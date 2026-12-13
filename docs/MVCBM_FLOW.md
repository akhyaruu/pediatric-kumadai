# MVCBM flow in pediatric-kumadai

Pointers to the code that runs each step of the MVCBM. References use file and function/class names (not line
numbers, which shift easily).

```
View 1..n ─► ResNet-18 (shared weights) ─► LSTM fusion ─► Concepts (sigmoid) ─► Diagnosis (sigmoid)
                                                               ▲
                                                 clinician intervention (optional)
```

## 1. Data (local, run once)

| Step | Code |
|---|---|
| Remove markers from the images (DeepFill), crop + pad to 400×400 | `prepare_data.py`: `step_deepfill`, `step_crop` → `DeepFill/`, `datasets/preprocessing.py` |
| Build the data dictionary per patient | `prepare_data.py`: `step_dict` → `datasets/generate_app_data.py`: `generate_files` |
| 90/10 train/test split per patient (stratified, seed 42) | `prepare_data.py`: `step_split` (use `--test-codes` to fix the split) |
| Impute tabular features (KNN, k=1, fitted on train; clinical and ultrasound columns separately) | `prepare_data.py`: `step_impute` |

- Concept list: `prepare_data.py` → `CONCEPTS` (order = c0, c1, …). The concepts must also be in
  `generate_app_data.py` → `TABULAR_FEATURES`.
- One dictionary entry: `{US_Number: [image files, diagnosis label, tabular features, concept values]}`.
  Tabular features = the 24 clinical/lab columns (`CLINICAL_FEATURES`) + the concepts; the MVCBM does not use them.
- Missing ultrasound findings (NaN) are set to 0 = "absent": `generate_app_data.py` → `update_feature_values`.
- Views are sorted by their view number (101.2 before 101.10): `generate_app_data.py` → `build_img_dict`.

## 2. Dataset → batch

`datasets/app_dataset.py` → `AppendicitisDataset.__getitem__`

- Each image: CLAHE (`hist_equal`), random augmentation (training data only), converted to 3 channels, ImageNet
  normalisation.
- Padded to 20 views (`MAX_VIEWS`); empty slots get the file name `padding.bmp`.
- Returns `images`, `label`, `concepts`, `features`, `file_names`.
- `features` is always empty as long as `ex_features: []` in the config, so clinical data never reach the model.
- Concepts used: the first `num_concepts` of the dictionary (`concept_ids`).

The mask of real vs. padded views is built in the training/validation loop:
`mask = batch_names != "padding.bmp"` (`train_mvcbm.py` → `_train_one_epoch_mvcbm`, `validate.py`).

## 3. Model

`networks.py` → `create_model` → class `MVCBM` (`__init__` and `forward`)

| Block in the diagram | Code | Notes |
|---|---|---|
| ResNet-18, shared weights | `ResNet18Encoder`, `ResNet18`, `encode_views` | ImageNet weights: `pretrained_models/resnet/resnet18-5c106cde.pth` (loaded by `_load_resnet_weights`). The 512-value feature vector is taken from the `avgpool` layer. Only real views are encoded. |
| LSTM fusion | `self.c_rnn` (`nn.LSTM`) | The view sequence is wrapped with `pack_padded_sequence`, so padding is ignored; patient summary = last hidden state (`joint_repr`). Any `aggregator` other than `'lstm'` (e.g. `'mean'`) = mean over views. |
| Concepts | `self.c_fc1` → `self.c_fc2` → `self.c_fc3` + sigmoid | 512 → 256 → 64 → `num_concepts`, ReLU in between. |
| Clinician intervention | arguments `intervention_concept_ids`, `concepts_true` | The selected concept predictions are replaced by the true values before the diagnosis head. |
| Diagnosis | `self.t_fc1` → `self.t_fc2` + sigmoid | `num_concepts` → `t_hidden_dim` (5) → 1, ReLU in between. Input is the concepts only (+ `ex_feat` if `fusion`, not used). |

`forward` returns `concepts_pred, target_pred_probs, target_pred_logits, attn_weights`.

## 4. Training (sequential)

`train_mvcbm.py`: `run` → `load_config` → `train_mvcbm` (or `train_mvcbm_kfold` if `validate: True`)

1. **Concept stage** (`mode = "c"`, `c_epochs`, `c_learning_rate`): the `t_*` modules are frozen; ResNet + LSTM +
   concept head are trained with `summed_concepts_loss`.
2. **Diagnosis stage** (`mode = "t"`, `t_epochs`, `t_learning_rate`): all modules except `t_*` are frozen, BatchNorm
   is set to eval (`set_bn_to_eval`); only the diagnosis head is trained with `target_loss`.
3. `joint` mode (`j_epochs`): everything is trained at once with `target_loss + alpha × summed_concepts_loss`.

- Loss: `loss.py` → `create_loss` → `MVCBLoss` (BCE per concept + BCE for the diagnosis).
- Class weights: diagnosis via `compute_class_weight("balanced")`, concepts via `calc_concept_weights` /
  `calc_concept_sample_weights` (`loss.py`).
- Optimizer: `create_optimizer` (Adam; only the parameters that are not frozen).
- One epoch: `_train_one_epoch_mvcbm`; AMP fp16 via `_autocast` / `_backward_step` (`amp: True`).

## 5. Evaluation and outputs

- `validate.py` → `validate_epoch_mvcbm`: losses + metrics on the test set (in the final training only at the last
  epoch, unless `validate_every_epoch: True`).
- Metrics: `utils/metrics.py` (`calc_tMetrics`: AUROC and AUPR of the diagnosis; `calc_concept_auroc`: AUROC per concept,
  NaN if the set has only one class). No other metrics are computed.
- Outputs in `log_directory`: log file, `checkpoints/final_model_<run_name>_<experiment_name>.pth`.
- `train_mvcbm` returns the test values of the last epoch (`t_loss`, `c_loss`, `total_loss`, `t_auroc`, `t_aupr`,
  `c<i>_loss`, `c<i>_auroc`, `c_mean_auroc`) → used by the notebook.

## 6. Running

- Configs: `configs/mvcbm_seq_lstm_diag_{2c,5c,9c}.yaml` (differ only in `num_concepts`, `run_name`,
  `log_directory`).
- Kaggle: `pediatric-kumadai.ipynb` → `kaggle_setup.find_data` (searches `/kaggle/input` for the data) →
  `kaggle_setup.kaggle_overrides` → `train_mvcbm.run` → `kaggle_setup.compare_runs`.
- Local: `python train_mvcbm.py --config configs/mvcbm_seq_lstm_diag_9c.yaml --seed 42`.
