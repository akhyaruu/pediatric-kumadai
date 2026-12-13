"""
MVCBM that uses the clinical/lab columns in ex_features only as an auxiliary training target: during the concept stage
the fused image representation also has to predict the (standardised) clinical features. The clinical features are
never an input, so predictions at test time come from the images alone. Selected with aux_clinical: True.
"""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn import utils

from networks import MVCBM, encode_views


class AuxClinicalMVCBM(MVCBM):
    def __init__(self, config):
        super().__init__(config)
        if self.aggregator != "lstm" or self.attention or self.fusion:
            raise ValueError("AuxClinicalMVCBM supports aggregator 'lstm' without attention and without fusion")
        aux_dim = config.get("aux_hidden_dim", 64)
        num_aux = len(config["ex_features"])
        # "c_" prefix: trained in the concept stage, frozen in the target stage like the rest of the concept model
        self.c_aux = nn.Sequential(nn.Linear(self.hidden_size, aux_dim), nn.ReLU(), nn.Linear(aux_dim, num_aux))
        self.register_buffer("aux_mean", torch.zeros(num_aux))
        self.register_buffer("aux_std", torch.ones(num_aux))
        self.aux_pred = None

    def set_aux_stats(self, mean, std):
        self.aux_mean.copy_(torch.as_tensor(mean, dtype=torch.float32))
        self.aux_std.copy_(torch.as_tensor(std, dtype=torch.float32))

    def aux_loss(self, ex_feat):
        target = (ex_feat.float() - self.aux_mean) / self.aux_std
        return F.mse_loss(self.aux_pred.float(), target)

    def forward(self, images_seq, mask, ex_feat, intervention_concept_ids=None, concepts_true=None):
        encoded_seq = encode_views(self.c_encoder, images_seq, mask)
        lengths = torch.sum(mask, dim=1).cpu()
        packed = utils.rnn.pack_padded_sequence(encoded_seq, lengths, batch_first=True, enforce_sorted=False)
        _, (hn, _) = self.c_rnn(packed)
        joint_repr = hn.squeeze(0)
        self.aux_pred = self.c_aux(joint_repr)

        concepts_pred = F.relu(self.c_fc1(joint_repr))
        concepts_pred = F.relu(self.c_fc2(concepts_pred))
        concepts_pred = torch.sigmoid(self.c_fc3(concepts_pred))

        if intervention_concept_ids is not None:
            for concept_idx in range(self.num_concepts):
                if concept_idx in intervention_concept_ids:
                    concepts_pred[:, concept_idx] = concepts_true[:, concept_idx]

        target_pred_logits = F.relu(self.t_fc1(concepts_pred))
        target_pred_logits = self.t_fc2(target_pred_logits)
        if self.num_classes == 2:
            target_pred_probs = torch.sigmoid(target_pred_logits)
        else:
            target_pred_probs = torch.softmax(target_pred_logits, 1)
        return concepts_pred, target_pred_probs, target_pred_logits, None


def clinical_stats(dataset):
    """Mean and std of the ex_features columns over the given (training) dataset, read from the data dictionary."""
    rows = np.array([[v[2][i] for i in dataset.feat_idx] for v in dataset.labels.values()], dtype=np.float64)
    std = rows.std(axis=0)
    std[std < 1e-6] = 1.0
    return rows.mean(axis=0), std
