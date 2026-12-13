"""
Utility functions for validating MVCBM and SSMVCBM models
"""
import numpy as np
import torch
from utils.metrics import calc_concept_auroc, calc_tMetrics


def validate_epoch_mvcbm(epoch, config, model, dataloader, loss_fn, fold=None, roc=None, prc=None):
    """
    Run a validation round for an MVCBM
    """
    model.eval()

    t_true_total = torch.Tensor()
    t_probs_total = torch.Tensor()
    c_true_total = torch.Tensor()
    c_probs_total = torch.Tensor()

    total = 0
    val_target_loss = 0
    val_concepts_loss = [0] * config["num_concepts"]
    val_summed_concepts_loss = 0
    val_total_loss = 0
    c_aurocs = []

    for k, batch in enumerate(dataloader):
        batch_images, target_true, batch_names = batch["images"], batch["label"], batch["file_names"]
        batch_images = batch_images.to(device=config["device"], dtype=torch.float32)
        target_true = target_true.to(device=config["device"], dtype=torch.float32)
        if config['dataset'] == 'app':
            batch_names = np.array(list(map(list, zip(*batch_names))), dtype=object)

        if config['dataset'] == 'app':
            mask = torch.tensor(batch_names != "padding.bmp").to(config["device"])
        elif config['dataset'] == 'mawa':
            mask = torch.ones((batch_images.shape[0], config['num_views'])).to(config['device'])
        elif config['dataset'] == 'synthetic':
            mask = torch.ones((batch_images.shape[0], config['num_views'])).to(config['device'])

        concepts_true = batch["concepts"].to(config["device"])
        clinical_feat = batch["features"].to(config["device"])
        total += batch_images.size(0)

        with torch.no_grad():
            if model.name in ["MVCBM", "CBM", "Dummy"]:
                # Forward pass
                concepts_pred, target_pred_probs, target_pred_logits, attn_weights = model(
                    batch_images, mask, clinical_feat)
                target_pred_probs = target_pred_probs.squeeze(1)
                target_pred_logits = target_pred_logits.squeeze(1)
                # Calculate the loss
                loss_fn.target_class_weight = None
                loss_fn.target_sample_weight = None
                loss_fn.c_weights = None
                target_loss, concepts_loss, summed_concepts_loss, total_loss = loss_fn(
                    concepts_pred, concepts_true, target_pred_probs, target_pred_logits, target_true)
                val_target_loss += target_loss.item() * batch_images.size(0)
                for concept_idx in range(len(val_concepts_loss)):
                    val_concepts_loss[concept_idx] += concepts_loss[concept_idx].item() * batch_images.size(0)
                val_summed_concepts_loss += summed_concepts_loss.item() * batch_images.size(0)
                val_total_loss += total_loss.item() * batch_images.size(0)
            else:
                # Forward pass
                target_pred = model(concepts_true, clinical_feat).squeeze(1)
                # Calculate loss
                loss_fn.target_class_weight = None
                loss_fn.target_sample_weight = None
                loss_fn.c_weights = None
                target_loss = loss_fn(target_pred, target_true)
                val_target_loss += target_loss.item() * batch_images.size(0)
                val_total_loss = val_target_loss
                target_pred_probs = target_pred

            # If last batch_size == 1
            if not target_pred_probs.shape:
                target_pred_probs = target_pred_probs.unsqueeze(0)

            # Append the results
            t_true_total = torch.cat((t_true_total, target_true.cpu()))
            t_probs_total = torch.cat((t_probs_total, target_pred_probs.cpu()))
            if model.name in ["MVCBM", "CBM", "Dummy"]:
                c_true_total = torch.cat((c_true_total, concepts_true.cpu()))
                c_probs_total = torch.cat((c_probs_total, concepts_pred.cpu()))

    if model.name in ["MVCBM", "CBM", "Dummy"]:
        for concept_idx in range(len(val_concepts_loss)):

            if len(np.unique(c_true_total[:, concept_idx].numpy())) != 2:
                print(np.unique(c_true_total[:, concept_idx].numpy()))
                print(f"Concept {concept_idx} has only one unique outcome value in the validation set!")
            c_aurocs.append(calc_concept_auroc(c_true_total[:, concept_idx], c_probs_total[:, concept_idx]))

    t_metrics = calc_tMetrics(t_true_total, t_probs_total)
    if fold is not None:
        roc.update(epoch + 1, fold, t_true_total, t_probs_total)
        prc.update(epoch + 1, fold, t_true_total, t_probs_total)

    model.train()

    return val_target_loss / total, [val_concepts_loss[i] / total for i in range(len(val_concepts_loss))], \
           val_summed_concepts_loss / total, val_total_loss / total, t_metrics, c_aurocs


def validate_epoch_ssmvcbm(epoch, mode, config, model, dataloader, loss_fn, beta, gamma, fold=None, roc=None, prc=None):
    """
    Run a validation round for an SSMVCBM
    """
    model.eval()

    true_total = torch.Tensor()
    probs_total = torch.Tensor()

    total = 0
    val_loss = 0
    val_s_concepts_loss = [0]*config["num_s_concepts"] if mode == "sc" else None
    c_aurocs = [] if mode == "sc" else None

    us_concepts_sample = torch.Tensor().to(device=config["device"])

    for k, batch in enumerate(dataloader):

        batch_images, target_true, batch_names = batch["images"], batch["label"], batch["file_names"]
        batch_images = batch_images.to(device=config["device"], dtype=torch.float32)
        target_true = target_true.to(device=config["device"], dtype=torch.float32)
        if config['dataset'] == 'app':
            batch_names = np.array(list(map(list, zip(*batch_names))), dtype=object)

        if config['dataset'] == 'app':
            mask = torch.tensor(batch_names != "padding.bmp").to(config["device"])
        elif config['dataset'] == 'mawa':
            mask = torch.ones((batch_images.shape[0], config['num_views'])).to(config['device'])
        elif config['dataset'] == 'synthetic':
            mask = torch.ones((batch_images.shape[0], config['num_views'])).to(config['device'])

        concepts_true = batch["concepts"].to(config["device"])
        clinical_feat = batch["features"].to(config["device"])
        total += batch_images.size(0)

        with torch.no_grad():
            # Forward pass
            s_concepts_pred, us_concepts_pred, s_attn_weights, us_attn_weights, discr_concepts_pred, \
            target_pred_probs, target_pred_logits = model(batch_images, mask, clinical_feat)
            target_pred_probs = target_pred_probs.squeeze(1)
            target_pred_logits = target_pred_logits.squeeze(1)
            us_concepts_sample = torch.cat((us_concepts_sample, us_concepts_pred))

            # Calculate the loss
            loss_fn.target_class_weight = None
            loss_fn.target_sample_weight = None
            loss_fn.c_weights = None
            target_loss, s_concepts_loss, summed_s_concepts_loss, summed_discr_concepts_loss, summed_gen_concepts_loss, us_corr_loss = \
                loss_fn(s_concepts_pred, discr_concepts_pred, concepts_true, target_pred_probs, target_pred_logits,
                        target_true, us_concepts_sample)
            if mode == "t":
                val_loss += target_loss.item()*batch_images.size(0)
                true_total = torch.cat((true_total, target_true.cpu()))
                probs_total = torch.cat((probs_total, target_pred_probs.cpu()))
            elif mode == "sc":
                for concept_idx in range(len(val_s_concepts_loss)):
                    val_s_concepts_loss[concept_idx] += s_concepts_loss[concept_idx].item()*batch_images.size(0)
                val_loss += summed_s_concepts_loss.item()*batch_images.size(0)
                true_total = torch.cat((true_total, concepts_true.cpu()))
                probs_total = torch.cat((probs_total, s_concepts_pred.cpu()))
            elif mode == "usc":
                val_loss += target_loss.item()*batch_images.size(0) + beta*summed_gen_concepts_loss.item()*batch_images.size(0)
            else:
                val_loss += summed_discr_concepts_loss.item()*batch_images.size(0)

    val_loss = val_loss/total

    val_s_concepts_loss_norm, t_metrics, us_cov = None, None, None
    if mode == "t":
        c_aurocs = None
        t_metrics = calc_tMetrics(true_total, probs_total)
        if fold is not None:
            roc.update(epoch+1, fold, true_total, probs_total)
            prc.update(epoch+1, fold, true_total, probs_total)

    elif mode == "sc":
        for concept_idx in range(len(val_s_concepts_loss)):
            if len(np.unique(true_total[:, concept_idx].numpy())) != 2:
                print(np.unique(true_total[:, concept_idx].numpy()))
                print(f"Concept {concept_idx} has only one unique outcome value in the validation set!")
            c_aurocs.append(calc_concept_auroc(true_total[:, concept_idx], probs_total[:, concept_idx]))
        val_s_concepts_loss_norm = [val_s_concepts_loss[i]/total for i in range(len(val_s_concepts_loss))]

    elif mode == "usc":
        val_loss += gamma*us_corr_loss.item()
        us_cov = torch.cov(us_concepts_sample.T).cpu()

    model.train()

    return val_loss, val_s_concepts_loss_norm, t_metrics, c_aurocs, us_cov
