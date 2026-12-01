"""
Teacher for the teacher-student method: an MVCBM whose concept head also receives clinical/lab features
(privileged information, used during training only). Selected with clinical_branch: True in the config; the
clinical columns are given in ex_features.
"""

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn import utils

from networks import MVCBM, encode_views


class TeacherMVCBM(MVCBM):
    def __init__(self, config):
        super().__init__(config)
        if self.aggregator != "lstm" or self.attention or self.fusion:
            raise ValueError("TeacherMVCBM supports aggregator 'lstm' without attention and without fusion")
        clinical_dim = config.get("clinical_hidden_dim", 32)
        self.c_clinical = nn.Sequential(
            nn.Linear(len(config["ex_features"]), clinical_dim),
            nn.ReLU(),
            nn.Linear(clinical_dim, clinical_dim),
            nn.ReLU(),
        )
        self.c_fc1 = nn.Linear(self.hidden_size + clinical_dim, 256)

    def forward(self, images_seq, mask, ex_feat, intervention_concept_ids=None, concepts_true=None):
        encoded_seq = encode_views(self.c_encoder, images_seq, mask)
        lengths = torch.sum(mask, dim=1).cpu()
        packed = utils.rnn.pack_padded_sequence(encoded_seq, lengths, batch_first=True, enforce_sorted=False)
        _, (hn, _) = self.c_rnn(packed)
        joint_repr = torch.cat((hn.squeeze(0), self.c_clinical(ex_feat.float())), dim=1)

        concepts_pred = F.relu(self.c_fc1(joint_repr))
        concepts_pred = F.relu(self.c_fc2(concepts_pred))
        concepts_pred = torch.sigmoid(self.c_fc3(concepts_pred))

        if intervention_concept_ids is not None:
            for concept_idx in range(self.num_concepts):
                if concept_idx in intervention_concept_ids:
                    concepts_pred[:, concept_idx] = concepts_true[:, concept_idx]

        # The diagnosis head sees the concepts only; it is used for evaluation, not for distillation
        target_pred_logits = F.relu(self.t_fc1(concepts_pred))
        target_pred_logits = self.t_fc2(target_pred_logits)
        if self.num_classes == 2:
            target_pred_probs = torch.sigmoid(target_pred_logits)
        else:
            target_pred_probs = torch.softmax(target_pred_logits, 1)
        return concepts_pred, target_pred_probs, target_pred_logits, None
