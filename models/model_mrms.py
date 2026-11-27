import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.utils import initialize_weights


class MWGAAttention(nn.Module):
    """Multi-Instance Weight-learning Gated Attention."""

    def __init__(self, input_dim=512, attention_dim=256, dropout=0.2):
        super(MWGAAttention, self).__init__()
        self.attention_a = nn.Sequential(
            nn.Linear(input_dim, attention_dim),
            nn.Tanh(),
            nn.Dropout(dropout),
        )
        self.attention_b = nn.Sequential(
            nn.Linear(input_dim, attention_dim),
            nn.Sigmoid(),
            nn.Dropout(dropout),
        )
        self.attention_c = nn.Linear(attention_dim, 1)

    def forward(self, h, attention_only=False):
        a = self.attention_a(h)
        b = self.attention_b(h)
        raw_attention = self.attention_c(a * b).transpose(1, 0)

        if attention_only:
            return raw_attention

        attention = F.softmax(raw_attention, dim=1)
        embedding = torch.mm(attention, h)
        return embedding, attention, raw_attention


class MRMSBranch(nn.Module):
    def __init__(self, input_dim=512, embed_dim=512, attention_dim=256, dropout=0.2):
        super(MRMSBranch, self).__init__()
        self.projector = nn.Sequential(
            nn.Linear(input_dim, embed_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.attention = MWGAAttention(embed_dim, attention_dim, dropout)
        self.instance_classifier = nn.Linear(embed_dim, 2)

    def forward(self, features, attention_only=False):
        h = self.projector(features)
        if attention_only:
            return self.attention(h, attention_only=True)

        embedding, attention, raw_attention = self.attention(h)
        return embedding, attention, raw_attention, h


class MRMSMIL(nn.Module):
    """
    MRMS weakly supervised model.

    The model keeps tumor and axillary lymph node features in two parallel MWGA
    branches, applies top-k pseudo-label instance supervision, and fuses the
    pathology embedding with a clinical risk score for final pCR prediction.
    """

    def __init__(
        self,
        input_dim=512,
        embed_dim=512,
        attention_dim=256,
        fusion_hidden_dim=256,
        clinical_dim=0,
        n_classes=2,
        dropout=0.2,
        k_sample=10,
        instance_loss_fn=None,
        use_clinical=True,
    ):
        super(MRMSMIL, self).__init__()
        self.tumor_branch = MRMSBranch(input_dim, embed_dim, attention_dim, dropout)
        self.aln_branch = MRMSBranch(input_dim, embed_dim, attention_dim, dropout)
        self.n_classes = n_classes
        self.k_sample = k_sample
        self.instance_loss_fn = instance_loss_fn or nn.CrossEntropyLoss()
        self.use_clinical = use_clinical
        self.clinical_dim = clinical_dim

        if clinical_dim > 0:
            self.clinical_risk = nn.Linear(clinical_dim, 1)
        else:
            self.clinical_risk = None

        fusion_input_dim = embed_dim * 2 + (1 if use_clinical else 0)
        self.fusion = nn.Sequential(
            nn.Linear(fusion_input_dim, fusion_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden_dim, fusion_hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden_dim // 2, n_classes),
        )

        initialize_weights(self)

    def relocate(self):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(device)

    @staticmethod
    def _as_feature_matrix(features):
        if features.dim() == 1:
            features = features.unsqueeze(0)
        if features.dim() != 2:
            raise ValueError("MRMSMIL expects feature tensors shaped [n_tiles, dim].")
        return features.float()

    @staticmethod
    def _target(length, value, device):
        return torch.full((length,), value, device=device).long()

    def _clinical_score(self, clinical_features, clinical_score, device):
        if not self.use_clinical:
            return None

        if clinical_score is not None:
            clinical_score = torch.as_tensor(clinical_score, device=device).float()
            return clinical_score.view(1, 1)

        if self.clinical_risk is not None and clinical_features is not None:
            clinical_features = torch.as_tensor(clinical_features, device=device).float().view(1, -1)
            return torch.sigmoid(self.clinical_risk(clinical_features))

        return torch.zeros((1, 1), device=device)

    def _branch_instance_loss(self, attention, h, classifier):
        device = h.device
        n_instances = h.size(0)
        if n_instances == 0:
            return torch.tensor(0.0, device=device), np.array([]), np.array([])

        k = min(self.k_sample, n_instances)
        scores = attention.view(-1)
        top_ids = torch.topk(scores, k=k, largest=True).indices
        bottom_ids = torch.topk(scores, k=k, largest=False).indices

        instances = torch.cat([h.index_select(0, top_ids), h.index_select(0, bottom_ids)], dim=0)
        targets = torch.cat([self._target(k, 1, device), self._target(k, 0, device)], dim=0)
        logits = classifier(instances)
        preds = torch.topk(logits, 1, dim=1).indices.squeeze(1)
        loss = self.instance_loss_fn(logits, targets)

        return loss, preds.detach().cpu().numpy(), targets.detach().cpu().numpy()

    def forward(
        self,
        tumor_features,
        aln_features,
        clinical_features=None,
        clinical_score=None,
        label=None,
        instance_eval=False,
        return_features=False,
        attention_only=False,
    ):
        tumor_features = self._as_feature_matrix(tumor_features)
        aln_features = self._as_feature_matrix(aln_features)
        device = tumor_features.device

        if attention_only:
            return {
                "tumor": self.tumor_branch(tumor_features, attention_only=True),
                "aln": self.aln_branch(aln_features, attention_only=True),
            }

        tumor_embedding, tumor_attention, tumor_raw_attention, tumor_h = self.tumor_branch(tumor_features)
        aln_embedding, aln_attention, aln_raw_attention, aln_h = self.aln_branch(aln_features)

        pathology_embedding = torch.cat([tumor_embedding, aln_embedding], dim=1)
        clinical_risk = self._clinical_score(clinical_features, clinical_score, device)

        if clinical_risk is not None:
            fusion_input = torch.cat([pathology_embedding, clinical_risk], dim=1)
        else:
            fusion_input = pathology_embedding

        logits = self.fusion(fusion_input)
        y_prob = F.softmax(logits, dim=1)
        y_hat = torch.topk(logits, 1, dim=1).indices

        results_dict = {}
        if instance_eval:
            tumor_loss, tumor_preds, tumor_targets = self._branch_instance_loss(
                tumor_attention, tumor_h, self.tumor_branch.instance_classifier
            )
            aln_loss, aln_preds, aln_targets = self._branch_instance_loss(
                aln_attention, aln_h, self.aln_branch.instance_classifier
            )
            instance_loss = 0.5 * (tumor_loss + aln_loss)
            results_dict.update(
                {
                    "instance_loss": instance_loss,
                    "tumor_instance_loss": tumor_loss,
                    "aln_instance_loss": aln_loss,
                    "inst_preds": np.concatenate([tumor_preds, aln_preds]),
                    "inst_labels": np.concatenate([tumor_targets, aln_targets]),
                }
            )

        if return_features:
            results_dict.update(
                {
                    "pathology_embedding": pathology_embedding,
                    "clinical_risk": clinical_risk,
                    "fusion_input": fusion_input,
                }
            )

        raw_attention = {"tumor": tumor_raw_attention, "aln": aln_raw_attention}
        return logits, y_prob, y_hat, raw_attention, results_dict


class MRMSTabularFusion(nn.Module):
    """Fusion head for the CSV data where WSI branch outputs are precomputed."""

    def __init__(self, pathology_dim=3, hidden_dim=32, n_classes=2, dropout=0.25):
        super(MRMSTabularFusion, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(pathology_dim + 1, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, n_classes),
        )
        initialize_weights(self)

    def forward(self, pathology_features, clinical_score):
        if pathology_features.dim() == 1:
            pathology_features = pathology_features.unsqueeze(0)
        if clinical_score.dim() == 1:
            clinical_score = clinical_score.unsqueeze(1)

        logits = self.net(torch.cat([pathology_features.float(), clinical_score.float()], dim=1))
        y_prob = F.softmax(logits, dim=1)
        y_hat = torch.topk(logits, 1, dim=1).indices
        return logits, y_prob, y_hat
