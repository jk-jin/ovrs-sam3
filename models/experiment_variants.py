from __future__ import annotations

import torch
from torch.nn import functional as F


def semantic_presence_logits(semantic_logits, presence_logits):
    """Return logits whose sigmoid is semantic probability times presence once.

    Compute in float32 to keep tiny probabilities accurate under AMP. The
    caller still merges aliases only after this per-prompt modulation.
    """
    log_probability = F.logsigmoid(semantic_logits.float()) + F.logsigmoid(presence_logits.float())
    return log_probability - torch.log(-torch.expm1(log_probability))


def semantic_instance_logits(semantic_logits, instance_logits, matching_logits,
                             presence_logits, confidence_threshold=0.5):
    """Fuse semantic probabilities with all confident, score-weighted instances.

    Inputs: semantic [N,1,H,W], instances [N,Q,H,W], matching [N,Q,1],
    presence [N,1]. Instance confidence is sigmoid(matching)*sigmoid(presence).
    Semantic responses are not presence-gated. Fusion occurs on the decoder grid.
    """
    confidence = matching_logits.float().sigmoid().squeeze(-1)
    confidence = confidence * presence_logits.float().sigmoid().reshape(-1, 1)
    fused = []
    for semantic, masks, scores in zip(semantic_logits, instance_logits, confidence):
        keep = scores >= confidence_threshold
        probability = semantic.float().sigmoid()
        if keep.any():
            weighted = masks[keep].float().sigmoid() * scores[keep, None, None]
            probability = torch.maximum(probability, weighted.amax(dim=0, keepdim=True))
        # Finite logits allow the shared semantic adapter to apply sigmoid once.
        fused.append(torch.logit(probability.clamp(1e-6, 1 - 1e-6)))
    return torch.stack(fused)
