"""BCE-Tversky loss of the paper (Section 'Loss function', Eqs. 1-3).

L = w_bce * BCE + w_tversky * (1 - TI)^gamma, with
TI = (sum p*y + eps) / (sum p*y + alpha * sum p*(1-y) + beta * sum (1-p)*y + eps).
Both terms are computed per image over valid (non-padded) pixels and then
averaged over the minibatch. Paper values: alpha=0.2, beta=0.8, gamma=1,
w_bce=w_tversky=0.5, eps=1e-7.
"""

from __future__ import annotations

import argparse
from typing import Optional

import torch
from torch import nn
import torch.nn.functional as F


def valid_pixel_weights(targets: torch.Tensor, valid_mask: Optional[torch.Tensor]) -> torch.Tensor:
    return (
        torch.ones_like(targets, dtype=torch.float32) if valid_mask is None else valid_mask.float()
    )


def masked_bce(logits: torch.Tensor, targets: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    # Reduce in float32, including under autocast, and give each image equal weight.
    values = F.binary_cross_entropy_with_logits(logits.float(), targets.float(), reduction="none")
    numerator = (values * weights).flatten(start_dim=1).sum(dim=1)
    denominator = weights.flatten(start_dim=1).sum(dim=1).clamp_min(1.0)
    return (numerator / denominator).mean()


class TverskyLoss(nn.Module):
    def __init__(
        self,
        *,
        alpha: float = 0.2,
        beta: float = 0.8,
        gamma: float = 1.0,
        eps: float = 1e-7,
    ) -> None:
        super().__init__()
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.eps = float(eps)

    def forward(
        self, logits: torch.Tensor, targets: torch.Tensor, valid_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        weights = valid_pixel_weights(targets, valid_mask)
        probs_f = (torch.sigmoid(logits.float()) * weights).flatten(start_dim=1)
        targets_f = (targets.float() * weights).flatten(start_dim=1)

        tp = (probs_f * targets_f).sum(dim=1)
        fp = (probs_f * (1.0 - targets_f)).sum(dim=1)
        fn = ((1.0 - probs_f) * targets_f).sum(dim=1)

        score = (tp + self.eps) / (tp + self.alpha * fp + self.beta * fn + self.eps)
        loss = 1.0 - score
        if self.gamma != 1.0:
            loss = torch.pow(loss, self.gamma)
        return loss.mean()


class BCETverskyLoss(nn.Module):
    def __init__(
        self, *, alpha: float, beta: float, gamma: float, bce_weight: float, tversky_weight: float
    ) -> None:
        super().__init__()
        self.tversky = TverskyLoss(alpha=alpha, beta=beta, gamma=gamma)
        self.bce_weight = float(bce_weight)
        self.tversky_weight = float(tversky_weight)

    def forward(
        self, logits: torch.Tensor, targets: torch.Tensor, valid_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        weights = valid_pixel_weights(targets, valid_mask)
        return self.bce_weight * masked_bce(
            logits, targets, weights
        ) + self.tversky_weight * self.tversky(logits, targets, valid_mask)


def build_loss(args: argparse.Namespace) -> nn.Module:
    return BCETverskyLoss(
        alpha=args.tversky_alpha,
        beta=args.tversky_beta,
        gamma=args.tversky_gamma,
        bce_weight=args.bce_weight,
        tversky_weight=args.tversky_weight,
    )
