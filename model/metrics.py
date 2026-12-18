"""Segmentation metrics used by model/train_segformer.py.

The training cells call calculate_iou, calculate_dice and
calculate_pixel_accuracy, but the cell that defined them was not committed.
This file restores them, written during the 2026 write-up, and adds one
thing the original numbers did not show: the score of the arm class on its
own.

With two classes, "mean IoU" averages the arm with the background. The
background covers most of every frame and scores close to 1, so the mean
always sits above the arm-only score.

Inputs are integer label maps of shape (N, H, W) as numpy arrays or torch
tensors (0 = background, 1 = arm). Each function returns per-class values.
"""
from __future__ import annotations

import numpy as np


def _np(x):
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x)


def _per_class(pred, target, num_classes, fn, eps):
    pred, target = _np(pred), _np(target)
    out = []
    for c in range(num_classes):
        p, t = pred == c, target == c
        inter = np.logical_and(p, t).sum()
        out.append(fn(inter, p.sum(), t.sum(), eps))
    return np.array(out, dtype=float)


def calculate_iou(pred, target, num_classes=2, eps=1e-6):
    """Per-class IoU over the whole batch. .mean() gives the reported mean IoU."""
    return _per_class(pred, target, num_classes,
                      lambda i, p, t, e: (i + e) / (p + t - i + e), eps)


def calculate_dice(pred, target, num_classes=2, eps=1e-6):
    """Per-class Dice over the whole batch."""
    return _per_class(pred, target, num_classes,
                      lambda i, p, t, e: (2 * i + e) / (p + t + e), eps)


def calculate_pixel_accuracy(pred, target):
    pred, target = _np(pred), _np(target)
    return float((pred == target).mean())


def arm_only_report(pred, target):
    """The numbers worth quoting for a single foreground object."""
    iou, dice = calculate_iou(pred, target), calculate_dice(pred, target)
    return {
        "arm_iou": float(iou[1]), "arm_dice": float(dice[1]),
        "background_iou": float(iou[0]), "mean_iou": float(iou.mean()),
        "pixel_accuracy": calculate_pixel_accuracy(pred, target),
        "arm_fraction_of_pixels": float((_np(target) == 1).mean()),
    }


if __name__ == "__main__":
    # Self-check on a synthetic frame: the arm covers 8% of a 512x512 image
    # and the prediction is off by a 3-pixel band along one edge.
    t = np.zeros((1, 512, 512), int)
    t[0, 100:300, 200:305] = 1
    p = t.copy()
    p[0, 100:300, 305:308] = 1
    for k, v in arm_only_report(p, t).items():
        print(f"{k:>24}: {v:.4f}")
