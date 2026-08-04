#!/usr/bin/env python3
"""Auditable reference implementation of the frozen thesis formula.

This small module is intended for documentation, unit tests, and downstream
analysis. The historical Stage 08R12 shell/Python scoring scripts remain the
source of record for the experiments reported in the thesis.
"""

from __future__ import annotations

import math

FORMULA_NAME = "BOTH_STRONG_B020_G010"
YES_COEFFICIENT = 0.20
NO_COEFFICIENT = 0.10


def locked_relation_score(
    base_score: float,
    augmented_score: float,
    c_yes: float,
    c_no: float,
    residual_scale: float,
) -> float:
    """Apply Stage 08R12F-V2 to one raw HiFi metric.

    Args:
        base_score: ``B``, the raw score without relation insertion.
        augmented_score: ``A``, the raw score after relation insertion.
        c_yes: accepted verifier evidence for the item.
        c_no: rejected all-NO verifier evidence for the item.
        residual_scale: locked metric/scope normalization scale.

    Returns:
        ``B + max(0, A-B) + 0.20*C_yes*scale - 0.10*C_no*scale``.
    """
    values = (base_score, augmented_score, c_yes, c_no, residual_scale)
    if not all(math.isfinite(float(value)) for value in values):
        raise ValueError("all formula inputs must be finite")
    if residual_scale < 0:
        raise ValueError("residual_scale must be non-negative")

    positive_residual = max(0.0, augmented_score - base_score)
    return (
        base_score
        + positive_residual
        + YES_COEFFICIENT * c_yes * residual_scale
        - NO_COEFFICIENT * c_no * residual_scale
    )
