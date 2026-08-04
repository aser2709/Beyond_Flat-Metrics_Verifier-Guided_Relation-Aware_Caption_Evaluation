from __future__ import annotations

import importlib.util
import math
import unittest
from pathlib import Path

MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "relation_scoring"
    / "locked_formula_reference.py"
)
SPEC = importlib.util.spec_from_file_location("locked_formula_reference", MODULE_PATH)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"Could not load {MODULE_PATH}")
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)

FORMULA_NAME = MODULE.FORMULA_NAME
NO_COEFFICIENT = MODULE.NO_COEFFICIENT
YES_COEFFICIENT = MODULE.YES_COEFFICIENT
locked_relation_score = MODULE.locked_relation_score


class LockedFormulaReferenceTests(unittest.TestCase):
    def test_frozen_identity(self) -> None:
        self.assertEqual(FORMULA_NAME, "BOTH_STRONG_B020_G010")
        self.assertEqual(YES_COEFFICIENT, 0.20)
        self.assertEqual(NO_COEFFICIENT, 0.10)

    def test_positive_residual_and_verifier_terms(self) -> None:
        value = locked_relation_score(
            base_score=0.40,
            augmented_score=0.55,
            c_yes=0.75,
            c_no=0.20,
            residual_scale=0.10,
        )
        expected = 0.40 + 0.15 + 0.20 * 0.75 * 0.10 - 0.10 * 0.20 * 0.10
        self.assertTrue(math.isclose(value, expected, rel_tol=0.0, abs_tol=1e-12))

    def test_negative_augmented_delta_is_clamped(self) -> None:
        value = locked_relation_score(
            base_score=0.60,
            augmented_score=0.20,
            c_yes=0.0,
            c_no=0.0,
            residual_scale=0.30,
        )
        self.assertEqual(value, 0.60)

    def test_zero_scale_reduces_to_base_plus_positive_residual(self) -> None:
        self.assertEqual(
            locked_relation_score(0.25, 0.40, 1.0, 1.0, 0.0),
            0.40,
        )

    def test_non_finite_inputs_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            locked_relation_score(float("nan"), 0.4, 0.0, 0.0, 0.1)

    def test_negative_scale_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            locked_relation_score(0.2, 0.4, 0.0, 0.0, -0.1)


if __name__ == "__main__":
    unittest.main()
