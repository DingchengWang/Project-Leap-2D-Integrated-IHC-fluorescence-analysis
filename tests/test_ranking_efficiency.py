"""Exact position-ranking parity against the retained pre-optimization source.

Only synthetic masks are used. No model, runtime loader, Fiji, or UI is loaded.
LEAP_RANKING_BASELINE may select the independently frozen assembly for acceptance.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import os
from pathlib import Path
import struct
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "engine/project_leap_2d"
CURRENT = ENGINE / "segmentation/candidate_selection.py"
BASELINE = Path(os.environ.get("LEAP_RANKING_BASELINE", str(
    ROOT / "Project Leap 2D V1.0.1/Analysis Package/project_leap_2d/segmentation/candidate_selection.py")))
BASELINE_SHA256 = "e858bf6b58bdbee2fc9d70d70bfbae547cb37d0ad40ff65232e439c73374d09f"
CONSTANT_NAMES = {
    "NEAR_DUPLICATE_CANDIDATE_IOU", "CHALLENGER_MIN_SCORE_MARGIN",
    "EXPECTED_Z_INTERVAL_COUNT", "PRE_DISTRIBUTION_BASELINE_CANDIDATE_FAMILIES",
    "EXPECTED_CANDIDATE_FAMILIES",
}
METRICS = (
    "structural_signal_coverage", "structural_precision", "unsupported_wide_fraction",
    "unanchored_area_fraction", "edge_proximity_area_fraction",
    "border_removed_area_fraction", "border_preserved_complete_area_fraction",
)


class CountingNumpy:
    def __init__(self):
        self.intersections = 0
        self.counts = 0

    def __getattr__(self, name):
        return getattr(np, name)

    def logical_and(self, *args, **kwargs):
        self.intersections += 1
        return np.logical_and(*args, **kwargs)

    def count_nonzero(self, *args, **kwargs):
        self.counts += 1
        return np.count_nonzero(*args, **kwargs)


class UnreadableMask:
    def __array__(self, *args, **kwargs):
        raise AssertionError("A later candidate was evaluated before its branch")


def load_ranking(path, numpy=np):
    namespace = {"np": numpy}
    for node in ast.parse((ENGINE / "settings.py").read_text()).body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id in CONSTANT_NAMES):
            namespace[node.targets[0].id] = eval(
                compile(ast.Expression(node.value), "<ranking constant>", "eval"), namespace)
    exec(compile(Path(path).read_text(), str(path), "exec"), namespace)
    return namespace


def synthetic_case(seed=7, shape=(31, 37), *, tied=False):
    rng = np.random.default_rng(seed)
    families = load_ranking(CURRENT)["PRE_DISTRIBUTION_BASELINE_CANDIDATE_FAMILIES"]
    masks = [rng.random(shape) < (.18 + .02 * (index % 6)) for index in range(18)]
    rows = []
    for index in range(18):
        row = {
            "candidate": index + 101,
            "candidate_module": ("morphology_baseline", "structural_refinement",
                                 "distributional_threshold")[index // 6],
            "candidate_family": families[index % 6] if index < 12 else "distributional_threshold",
            "z_start_0based": 7, "z_end_0based_inclusive": 18,
            "projection": "max", "z_mode": "fixed-window-1",
            "soma_supported_components": 3 if tied else int(rng.integers(0, 9)),
            "final_incomplete_border_touching_components": 0 if tied else int(rng.integers(0, 3)),
        }
        for metric in METRICS:
            raw = .5 if tied else float(rng.random())
            row[metric] = round(raw, 6)
            row["_raw_" + metric] = raw
        rows.append(row)
    if tied:
        masks = [masks[0].copy() for _ in masks]
    return masks, rows


def exact_value(value):
    if isinstance(value, (float, np.floating)):
        return ("float64", struct.pack("!d", float(value)).hex())
    if isinstance(value, dict):
        return {key: exact_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [exact_value(item) for item in value]
    return value


def evaluate(namespace, masks, rows, function="rank_position_production_candidates", **kwargs):
    changed_rows = copy.deepcopy(rows)
    try:
        result = namespace[function](masks, changed_rows, **kwargs)
        error = None
    except Exception as exc:
        result, error = None, (type(exc).__name__, str(exc))
    return exact_value(result), exact_value(changed_rows), error


class RankingEfficiencyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if hashlib.sha256(BASELINE.read_bytes()).hexdigest() != BASELINE_SHA256:
            raise AssertionError("The independent ranking baseline has changed")

    def compare(self, masks, rows, function="rank_position_production_candidates", **kwargs):
        before = [mask.copy() if isinstance(mask, np.ndarray) else mask for mask in masks]
        reference_np, current_np = CountingNumpy(), CountingNumpy()
        expected = evaluate(load_ranking(BASELINE, reference_np), masks, rows, function, **kwargs)
        actual = evaluate(load_ranking(CURRENT, current_np), masks, rows, function, **kwargs)
        self.assertEqual(actual, expected)
        for original, mask in zip(before, masks):
            if isinstance(mask, np.ndarray):
                np.testing.assert_array_equal(mask, original)
        return actual, reference_np, current_np

    def test_complete_ranking_exact_fields_across_fixed_random_cases(self):
        for seed in range(20):
            with self.subTest(seed=seed):
                actual, reference, current = self.compare(*synthetic_case(seed))
                self.assertIsNone(actual[2])
                self.assertEqual((reference.intersections, current.intersections), (234, 153))
                self.assertEqual((reference.counts, current.counts), (270, 189))

    def test_empty_full_duplicate_near_duplicate_and_strided_masks(self):
        for kind in ("empty", "full", "exact", "near", "strided", "uint8"):
            with self.subTest(kind=kind):
                masks, rows = synthetic_case(tied=True)
                if kind in ("empty", "full"):
                    masks = [np.full(mask.shape, kind == "full", dtype=bool) for mask in masks]
                elif kind == "exact":
                    masks = [masks[0]] * 18
                elif kind == "near":
                    masks = [np.ones((31, 37), dtype=bool) for mask in masks]
                    for index, mask in enumerate(masks):
                        mask[index, index] = False
                elif kind == "strided":
                    masks = [mask[::-1, ::2] for mask in masks]
                elif kind == "uint8":
                    masks = [mask.astype(np.uint8) * 3 for mask in masks]
                actual, _, _ = self.compare(masks, rows)
                self.assertIsNone(actual[2])
                self.assertEqual(actual[0][0], 0)

    def test_guard_acceptance_and_rejection_match_all_details(self):
        for reject in (False, True):
            masks, rows = synthetic_case(tied=True)
            for row in rows[12:]:
                for key in METRICS:
                    row[key] = row["_raw_" + key] = 1.0 if key in METRICS[:2] else 0.0
                if reject:
                    row["final_incomplete_border_touching_components"] = 10
            actual, _, _ = self.compare(masks, rows)
            self.assertIsNone(actual[2])
            self.assertEqual(actual[0][1]["guard"]["passed"], not reject)
            self.assertEqual(actual[0][0], 0 if reject else 12)

    def test_failed_candidates_do_not_evaluate_later_masks(self):
        for failed, expected_counts in ((0, (0, 0)), (7, (15, 15)), (13, (81, 66))):
            masks, rows = synthetic_case()
            rows[failed]["error"] = "synthetic failure"
            for index in range(6 if failed < 12 else 12, 18):
                masks[index] = UnreadableMask()
            actual, reference, current = self.compare(masks, rows)
            self.assertEqual((reference.intersections, current.intersections), expected_counts)
            if failed == 0:
                self.assertEqual(actual[2][0], "RuntimeError")
            else:
                self.assertIsNone(actual[2])

    def test_validation_and_ranking_errors_match_partial_row_mutation(self):
        for kind in ("mask_count", "row_count", "module_order", "z", "duplicate_id",
                     "family", "metric", "shape6", "shape12"):
            with self.subTest(kind=kind):
                masks, rows = synthetic_case()
                if kind == "mask_count": masks.pop()
                elif kind == "row_count": masks.pop(); rows.pop()
                elif kind == "module_order": rows[7]["candidate_module"] = "wrong"
                elif kind == "z": rows[17]["z_start_0based"] = 8
                elif kind == "duplicate_id": rows[17]["candidate"] = rows[0]["candidate"]
                elif kind == "family": rows[0]["candidate_family"] = "unknown"
                elif kind == "metric": del rows[4]["structural_precision"]
                elif kind == "shape6": masks[5] = np.zeros((4, 7), dtype=bool)
                elif kind == "shape12": masks[11] = np.zeros((4, 7), dtype=bool)
                actual, _, _ = self.compare(masks, rows)
                self.assertIsNotNone(actual[2])

    def test_standalone_rankers_keep_empty_single_and_filtered_behaviour(self):
        masks, rows = synthetic_case()
        for count in (0, 1, 6):
            for function in ("rank_candidates", "rank_production_candidates"):
                self.compare(masks[:count], rows[:count], function)
        filtered = copy.deepcopy(rows[:6])
        filtered[2]["error"] = "synthetic failure"
        self.compare(masks[:6], filtered, "rank_production_candidates")

    def test_each_position_call_has_a_fresh_cache(self):
        masks, rows = synthetic_case()
        namespace = load_ranking(CURRENT)
        self.assertEqual(evaluate(namespace, masks, rows), evaluate(load_ranking(BASELINE), masks, rows))
        masks[0][:] = False
        self.assertEqual(evaluate(namespace, masks, rows), evaluate(load_ranking(BASELINE), masks, rows))


if __name__ == "__main__":
    unittest.main()
