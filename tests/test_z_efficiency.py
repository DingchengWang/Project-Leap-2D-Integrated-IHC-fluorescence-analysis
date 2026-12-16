"""Bounded Z scheduling and input validation using synthetic arrays only."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import importlib.util
from pathlib import Path
import sys
import threading
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "engine/project_leap_2d/segmentation/z_position_quality.py"
spec = importlib.util.spec_from_file_location("z_efficiency_under_test", SOURCE)
z = importlib.util.module_from_spec(spec)
spec.loader.exec_module(z)


def synthetic_z_fixture(runtime, *, side=128, depth=41, dtype=np.uint16):
    """Calibrated nuclei and structural bodies with a nontrivial axial profile."""
    rng = np.random.default_rng(1842)
    zz, yy, xx = np.ogrid[:depth, :side, :side]
    dapi = rng.integers(80, 180, (depth, side, side)).astype(np.float64)
    structure = rng.integers(100, 230, (depth, side, side)).astype(np.float64)
    mask = np.zeros((side, side), dtype=bool)
    for fy, fx, fz in ((.30, .30, .43), (.69, .33, .53), (.49, .73, .61)):
        cy, cx, cz = side * fy, side * fx, (depth - 1) * fz
        radial = (yy - cy) ** 2 + (xx - cx) ** 2
        axial = np.exp(-((zz - cz) ** 2) / (2 * 3.0 ** 2))
        dapi += 42000 * axial * np.exp(-radial / (2 * 3.3 ** 2))
        structure += 32000 * axial * np.exp(-radial / (2 * 7.0 ** 2))
        mask |= radial[0] <= 13 ** 2
    dapi = np.rint(dapi).astype(dtype)
    structure = np.rint(structure).astype(dtype)
    starts = np.linspace(2, depth - 15, 5, dtype=int)
    rows = [{"z_start_0based": int(start), "z_end_0based_inclusive": int(start + 12)}
            for start in starts]
    return {
        "position_best_candidates": [(mask.copy(), row, None) for row in rows],
        "dapi_stack": dapi, "structural_stacks": {"eGFP": structure},
        "position_projections": [(dapi[start:start + 13].max(axis=0),
                                  {"eGFP": structure[start:start + 13].max(axis=0)})
                                 for start in starts],
        "pixel_width_um": .5, "pixel_height_um": .5, "pixel_depth_um": .5,
        "compartment_config": runtime.CompartmentConfig(),
        "validation_config": runtime.DapiNucleus3DConfig(),
    }


class ZEfficiencyTests(unittest.TestCase):
    def test_percentiles_match_direct_values_for_dtypes_views_and_worker_limits(self):
        rng = np.random.default_rng(715)
        for dtype in (np.uint8, np.uint16, np.int16, np.float32, np.float64):
            volume = rng.integers(0, 190, (9, 31, 46)).astype(dtype)[:, :, ::2]
            volume.setflags(write=False)
            expected = tuple(tuple(map(float, np.percentile(plane, [0.5, 99.8]))) for plane in volume)
            for workers in (1, 2, 4, 20):
                with self.subTest(dtype=np.dtype(dtype).name, workers=workers):
                    self.assertEqual(z._dapi_plane_normalization_bounds(volume, max_workers=workers), expected)

    def test_rolling_refill_is_bounded_and_preserves_order(self):
        workers = 3
        volume = np.broadcast_to(np.arange(11)[:, None, None], (11, 8, 8))
        release_first = threading.Event()
        first_timed_out = threading.Event()
        lock = threading.Lock()
        counts = {"active": 0, "max_active": 0, "pending": 0, "max_pending": 0}
        futures = []

        class TrackedExecutor(ThreadPoolExecutor):
            def submit(self, function, *args, **kwargs):
                with lock:
                    counts["pending"] += 1
                    counts["max_pending"] = max(counts["max_pending"], counts["pending"])
                future = super().submit(function, *args, **kwargs)
                futures.append(future)
                def finished(_future):
                    with lock:
                        counts["pending"] -= 1
                future.add_done_callback(finished)
                return future

        def uneven_percentile(plane, _percentiles):
            index = int(plane[0, 0])
            with lock:
                counts["active"] += 1
                counts["max_active"] = max(counts["max_active"], counts["active"])
            try:
                if index == 0 and not release_first.wait(2):
                    first_timed_out.set()
                if index >= workers:
                    release_first.set()
                return np.array([index, index + .5])
            finally:
                with lock:
                    counts["active"] -= 1

        with patch.object(z, "ThreadPoolExecutor", TrackedExecutor), patch.object(z.np, "percentile", uneven_percentile):
            result = z._dapi_plane_normalization_bounds(volume, max_workers=workers)
        self.assertFalse(first_timed_out.is_set(), "The next Z plane must start before the slow first plane finishes")
        self.assertEqual(result, tuple((index, index + .5) for index in range(len(volume))))
        self.assertLessEqual(counts["max_active"], workers)
        self.assertLessEqual(counts["max_pending"], workers)
        self.assertTrue(all(future.done() for future in futures))

    def test_worker_failure_propagates_and_leaves_no_running_pool(self):
        futures = []
        class TrackedExecutor(ThreadPoolExecutor):
            def submit(self, function, *args, **kwargs):
                future = super().submit(function, *args, **kwargs)
                futures.append(future)
                return future
        def failing_percentile(plane, _percentiles):
            if int(plane[0, 0]) == 0:
                raise ValueError("synthetic percentile failure")
            return np.array([1., 2.])
        volume = np.broadcast_to(np.arange(40)[:, None, None], (40, 8, 8))
        with patch.object(z, "ThreadPoolExecutor", TrackedExecutor), patch.object(z.np, "percentile", failing_percentile):
            with self.assertRaisesRegex(ValueError, "synthetic percentile failure"):
                z._dapi_plane_normalization_bounds(volume, max_workers=3)
        self.assertLessEqual(len(futures), 3)
        self.assertTrue(all(future.done() for future in futures))
        self.assertFalse(any(thread.name.startswith("ihc-z-dapi-bounds") for thread in threading.enumerate()))

    def validation_arguments(self, stack):
        return {"position_best_candidates": [None] * 5, "position_projections": [None] * 5,
                "dapi_stack": stack, "structural_stacks": {}, "pixel_width_um": 1,
                "pixel_height_um": 1, "pixel_depth_um": 1, "compartment_config": None}

    def test_only_signed_and_unsigned_integer_stacks_skip_finite_scan(self):
        for dtype in ("i1", "u1", "i2", "u2", "i4", "u4", "i8", "u8", ">u2", "bool", "f4", "f8", "c8"):
            stack = np.ones((3, 5, 7), dtype=dtype)
            with self.subTest(dtype=dtype), patch.object(z.np, "isfinite", wraps=np.isfinite) as finite:
                with patch.object(z, "_active_structural_weights", side_effect=RuntimeError("validation passed")):
                    with self.assertRaisesRegex(RuntimeError, "validation passed"):
                        z.score_z_position_best_candidates(**self.validation_arguments(stack))
                self.assertEqual(finite.call_count, 0 if stack.dtype.kind in "iu" else 1)

    def test_nonfinite_and_non_numeric_inputs_keep_original_rejection(self):
        for value in (np.nan, np.inf, -np.inf):
            stack = np.ones((3, 5, 7), dtype=np.float32)
            stack[1, 2, 3] = value
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "DAPI stack must contain"):
                z.score_z_position_best_candidates(**self.validation_arguments(stack))
        with self.assertRaises(TypeError):
            z.score_z_position_best_candidates(**self.validation_arguments(np.ones((3, 5, 7), dtype=object)))
        for stack in (np.ones((5, 7), dtype=np.uint16), np.ones((1, 5, 7), dtype=np.uint16)):
            with self.assertRaisesRegex(ValueError, "DAPI stack must contain"):
                z.score_z_position_best_candidates(**self.validation_arguments(stack))

    def test_actual_five_position_selection_is_identical_across_worker_counts(self):
        sys.path.insert(0, str(ROOT / "engine"))
        from project_leap_2d.runtime_loader import load_runtime
        runtime = load_runtime()
        arguments = synthetic_z_fixture(runtime)
        expected = runtime.score_z_position_best_candidates(**arguments, max_workers=1)
        actual = runtime.score_z_position_best_candidates(**arguments, max_workers=4)
        self.assertEqual(actual, expected)
        self.assertEqual(actual["status"], "selected")
        self.assertIsNotNone(actual["best_index"])
        self.assertTrue(any(position["valid"] for position in actual["positions"]))


if __name__ == "__main__":
    unittest.main()
