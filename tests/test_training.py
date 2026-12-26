"""CPU tests for crown_training. The model test needs DINOv3's source in CROWN_DINO; it uses random weights."""

import json
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock

try:
    import cv2
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch
    import detectron2  # noqa: F401
except ImportError as error:
    raise unittest.SkipTest(f"training dependencies are not installed: {error}")

from crown_training import metrics, paths, postprocess, prepare_oam, queue

REPO = Path(__file__).resolve().parents[1]


def square(x, y, size):
    return [[x, y, x + size, y, x + size, y + size, x, y + size]]


def mask(x, y, size, shape=(64, 64)):
    m = np.zeros(shape, bool)
    m[y : y + size, x : x + size] = True
    return metrics.rle(m)


def oam_tile(**changes):
    image = np.full((2048, 2048, 3), 120, np.uint8)
    image[1024:, 1024:] = 0
    labels = [
        dict(category_id="2", iscrowd=0, segmentation=square(1000, 100, 60)),  # crosses two crops
        dict(category_id="2", iscrowd=0, segmentation=square(200, 200, 50)),
        dict(category_id="1", iscrowd=0, segmentation=square(100, 1200, 400)),  # grouped canopy
    ]
    # the published lat and lon columns are swapped: this tile is at 60 N, 10 E
    row = dict(image_id=1, lat=10.0, lon=60.0, bounds=[1113194.9, 8362698.5, 0.0, 0.0], oam_id="s", license="CC-BY 4.0")
    return {**row, "coco_annotations": json.dumps(labels), "image": {"bytes": cv2.imencode(".png", image)[1].tobytes()}, **changes}


class MetricTests(unittest.TestCase):
    def test_matching_merge_and_split(self):
        a, b, both = mask(0, 0, 10), mask(12, 0, 10), np.zeros((64, 64), bool)
        both[0:10, 0:22] = True
        hit = metrics.image_stats([dict(score=0.9, segmentation=a)], [a, b], 0.1)
        self.assertEqual((hit["tp"], hit["gt_hit"], hit["merge"]), (1, [1, 0], 0))
        self.assertEqual(metrics.image_stats([dict(score=0.9, segmentation=metrics.rle(both))], [a, b], 0.1)["merge"], 1)
        parts = [dict(score=0.9, segmentation=a), dict(score=0.8, segmentation=b)]
        self.assertEqual(metrics.image_stats(parts, [metrics.rle(both)], 0.1)["split"], 1)

    def test_bootstrap_of_identical_runs_is_zero(self):
        rows = [dict(image_id=i, block=[i, 0], tp=i, pred=5, gt=6) for i in range(5)]
        self.assertEqual(metrics.paired_bootstrap(rows, rows), dict(delta=0.0, lo=0.0, hi=0.0))

    def test_flip_average_halves_the_score_of_a_mask_seen_once(self):
        seen_twice, seen_once = mask(0, 0, 10), mask(30, 30, 10)
        views = [
            [dict(score=0.8, segmentation=seen_twice), dict(score=0.8, segmentation=seen_once)],
            [dict(score=0.6, segmentation=seen_twice)],
        ]
        self.assertEqual([round(p["score"], 3) for p in postprocess.consensus(views, 0.4, 0.0)], [0.7, 0.4])


class OamTests(unittest.TestCase):
    def test_crop_rules_and_corrected_location(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "images").mkdir()
            result = list(prepare_oam.crops(oam_tile(), out))
            self.assertEqual([why for why, _ in result], ["kept", "kept", "grouped canopy", "black edge"])
            left, right = result[0][1], result[1][1]
            self.assertEqual((len(left["annotations"]), len(right["annotations"])), (2, 1))
            self.assertEqual(right["annotations"][0]["bbox"], [0, 100, 36, 60])
            self.assertAlmostEqual(left["gsd"], 0.05)
            melbourne = oam_tile(lat=145.1, lon=-37.8, bounds=[16152458.1, -4551000.0, 0.0, 0.0])
            self.assertEqual([why for why, _ in prepare_oam.crops(melbourne, out)], ["in Victoria"])
            with self.assertRaises(AssertionError):
                list(prepare_oam.crops(oam_tile(lat=60.0, lon=10.0), out))


class SplitTests(unittest.TestCase):
    def test_locked_test_set(self):
        from crown_training import data

        split = data.split()
        self.assertEqual([len(split[k]) for k in ("train", "val", "test")], [3407, 213, 146])
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(data, "WORK", Path(tmp)):
            with self.assertRaisesRegex(RuntimeError, "locked"):
                data.records("test")


class QueueTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        for name, value in dict(WORK=self.work, QUEUE=self.work / "queue", RUNS=self.work / "runs", GO=self.work / "queue/GO").items():
            patch = mock.patch.object(queue, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        queue.QUEUE.mkdir()
        for number, name in ((10, "first"), (20, "second")):
            job = dict(name=name, min_free_mib=1, output="val_000010.json", args=["--init", "{work}/x.pth"])
            (queue.QUEUE / f"{number}-{name}.json").write_text(json.dumps(job))

    def go(self, *outcomes):
        """Runs the queue against scripted trainer outcomes: 'ok', 'stop' or an exit code."""
        calls, outcomes = [], list(outcomes)

        def launch(job):
            calls.append(job["name"])
            outcome = outcomes.pop(0)
            if outcome == "ok":
                queue.output(job).parent.mkdir(parents=True, exist_ok=True)
                queue.output(job).write_text("{}")
            if outcome == "stop":
                queue.GO.unlink()
            return outcome if isinstance(outcome, int) else 0

        with mock.patch.object(queue, "launch", launch), mock.patch.object(queue.time, "sleep"):
            try:
                queue.go()
            except SystemExit as error:
                calls.append(str(error))
        self.assertFalse(queue.GO.exists())
        return calls

    def test_order_and_skipping_finished_jobs(self):
        self.assertEqual(self.go("ok", "ok"), ["first", "second"])
        self.assertEqual(self.go(), [])

    def test_busy_gpu_is_retried_and_failure_stops(self):
        self.assertEqual(self.go(75, "ok", 1), ["first", "first", "second", "second failed with exit code 1; queue stopped"])

    def test_missing_output_is_a_failure(self):
        self.assertIn("failed", self.go(0)[-1])

    def test_stop_does_not_start_the_next_job(self):
        self.assertEqual(self.go("stop"), ["first"])

    def test_resume_and_unsaved_run(self):
        job, run = queue.jobs()[0], queue.RUNS / "first"
        run.mkdir(parents=True)
        self.assertNotIn("--resume", queue.command(job))
        self.assertFalse(run.exists())
        self.assertEqual(len(list(queue.RUNS.glob("first_aborted_*"))), 1)
        run.mkdir()
        (run / "last.pth").touch()
        self.assertEqual(queue.command(job)[-1], "--resume")

    def test_gpu_runner_without_our_directory_or_environment(self):
        runner = self.work / "runner.py"
        runner.write_text(
            textwrap.dedent("""
            import json, subprocess, sys
            spec = json.load(open(sys.argv[1]))
            sys.exit(subprocess.call([sys.executable, *spec["python_args"]], cwd="/", env={"PATH": "/usr/bin:/bin"}))
        """)
        )
        with mock.patch.dict(os.environ, CROWN_GPU_RUNNER=str(runner)), mock.patch.object(queue, "TRAINER", "tests.fake_trainer"):
            self.assertEqual(queue.launch(queue.jobs()[0]), 0)
        self.assertEqual(json.loads((self.work / "seen.json").read_text()), ["first", "--init", str(self.work.resolve() / "x.pth")])


@unittest.skipUnless((paths.DINO / "dinov3").is_dir(), "set CROWN_DINO to a DINOv3 checkout")
class TrainingTests(unittest.TestCase):
    """Trains two steps on OAM crops, continues on the main data set, stops, resumes and evaluates."""

    def test_two_stage_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run([sys.executable, "-m", "tests.training_smoke", tmp], cwd=REPO, check=True)


if __name__ == "__main__":
    unittest.main()
