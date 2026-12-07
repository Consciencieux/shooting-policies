import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import panel


class Args:
    def __init__(self, run):
        self.run = Path(run)
        self.iterations = 5
        self.matches = 64
        self.players = 2
        self.resume = None
        self.eval_only = None
        self.init = None
        self.demo = None


class PanelTests(unittest.TestCase):
    def test_training_rows_hide_a_single_task_when_no_model_exists(self):
        selected = {"task": "train", "players": "2", "matches": "64", "iterations": "5"}
        self.assertEqual(panel.rows_for(selected, has_model=False), ["matches", "iterations", "players"])

    def test_model_adds_eval_and_eval_hides_training_rows(self):
        selected = {"task": "train", "players": "2", "matches": "64", "iterations": "5"}
        self.assertEqual(
            panel.rows_for(selected, has_model=True),
            ["task", "matches", "iterations", "players"],
        )
        selected["task"] = "eval"
        self.assertEqual(panel.rows_for(selected, has_model=True), ["task", "players"])

    def test_eval_without_a_model_falls_back_to_training(self):
        selected = {"task": "eval", "players": "4", "matches": "32", "iterations": "1"}
        panel.keep_valid(selected, has_model=False)
        self.assertEqual(selected["task"], "train")

    def test_custom_match_count_stays_in_numeric_order(self):
        values = panel.choices("matches", has_model=False, current="48")
        self.assertEqual(values, ["32", "48", "64", "128"])

    def test_latest_resume_uses_the_highest_unfinished_round(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            for number in (1, 3):
                folder = run / f"iter-{number:03d}"
                folder.mkdir()
                (folder / "resume.pt").write_bytes(b"")
            pending = panel.latest_resume(run, 5)
            self.assertEqual(pending, run / "iter-003" / "resume.pt")
            self.assertIsNone(panel.latest_resume(run, 3))

    def test_finished_round_is_not_offered(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            folder = run / "iter-005"
            folder.mkdir()
            (folder / "resume.pt").write_bytes(b"")
            self.assertIsNone(panel.latest_resume(run, 5))

    def test_apply_points_eval_at_best_onnx_and_keeps_training_sizes(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = Args(tmp)
            panel.apply(args, {"task": "train", "players": "3", "matches": "32", "iterations": "10"})
            self.assertEqual((args.players, args.matches, args.iterations), (3, 32, 10))
            self.assertIsNone(args.eval_only)
            panel.apply(args, {"task": "eval", "players": "4", "matches": "32", "iterations": "10"})
            self.assertEqual(args.players, 4)
            self.assertEqual(args.eval_only, Path(tmp) / "best.onnx")
            self.assertEqual(args.matches, 32)

    def test_resume_choice_skips_the_panel(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            folder = run / "iter-003"
            folder.mkdir()
            (folder / "resume.pt").write_bytes(b"")
            args = Args(run)
            seen = []
            result = panel.choose(
                args,
                ask=lambda *unused: "resume",
                panel=lambda *unused, **kwargs: seen.append(kwargs) or None,
            )
            self.assertIs(result, args)
            self.assertEqual(args.resume, folder / "resume.pt")
            self.assertEqual(seen, [])

    def test_new_run_uses_the_panel(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            folder = run / "iter-002"
            folder.mkdir()
            (folder / "resume.pt").write_bytes(b"")
            args = Args(run)

            def panel_fn(selected, **kwargs):
                selected["matches"] = "128"
                selected["iterations"] = "1"
                selected["players"] = "4"
                return selected

            result = panel.choose(args, ask=lambda *unused: "new", panel=panel_fn)
            self.assertEqual((result.matches, result.iterations, result.players), (128, 1, 4))

    def test_cancel_stops(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            folder = run / "iter-002"
            folder.mkdir()
            (folder / "resume.pt").write_bytes(b"")
            args = Args(run)
            result = panel.choose(args, ask=lambda *unused: "cancel", panel=lambda *unused, **kwargs: None)
            self.assertIsNone(result)

    def test_explicit_sizes_do_not_open_the_panel_after_starting_over(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            folder = run / "iter-002"
            folder.mkdir()
            (folder / "resume.pt").write_bytes(b"")
            args = Args(run)
            result = panel.choose(
                args,
                ask=lambda *unused: "new",
                panel=lambda *unused, **kwargs: self.fail("panel opened"),
                settings=False,
            )
            self.assertIs(result, args)
            self.assertIsNone(args.resume)

    def test_explicit_task_does_not_open_the_panel(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = Args(tmp)
            args.eval_only = Path(tmp) / "best.onnx"
            called = []
            result = panel.choose(args, ask=lambda *unused: called.append("ask"), panel=lambda *a, **k: called.append("panel"))
            self.assertIs(result, args)
            self.assertEqual(called, [])

    def test_arrow_sequence_is_not_treated_as_escape(self):
        read_fd, write_fd = os.pipe()
        try:
            os.write(write_fd, b"\x1b[A\x1b[B\x1b[D\x1b[C\x1bOA")
            self.assertEqual(
                [panel.read_key(read_fd) for _ in range(5)],
                ["up", "down", "left", "right", "up"],
            )
            os.write(write_fd, b"q\r")
            self.assertEqual(panel.read_key(read_fd), "q")
            self.assertEqual(panel.read_key(read_fd), "enter")
            os.write(write_fd, b"\x1b")
            self.assertEqual(panel.read_key(read_fd), "esc")
        finally:
            os.close(read_fd)
            os.close(write_fd)

    def test_frame_names_the_run_and_the_overwrite(self):
        selected = {"task": "train", "players": "2", "matches": "64", "iterations": "5"}
        text = panel.frame(selected, ["matches"], 0, Path("runs/pilot"), True)
        self.assertIn("runs/pilot", text)
        self.assertIn("best.onnx", text)
        self.assertIn("[64 场]", text)
        selected["task"] = "eval"
        eval_text = panel.frame(selected, ["task", "players"], 0, Path("runs/pilot"), True)
        self.assertIn("评估文件", eval_text)
        self.assertNotIn("重新训练会覆盖", eval_text)


if __name__ == "__main__":
    unittest.main()
