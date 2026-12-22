import subprocess
import sys
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from tools.emotion_worker import EmotionWorkers
from app.emotion_scores import TEXT_MODEL


class WorkerTests(unittest.TestCase):
    def test_sequential_reuse_and_timeout_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "worker.py"
            script.write_text(
                "import json, sys, time\n"
                "n = 0\n"
                "for line in sys.stdin:\n"
                "    request = json.loads(line)\n"
                "    if request.get('slow'): time.sleep(20)\n"
                "    n += 1\n"
                "    print(json.dumps({'n': n}), flush=True)\n", encoding="utf-8")
            command = [sys.executable, str(script)]
            with patch.object(EmotionWorkers, "supported", return_value=True), EmotionWorkers() as worker:
                self.assertEqual(worker(command, {}, 10), {"n": 1})
                self.assertEqual(worker(command, {}, 10), {"n": 2})
                with self.assertRaises(subprocess.TimeoutExpired):
                    worker(command, {"slow": True}, 0.1)
                self.assertFalse(worker.processes)
                self.assertEqual(worker(command, {}, 10), {"n": 1})
            self.assertFalse(worker.processes)

    def test_other_runners_keep_single_request_protocol(self):
        with EmotionWorkers() as worker, patch("app.emotion._run", return_value={"label": "happy"}) as run:
            command = [sys.executable, "custom_script.py"]
            request = {"input_kind": "text"}
            self.assertEqual(worker(command, request, 5), {"label": "happy"})
            run.assert_called_once_with(command, request, 5)

    def test_real_worker_protocol_reports_missing_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp, EmotionWorkers() as worker:
            command = [sys.executable, "-m", "tools.scored_emotion", "text", "--model",
                       str(Path(tmp) / "absent")]
            request = {"input_kind": "text", "model_id": TEXT_MODEL, "version": "a" * 40,
                       "transcript": "private text", "settings": {"seed": 0, "temperature": 0,
                       "quantization": "none", "prompt_version": "native-softmax-v1"}}
            result = worker(command, request, 10)
            self.assertEqual(result["diagnostic"], {"stage": "model_load", "code": "model_missing"})
            self.assertFalse(worker.processes)
            self.assertNotIn("private text", str(result))

    def test_nonzero_exit_matches_single_shot_diagnostic(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "crash.py"
            script.write_text("import sys\nsys.stdin.readline()\nsys.exit(7)\n", encoding="utf-8")
            command = [sys.executable, str(script)]
            with patch.object(EmotionWorkers, "supported", return_value=True), EmotionWorkers() as worker:
                reply = worker(command, {"k": 1}, 10)
                self.assertEqual(reply, {"error": "inference_failed", "diagnostic": {
                    "stage": "process_exit", "code": "nonzero_exit", "returncode": 7}})
                self.assertFalse(worker.processes)

    def test_discard_and_close_survive_broken_stdin_close(self):
        from unittest.mock import MagicMock
        worker = EmotionWorkers()
        p1, p2 = MagicMock(), MagicMock()
        p1.poll.return_value = None
        p2.poll.return_value = None
        p1.stdin.close.side_effect = OSError(22, "Invalid argument")
        worker.processes = {("a",): p1, ("b",): p2}
        worker.close()
        self.assertFalse(worker.processes)
        p1.stdout.close.assert_called_once()
        p2.stdout.close.assert_called_once()

    def test_invalid_output_or_revision_mismatch_invalidates_worker(self):
        import json
        import os
        from app import emotion
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "bad.py"
            script.write_text(
                "import json, sys\n"
                "for _ in sys.stdin:\n"
                "    print(json.dumps({'label': 'not_a_real_label'}), flush=True)\n", encoding="utf-8")
            command = [sys.executable, str(script)]
            spec = json.dumps({"command": command, "model_id": TEXT_MODEL, "version": "a" * 40,
                               "quantization": "none", "prompt_version": "native-softmax-v1"})
            with (patch.object(EmotionWorkers, "supported", return_value=True),
                  patch.dict(os.environ, {"EMOLABEL_EMOTION_TEXT": spec}),
                  EmotionWorkers() as worker):
                rec = emotion._classify_one("text", {"clip_id": "c1", "input_tag": "t", "transcript": "안녕"}, worker)
                self.assertEqual(rec["reason"], "invalid_output")
                self.assertFalse(worker.processes)


if __name__ == "__main__":
    unittest.main()
