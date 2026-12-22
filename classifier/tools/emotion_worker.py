"""Optional sequential JSON-lines workers for the project's scored adapters only."""
import json
import os
from queue import Empty, Queue
import subprocess
from threading import Thread

from app import config, emotion


class EmotionWorkers:
    """Keep one model process per modality; never change the web runner's defaults."""

    def __init__(self):
        self.processes = {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    @staticmethod
    def supported(command, request):
        return (len(command) == 6 and command[1:3] == ["-m", "tools.scored_emotion"]
                and command[3] == request["input_kind"] and command[4] == "--model")

    @staticmethod
    def _close_pipes(process, thread=None):
        if thread is not None and thread.is_alive():
            thread.join(timeout=1)
        if thread is None or not thread.is_alive():
            for stream in (process.stdin, process.stdout):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass

    def _discard(self, key, *, force=False, thread=None):
        process = self.processes.pop(key, None)
        if process is None:
            return
        try:
            if force:
                emotion._stop_tree(process)
            elif process.poll() is None:
                try:
                    process.stdin.close()
                except OSError:
                    pass
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    emotion._stop_tree(process)
        finally:
            self._close_pipes(process, thread=thread)

    def invalidate(self, command):
        self._discard(tuple(command), force=True)

    def close(self):
        for key in list(self.processes):
            try:
                self._discard(key)
            except OSError:
                pass

    def __call__(self, command, request, timeout):
        if not self.supported(command, request):
            return emotion._run(command, request, timeout)
        key = tuple(command)
        process = self.processes.get(key)
        if process is None or process.poll() is not None:
            self._discard(key)
            process = subprocess.Popen(
                [*command, "--serve"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL, cwd=config.PROJECT_ROOT,
                start_new_session=os.name != "nt",
            )
            self.processes[key] = process

        result = Queue(maxsize=1)

        def exchange():
            try:
                payload = (json.dumps(request, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
                try:
                    process.stdin.write(payload)
                    process.stdin.flush()
                    line = process.stdout.readline(emotion.MAX_RESULT_BYTES + 1)
                except (BrokenPipeError, OSError):
                    line = b""
                if not line:
                    try:
                        code = process.wait(timeout=1)
                    except subprocess.TimeoutExpired:
                        code = process.poll()
                    if code:
                        result.put({"error": "inference_failed", "diagnostic": {
                            "stage": "process_exit", "code": "nonzero_exit", "returncode": code}})
                        return
                    raise ValueError("Missing worker reply")
                if len(line) > emotion.MAX_RESULT_BYTES or not line.endswith(b"\n"):
                    raise ValueError("Oversized or incomplete worker reply")
                result.put(json.loads(line.decode("utf-8"), object_pairs_hook=emotion._unique_fields))
            except Exception as exc:
                result.put(exc)

        thread = Thread(target=exchange, daemon=True)
        thread.start()
        try:
            try:
                reply = result.get(timeout=timeout)
            except Empty:
                raise subprocess.TimeoutExpired(command, timeout) from None
            if isinstance(reply, Exception):
                raise reply
            # A model error may have left its internal state unusable. Restart
            # for a later clip rather than retrying/altering this clip's result.
            if not isinstance(reply, dict) or "error" in reply:
                self._discard(key, force=True, thread=thread)
            return reply
        except BaseException:
            self._discard(key, force=True, thread=thread)
            raise
        finally:
            if thread.is_alive():
                thread.join(timeout=1)
