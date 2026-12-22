import os
import threading
import time

import pytest


@pytest.fixture(autouse=True)
def _default_engine_env(monkeypatch):
    """Tests must not depend on the main checkout's .env (load_dotenv searches parent directories)."""
    monkeypatch.setenv("ASR_ENGINE", "modal")
    # Loading the local engine sets these for its model subprocesses. Every test starts
    # without them; setenv first gives monkeypatch a value to undo afterwards
    for name in ("TORCH_HOME", "HF_HOME", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR"):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)


_DASH_MANIFEST = """<?xml version="1.0"?>
<MPD xmlns="urn:mpeg:dash:schema:mpd:2011" type="static" mediaPresentationDuration="PT5S"
     profiles="urn:mpeg:dash:profile:isoff-on-demand:2011">
<Period><AdaptationSet mimeType="audio/mp4"><Representation id="a" bandwidth="64000">
<BaseURL>{base_url}</BaseURL>
</Representation></AdaptationSet></Period></MPD>
"""


@pytest.fixture
def dash_manifest():
    """Build a DASH manifest whose only media file is base_url (an absolute path or a URL)."""
    return lambda base_url: _DASH_MANIFEST.format(base_url=base_url)


@pytest.fixture
def playlist_probe_samples(tmp_path, dash_manifest):
    """
    Samples for the duration probes, served by a local HTTP server that records its requests.

    Yields (paths, requests): a.mp3 is a DASH manifest pointing at target.m4a on the
    server, b.mp3 holds 3 seconds of Ogg Opus, target.m4a is the 5-second file itself.
    """
    import functools
    import http.server
    import subprocess
    import threading

    def synth(name, seconds, *codec_args):
        subprocess.run(
            [
                "ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}",
                *codec_args, str(tmp_path / name),
            ],
            check=True,
        )

    synth("target.m4a", 5, "-c:a", "aac")
    synth("b.mp3", 3, "-c:a", "libopus", "-f", "ogg")
    requests = []

    class Handler(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send_response(self, *args, **kwargs):
            requests.append(self.path)
            super().send_response(*args, **kwargs)

    server = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), functools.partial(Handler, directory=str(tmp_path))
    )
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}/target.m4a"
        (tmp_path / "a.mp3").write_text(dash_manifest(url))
        yield {name: str(tmp_path / name) for name in ("a.mp3", "b.mp3", "target.m4a")}, requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


class _StandIns:
    """
    Fake executables that note their PID, then sleep until they are killed, for tests
    of what happens to a running subprocess.
    """

    def __init__(self, root):
        self.bin = root / "stand-in-bin"
        self._pid_dir = root / "stand-in-pids"
        self._quick_dir = root / "stand-in-quick-runs"
        self.bin.mkdir()
        self._pid_dir.mkdir()
        self._quick_dir.mkdir()

    def make(self, name, writes_last_argument=False, writes_after=(), quick_runs=0):
        """
        Create the executable. Before it notes its PID it writes a little to the path
        given last with writes_last_argument (ffmpeg's output; not when that is "-"), and
        to the path that follows each option in writes_after (the separation's outputs).
        Its first quick_runs runs do neither: they print an error and end with 0 at once,
        as ffmpeg does after it skipped damaged data.
        """
        lines = ["#!/bin/sh"]
        if writes_last_argument:
            lines += ["for last; do :; done", '[ "$last" = - ] || echo partial > "$last"']
        if writes_after:
            lines += [
                "option=",
                "for argument; do",
                f'  case "$option" in {"|".join(writes_after)}) echo partial > "$argument";; esac',
                "  option=$argument",
                "done",
            ]
        if quick_runs:
            lines += [
                f'if [ "$(ls "{self._quick_dir}" | wc -l)" -lt {quick_runs} ]; then',
                f'  : > "{self._quick_dir}/$$"',
                "  echo 'Header missing' >&2",
                "  exit 0",
                "fi",
            ]
        # exec keeps the PID, so killing it kills the sleep
        lines += [f'echo started > "{self._pid_dir}/$$"', "exec sleep 600"]
        path = self.bin / name
        path.write_text("\n".join(lines) + "\n")
        path.chmod(0o755)
        return str(path)

    def pids(self):
        return [int(name) for name in os.listdir(self._pid_dir)]

    @staticmethod
    def alive(pid):
        """Whether the process still exists (a child that ended but was not reaped counts as alive)."""
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        return True

    def cancel_once_running(self, call, processes=1):
        """
        Run call(cancel_event) on a thread and set the flag once that many stand-ins
        run. Returns what call raised (None if it returned).

        The 10-second limits only catch a hang: a call that ignores the flag is cut
        loose by killing the stand-ins, and the test fails.
        """
        cancel = threading.Event()
        raised = []

        def target():
            try:
                call(cancel)
                raised.append(None)
            except BaseException as e:
                raised.append(e)

        thread = threading.Thread(target=target)
        thread.start()
        deadline = time.monotonic() + 10
        while len(self.pids()) < processes and thread.is_alive() and time.monotonic() < deadline:
            time.sleep(0.01)
        cancel.set()
        thread.join(10)
        if thread.is_alive():
            self.kill_all()
            thread.join()
            pytest.fail("the call did not stop when the cancel flag was set")
        return raised[0]

    def kill_all(self):
        for pid in self.pids():
            if self.alive(pid):
                os.kill(pid, 9)


@pytest.fixture
def stand_ins(tmp_path):
    made = _StandIns(tmp_path)
    yield made
    made.kill_all()  # nothing outlives a failed test
