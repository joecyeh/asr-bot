import pytest


@pytest.fixture(autouse=True)
def _default_engine_env(monkeypatch):
    """Tests must not depend on the main checkout's .env (load_dotenv searches parent directories)."""
    monkeypatch.setenv("ASR_ENGINE", "modal")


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
