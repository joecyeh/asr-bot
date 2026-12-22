"""
Shared base for sidecar-backed models (MOSS).

The model runs in a subprocess with its own venv, and the main program calls it over
localhost HTTP; this module manages the sidecar's lifecycle in one place (start /
health check / restart / reaping) and classifies request errors, so subclasses only
provide the start command, the prerequisite checks and the request itself.

Lifecycle safety:
- Check the port before starting: if something already answers /health, refuse to
  start (so an orphan sidecar is never shared)
- /health returns the PID, and the client checks it is the process it started (no
  false health)
- Every failed or interrupted start reclaims the subprocess; every kill is followed by
  a wait to reap it. The exit cleanup is registered before a background start begins,
  and as soon as the subprocess of any other start exists, so the program never ends
  with a sidecar still loading
- Error classes: HTTP 4xx/5xx are not resent (the error body is read and raised);
  a timeout or disconnect restarts our own sidecar and retries once
"""

import atexit
import json
import os
import socket
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request

from .asr_base import ASRModelBase
from .config import AppConfig
from .logger import get_logger
from .transcriber import TranscriptionCancelled, _check_cancelled

# How often a wait for the background start looks at the cancel flag
_CANCEL_POLL_SEC = 0.2


class SidecarModel(ASRModelBase):
    """Lifecycle wrapper for a localhost HTTP sidecar; subclasses implement transcribe."""

    # Overridden by subclasses: name shown in logs, log file name, the port's
    # environment variable, startup timeout
    _display_name = "sidecar"
    _log_filename = "sidecar.log"
    _port_env_name = "PORT"
    _startup_timeout_sec = 180
    # Background start thread and why it failed (see start_in_background); class-level
    # defaults give instances created without __init__ (tests) a consistent state too
    _start_thread: threading.Thread | None = None
    _start_error: BaseException | None = None

    def __init__(self, config: AppConfig, port: int):
        self._config = config
        self._logger = get_logger(type(self).__module__, config.log_level)
        self._port = port
        self._base_url = f"http://127.0.0.1:{port}"
        self._proc: subprocess.Popen | None = None
        self._log_handle = None
        if config.enable_vocal_separation:
            # Start on first use, after Demucs, so the first Demucs run gets an empty
            # GPU; before later runs MOSS gives VRAM back through /release
            self._check_prerequisites()
            self._logger.info(
                f"{self._display_name} will load at the first transcription, after vocal enhancement"
            )
        else:
            self._start_sidecar()
        # _start_sidecar and close pair atexit unregister/register, so restarts do not
        # pile up bound methods that keep the instance alive

    # ---- Subclass interface ----

    def _check_prerequisites(self) -> None:
        """Check the interpreter / weights paths and the like before starting; raise FileNotFoundError if one is missing."""

    def _sidecar_command(self) -> list[str]:
        """The full command line of the sidecar subprocess."""
        raise NotImplementedError

    # ---- Sidecar lifecycle ----

    @property
    def _log_path(self) -> str:
        return os.path.join(tempfile.gettempdir(), self._log_filename)

    def _probe_health(self, timeout: float = 3.0) -> dict | None:
        """Probe /health; None when nothing answers."""
        try:
            with urllib.request.urlopen(
                f"{self._base_url}/health", timeout=timeout
            ) as r:
                return json.load(r)
        except (urllib.error.URLError, OSError, ValueError):
            return None

    def _start_sidecar(self) -> None:
        self._check_prerequisites()

        # Port check: an answer means a leftover orphan sidecar or another bot/CLI instance
        existing = self._probe_health()
        if existing is not None:
            raise RuntimeError(
                f"Port {self._port} already has a sidecar running"
                f" (pid={existing.get('pid', '?')}). "
                f"Stop the leftover process first, or set another port with {self._port_env_name}."
            )

        self._logger.info(
            f"Starting the {self._display_name} sidecar (port {self._port})..."
        )
        # Sidecar output goes to a log file so a failed start can be traced. It is
        # truncated on every start: debugging needs the latest start, and appending
        # would grow with every restart in a warm container
        if self._log_handle:
            self._log_handle.close()
        self._log_handle = open(self._log_path, "wb")
        proc = self._proc = subprocess.Popen(
            self._sidecar_command(),
            stdout=self._log_handle,
            stderr=self._log_handle,
        )
        # Registered before the health check, so exiting while the sidecar still loads
        # stops it too. Unregister, then register: there is always exactly one
        # registration (restarts do not pile up), removed on close (see close). A
        # background start is registered by start_in_background instead: doing it here
        # while the program already exits would drop that registration unrun
        if threading.current_thread() is not self._start_thread:
            atexit.unregister(self.close)
            atexit.register(self.close)
        try:
            self._wait_healthy(proc)
        except BaseException:
            # Every failed start reclaims the subprocess, leaving no orphan; Ctrl-C
            # (KeyboardInterrupt) during the wait included
            self._terminate_proc()
            raise

    def _wait_healthy(self, proc: subprocess.Popen) -> None:
        # proc is the process this start spawned, not self._proc: close() on another
        # thread may stop it and clear self._proc at any moment, which must end this wait
        deadline = time.monotonic() + self._startup_timeout_sec
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(
                    f"{self._display_name} sidecar failed to start"
                    f" (exit code {proc.returncode}); see {self._log_path}"
                )
            info = self._probe_health(timeout=5)
            if info is not None:
                # Check the PID: the responder must be the process we started (no false
                # health from an orphan)
                if info.get("pid") != proc.pid:
                    raise RuntimeError(
                        f"Port {self._port} is taken by another sidecar"
                        f" (responder pid={info.get('pid')}, "
                        f"our pid={proc.pid})"
                    )
                if info.get("status") == "ok":
                    self._on_ready(info)
                    return
            time.sleep(2)
        raise TimeoutError(
            f"{self._display_name} sidecar not ready within {self._startup_timeout_sec}s; "
            f"see {self._log_path}"
        )

    def _on_ready(self, info: dict) -> None:
        """
        Called with the /health answer when the sidecar is ready, to log it. A subclass
        may override it to log more, or raise to reject the sidecar (the start then
        fails and the process is stopped).
        """
        self._logger.info(
            f"{self._display_name} sidecar ready (device={info.get('device')}) ✓"
        )

    def _terminate_proc(self) -> None:
        """Stop the subprocess and make sure it is reaped (every kill is followed by a wait, so no zombie is left)."""
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                try:
                    self._proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    # Still not reaped after SIGKILL (common when stuck in uninterruptible
                    # sleep in the GPU driver): the process may still hold the port and
                    # VRAM. Do not stay silent: log the PID for manual action; the port
                    # check on the next start prevents sharing
                    self._logger.error(
                        f"{self._display_name} sidecar (PID {self._proc.pid}) was not reaped "
                        f"within 5 seconds of SIGKILL and may still hold the port/VRAM; "
                        f"if a later start fails, kill it by hand: kill -9 {self._proc.pid}"
                    )
        self._proc = None

    def _restart(self) -> None:
        self._logger.warning(f"Restarting the {self._display_name} sidecar...")
        self._terminate_proc()
        self._start_sidecar()

    def start_in_background(self) -> None:
        """
        Start the sidecar on a background thread so loading overlaps the CPU work that
        follows (VAD etc.).

        Does nothing when it is already running or a start thread exists. A failed
        start does not raise here: the exception is kept, and the next _ensure_alive
        logs a warning and starts again (the usual error path).
        """
        if self._proc and self._proc.poll() is None:
            return
        if self._start_thread is not None:
            return

        def run():
            try:
                self._start_sidecar()
            except BaseException as e:
                self._start_error = e

        self._start_error = None
        self._start_thread = threading.Thread(
            target=run, daemon=True, name=f"{self._display_name}-sidecar-start"
        )
        # Registered here, on the caller's thread: the program may end at any point of
        # the start, and this thread is a daemon
        atexit.unregister(self.close)
        atexit.register(self.close)
        self._start_thread.start()

    def _join_background_start(self, cancel_event=None, reraise: bool = False) -> None:
        """
        Wait for the background start to end; a failure only logs a warning, and the
        caller decides from _proc whether to start again (reraise raises it instead).

        With a cancel_event the wait ends with TranscriptionCancelled once the flag is
        set: /stop does not wait for the load, which goes on and serves the next file.
        """
        thread = self._start_thread  # close() on another thread may clear it meanwhile
        if thread is None:
            return
        if cancel_event is not None:
            while thread.is_alive() and not cancel_event.wait(_CANCEL_POLL_SEC):
                pass
            # Looked at once more after the wait: the flag may have been set just
            # before the start ended
            if cancel_event.is_set():
                raise TranscriptionCancelled()
        thread.join()
        self._start_thread = None
        if self._start_error is not None:
            error, self._start_error = self._start_error, None
            if reraise:
                raise error
            self._logger.warning(
                f"{self._display_name} sidecar failed to start in the background: {error}"
            )

    def _ensure_alive(self, cancel_event=None) -> bool:
        """
        Restart the sidecar if it died. Returns whether it restarted.

        Every wait for a start here, one already running in the background or the
        restart itself, ends on the cancel_event as _join_background_start describes.
        """
        self._join_background_start(cancel_event)
        if self._proc and self._proc.poll() is None:
            return False
        self._logger.warning(
            f"{self._display_name} sidecar has exited; trying to restart it..."
        )
        if cancel_event is None:
            self._start_sidecar()
        else:
            # On the background thread, so that this wait can watch the flag as well
            self.start_in_background()
            self._join_background_start(cancel_event, reraise=True)
        return True

    def close(self) -> None:
        # finally drops the atexit reference (so the instance can be collected) even
        # if shutting down raises; a later restart through _ensure_alive registers again
        try:
            # Stop a sidecar that is already spawned, ready or not: a start still waiting
            # for /health ends at once, so exiting never waits out the startup timeout
            self._terminate_proc()
            # A start that had not spawned its process yet finishes first, and what it
            # spawned is stopped here: the thread never leaves a sidecar behind
            self._join_background_start()
            self._terminate_proc()
            if self._log_handle:
                self._log_handle.close()
                self._log_handle = None
        finally:
            atexit.unregister(self.close)

    # ---- Request layer ----

    def _post_json(self, path: str, payload: dict, timeout: float) -> dict:
        req = urllib.request.Request(
            f"{self._base_url}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)

    def _request_with_recovery(self, send, cancel_event=None):
        """
        Send one request (send is a callable with no arguments) and apply the shared
        error classes:

        - HTTP 4xx/5xx (the 503 for OOM included): deterministic errors that a resend
          would repeat, so the error the sidecar reported is wrapped in a RuntimeError
          and raised
        - timeout / disconnect: the sidecar may be hung or dead, so restart our own
          process and try once more. Once cancel_event is set the request ends with
          TranscriptionCancelled instead: set before the connection broke, the
          process is stopped and none is started; set during the restart, which
          cannot be interrupted, nothing is sent again
        """
        try:
            return send()
        except urllib.error.HTTPError as e:
            raise self._http_error(e) from e
        except (urllib.error.URLError, OSError, socket.timeout) as e:
            # /stop came first (a Ctrl-C in the terminal reaches the sidecar as well):
            # nothing to resend. The process is stopped all the same: it may be hung
            # rather than dead, and the next file would wait out its own timeout on
            # it. That file starts a new one
            if cancel_event is not None and cancel_event.is_set():
                self._terminate_proc()
                raise TranscriptionCancelled()
            reason = getattr(e, "reason", e)
            self._logger.warning(f"sidecar connection error ({reason}); restarting and retrying once")
            self._restart()
            # /stop during the restart: by now nothing could stop the resent request
            _check_cancelled(cancel_event)
            try:
                return send()
            except urllib.error.HTTPError as e2:
                raise self._http_error(e2) from e2

    def _http_error(self, e: urllib.error.HTTPError) -> RuntimeError:
        try:
            body = json.loads(e.read())
            if not isinstance(body, dict):
                body = {}
        except Exception:
            body = {}
        return self._make_http_error(e.code, body, e.reason)

    def _make_http_error(self, code: int, body: dict, reason) -> RuntimeError:
        """Build the exception from the sidecar's error response; subclasses may classify by the body."""
        return RuntimeError(
            f"{self._display_name} sidecar transcription failed (HTTP {code}): "
            f"{body.get('error') or reason}"
        )
