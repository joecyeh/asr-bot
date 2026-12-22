"""One definition of the model environments and weights, shared by the GPU image and the local setup script."""
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_the_shared_definition_imports_without_modal():
    """A machine that only runs ASR_ENGINE=local has no modal package."""
    code = (
        "import sys; sys.modules['modal'] = None\n"
        "from src import model_envs\n"
        "print(model_envs.MOSS_REVISION)"
    )
    # A new process: this one already imported modal while collecting the tests
    proc = subprocess.run([sys.executable, "-c", code], cwd=_ROOT, capture_output=True, text=True, timeout=120)

    assert proc.returncode == 0, proc.stderr
    assert re.fullmatch(r"[0-9a-f]{40}", proc.stdout.strip())


def test_the_modal_download_uses_the_shared_commit():
    import modal_weights
    from src import model_envs

    assert modal_weights.MOSS_REVISION == model_envs.MOSS_REVISION


# ---------- scripts/setup_local_gpu.py ----------

def _setup_script():
    sys.path.insert(0, os.path.join(_ROOT, "scripts"))
    import setup_local_gpu

    return setup_local_gpu


class _RecordingRun:
    """
    Stands in for subprocess.run: records each command and its environment. A
    `python -c` snippet is really executed, here, against fake huggingface_hub, demucs
    and torch modules that record what they are called with; nothing else runs.
    """

    def __init__(self, cpu_only=()):
        self.calls = []
        self.snapshot_downloads = []  # (interpreter, repo, keyword arguments)
        self.demucs_models = []  # (interpreter, model)
        self._cpu_only = cpu_only  # interpreters whose torch reports no CUDA

    def __call__(self, cmd, **kwargs):
        self.calls.append((cmd, kwargs))
        code = self._run_snippet(cmd[0], cmd[2], cmd[3:]) if cmd[1] == "-c" else 0
        return subprocess.CompletedProcess(cmd, code)

    def _run_snippet(self, python, code, args):
        from types import SimpleNamespace
        from unittest import mock

        modules = {
            "huggingface_hub": SimpleNamespace(
                snapshot_download=lambda repo, **kwargs: self.snapshot_downloads.append((python, repo, kwargs))
            ),
            "demucs": SimpleNamespace(),
            "demucs.pretrained": SimpleNamespace(
                get_model=lambda model: self.demucs_models.append((python, model))
            ),
            "torch": SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: python not in self._cpu_only)),
        }
        with mock.patch.dict(sys.modules, modules), mock.patch.object(sys, "argv", ["-c", *args]):
            try:
                exec(code, {})
            except SystemExit as e:
                return e.code or 0
        return 0

    @property
    def commands(self):
        return [cmd for cmd, _ in self.calls]


def _local_config(root, **overrides):
    from src.config import AppConfig

    paths = {
        "moss_python": f"{root}/envs/venv_moss/bin/python",
        "diar_python": f"{root}/envs/venv_diar/bin/python",
        "moss_model_dir": f"{root}/envs/pretrained_models/MOSS-Transcribe-Diarize",
    }
    return AppConfig(**{**paths, **overrides})


def _make_interpreters(config):
    for python in (config.moss_python, config.diar_python):
        os.makedirs(os.path.dirname(python))
        open(python, "w").close()


def test_rerun_with_existing_environments_in_a_path_with_a_space(monkeypatch, tmp_path):
    script = _setup_script()
    root = tmp_path / "my proj"
    config = _local_config(root)
    _make_interpreters(config)
    run = _RecordingRun()
    monkeypatch.setattr(subprocess, "run", run)

    assert script.setup(config) == 0

    assert not [cmd for cmd in run.commands if cmd[:2] == ["uv", "venv"]]
    for python in (config.moss_python, config.diar_python):
        assert [cmd for cmd in run.commands if cmd[:5] == ["uv", "pip", "install", "--python", python]]
    assert [cmd for cmd in run.commands if cmd[0] == config.moss_python and config.moss_model_dir in cmd]
    assert [cmd for cmd in run.commands if cmd[0] == config.diar_python and config.demucs_model in cmd]
    # Each command is an argument list, with every path under the project as one argument
    paths = {config.moss_python, config.diar_python, config.moss_model_dir}
    for cmd, kwargs in run.calls:
        assert isinstance(cmd, list) and not kwargs.get("shell")
        assert all(arg in paths for arg in cmd if "my proj" in arg)


def test_local_downloads_pin_the_commit_and_the_demucs_model(monkeypatch, tmp_path):
    from src import model_envs

    script = _setup_script()
    config = _local_config(tmp_path, moss_model_dir="/tmp/x/weights")
    run = _RecordingRun()
    monkeypatch.setattr(subprocess, "run", run)

    script.download_weights(config)

    # What the download code itself handed to the libraries, each in its own environment
    assert run.snapshot_downloads == [(
        config.moss_python,
        "OpenMOSS-Team/MOSS-Transcribe-Diarize",
        {"revision": model_envs.MOSS_REVISION, "local_dir": "/tmp/x/weights"},
    )]
    assert run.demucs_models == [(config.diar_python, model_envs.DEMUCS_MODEL)]


def test_setup_fails_when_an_environment_has_a_cpu_only_torch(monkeypatch, tmp_path, capsys):
    script = _setup_script()
    config = _local_config(tmp_path)
    _make_interpreters(config)

    for python, env_dir in (
        (config.diar_python, f"{tmp_path}/envs/venv_diar"),
        (config.moss_python, f"{tmp_path}/envs/venv_moss"),
    ):
        monkeypatch.setattr(subprocess, "run", _RecordingRun(cpu_only=(python,)))

        assert script.setup(config) != 0
        assert env_dir in capsys.readouterr().err


def _environment_installs(commands):
    """
    {environment folder name: (Python version, [(packages, index URL), ...])} from
    `uv venv` and `uv pip install` commands given as argument lists.
    """
    versions, installs = {}, {}
    for cmd in commands:
        if cmd[:2] == ["uv", "venv"]:
            versions[os.path.basename(cmd[-1])] = cmd[cmd.index("--python") + 1]
        elif cmd[:4] == ["uv", "pip", "install", "--python"]:
            env = os.path.basename(os.path.dirname(os.path.dirname(cmd[4])))
            rest, index_url = cmd[5:], None
            if "--index-url" in rest:
                at = rest.index("--index-url")
                index_url = rest[at + 1]
                rest = rest[:at] + rest[at + 2:]
            installs.setdefault(env, []).append((tuple(rest), index_url))
    return {env: (versions[env], installs[env]) for env in versions}


def test_the_local_script_and_the_image_install_the_same_things(monkeypatch, tmp_path):
    import json
    import shlex

    # What modal_app really passes to Image.run_commands, recorded in a new process
    # (this one built the image before anything could record it)
    code = (
        "import json, modal\n"
        "recorded = []\n"
        "original = modal.Image.run_commands\n"
        "def recording(self, *commands, **kwargs):\n"
        "    recorded.extend(commands)\n"
        "    return original(self, *commands, **kwargs)\n"
        "modal.Image.run_commands = recording\n"
        "import modal_app\n"
        "print(json.dumps(recorded))"
    )
    proc = subprocess.run([sys.executable, "-c", code], cwd=_ROOT, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    image = _environment_installs([shlex.split(cmd) for cmd in json.loads(proc.stdout)])

    script = _setup_script()
    run = _RecordingRun()
    monkeypatch.setattr(subprocess, "run", run)
    script.setup(_local_config(tmp_path))  # neither environment exists yet
    local = _environment_installs(run.commands)

    assert set(local) == {"venv_moss", "venv_diar"}
    assert local == image


# ---------- Cache locations of ASR_ENGINE=local ----------

def _run_local_pipeline(monkeypatch, tmp_path, preset=None):
    """
    One file through the local engine with vocal separation on, the MOSS and Demucs
    processes swapped for recording fakes.

    Returns ((Demucs command, its environment), (MOSS command, its environment)), each
    environment as it was when the process was started; a process started without env=
    gets this process's environment. The cache variables are unset first unless given
    in preset, so nothing an earlier step left in this process counts.
    """
    import wave

    from test_moss_model import _fake_sidecar, _installed

    from src import transcriber
    from src.asr_model import load_model
    from src.config import load_config
    from src.moss_model import MossModel
    from src.vad import SpeechSegment

    _only_these_cache_locations(monkeypatch, preset)
    paths = _installed(tmp_path, monkeypatch)
    for name, value in (
        ("ASR_ENGINE", "local"),
        ("ENABLE_VOCAL_SEPARATION", "true"),
        ("MOSS_PYTHON", paths.moss_python),
        ("DIAR_PYTHON", paths.diar_python),
        ("MOSS_MODEL_DIR", paths.moss_model_dir),
    ):
        monkeypatch.setenv(name, value)
    config = load_config()

    started = _fake_sidecar(monkeypatch, tmp_path)
    monkeypatch.setattr(MossModel, "_post_json", lambda self, path, payload, timeout: {"text": ""})
    monkeypatch.setattr(transcriber, "_detect_speech", lambda path, config: [SpeechSegment(0.0, 1.0)])

    def silent_wav(path, rate, channels):
        with wave.open(str(path), "wb") as w:
            w.setnchannels(channels)
            w.setsampwidth(2)
            w.setframerate(rate)
            w.writeframes(bytes(2 * channels * rate))  # one second

    demucs = []
    real_run = subprocess.run

    def run(cmd, **kwargs):
        if cmd[0] != config.diar_python:
            return real_run(cmd, **kwargs)  # ffmpeg
        demucs.append((cmd, dict(kwargs.get("env") or os.environ)))
        for flag in ("--out-mix", "--out-original"):
            silent_wav(cmd[cmd.index(flag) + 1], 16_000, 1)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(subprocess, "run", run)
    audio = tmp_path / "talk.wav"
    silent_wav(audio, 44_100, 2)

    model = load_model(config)
    try:
        transcriber.transcribe_file(model, str(audio), config)
        [moss] = started
        return demucs[0], (moss.cmd, moss.env)
    finally:
        model.close()


def _only_these_cache_locations(monkeypatch, preset=None):
    """The environment of a new terminal: no cache location set, except those in preset."""
    for name in ("TORCH_HOME", "HF_HOME", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR"):
        monkeypatch.delenv(name, raising=False)
    for name, value in (preset or {}).items():
        monkeypatch.setenv(name, value)


def _demucs_download(monkeypatch, tmp_path, preset=None):
    """The setup script's Demucs download: (the model it asked for, its environment); see _run_local_pipeline for preset."""
    from src.config import load_config

    _only_these_cache_locations(monkeypatch, preset)
    script = _setup_script()
    run = _RecordingRun()
    monkeypatch.setattr(subprocess, "run", run)
    config = load_config()
    script.download_weights(config)
    [(_, kwargs)] = [(cmd, kwargs) for cmd, kwargs in run.calls if cmd[0] == config.diar_python]
    [(_, model)] = run.demucs_models
    return model, dict(kwargs.get("env") or os.environ)


def test_download_and_run_agree_on_the_cache_and_the_demucs_model(monkeypatch, tmp_path):
    from src import model_envs

    monkeypatch.delenv("DEMUCS_MODEL", raising=False)
    envs = os.path.join(_ROOT, "envs") + os.sep

    (demucs_cmd, demucs_env), (_, moss_env) = _run_local_pipeline(monkeypatch, tmp_path)
    downloaded_model, download_env = _demucs_download(monkeypatch, tmp_path)

    assert demucs_env["TORCH_HOME"].startswith(envs)
    assert download_env["TORCH_HOME"] == demucs_env["TORCH_HOME"]
    assert demucs_cmd[demucs_cmd.index("--model") + 1] == downloaded_model == model_envs.DEMUCS_MODEL
    for name in ("HF_HOME", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR"):
        assert moss_env[name].startswith(envs)


def test_a_cache_location_already_set_and_demucs_model_win(monkeypatch, tmp_path):
    preset = {"TORCH_HOME": "/x/torch"}
    monkeypatch.setenv("DEMUCS_MODEL", "htdemucs")

    (demucs_cmd, demucs_env), _ = _run_local_pipeline(monkeypatch, tmp_path, preset)
    downloaded_model, download_env = _demucs_download(monkeypatch, tmp_path, preset)

    assert demucs_env["TORCH_HOME"] == download_env["TORCH_HOME"] == "/x/torch"
    assert demucs_cmd[demucs_cmd.index("--model") + 1] == downloaded_model == "htdemucs"
