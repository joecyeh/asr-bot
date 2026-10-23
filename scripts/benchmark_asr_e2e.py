"""Run isolated, serial end-to-end MOSS window-size experiments.

Each window size runs in a fresh subprocess through the real ``transcribe_file``
flow (conversion, Demucs, VAD, sidecar startup, windowed inference, output).
Telegram transfer/queue time is not measured. Run with the main .venv Python:

    .venv/bin/python scripts/benchmark_asr_e2e.py \
        --input data/benchmarks/sample_10min.m4a \
        --output data/benchmarks/windows_trial1 --windows 600 300

Then compare the runs with ``analyze_asr_e2e.py``. Output goes under
``data/benchmarks/`` (git-ignored) because it contains full transcripts.
"""

import argparse
from dataclasses import asdict
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
GIB = 1024**3


def timestamp():
    return datetime.now(ZoneInfo("Asia/Taipei")).isoformat(timespec="seconds")


def disk_free(path):
    return shutil.disk_usage(path).free / GIB


def check_disk(path, min_free_gib):
    free = disk_free(path)
    if free < min_free_gib:
        raise RuntimeError(f"Only {free:.1f} GiB free under {path}; aborting to protect the machine")
    return free


def save(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def worker(args):
    imported = time.perf_counter()
    from src.config import load_config
    cfg = load_config()
    import src.audio_utils as audio
    import src.transcriber as transcriber
    import src.vad as vad
    from src.moss_model import MossModel
    cfg.asr_engine = "moss"
    cfg.moss_attn = "sdpa"
    cfg.moss_window_sec = args.worker
    cfg.moss_port = 18083
    cfg.enable_vocal_separation = True
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("GPU not available; refusing CPU benchmark")
    report = dict(started_at=timestamp(), window_sec=args.worker,
                  input=str(args.input), input_sha256=hashlib.sha256(args.input.read_bytes()).hexdigest(),
                  stages={}, windows=[], settings={
                      "engine": cfg.asr_engine, "attn": cfg.moss_attn, "decode": cfg.moss_decode,
                      "demucs_model": cfg.demucs_model, "mix_ratio": cfg.vocal_mix_ratio,
                      "vad_threshold": cfg.vad_threshold, "overlap_sec": 30,
                      "token_budget": "duration * 16 + 512",
                  })
    stages = report["stages"]

    def timed(owner, name, label):
        original = getattr(owner, name)

        def wrapped(*a, **kw):
            t = time.perf_counter()
            try:
                return original(*a, **kw)
            finally:
                stages.setdefault(label, []).append(time.perf_counter() - t)

        setattr(owner, name, wrapped)

    timed(transcriber, "convert_to_wav", "input_conversion")
    timed(audio, "convert_to_wav_hq", "hq_conversion")
    timed(audio, "separate_vocals", "demucs")
    timed(transcriber, "_separation_catastrophic", "separation_quality")
    timed(vad, "detect_speech_segments", "vad_calls")
    timed(vad, "extract_segment", "window_extraction")

    class MeasuredMoss(MossModel):
        _log_filename = "moss_e2e_sidecar.log"

        def _start_sidecar(self):
            t = time.perf_counter()
            try:
                return super()._start_sidecar()
            finally:
                stages.setdefault("asr_startup", []).append(time.perf_counter() - t)

        def _transcribe_window(self, wav_path, start_sec, end_sec, cancel_event):
            if "asr_audio_sha256" not in report:
                report["asr_audio_sha256"] = hashlib.sha256(Path(wav_path).read_bytes()).hexdigest()
            t = time.perf_counter()
            result = super()._transcribe_window(wav_path, start_sec, end_sec, cancel_event)
            report["windows"].append(dict(start=start_sec, end=end_sec,
                                          seconds=time.perf_counter() - t,
                                          output_segments=len(result)))
            return result

    report["import_config_seconds"] = time.perf_counter() - imported
    model = None

    def interrupt(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    started = time.perf_counter()
    try:
        model = MeasuredMoss(cfg)
        result = transcriber.transcribe_file(model, str(args.input), cfg)
        output = args.output / "transcript.txt"
        output.write_text(result.formatted_text, encoding="utf-8")
        report["e2e_seconds"] = time.perf_counter() - started
        report["segments"] = [asdict(s) for s in result.time_stamps or []]
        report["speaker_count"] = len({s.speaker for s in result.time_stamps or []})
        report["output_sha256"] = hashlib.sha256(output.read_bytes()).hexdigest()
        report["finished_at"] = timestamp()
        sidecar_log = Path(model._log_path)
        if sidecar_log.exists():
            shutil.copy2(sidecar_log, args.output / "sidecar.log")
            report["generated_tokens"] = [int(n) for n in re.findall(r", (\d+) tokens, ", sidecar_log.read_text())]
        tokens = report.get("generated_tokens", [])
        if len(tokens) != len(report["windows"]):
            raise RuntimeError("Missing generation counts; cannot verify truncation")
        report["hit_token_limit"] = any(
            n >= int((w["end"] - w["start"]) * 16) + 512
            for n, w in zip(tokens, report["windows"])
        )
    finally:
        t = time.perf_counter()
        if model:
            model.close()
        report["shutdown_seconds"] = time.perf_counter() - t
        save(args.output / "result.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--windows", type=int, nargs="+", default=[600, 300, 180])
    parser.add_argument("--min-free-gib", type=float, default=20,
                        help="abort when free space under the output directory drops below this")
    parser.add_argument("--worker", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.input = args.input.resolve()
    args.output = args.output.resolve()
    if not args.input.is_file() or any(w < 60 for w in args.windows):
        parser.error("Existing input and window sizes >= 60 are required")
    if not args.output.is_relative_to(ROOT / "data/benchmarks"):
        parser.error("Output must be under project data/benchmarks")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    if args.worker:
        worker(args)
        return
    args.output.mkdir(parents=True, exist_ok=True)
    with open("/tmp/asr_bot_moss_benchmark.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rows = []
        summary = {"started_at": timestamp(), "scope": "local E2E including Demucs; excludes Telegram and imports", "runs": rows}
        proc = None

        def interrupt(signum, frame):
            raise KeyboardInterrupt

        signal.signal(signal.SIGTERM, interrupt)
        try:
            for i, window in enumerate(args.windows, 1):
                free = check_disk(args.output, args.min_free_gib)
                run_dir = args.output / f"run_{i}_{window}s"
                run_dir.mkdir()  # never overwrite an earlier run
                temp = run_dir / "tmp"
                temp.mkdir()
                env = dict(os.environ, TMPDIR=str(temp))
                cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", str(window),
                       "--input", str(args.input), "--output", str(run_dir)]
                print(f"Running {window}s window (free space {free:.1f} GiB)", flush=True)
                t = time.perf_counter()
                with open(run_dir / "pipeline.log", "w") as log:
                    proc = subprocess.Popen(cmd, stdout=log, stderr=log, env=env, start_new_session=True)
                    while proc.poll() is None:
                        check_disk(args.output, args.min_free_gib)
                        time.sleep(1)
                if proc.returncode:
                    raise RuntimeError(f"Run failed ({proc.returncode}); see {run_dir / 'pipeline.log'}")
                row = json.loads((run_dir / "result.json").read_text())
                row["process_wall_seconds"] = time.perf_counter() - t
                row["disk_free_gib"] = disk_free(args.output)
                row["run_dir"] = str(run_dir.relative_to(ROOT))
                rows.append(row)
                save(args.output / "summary.json", summary)
                shutil.rmtree(temp)
                print(f"Completed {window}s: {row['e2e_seconds']:.2f}s", flush=True)
            summary["finished_at"] = timestamp()
            save(args.output / "summary.json", summary)
        finally:
            if proc and proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()


if __name__ == "__main__":
    main()
