"""Engine snapshot: run the same recordings through each production ASR engine.

Segment engines (firered, breeze) get identical Silero VAD segments, cut with
the bot's own ``extract_segment``; MOSS transcribes the whole file through its
own windowing (``transcribe_long``). Model load and a one-segment warm-up are
excluded from the timing; vocal enhancement is off. GPU memory is the peak
increase of total GPU usage (nvidia-smi) over the level measured before the
engine was loaded: WSL2 cannot report per-process figures, and
``torch.cuda.max_memory_allocated`` would miss the CTranslate2 engine anyway.
Run it with nothing else on the GPU.

    .venv/bin/python scripts/benchmark_engines.py \\
        --inputs data/rec1.m4a data/rec2.m4a --output data/benchmarks/engines

Writes one ``<engine>.json`` per engine (with per-segment text, so keep it
under the git-ignored ``data/``) plus ``summary.md``. "Non-empty output" is not
an accuracy metric: there is no reference transcript.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PAD_SEC = 0.4


def gpu_used_mib():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.strip()
    return int(out.splitlines()[0])


class GpuPeak:
    """Poll total GPU usage and keep the peak increase over the starting level."""

    def __init__(self, interval=0.5):
        self.interval, self.baseline, self.peak = interval, gpu_used_mib(), 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            try:
                self.peak = max(self.peak, gpu_used_mib() - self.baseline)
            except Exception:
                pass
            self._stop.wait(self.interval)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()


def vad_segments(wav, threshold):
    """Same segmentation protocol as the original July snapshot: threshold 0.5,
    0.4 s padding capped at half the gap to the neighbouring segment."""
    from src.vad import detect_speech_segments

    segs = detect_speech_segments(wav, threshold=threshold)
    items = []
    for i, s in enumerate(segs):
        pre = PAD_SEC if i == 0 else min(PAD_SEC, (s.start_sec - segs[i - 1].end_sec) / 2)
        post = PAD_SEC if i == len(segs) - 1 else min(PAD_SEC, (segs[i + 1].start_sec - s.end_sec) / 2)
        items.append(dict(start=s.start_sec, end=s.end_sec, pre=pre, post=post))
    return items


def run_segments(model, wav, segs):
    from src.vad import extract_segment

    rows, elapsed = [], 0.0
    for i, s in enumerate(segs):
        seg_wav = extract_segment(wav, s["start"], s["end"], pre_pad_sec=s["pre"], post_pad_sec=s["post"])
        try:
            t = time.perf_counter()
            res = model.transcribe(seg_wav)
            elapsed += time.perf_counter() - t
        finally:
            os.remove(seg_wav)
        text = res[0].text.strip() if res else ""
        rows.append(dict(idx=i, start=s["start"], end=s["end"], text=text))
    return rows, elapsed


def run_whole(model, wav):
    t = time.perf_counter()
    segs = model.transcribe_long(wav)
    elapsed = time.perf_counter() - t
    rows = [dict(idx=i, start=s.start_time, end=s.end_time, speaker=s.speaker, text=s.text) for i, s in enumerate(segs)]
    return rows, elapsed


def fmt_time(sec):
    m, s = divmod(int(round(sec)), 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inputs", nargs="+", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--engines", nargs="+", default=["firered", "breeze", "moss"])
    parser.add_argument("--vad-threshold", type=float, default=0.5)
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    args.output.mkdir(parents=True, exist_ok=True)

    import torchaudio

    from src.asr_model import load_model
    from src.audio_utils import convert_to_wav
    from src.config import load_config

    files = {}
    for path in args.inputs:
        wav = convert_to_wav(str(path))
        info = torchaudio.info(wav)
        total = info.num_frames / info.sample_rate
        segs = vad_segments(wav, args.vad_threshold)
        files[path.name] = dict(wav=wav, total_sec=total, segments=segs,
                                sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        print(f"{path.name}: {total:.1f}s, {len(segs)} VAD segments", flush=True)
    total_audio = sum(f["total_sec"] for f in files.values())
    total_segments = sum(len(f["segments"]) for f in files.values())

    summary = []
    for engine in args.engines:
        cfg = load_config()
        cfg.asr_engine = engine
        cfg.enable_vocal_separation = False
        cfg.firered_idle_timeout_sec = 0
        t0 = time.perf_counter()
        peak = GpuPeak()
        peak.__enter__()
        model = load_model(cfg)
        whole = hasattr(model, "transcribe_long")
        first = next(iter(files.values()))
        if whole:
            warm = None  # MOSS compiles per cache bucket on first use; counted below
        else:
            s = first["segments"][0]
            from src.vad import extract_segment
            warm = extract_segment(first["wav"], s["start"], s["end"], pre_pad_sec=s["pre"], post_pad_sec=s["post"])
            model.transcribe(warm)
            os.remove(warm)
        load_sec = time.perf_counter() - t0
        report = dict(engine=engine, mode="whole-file" if whole else "vad-segments",
                      load_and_warmup_sec=load_sec, settings=dict(
                          vad_threshold=args.vad_threshold, pad_sec=PAD_SEC,
                          moss_decode=cfg.moss_decode, moss_window_sec=cfg.moss_window_sec,
                          moss_attn=cfg.moss_attn, breeze_model=cfg.breeze_model), files={})
        try:
            for name, f in files.items():
                rows, elapsed = run_whole(model, f["wav"]) if whole else run_segments(model, f["wav"], f["segments"])
                nonempty = sum(1 for r in rows if r["text"])
                report["files"][name] = dict(
                    sha256=f["sha256"], total_sec=f["total_sec"], elapsed_sec=elapsed,
                    rtf=elapsed / f["total_sec"], n_segments=len(rows), nonempty=nonempty, rows=rows)
                print(f"[{engine}] {name}: {elapsed:.1f}s, RTF {elapsed / f['total_sec']:.3f}, "
                      f"{nonempty}/{len(rows)} non-empty, peak GPU so far +{peak.peak} MiB", flush=True)
        finally:
            model.close()
            peak.__exit__(None, None, None)
        report["gpu_baseline_mib"] = peak.baseline
        report["peak_gpu_increase_mib"] = peak.peak
        (args.output / f"{engine}.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
        elapsed = sum(f["elapsed_sec"] for f in report["files"].values())
        n = sum(f["n_segments"] for f in report["files"].values())
        ne = sum(f["nonempty"] for f in report["files"].values())
        summary.append(dict(engine=engine, mode=report["mode"], elapsed=elapsed, rtf=elapsed / total_audio,
                            n=n, nonempty=ne, peak=report["peak_gpu_increase_mib"]))

    lines = [f"Audio: {len(files)} files, {fmt_time(total_audio)} total, {total_segments} VAD segments "
             f"(threshold {args.vad_threshold}).", "",
             "| Engine | Mode | ASR time | RTF | Non-empty output | Peak GPU memory (engine) |",
             "|---|---|---:|---:|---:|---:|"]
    for r in summary:
        cov = f"{100 * r['nonempty'] / r['n']:.1f}% of {r['n']} segments" if r["mode"] == "vad-segments" \
            else f"{r['n']} segments emitted"
        lines.append(f"| {r['engine']} | {r['mode']} | {fmt_time(r['elapsed'])} | {r['rtf']:.3f} | {cov} | {r['peak'] / 1024:.2f} GB |")
    text = "\n".join(lines) + "\n"
    (args.output / "summary.md").write_text(text)
    print(text, flush=True)


if __name__ == "__main__":
    main()
