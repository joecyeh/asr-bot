"""Transcribe several files in a row in one bot process, measuring the resident sidecar
and what builds up across files (VRAM / RSS).

Run in the main environment:
  MOSS_DECODE=fast .venv/bin/python scripts/benchmark_resident.py \
      --inputs a.wav b.m4a ... [--passes 2] [--save-dir DIR]

First file of the first pass: the sidecar has not started yet (vocal enhancement mode
loads it late) and starts after Demucs, the same as a single-file E2E run.
Each later file: only /release before Demucs, with MOSS staying resident. Each file
prints the total time, the transcript SHA256, sidecar RSS and GPU use (for trends); with
--save-dir each file writes JSON (with segments) for comparison.
"""

import argparse
import hashlib
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path, nargs="+")
    parser.add_argument("--passes", type=int, default=2)
    parser.add_argument("--port", type=int, default=18083)
    parser.add_argument("--save-dir", type=Path, help="Write pass_N.json for each pass (with segments, for analyze_asr_e2e to compare)")
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    from src.config import load_config
    from src.moss_model import MossModel
    from src.transcriber import transcribe_file

    cfg = load_config()
    cfg.asr_engine = "moss"
    cfg.moss_port = args.port
    cfg.enable_vocal_separation = True
    print(f"decode={cfg.moss_decode} window={cfg.moss_window_sec} attn={cfg.moss_attn}", flush=True)

    def gpu_used_mb():
        import subprocess
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True).stdout.strip()
        return out.splitlines()[0] if out else "?"

    def sidecar_rss_mb(m):
        try:
            with open(f"/proc/{m._proc.pid}/status") as f:
                for line in f:
                    if line.startswith("VmRSS"):
                        return int(line.split()[1]) // 1024
        except Exception:
            return "?"

    model = MossModel(cfg)
    try:
        n = 0
        for i in range(1, args.passes + 1):
            for audio in args.inputs:
                n += 1
                t = time.perf_counter()
                result = transcribe_file(model, str(audio), cfg)
                elapsed = time.perf_counter() - t
                sha = hashlib.sha256(result.formatted_text.encode()).hexdigest()
                print(f"PASS {i} FILE {audio.name}: {elapsed:.2f}s, segments {len(result.time_stamps or [])}, "
                      f"sha {sha[:12]}, sidecar RSS {sidecar_rss_mb(model)} MB, GPU {gpu_used_mb()} MB", flush=True)
                if args.save_dir:
                    import json
                    from dataclasses import asdict

                    args.save_dir.mkdir(parents=True, exist_ok=True)
                    (args.save_dir / f"run{n:02d}_pass{i}_{audio.stem}.json").write_text(json.dumps(dict(
                        window_sec=cfg.moss_window_sec, e2e_seconds=elapsed,
                        input_sha256=hashlib.sha256(audio.read_bytes()).hexdigest(),
                        asr_audio_sha256="n/a", hit_token_limit=False, output_sha256=sha,
                        settings={"decode": cfg.moss_decode},
                        segments=[asdict(s) for s in result.time_stamps or []],
                    ), ensure_ascii=False, indent=2))
    finally:
        model.close()


if __name__ == "__main__":
    main()
