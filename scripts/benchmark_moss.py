"""Compare one MOSS window's inference under transformers generate(): dynamic cache vs.
static cache + compile, without starting the bot or an HTTP server.

(The sidecar is always loaded with --decode hf; for this project's default fast decoding
path, see benchmark_resident.py.)

Run in the MOSS environment, for example:
  envs/venv_moss/bin/python scripts/benchmark_moss.py \
      --input /tmp/sample_5min.wav --output /tmp/moss_benchmark.json

Use a representative short WAV as input (5 minutes, say); this tool does not split
windows or do vocal enhancement. The report records only performance and output hashes,
not the transcript; the output match rate is not recognition accuracy.
"""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
from difflib import SequenceMatcher


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--model-dir", type=Path,
                        default=root / "envs/pretrained_models/MOSS-Transcribe-Diarize")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--max-new-tokens", type=int)
    args = parser.parse_args()
    if args.repeats < 1 or (args.max_new_tokens is not None and args.max_new_tokens < 1):
        parser.error("repeats / max-new-tokens must be greater than 0")
    if not args.input.is_file():
        parser.error("The input audio does not exist")
    if args.output and args.output.resolve() == args.input.resolve():
        parser.error("The report must not overwrite the input audio")

    # Use only local weights; never download files for a benchmark.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    saved_argv = sys.argv
    try:
        sys.argv = ["moss_server.py", "--model-dir", str(args.model_dir), "--attn", "sdpa", "--decode", "hf"]
        spec = importlib.util.spec_from_file_location("moss_benchmark_server", root / "sidecar/moss_server.py")
        server = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(server)
    finally:
        sys.argv = saved_argv
    torch = server.torch
    if not torch.cuda.is_available():
        parser.error("This comparison needs a working CUDA GPU")
    info = server.sf.info(str(args.input))
    duration = info.frames / info.samplerate
    if duration <= 0:
        parser.error("The audio must not be empty")
    limit = args.max_new_tokens or int(duration * 10) + 512
    server._load_model()

    # Count from the real generate output, EOS included; a character count must not
    # stand in for the token count.
    original_generate = server.MODEL.generate
    counts = {}

    def generate(**kwargs):
        output = original_generate(**kwargs)
        counts["tokens"] = int(output.shape[-1] - kwargs["input_ids"].shape[-1])
        return output

    server.MODEL.generate = generate
    report = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "cpu_threads": torch.get_num_threads(),
        "audio_seconds": duration,
        "max_new_tokens": limit,
        "runs": [],
    }
    reference = None
    for repeat in range(args.repeats):
        for compiled in (False, True):
            server.MODEL.generation_config.cache_implementation = "static" if compiled else "dynamic"
            server.MODEL.generation_config.disable_compile = not compiled
            # Drop the cache kept by the previous round so the baseline mode does not
            # include the static cache's VRAM.
            server.MODEL._cache = None
            server.gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            started = time.perf_counter()
            raw, cancelled = server.transcribe_path(str(args.input), "benchmark", limit)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            if reference is None:
                reference = raw
            row = {
                "compile": compiled,
                "repeat": repeat + 1,
                "seconds": elapsed,
                "rtf": elapsed / duration,
                "tokens": counts["tokens"],
                "tokens_per_second": counts["tokens"] / elapsed,
                "hit_token_limit": counts["tokens"] >= limit,
                "peak_vram_mib": torch.cuda.max_memory_allocated() / 1024**2,
                "cancelled": cancelled,
                "output_sha256": hashlib.sha256(raw.encode()).hexdigest(),
                "output_similarity_to_first": SequenceMatcher(None, reference, raw, autojunk=False).ratio(),
            }
            report["runs"].append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
    if args.output:
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
