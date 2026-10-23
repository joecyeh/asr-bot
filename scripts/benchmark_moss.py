"""比較同一個 MOSS 視窗在 transformers generate() 下 dynamic cache 與 static cache＋compile 的推論，不啟動 Bot 或 HTTP server。

（固定以 --decode hf 載入 sidecar；本專案預設的 fast 解碼路徑另見 benchmark_resident.py。）

在 MOSS 環境執行，例如：
  envs/venv_moss/bin/python scripts/benchmark_moss.py \
      --input /tmp/sample_5min.wav --output /tmp/moss_benchmark.json

輸入請用代表性的短 WAV（例如 5 分鐘），這支工具不切窗、不做人聲增強。
報告只記錄效能與輸出雜湊，不儲存逐字稿；輸出一致率不代表辨識準確率。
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

    # 只使用本機權重，不因效能測試下載檔案。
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

    # 從實際 generate 輸出計數，包含 EOS；不可用字數冒充 token 數。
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
            # 丟棄前一輪保留的 cache，避免基準模式混入靜態快取的顯存。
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
