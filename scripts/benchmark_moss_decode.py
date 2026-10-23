"""Per-step MOSS decoding time across transformers KV cache modes (no bot / HTTP).

Run in the MOSS environment:
  envs/venv_moss/bin/python scripts/benchmark_moss_decode.py \
      --input sample_600s.wav \
      --modes dynamic static static_compile --output <report.json>

Note: the per-step cuda.synchronize() in StoppingCriteria inflates the total generation
time (about 1.7x for a 600-second window); the value of this tool is the relative trend
of the per-step milliseconds over the first N / last N steps, not the absolute total.

Each mode runs once on the same audio and records: generation seconds, tokens, token/s,
the average milliseconds per step over the first N / last N tokens (to tell whether it
slows down as the context grows), the output SHA256 and the text similarity to dynamic.
The transcript is not saved.
"""

import argparse
import hashlib
import importlib.util
import json
import os
from difflib import SequenceMatcher
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def load_server(model_dir):
    saved = sys.argv
    try:
        sys.argv = ["moss_server.py", "--model-dir", str(model_dir), "--attn", "sdpa", "--decode", "hf"]
        spec = importlib.util.spec_from_file_location("moss_bench_server", ROOT / "sidecar/moss_server.py")
        server = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(server)
    finally:
        sys.argv = saved
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--model-dir", type=Path, default=ROOT / "envs/pretrained_models/MOSS-Transcribe-Diarize")
    parser.add_argument("--modes", nargs="+", default=["dynamic", "static", "static_compile"])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--head", type=int, default=500, help="Average over the first N tokens")
    parser.add_argument("--tail", type=int, default=500, help="Average over the last N tokens")
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    server = load_server(args.model_dir)
    torch = server.torch
    if not torch.cuda.is_available():
        parser.error("Needs a CUDA GPU")
    server._load_model()
    MODEL, PROCESSOR, DEVICE = server.MODEL, server.PROCESSOR, server.DEVICE

    audio = server._load_audio(str(args.input))
    duration = len(audio) / server.SR
    max_new_tokens = int(duration * 16) + 512
    messages = [{"role": "user", "content": [
        {"type": "audio", "audio": str(args.input)},
        {"type": "text", "text": server.PROMPT},
    ]}]
    text = PROCESSOR.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    class StepTimer(server.StoppingCriteria):
        def __init__(self):
            self.times = []

        def __call__(self, input_ids, scores, **kw):
            torch.cuda.synchronize()
            self.times.append(time.perf_counter())
            return torch.zeros((input_ids.shape[0],), dtype=torch.bool, device=input_ids.device)

    report = {"input": str(args.input), "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
              "duration_sec": duration, "max_new_tokens": max_new_tokens, "runs": {}}
    baseline_text = None

    for mode in args.modes:
        gen_kwargs = {}
        if mode.startswith("static"):
            gen_kwargs["cache_implementation"] = "static"
        MODEL.generation_config.disable_compile = (mode != "static_compile")
        timer = StepTimer()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            inputs = PROCESSOR(text=text, audio=[audio], max_length=131072,
                               audio_kwargs={"device": DEVICE}, return_tensors="pt").to(DEVICE)
            prompt_len = int(inputs["attention_mask"][0].sum().item())
            t1 = time.perf_counter()
            out = MODEL.generate(
                input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
                input_features=inputs["input_features"], audio_feature_lengths=inputs["audio_feature_lengths"],
                audio_chunk_mapping=inputs["audio_chunk_mapping"], max_new_tokens=max_new_tokens,
                do_sample=False, stopping_criteria=server.StoppingCriteriaList([timer]), **gen_kwargs,
            )
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            generated = out[0][prompt_len:].cpu()
        raw = PROCESSOR.tokenizer.decode(generated, skip_special_tokens=True).strip()
        steps = [b - a for a, b in zip(timer.times, timer.times[1:])]
        n = len(generated)
        run = {
            "prompt_tokens": prompt_len, "generated_tokens": n, "hit_limit": n >= max_new_tokens,
            "prefill_to_first_token_sec": (timer.times[0] - t1) if timer.times else None,
            "generation_sec": t2 - t1, "token_per_sec": n / (t2 - t1),
            "head_step_ms": 1000 * sum(steps[:args.head]) / max(1, len(steps[:args.head])),
            "tail_step_ms": 1000 * sum(steps[-args.tail:]) / max(1, len(steps[-args.tail:])),
            "peak_vram_gib": torch.cuda.max_memory_allocated() / 1024**3,
            "output_sha256": hashlib.sha256(raw.encode()).hexdigest(),
            "segments": len(server.re.findall(r"\[S\d+\]", raw)) if hasattr(server, "re") else None,
        }
        if baseline_text is None:
            baseline_text = raw
            run["similarity_vs_dynamic"] = 1.0
        else:
            run["similarity_vs_dynamic"] = SequenceMatcher(None, baseline_text, raw).ratio()
        report["runs"][mode] = run
        print(json.dumps({mode: run}, ensure_ascii=False), flush=True)
        if args.output:
            args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2))
        del out, inputs
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
