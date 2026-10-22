# Benchmark tools

Reproducible measurement tools used for the numbers in
[docs/performance-notes.md](../docs/performance-notes.md). None of them change
the bot's production settings. All need a CUDA GPU and the local model weights;
run them while no other GPU job is active.

Transcripts and JSON results belong under `data/benchmarks/` (git-ignored):
they contain full transcripts of whatever audio you benchmark.

| Script | Environment | What it measures |
|---|---|---|
| `benchmark_engines.py` | main `.venv` | Engine snapshot behind the README table: the same recordings through FireRed, Breeze-26 and MOSS via the bot's own engine classes (VAD segments for the first two, whole-file windowing for MOSS). ASR time, RTF, non-empty segments, peak GPU memory increase. |
| `benchmark_asr_e2e.py` | main `.venv` | Local end-to-end time per MOSS window size (conversion, Demucs, VAD, sidecar startup, windowed inference, output), one fresh subprocess per window size. |
| `analyze_asr_e2e.py` | any | Compares the runs of one `summary.json` against the first run: normalized text similarity, speaker agreement on matched text, token-limit hits. Not a WER/DER evaluator. |
| `benchmark_resident.py` | main `.venv` | Transcribes several files back-to-back in one bot process to check that the resident sidecar does not leak VRAM/RSS across files (`MOSS_DECODE=fast` recommended). |
| `benchmark_moss.py` | `envs/venv_moss` | Single window through `transformers` `generate()`: dynamic cache vs. static cache + compile. |
| `benchmark_moss_decode.py` | `envs/venv_moss` | Per-step decode latency (head/tail averages) for the same `generate()` cache modes; the total time is inflated by per-step synchronization, read the per-step trend. |

## Engine snapshot

```bash
.venv/bin/python scripts/benchmark_engines.py \
  --inputs data/rec1.m4a data/rec2.m4a data/rec3.m4a \
  --output data/benchmarks/engines
```

Model load and a one-segment warm-up are excluded; vocal enhancement is off;
GPU memory is the peak increase of total usage reported by nvidia-smi (WSL2
has no per-process figures), so run it with nothing else on the GPU.

## Window-size experiment

```bash
.venv/bin/python scripts/benchmark_asr_e2e.py \
  --input data/benchmarks/sample_10min.m4a \
  --output data/benchmarks/windows_trial1 --windows 600 300

.venv/bin/python scripts/analyze_asr_e2e.py \
  data/benchmarks/windows_trial1/summary.json \
  --output data/benchmarks/windows_trial1/comparison.json
```

The runner holds `/tmp/asr_bot_moss_benchmark.lock` so two benchmarks cannot
overlap, uses port 18083 for its own sidecar, and aborts when free space under
the output directory drops below `--min-free-gib` (default 20). Nested stage
timings in `result.json` overlap; do not add them up.

## Resident sidecar / multi-file run

```bash
MOSS_DECODE=fast .venv/bin/python scripts/benchmark_resident.py \
  --inputs a.m4a b.m4a c.wav --passes 2 --save-dir data/benchmarks/resident
```

Prints per-file wall time, transcript hash, sidecar RSS and GPU memory; a
stable hash across passes and a flat memory trend are the expected outcome.

## MOSS decode internals

```bash
ffmpeg -i sample.m4a -t 300 -ac 1 -ar 16000 -c:a pcm_s16le /tmp/sample_5min.wav
envs/venv_moss/bin/python scripts/benchmark_moss.py --input /tmp/sample_5min.wav --repeats 2
envs/venv_moss/bin/python scripts/benchmark_moss_decode.py --input /tmp/sample_5min.wav
```

Both load `sidecar/moss_server.py` in-process with `--decode hf` so the
`transformers` cache modes are compared on the stock attention implementation.
