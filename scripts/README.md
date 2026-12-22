# Scripts

## Local GPU setup

`setup_local_gpu.py` prepares what `ASR_ENGINE=local` needs: it builds
`envs/venv_moss` and `envs/venv_diar`, downloads the MOSS weights and the Demucs
model, and checks that both environments can use CUDA. Run it from the main
environment; it is safe to run again.

```bash
.venv/bin/python scripts/setup_local_gpu.py
```

What it installs and downloads is defined in `src/model_envs.py`, which the
Modal image reads as well. The README's Quick Start has the full steps.

## Benchmark tools

Local measurement tools for MOSS. None of them change the bot's settings. All
need the local MOSS environment and weights that `setup_local_gpu.py` installs
and a CUDA GPU; run them while no other GPU job is active, the bot in local
mode included.

`benchmark_asr_e2e.py` and `benchmark_resident.py` always turn vocal separation
on, so they also need the local Demucs environment `envs/venv_diar` (or
`DIAR_PYTHON` pointing at one). Without it the pipeline logs that vocal
separation failed and goes on with the original audio, so the run silently
skips Demucs while its report still has a Demucs stage.

These two tools need more than the local GPU setup gives them:

- `benchmark_asr_e2e.py` checks for CUDA with the torch of the environment it
  runs in and refuses to start without it. The README installs the CPU build
  of torch in the main `.venv`, which is all the bot and the CLI need, so this
  tool needs a main environment with a CUDA build of torch instead.
  `benchmark_resident.py` has no such check.
- Neither tool sets the cache locations that `ASR_ENGINE=local` sets. Export
  them yourself first, or the Demucs process looks for its model in torch's
  default cache in your home directory, not in the copy `setup_local_gpu.py`
  downloaded, and MOSS writes its caches to their default places as well:

  ```bash
  export TORCH_HOME="$PWD/envs/torch" HF_HOME="$PWD/envs/huggingface" \
    TRITON_CACHE_DIR="$PWD/envs/triton" TORCHINDUCTOR_CACHE_DIR="$PWD/envs/inductor"
  ```

Transcripts and JSON results belong under `data/benchmarks/` (git-ignored):
they contain full transcripts of whatever audio you benchmark.

| Script | Environment | What it measures |
|---|---|---|
| `benchmark_asr_e2e.py` | main `.venv` | Local end-to-end time per MOSS window size (conversion, Demucs, VAD, sidecar startup, windowed inference, output), one fresh subprocess per window size. |
| `analyze_asr_e2e.py` | any | Compares the runs of one `summary.json` against the first run: normalized text similarity, speaker agreement on matched text, token-limit hits. Not a WER/DER evaluator. |
| `benchmark_resident.py` | main `.venv` | Transcribes several files back-to-back in one bot process to check that the resident sidecar does not leak VRAM/RSS across files (`MOSS_DECODE=fast` recommended). |
| `benchmark_moss.py` | `envs/venv_moss` | Single window through `transformers` `generate()`: dynamic cache vs. static cache + compile. |
| `benchmark_moss_decode.py` | `envs/venv_moss` | Per-step decode latency (head/tail averages) for the same `generate()` cache modes; the total time is inflated by per-step synchronization, read the per-step trend. |

### Window-size experiment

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

### Resident sidecar / multi-file run

```bash
MOSS_DECODE=fast .venv/bin/python scripts/benchmark_resident.py \
  --inputs a.m4a b.m4a c.wav --passes 2 --save-dir data/benchmarks/resident
```

Prints per-file wall time, transcript hash, sidecar RSS and GPU memory; a
stable hash across passes and a flat memory trend are the expected outcome.

### MOSS decode internals

```bash
ffmpeg -i sample.m4a -t 300 -ac 1 -ar 16000 -c:a pcm_s16le /tmp/sample_5min.wav
envs/venv_moss/bin/python scripts/benchmark_moss.py --input /tmp/sample_5min.wav --repeats 2
envs/venv_moss/bin/python scripts/benchmark_moss_decode.py --input /tmp/sample_5min.wav
```

Both load `sidecar/moss_server.py` in-process with `--decode hf` so the
`transformers` cache modes are compared on the stock attention implementation.
