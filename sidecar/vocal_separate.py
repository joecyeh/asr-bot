"""
Vocal separation runner (Demucs htdemucs_ft vocals specialist).

Runs as a subprocess in venv_diar (torch 2.16.0 cu132). Current design:
- Model: the vocals specialist of htdemucs_ft (signature 04573f0d), avoiding 4x the
  cost of the full bag
- Input: 44.1kHz stereo high-quality WAV (not downsampled to 16k mono first: that
  information cannot be recovered)
- Two output files (paths chosen by the caller, both 16kHz mono PCM16):
  - mix: 0.8 * vocals + 0.2 * original (observation adding: enhancement artifacts
    hurt ASR more than leftover noise, and mixing the original back in makes up for it)
  - original: the original audio resampled by the same pipeline, exactly as long as
    mix. The caller checks only its format and length and then deletes it; the
    separation quality check runs on the caller's own 16kHz conversion instead
- Long files are streamed: outer 300-second chunks (each read with 7.8 seconds of
  context on both sides, trimmed afterwards); the full waveform stays on the CPU and
  only the inner chunks go to the GPU, so 7GB RAM / 8GB VRAM can handle a 1-hour file.
  Chunk bodies do not overlap in source time and are joined directly: the context
  already keeps boundary discontinuities tiny, and the output's total length and time
  axis are kept exactly (a crossfade over different time ranges would compress the
  time axis instead)

Usage:
  venv_diar/bin/python sidecar/vocal_separate.py \
      --wav <hq_44k_stereo.wav> --out-mix <mix.wav> --out-original <orig.wav> \
      [--model 04573f0d] [--mix-ratio 0.8]

Output: the last stdout line is JSON {"ok": true}
"""

import argparse
import json
import sys

OUT_SR = 16_000
CHUNK_SEC = 300.0        # outer streaming chunk
CONTEXT_SEC = 7.8        # context on each side (= HT-Demucs's largest segment)


def load_separation_model(name: str):
    """Load the separation model; if the vocals specialist fails, fall back to the htdemucs_ft bag, then htdemucs."""
    from demucs.pretrained import get_model

    for candidate in (name, "htdemucs_ft", "htdemucs"):
        try:
            model = get_model(candidate)
            print(f"[vocal_separate] model: {candidate}", file=sys.stderr, flush=True)
            return model
        except Exception as e:
            print(
                f"[vocal_separate] loading {candidate} failed: {e}",
                file=sys.stderr, flush=True,
            )
    raise RuntimeError("Every Demucs model failed to load")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wav", required=True, help="44.1kHz stereo high-quality WAV")
    parser.add_argument("--out-mix", required=True)
    parser.add_argument("--out-original", required=True)
    parser.add_argument("--model", default="04573f0d")
    parser.add_argument("--mix-ratio", type=float, default=0.8)
    args = parser.parse_args()

    import soundfile as sf
    import torch
    import torchaudio
    from demucs.apply import apply_model
    from demucs.audio import convert_audio

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_separation_model(args.model)
    model.to(device).eval()
    model_sr = model.samplerate

    # A BagOfModels without its own sources attribute uses its first model's
    sources = getattr(model, "sources", None) or model.models[0].sources
    vocals_idx = sources.index("vocals")

    info = sf.info(args.wav)
    total_frames = info.frames
    in_sr = info.samplerate
    chunk_frames = int(CHUNK_SEC * in_sr)
    ctx_frames = int(CONTEXT_SEC * in_sr)

    resampler = None
    if model_sr != OUT_SR:
        resampler = torchaudio.transforms.Resample(model_sr, OUT_SR)

    mix_parts: list = []
    orig_parts: list = []

    pos = 0
    n_chunk = 0
    while pos < total_frames:
        n_chunk += 1
        # Read with context (the full waveform never goes to the GPU, nor whole into RAM)
        read_start = max(0, pos - ctx_frames)
        read_end = min(total_frames, pos + chunk_frames + ctx_frames)
        data, sr = sf.read(
            args.wav, start=read_start, frames=read_end - read_start, dtype="float32", always_2d=True
        )
        # soundfile returns [frames, channels]; Demucs takes [channels, frames]
        wave = torch.from_numpy(data).T.contiguous()
        wave = convert_audio(wave, sr, model_sr, model.audio_channels)

        ref = wave.mean(0)
        wave_norm = (wave - ref.mean()) / (ref.std() + 1e-8)

        with torch.no_grad():
            out = apply_model(
                model,
                wave_norm[None],       # waveform stays on the CPU; only inner chunks go to the GPU
                device=device,
                split=True,
                segment=7.8,
                overlap=0.25,          # quality first (0.1 is the speed setting)
                shifts=0,              # reproducible
                num_workers=0,
            )[0]
        # Keep only vocals, undo the normalization at once and free the other stems
        vocals = out[vocals_idx] * (ref.std() + 1e-8) + ref.mean()
        del out

        # Drop the context and downsample to 16k mono
        model_scale = model_sr / in_sr
        lead = round((pos - read_start) * model_scale)
        body = round(min(chunk_frames, total_frames - pos) * model_scale)
        vocals = vocals[:, lead:lead + body].mean(dim=0, keepdim=True)
        original = wave[:, lead:lead + body].mean(dim=0, keepdim=True)
        if resampler is not None:
            vocals = resampler(vocals)
            original = resampler(original)

        # Align both lengths (trim them equal when resampling edges differ by 1-2 frames)
        n = min(vocals.shape[1], original.shape[1])
        vocals, original = vocals[:, :n], original[:, :n]
        mixed = args.mix_ratio * vocals + (1.0 - args.mix_ratio) * original

        # Join directly: bodies do not overlap in source time, so the time axis and total
        # length are kept exactly
        mix_parts.append(mixed)
        orig_parts.append(original)

        print(
            f"[vocal_separate] chunk {n_chunk} ({pos / in_sr:.0f}s / {total_frames / in_sr:.0f}s)",
            file=sys.stderr, flush=True,
        )
        pos += chunk_frames

    mix_full = torch.cat(mix_parts, dim=1).clamp(-1.0, 1.0)
    orig_full = torch.cat(orig_parts, dim=1).clamp(-1.0, 1.0)
    n = min(mix_full.shape[1], orig_full.shape[1])
    sf.write(args.out_mix, mix_full[:, :n].T.numpy(), OUT_SR, subtype="PCM_16")
    sf.write(args.out_original, orig_full[:, :n].T.numpy(), OUT_SR, subtype="PCM_16")

    print(json.dumps({"ok": True}))


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"[vocal_separate] {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        sys.exit(1)
