"""
人聲分離 runner（Demucs htdemucs，two-stems=vocals）。

在 venv_diar（torch 2.7.1 cu126）以子行程執行，
從吵雜錄音中抽出人聲 stem，改善小聲＋背景噪音情境的辨識品質。

用法：
  venv_diar/bin/python sidecar/vocal_separate.py --wav <in.wav> --out <vocals.wav>

輸出：stdout 最後一行 JSON {"vocals": "<out path>"}
"""

import argparse
import json
import sys


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wav", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    import torch
    import torchaudio
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = get_model("htdemucs")
    model.to(device).eval()

    wave, sr = torchaudio.load(args.wav)
    # htdemucs 期望 44.1kHz 立體聲
    if sr != model.samplerate:
        wave = torchaudio.transforms.Resample(sr, model.samplerate)(wave)
    if wave.shape[0] == 1:
        wave = wave.repeat(2, 1)

    ref = wave.mean(0)
    wave_norm = (wave - ref.mean()) / (ref.std() + 1e-8)

    with torch.no_grad():
        sources = apply_model(
            model,
            wave_norm[None].to(device),
            device=device,
            split=True,      # 分塊處理，長音檔不爆 VRAM
            overlap=0.1,
        )[0]
    sources = sources * (ref.std() + 1e-8) + ref.mean()

    vocals = sources[model.sources.index("vocals")].cpu()
    # 轉回 16k mono（下游 VAD / ASR 的標準格式）
    vocals = vocals.mean(dim=0, keepdim=True)
    vocals = torchaudio.transforms.Resample(model.samplerate, 16_000)(vocals)
    torchaudio.save(args.out, vocals, 16_000)

    print(json.dumps({"vocals": args.out}))


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"[vocal_separate] {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        sys.exit(1)
