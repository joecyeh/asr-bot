"""
人聲分離 runner（Demucs htdemucs_ft vocals specialist）。

在 venv_diar（torch 2.7.1 cu126）以子行程執行。設計定案（2026-07 與 GPT-5.6 覆核）：
- 模型：htdemucs_ft 的 vocals specialist（簽名 04573f0d），避開完整 bag 的 4 倍成本
- 輸入：44.1kHz stereo 高品質 WAV（不可先降 16k mono——資訊不可復原）
- 輸出兩檔（由呼叫端指定路徑，皆 16kHz mono PCM16）：
  - mix：0.8 * vocals + 0.2 * original（observation adding，
    enhancement artifact 對 ASR 比殘留噪音更有害，混回原音可補救）
  - original：同一管線降頻的原音（餵 diarization 與逐段回退，長度與 mix 完全對齊）
- 長檔串流：外層 300 秒分塊（帶 7.8 秒 context、0.5 秒 crossfade），
  完整 waveform 留在 CPU，僅內部 chunk 上 GPU——7GB RAM / 8GB VRAM 可跑 1 小時檔

用法：
  venv_diar/bin/python sidecar/vocal_separate.py \
      --wav <hq_44k_stereo.wav> --out-mix <mix.wav> --out-original <orig.wav> \
      [--model 04573f0d] [--mix-ratio 0.8]

輸出：stdout 最後一行 JSON {"ok": true}
"""

import argparse
import json
import sys

OUT_SR = 16_000
CHUNK_SEC = 300.0        # 外層串流分塊
CONTEXT_SEC = 7.8        # 左右 context（= HT-Demucs 最大 segment）
CROSSFADE_SEC = 0.5


def load_separation_model(name: str):
    """載入分離模型；vocals specialist 失敗時回退 htdemucs_ft bag、再退 htdemucs。"""
    from demucs.pretrained import get_model

    for candidate in (name, "htdemucs_ft", "htdemucs"):
        try:
            model = get_model(candidate)
            print(f"[vocal_separate] 模型：{candidate}", file=sys.stderr, flush=True)
            return model
        except Exception as e:
            print(
                f"[vocal_separate] 載入 {candidate} 失敗：{e}",
                file=sys.stderr, flush=True,
            )
    raise RuntimeError("所有 Demucs 模型皆載入失敗")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wav", required=True, help="44.1kHz stereo 高品質 WAV")
    parser.add_argument("--out-mix", required=True)
    parser.add_argument("--out-original", required=True)
    parser.add_argument("--model", default="04573f0d")
    parser.add_argument("--mix-ratio", type=float, default=0.8)
    args = parser.parse_args()

    import torch
    import torchaudio
    from demucs.apply import apply_model
    from demucs.audio import convert_audio

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_separation_model(args.model)
    model.to(device).eval()
    model_sr = model.samplerate

    # BagOfModels 沒有單一 sources 屬性時取第一個子模型的
    sources = getattr(model, "sources", None) or model.models[0].sources
    vocals_idx = sources.index("vocals")

    info = torchaudio.info(args.wav)
    total_frames = info.num_frames
    in_sr = info.sample_rate
    chunk_frames = int(CHUNK_SEC * in_sr)
    ctx_frames = int(CONTEXT_SEC * in_sr)

    resampler = None
    if model_sr != OUT_SR:
        resampler = torchaudio.transforms.Resample(model_sr, OUT_SR)

    xfade = int(CROSSFADE_SEC * OUT_SR)
    mix_parts: list = []
    orig_parts: list = []
    prev_mix_tail = None
    prev_orig_tail = None

    pos = 0
    n_chunk = 0
    while pos < total_frames:
        n_chunk += 1
        # 帶 context 讀取（完整 waveform 不進 GPU、不整檔進 RAM）
        read_start = max(0, pos - ctx_frames)
        read_end = min(total_frames, pos + chunk_frames + ctx_frames)
        wave, sr = torchaudio.load(
            args.wav, frame_offset=read_start, num_frames=read_end - read_start
        )
        wave = convert_audio(wave, sr, model_sr, model.audio_channels)

        ref = wave.mean(0)
        wave_norm = (wave - ref.mean()) / (ref.std() + 1e-8)

        with torch.no_grad():
            out = apply_model(
                model,
                wave_norm[None],       # waveform 留 CPU，內部 chunk 才上 GPU
                device=device,
                split=True,
                segment=7.8,
                overlap=0.25,          # 品質優先（0.1 為速度設定）
                shifts=0,              # 可重現
                num_workers=0,
            )[0]
        # 只取 vocals，立即反正規化並釋放其餘 stem
        vocals = out[vocals_idx] * (ref.std() + 1e-8) + ref.mean()
        del out

        # 去掉 context、降 16k mono
        model_scale = model_sr / in_sr
        lead = round((pos - read_start) * model_scale)
        body = round(min(chunk_frames, total_frames - pos) * model_scale)
        vocals = vocals[:, lead:lead + body].mean(dim=0, keepdim=True)
        original = wave[:, lead:lead + body].mean(dim=0, keepdim=True)
        if resampler is not None:
            vocals = resampler(vocals)
            original = resampler(original)

        # 對齊兩者長度（resample 邊界差 1-2 frame 時 trim 到一致）
        n = min(vocals.shape[1], original.shape[1])
        vocals, original = vocals[:, :n], original[:, :n]
        mixed = args.mix_ratio * vocals + (1.0 - args.mix_ratio) * original

        # 交界 crossfade，避免分塊邊界的相位跳點
        if prev_mix_tail is not None and xfade > 0 and mixed.shape[1] > xfade:
            fade_in = torch.linspace(0.0, 1.0, xfade)
            mixed[:, :xfade] = mixed[:, :xfade] * fade_in + prev_mix_tail * (1 - fade_in)
            original[:, :xfade] = (
                original[:, :xfade] * fade_in + prev_orig_tail * (1 - fade_in)
            )
        keep = mixed.shape[1] - (xfade if pos + chunk_frames < total_frames else 0)
        prev_mix_tail = mixed[:, keep:keep + xfade].clone() if keep < mixed.shape[1] else None
        prev_orig_tail = (
            original[:, keep:keep + xfade].clone() if keep < original.shape[1] else None
        )
        mix_parts.append(mixed[:, :keep])
        orig_parts.append(original[:, :keep])

        print(
            f"[vocal_separate] chunk {n_chunk}（{pos / in_sr:.0f}s / {total_frames / in_sr:.0f}s）",
            file=sys.stderr, flush=True,
        )
        pos += chunk_frames

    mix_full = torch.cat(mix_parts, dim=1).clamp(-1.0, 1.0)
    orig_full = torch.cat(orig_parts, dim=1).clamp(-1.0, 1.0)
    n = min(mix_full.shape[1], orig_full.shape[1])
    save_kwargs = {"encoding": "PCM_S", "bits_per_sample": 16}
    torchaudio.save(args.out_mix, mix_full[:, :n], OUT_SR, **save_kwargs)
    torchaudio.save(args.out_original, orig_full[:, :n], OUT_SR, **save_kwargs)

    print(json.dumps({"ok": True}))


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"[vocal_separate] {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        sys.exit(1)
