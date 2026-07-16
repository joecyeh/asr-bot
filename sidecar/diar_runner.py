"""
語者分離 runner（pyannote community-1）。

在獨立的 pyannote 4.x 環境（venv_diar）中以子行程執行：
主環境的 pyannote 3.x 與新版 torch/huggingface_hub 已不相容，
且 community-1 需要 pyannote.audio 4.x（會連動更換 torch 版本）。

用法：
  venv_diar/bin/python sidecar/diar_runner.py --wav <path> [--min-speakers N] [--max-speakers N]

輸出（stdout 最後一行 JSON）：
  {"turns": [{"speaker": "Speaker 1", "start": 1.23, "end": 4.56}, ...]}

HF token 由環境變數 HF_TOKEN 提供。
"""

import argparse
import json
import os
import sys


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wav", required=True)
    parser.add_argument("--min-speakers", type=int, default=None)
    parser.add_argument("--max-speakers", type=int, default=None)
    args = parser.parse_args()

    import torch
    import torchaudio
    from pyannote.audio import Pipeline

    pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-community-1",
        token=os.environ.get("HF_TOKEN") or None,
    )
    pipeline.to(torch.device("cuda:0" if torch.cuda.is_available() else "cpu"))

    # torchcodec 與本環境 torch 版本不相容，依 model card 改餵 waveform dict
    # （官方也註明 in-memory 方式較快）
    waveform, sample_rate = torchaudio.load(args.wav)
    kwargs = {}
    if args.min_speakers is not None:
        kwargs["min_speakers"] = args.min_speakers
    if args.max_speakers is not None:
        kwargs["max_speakers"] = args.max_speakers
    output = pipeline({"waveform": waveform, "sample_rate": sample_rate}, **kwargs)

    # exclusive：非重疊、專為與轉錄時間戳對齊設計（model card 建議的 ASR 用法）
    annotation = getattr(
        output, "exclusive_speaker_diarization", None
    ) or output.speaker_diarization

    turns = []
    mapping: dict[str, str] = {}
    for turn, speaker in annotation:
        if speaker not in mapping:
            mapping[speaker] = f"Speaker {len(mapping) + 1}"
        turns.append(
            {"speaker": mapping[speaker], "start": turn.start, "end": turn.end}
        )

    print(json.dumps({"turns": turns}, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"[diar_runner] {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        sys.exit(1)
