# -*- mode: python ; coding: utf-8 -*-
"""
ASR Bot — PyInstaller spec 檔。

使用方式：
  python build_exe.py       （推薦，自動下載模型 + ffmpeg + 打包）
  pyinstaller build_exe.spec（手動，需先準備好 models/ 和 ffmpeg/）
"""

import os
from pathlib import Path

block_cipher = None

BASE_DIR = Path(SPECPATH)

# === 資料檔案 ===
datas = []

# 模型權重
models_dir = BASE_DIR / "models" / "Breeze-ASR-25"
if models_dir.is_dir():
    datas.append((str(models_dir), os.path.join("models", "Breeze-ASR-25")))

# ffmpeg
ffmpeg_dir = BASE_DIR / "ffmpeg"
if ffmpeg_dir.is_dir():
    datas.append((str(ffmpeg_dir), "ffmpeg"))

# silero_vad 模型資料（PyInstaller 不會自動打包 package data）
import silero_vad as _silero_vad
_silero_vad_dir = Path(_silero_vad.__file__).parent / "data"
if _silero_vad_dir.is_dir():
    datas.append((str(_silero_vad_dir), os.path.join("silero_vad", "data")))

# src 模組
datas.append((str(BASE_DIR / "src"), "src"))

# === Hidden imports ===
hiddenimports = [
    # transformers 動態 import
    "transformers",
    "transformers.models",
    "transformers.models.whisper",
    "transformers.models.whisper.modeling_whisper",
    "transformers.models.whisper.processing_whisper",
    "transformers.models.whisper.tokenization_whisper",
    "transformers.models.whisper.feature_extraction_whisper",
    "transformers.pipelines",
    "transformers.pipelines.automatic_speech_recognition",
    # 音訊處理
    "soundfile",
    "librosa",
    "pydub",
    "torchaudio",
    "torchaudio.transforms",
    # tokenizer
    "sentencepiece",
    # VAD
    "silero_vad",
    # 數值計算
    "numpy",
    "scipy",
    "scipy.signal",
    # torch CPU
    "torch",
    "torch.nn",
    # Keep torch.cuda python package for CPU fallback checks such as
    # torch.cuda.is_available(); GPU DLLs are still stripped below.
    "torch.cuda",
]

# === 排除項目 ===
excludes = [
    # CUDA / GPU
    # GUI-only build: speaker diarization / bot / Qwen path are not used
    "pyannote",
    "pyannote.audio",
    "qwen_asr",
    "fastapi",
    "uvicorn",
    "python-multipart",
    # Telegram
    "telegram",
    "telegram.ext",
    # torchcodec: 需要 FFmpeg DLLs，排除後 transformers 會自動 fallback
    "torchcodec",
    # 其他
    "matplotlib",
    "IPython",
    "jupyter",
    "notebook",
    "pytest",
]

a = Analysis(
    [str(BASE_DIR / "gui.py")],
    pathex=[str(BASE_DIR)],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

# 排除 CUDA DLLs 以減少體積
cuda_patterns = ["cublas", "cudnn", "cusparse", "cufft", "curand", "cusolver", "nccl", "nvrtc"]
a.binaries = [
    (name, path, typ)
    for name, path, typ in a.binaries
    if not any(pattern in name.lower() for pattern in cuda_patterns)
]

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="ASR-Bot",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,  # 不顯示命令列視窗
    icon=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="ASR-Bot",
)
