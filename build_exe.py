"""
ASR Bot — EXE 打包腳本。

自動化流程：
1. 下載 Breeze-ASR-25 模型到 models/ 目錄
2. 下載 ffmpeg Windows 靜態編譯版到 ffmpeg/ 目錄
3. 執行 PyInstaller 打包
"""

import os
import sys
import shutil
import subprocess
import zipfile
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).parent
MODELS_DIR = BASE_DIR / "models" / "Breeze-ASR-25"
FFMPEG_DIR = BASE_DIR / "ffmpeg"

BREEZE_MODEL_NAME = "MediaTek-Research/Breeze-ASR-25"

# ffmpeg release — gyan.dev 提供的 Windows 靜態編譯版
FFMPEG_URL = "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip"


def download_model():
    """使用 transformers 下載 Breeze-ASR-25 模型到本地。"""
    if MODELS_DIR.is_dir() and any(MODELS_DIR.iterdir()):
        print(f"[INFO] 模型已存在：{MODELS_DIR}，跳過下載")
        return

    print(f"[INFO] 正在下載 Breeze-ASR-25 模型到 {MODELS_DIR}...")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    from transformers import WhisperProcessor, WhisperForConditionalGeneration

    print("[INFO] 下載 processor...")
    processor = WhisperProcessor.from_pretrained(BREEZE_MODEL_NAME)
    processor.save_pretrained(str(MODELS_DIR))

    print("[INFO] 下載模型權重...")
    model = WhisperForConditionalGeneration.from_pretrained(BREEZE_MODEL_NAME)
    model.save_pretrained(str(MODELS_DIR))

    print(f"[INFO] 模型下載完成：{MODELS_DIR}")


def download_ffmpeg():
    """下載 ffmpeg Windows 靜態編譯版。"""
    ffmpeg_exe = FFMPEG_DIR / "ffmpeg.exe"
    if ffmpeg_exe.is_file():
        print(f"[INFO] ffmpeg 已存在：{ffmpeg_exe}，跳過下載")
        return

    print("[INFO] 正在下載 ffmpeg...")
    FFMPEG_DIR.mkdir(parents=True, exist_ok=True)

    zip_path = BASE_DIR / "ffmpeg-download.zip"

    # 下載
    urllib.request.urlretrieve(FFMPEG_URL, str(zip_path))

    # 解壓，找到 ffmpeg.exe 和 ffprobe.exe
    print("[INFO] 正在解壓 ffmpeg...")
    with zipfile.ZipFile(str(zip_path), "r") as zf:
        for member in zf.namelist():
            filename = os.path.basename(member)
            if filename in ("ffmpeg.exe", "ffprobe.exe"):
                # 直接解壓到 ffmpeg/ 目錄
                target = FFMPEG_DIR / filename
                with zf.open(member) as src, open(str(target), "wb") as dst:
                    shutil.copyfileobj(src, dst)

    # 清理 zip
    zip_path.unlink()

    if ffmpeg_exe.is_file():
        print(f"[INFO] ffmpeg 下載完成：{FFMPEG_DIR}")
    else:
        print("[ERROR] ffmpeg.exe 未找到，請手動下載並放入 ffmpeg/ 目錄")
        sys.exit(1)


def run_pyinstaller():
    """執行 PyInstaller 打包。"""
    spec_file = BASE_DIR / "build_exe.spec"
    if not spec_file.is_file():
        print(f"[ERROR] 找不到 spec 檔案：{spec_file}")
        sys.exit(1)

    print("[INFO] 正在執行 PyInstaller 打包...")
    result = subprocess.run(
        [sys.executable, "-m", "PyInstaller", str(spec_file), "--noconfirm"],
        cwd=str(BASE_DIR),
    )

    if result.returncode != 0:
        print("[ERROR] PyInstaller 打包失敗")
        sys.exit(1)

    exe_path = BASE_DIR / "dist" / "ASR-Bot" / "ASR-Bot.exe"
    if exe_path.is_file():
        print(f"[INFO] 打包完成！EXE 位於：{exe_path}")
    else:
        print("[WARN] 打包可能已完成，但未找到預期的 exe 檔案")


def main():
    print("=" * 50)
    print("ASR Bot — EXE 打包腳本")
    print("=" * 50)

    # 1. 下載模型
    download_model()

    # 2. 下載 ffmpeg
    download_ffmpeg()

    # 3. 打包
    run_pyinstaller()

    print("=" * 50)
    print("完成！請檢查 dist/ASR-Bot/ 目錄")
    print("=" * 50)


if __name__ == "__main__":
    main()
