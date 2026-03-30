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

from dotenv import load_dotenv

BASE_DIR = Path(__file__).parent
MODELS_DIR = BASE_DIR / "models" / "Breeze-ASR-25"
FFMPEG_DIR = BASE_DIR / "ffmpeg"

BREEZE_MODEL_NAME = "MediaTek-Research/Breeze-ASR-25"

# ffmpeg release — gyan.dev 提供的 Windows 靜態編譯版
FFMPEG_URL = "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip"


load_dotenv(BASE_DIR / ".env")

# Keep both common variable names aligned for downstream HF libraries.
if os.getenv("HF_TOKEN") and not os.getenv("HUGGINGFACE_HUB_TOKEN"):
    os.environ["HUGGINGFACE_HUB_TOKEN"] = os.environ["HF_TOKEN"]


def get_hf_token() -> str:
    """取得 Hugging Face token。"""
    return (os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN") or "").strip()


def file_contains_bytes(path: Path, needle: bytes) -> bool:
    """以串流方式搜尋檔案內容，避免一次讀入大型檔案。"""
    overlap = max(len(needle) - 1, 0)
    tail = b""
    try:
        with path.open("rb") as f:
            while True:
                chunk = f.read(1024 * 1024)
                if not chunk:
                    return False
                data = tail + chunk
                if needle in data:
                    return True
                tail = data[-overlap:] if overlap else b""
    except (FileNotFoundError, PermissionError, OSError):
        return False


def iter_dist_files(dist_dir: Path):
    """穩健地列舉 dist 內檔案，略過暫時不存在或無法讀取的路徑。"""
    for root, dirnames, filenames in os.walk(dist_dir, onerror=lambda _: None):
        root_path = Path(root)

        # 避免後續再進入明顯失效的目錄連結
        safe_dirnames = []
        for dirname in dirnames:
            dir_path = root_path / dirname
            try:
                if dir_path.exists():
                    safe_dirnames.append(dirname)
            except OSError:
                continue
        dirnames[:] = safe_dirnames

        for filename in filenames:
            file_path = root_path / filename
            try:
                if file_path.is_file():
                    yield file_path
            except OSError:
                continue


def verify_dist_has_no_secrets(dist_dir: Path):
    """確認打包產物不含 .env 或 HF token。"""
    if not dist_dir.is_dir():
        print(f"[WARN] 找不到 dist 目錄，略過敏感資訊掃描：{dist_dir}")
        return

    env_files = [path for path in iter_dist_files(dist_dir) if path.name.lower() == ".env"]
    if env_files:
        print("[ERROR] 打包產物包含 .env，已中止")
        for path in env_files:
            print(f"  - {path}")
        sys.exit(1)

    hf_token = get_hf_token()
    if hf_token:
        token_bytes = hf_token.encode("utf-8")
        matched_files = []
        for path in iter_dist_files(dist_dir):
            if file_contains_bytes(path, token_bytes):
                matched_files.append(path)

        if matched_files:
            print("[ERROR] 打包產物包含 HF token 字串，已中止")
            for path in matched_files:
                print(f"  - {path}")
            sys.exit(1)

    print("[INFO] 已驗證打包產物未包含 .env 或 HF token")


def download_model():
    """使用 transformers 下載 Breeze-ASR-25 模型到本地。"""
    if MODELS_DIR.is_dir() and any(MODELS_DIR.iterdir()):
        print(f"[INFO] 模型已存在：{MODELS_DIR}，跳過下載")
        return

    print(f"[INFO] 正在下載 Breeze-ASR-25 模型到 {MODELS_DIR}...")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    from transformers import WhisperProcessor, WhisperForConditionalGeneration

    hf_token = get_hf_token()
    if hf_token:
        print("[INFO] 已載入 Hugging Face token，將使用認證下載")
    else:
        print("[WARN] 未載入 Hugging Face token，將使用未認證下載")

    print("[INFO] 下載 processor...")
    processor = WhisperProcessor.from_pretrained(BREEZE_MODEL_NAME, token=hf_token)
    processor.save_pretrained(str(MODELS_DIR))

    print("[INFO] 下載模型權重...")
    model = WhisperForConditionalGeneration.from_pretrained(
        BREEZE_MODEL_NAME,
        token=hf_token,
    )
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
    build_env = os.environ.copy()
    build_env.pop("HF_TOKEN", None)
    build_env.pop("HUGGINGFACE_HUB_TOKEN", None)
    result = subprocess.run(
        [sys.executable, "-m", "PyInstaller", str(spec_file), "--noconfirm"],
        cwd=str(BASE_DIR),
        env=build_env,
    )

    if result.returncode != 0:
        print("[ERROR] PyInstaller 打包失敗")
        sys.exit(1)

    exe_path = BASE_DIR / "dist" / "ASR-Bot" / "ASR-Bot.exe"
    verify_dist_has_no_secrets(exe_path.parent)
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
