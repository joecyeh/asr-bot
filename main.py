"""
ASR Bot — application entry point.

Two modes:
  1. CLI mode: python3 main.py --input audio.m4a [--output transcript.txt]
  2. Telegram Bot mode: python3 main.py --bot
"""

import argparse
import os
import sys

from src.audio_utils import cleanup_stale_temp_files
from src.config import load_config
from src.logger import get_logger, write_console_text
from src.asr_model import load_model
from src.transcriber import transcribe_file


# Dedicated subdirectory for the CLI's atomic writes: a namespace the app owns, so
# cleanup never touches look-alike files in the user's output directory
_CLI_TMP_DIRNAME = ".asr_bot_tmp"


def _cleanup_stale_cli_tmp(out_dir: str, max_age_hours: float = 24.0) -> None:
    """
    Remove stale leftovers from the app's subdirectory in the output directory
    (after a SIGKILL or power loss the finally block never ran).

    cleanup_stale_temp_files only sweeps the system temp directory, not the
    output directory the user chose.
    """
    import glob
    import time

    tmp_dir = os.path.join(out_dir, _CLI_TMP_DIRNAME)
    if not os.path.isdir(tmp_dir):
        return
    cutoff = time.time() - max_age_hours * 3600
    for path in glob.glob(os.path.join(tmp_dir, "*")):
        try:
            if os.path.getmtime(path) < cutoff:
                os.remove(path)
        except OSError:
            pass
    try:
        os.rmdir(tmp_dir)  # remove it once empty; live files raise OSError and it stays
    except OSError:
        pass


def run_cli(args):
    """CLI mode: transcribe the audio file directly."""
    config = load_config()
    logger = get_logger("cli", config.log_level)

    # Reclaim temp files left by an earlier crash (24-hour threshold, so files that a
    # bot running at the same time is still processing are not deleted)
    cleanup_stale_temp_files()

    logger.info(f"輸入音檔：{args.input}")

    # Check the input and output paths before transcribing, so a long recording does
    # not finish only to find the output cannot be written
    if not os.path.isfile(args.input):
        logger.error(f"找不到輸入音檔：{args.input}")
        sys.exit(1)

    if args.output:
        if os.path.abspath(args.output) == os.path.abspath(args.input):
            logger.error("輸出路徑不可與輸入音檔相同（會覆寫原始錄音）")
            sys.exit(1)
        output_dir = os.path.dirname(os.path.abspath(args.output))
        if not os.path.isdir(output_dir):
            logger.error(f"輸出目錄不存在：{output_dir}")
            sys.exit(1)
        # Atomic-write temp files left in the output directory when the CLI was killed
        _cleanup_stale_cli_tmp(output_dir)

    # Load the model
    logger.info(f"ASR 引擎：{config.asr_engine}")
    logger.info("Setting up the remote engine and checking the GPU container deployment...")
    model = load_model(config)

    # Transcribe
    result = transcribe_file(model, args.input, config)

    if not result.text.strip() and not (result.formatted_text or "").strip():
        logger.warning("未偵測到語音內容")
        sys.exit(1)

    # Prepare the output text
    output_text = result.formatted_text or result.text

    # Output: write a temp file in the same directory and rename it only on success,
    # so a failure or kill mid-write leaves no half transcript that looks complete,
    # and an existing file is not emptied
    if args.output:
        import tempfile

        tmp_out = None
        tmp_dir = None
        try:
            out_dir = os.path.dirname(os.path.abspath(args.output))
            tmp_dir = os.path.join(out_dir, _CLI_TMP_DIRNAME)
            os.makedirs(tmp_dir, exist_ok=True)
            fd, tmp_out = tempfile.mkstemp(dir=tmp_dir, prefix="transcript_")
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(output_text)
                if not output_text.endswith("\n"):
                    f.write("\n")
            os.replace(tmp_out, args.output)
            tmp_out = None
            logger.info(f"逐字稿已儲存至：{args.output}（{len(output_text)} 字）")
        except OSError as e:
            # If writing fails, print to the terminal instead so the transcript is kept
            logger.error(f"寫入 {args.output} 失敗（{e}），改輸出到終端：")
            write_console_text(output_text)
            sys.exit(1)
        finally:
            if tmp_out and os.path.exists(tmp_out):
                os.remove(tmp_out)
            if tmp_dir:
                try:
                    os.rmdir(tmp_dir)  # remove it once empty
                except OSError:
                    pass
    else:
        write_console_text(output_text)


def run_bot():
    """Telegram Bot mode."""
    from src.telegram_bot import create_bot

    config = load_config()
    logger = get_logger("bot", config.log_level)

    logger.info("=" * 50)
    logger.info("ASR Bot 啟動中...")
    logger.info("=" * 50)

    # Check the Telegram token
    if not config.telegram_bot_token or config.telegram_bot_token == "your-telegram-bot-token-here":
        logger.error("錯誤：請在 .env 檔案中設定有效的 TELEGRAM_BOT_TOKEN")
        sys.exit(1)

    # Show the settings
    engine_desc = {
        "modal": "MOSS-Transcribe-Diarize on a Modal GPU (modal_app.py)",
    }.get(config.asr_engine.lower(), "")
    logger.info(
        f"ASR 引擎：{config.asr_engine}"
        + (f"（{engine_desc}）" if engine_desc else "")
    )
    logger.info(f"啟用時間戳記：{config.enable_timestamps}")

    # Load the model
    logger.info("Setting up the remote engine and checking the GPU container deployment...")
    model = load_model(config)

    # Start the bot
    logger.info("正在啟動 Telegram Bot...")
    app = create_bot(model, config)
    del model

    logger.info("✅ ASR Bot 已就緒，等待使用者訊息...")
    app.run_polling(drop_pending_updates=True)


def main():
    parser = argparse.ArgumentParser(
        description="ASR 語音轉文字工具（MOSS-Transcribe-Diarize，在 GPU 容器上執行）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用範例：
  # CLI 模式 — 轉錄音檔並輸出到終端
  python3 main.py --input 會議錄音.m4a

  # CLI 模式 — 轉錄音檔並儲存到檔案
  python3 main.py --input 會議錄音.m4a --output 逐字稿.txt

  # Telegram Bot 模式（需先設定 .env 中的 TELEGRAM_BOT_TOKEN）
  python3 main.py -b
        """,
    )

    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--input", "-i",
        type=str,
        help="輸入音訊檔案路徑（m4a/mp3/ogg/wav/flac 等）",
    )
    group.add_argument(
        "--bot", "-b",
        action="store_true",
        help="啟動 Telegram Bot 模式（預設）",
    )

    parser.add_argument(
        "--output", "-o",
        type=str,
        default=None,
        help="輸出逐字稿檔案路徑（僅 CLI 模式，省略則輸出到終端）",
    )

    args = parser.parse_args()

    if args.input:
        run_cli(args)
    else:
        run_bot()


if __name__ == "__main__":
    main()
