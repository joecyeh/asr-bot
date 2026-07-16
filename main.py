"""
ASR Bot — 應用程式入口。

支援兩種模式：
  1. CLI 模式：python3 main.py --input 音檔.m4a [--output 逐字稿.txt]
  2. Telegram Bot 模式：python3 main.py --bot
"""

import argparse
import os
import sys
import warnings

# 關掉 transformers 的重複警告
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
warnings.filterwarnings("ignore", message=".*TRANSFORMERS_CACHE.*")
warnings.filterwarnings("ignore", message=".*pad_token_id.*")
# 關掉 pyannote 的 TF32 / std() 警告
warnings.filterwarnings("ignore", message=".*TensorFloat-32.*")
warnings.filterwarnings("ignore", message=".*std\\(\\): degrees of freedom.*")

from src.config import load_config
from src.logger import get_logger, write_console_text
from src.asr_model import load_model
from src.transcriber import transcribe_file


def run_cli(args):
    """CLI 模式：直接轉錄音檔。"""
    config = load_config()

    # CLI 參數覆蓋 .env 設定
    if args.engine:
        config.asr_engine = args.engine
    if args.speaker_labels:
        config.enable_speaker_labels = True

    logger = get_logger("cli", config.log_level)

    logger.info(f"輸入音檔：{args.input}")

    # 轉錄前先驗證輸入輸出路徑，避免長錄音轉完才發現寫不進去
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

    # 載入模型
    logger.info(f"ASR 引擎：{config.asr_engine}")
    logger.info("正在載入 ASR 模型，首次執行可能需要下載模型權重...")
    model = load_model(config)

    # 轉錄
    result = transcribe_file(model, args.input, config)

    if not result.text.strip():
        logger.warning("未偵測到語音內容")
        sys.exit(1)

    # 準備輸出文字
    output_text = result.formatted_text or result.text

    # 輸出
    if args.output:
        try:
            with open(args.output, "w", encoding="utf-8") as f:
                f.write(output_text)
                if not output_text.endswith("\n"):
                    f.write("\n")
            logger.info(f"逐字稿已儲存至：{args.output}（{len(output_text)} 字）")
        except OSError as e:
            # 寫檔失敗時改輸出到終端，保住轉錄結果
            logger.error(f"寫入 {args.output} 失敗（{e}），改輸出到終端：")
            write_console_text(output_text)
            sys.exit(1)
    else:
        write_console_text(output_text)


def run_bot():
    """Telegram Bot 模式。"""
    from src.telegram_bot import create_bot

    config = load_config()
    logger = get_logger("bot", config.log_level)

    logger.info("=" * 50)
    logger.info("ASR Bot 啟動中...")
    logger.info("=" * 50)

    # 檢查 Telegram Token
    if not config.telegram_bot_token or config.telegram_bot_token == "your-telegram-bot-token-here":
        logger.error("錯誤：請在 .env 檔案中設定有效的 TELEGRAM_BOT_TOKEN")
        sys.exit(1)

    # 顯示設定
    logger.info(f"ASR 引擎：{config.asr_engine}")
    if config.asr_engine == "qwen":
        logger.info(f"模型名稱：{config.qwen_model_name}")
    elif config.asr_engine == "sensevoice":
        logger.info(f"模型名稱：{config.sensevoice_model_name}")
    else:
        logger.info(f"模型名稱：{config.breeze_model_name}")
    logger.info(f"運算裝置：{config.device}")
    logger.info(f"資料型態：{config.dtype}")
    logger.info(f"啟用時間戳記：{config.enable_timestamps}")
    if config.enable_timestamps:
        logger.info(f"ForcedAligner：{config.qwen_forced_aligner_name}")
    logger.info(f"最大生成 Token 數：{config.max_new_tokens}")
    logger.info(f"啟用 VAD：{config.enable_vad}")
    logger.info(f"啟用語者標籤：{config.enable_speaker_labels}")
    logger.info(f"文字回覆上限：{config.max_text_length} 字")

    # 載入模型
    logger.info("正在載入 ASR 模型，首次執行可能需要下載模型權重...")
    model = load_model(config)

    # 啟動 Bot
    logger.info("正在啟動 Telegram Bot...")
    app = create_bot(model, config)
    # 不在本函式保留模型引用：/engine 切換引擎時 telegram_bot 需能
    # 釋放舊模型記憶體，若這裡還握著引用，del + gc 就收不回來
    del model

    logger.info("✅ ASR Bot 已就緒，等待使用者訊息...")
    app.run_polling(drop_pending_updates=True)


def main():
    parser = argparse.ArgumentParser(
        description="ASR 語音轉文字工具（支援 Qwen3-ASR / Breeze-ASR-25 / SenseVoice-Small）",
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

    parser.add_argument(
        "--engine", "-e",
        type=str,
        choices=["qwen", "breeze", "sensevoice"],
        default=None,
        help="ASR 引擎（qwen / breeze / sensevoice，預設讀取 .env）",
    )

    parser.add_argument(
        "--speaker-labels", "-s",
        action="store_true",
        default=False,
        help="啟用語者標籤（Speaker Diarization）",
    )

    args = parser.parse_args()

    if args.input:
        run_cli(args)
    else:
        run_bot()


if __name__ == "__main__":
    main()
