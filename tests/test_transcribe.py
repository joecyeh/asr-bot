"""
ASR 轉錄測試腳本。

使用sample.m4a 測試完整的轉錄流程。
"""

import os
import sys
import time

# 將專案根目錄加入路徑
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import load_config
from src.logger import get_logger
from src.asr_model import load_model
from src.transcriber import transcribe_file


def main():
    # 載入設定
    config = load_config()
    logger = get_logger("test", config.log_level)

    logger.info("=" * 50)
    logger.info("ASR 轉錄測試開始")
    logger.info("=" * 50)

    # 測試音檔
    test_audio = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "sample.m4a",
    )

    if not os.path.exists(test_audio):
        logger.error(f"測試音檔不存在：{test_audio}")
        sys.exit(1)

    file_size_mb = os.path.getsize(test_audio) / (1024 * 1024)
    logger.info(f"測試音檔：{test_audio}")
    logger.info(f"檔案大小：{file_size_mb:.1f} MB")

    # 載入模型
    logger.info("正在載入 ASR 模型...")
    model = load_model(config)

    # 執行轉錄
    logger.info("開始轉錄...")
    start_time = time.time()

    result = transcribe_file(model, test_audio, config)

    elapsed = time.time() - start_time
    logger.info(f"轉錄完成，耗時 {elapsed:.1f} 秒")

    # 顯示結果
    logger.info("=" * 50)
    logger.info(f"偵測語言：{result.language}")
    logger.info(f"文字長度：{len(result.text)} 字")
    logger.info("=" * 50)

    # 輸出純文字
    print("\n" + "=" * 50)
    print("【純文字逐字稿】")
    print("=" * 50)
    print(result.text)

    # 輸出帶時間戳的逐字稿
    if result.formatted_text and result.formatted_text != result.text:
        print("\n" + "=" * 50)
        print("【帶時間戳記逐字稿】")
        print("=" * 50)
        print(result.formatted_text)

    # 輸出時間戳記詳情
    if result.time_stamps:
        print("\n" + "=" * 50)
        print(f"【時間戳記詳情】（共 {len(result.time_stamps)} 項）")
        print("=" * 50)
        for ts in result.time_stamps[:20]:  # 只顯示前 20 項
            print(f"  {ts.start_time:.2f}s -> {ts.end_time:.2f}s : {ts.text}")
        if len(result.time_stamps) > 20:
            print(f"  ... 省略 {len(result.time_stamps) - 20} 項")

    logger.info("測試完成 ✓")


if __name__ == "__main__":
    main()
