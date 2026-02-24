"""
ASR 推論測試 — 使用 sample_30s.m4a（前 30 秒）。
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import load_config
from src.logger import get_logger
from src.asr_model import load_model
from src.transcriber import transcribe_file


def main():
    config = load_config()
    logger = get_logger("test_30s", config.log_level)

    test_audio = "/workspace/sample_30s.m4a"
    if not os.path.exists(test_audio):
        logger.error(f"測試音檔不存在：{test_audio}")
        sys.exit(1)

    file_size_kb = os.path.getsize(test_audio) / 1024
    logger.info(f"測試音檔：{test_audio} ({file_size_kb:.1f} KB)")

    # 載入模型
    logger.info("正在載入 ASR 模型...")
    t0 = time.time()
    model = load_model(config)
    logger.info(f"模型載入完成，耗時 {time.time() - t0:.1f} 秒")

    # 轉錄
    logger.info("開始轉錄...")
    t0 = time.time()
    result = transcribe_file(model, test_audio, config)
    elapsed = time.time() - t0
    logger.info(f"轉錄完成，耗時 {elapsed:.1f} 秒")

    # 顯示結果
    print()
    print("=" * 50)
    print(f"語言：{result.language}")
    print(f"文字長度：{len(result.text)} 字")
    print("=" * 50)

    print("【純文字】")
    print(result.text)
    print()

    if result.formatted_text and result.formatted_text != result.text:
        print("【帶時間戳記】")
        print(result.formatted_text)
        print()

    if result.time_stamps:
        n = len(result.time_stamps)
        print(f"【時間戳記詳情】（共 {n} 項）")
        for ts in result.time_stamps[:30]:
            print(f"  {ts.start_time:.2f}s -> {ts.end_time:.2f}s : {ts.text}")
        if n > 30:
            print(f"  ... 省略 {n - 30} 項")

    print()
    print("=== ASR INFERENCE TEST PASSED ===")


if __name__ == "__main__":
    main()
