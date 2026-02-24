"""
繁體中文日誌模組。

提供統一的日誌格式與繁體中文訊息。
"""

import logging
import sys


def get_logger(name: str, level: str = "INFO") -> logging.Logger:
    """
    取得繁體中文 Logger 實例。

    Args:
        name: Logger 名稱。
        level: 日誌等級（DEBUG / INFO / WARNING / ERROR）。

    Returns:
        logging.Logger: 設定好的 Logger。
    """
    logger = logging.getLogger(name)

    if logger.handlers:
        return logger

    logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(getattr(logging, level.upper(), logging.INFO))

    formatter = logging.Formatter(
        fmt="[%(asctime)s] [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)

    # 防止日誌重複輸出
    logger.propagate = False

    return logger
