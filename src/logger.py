"""
繁體中文日誌模組。

提供統一的日誌格式與繁體中文訊息。
"""

import logging
import sys


def _encode_for_stream(text: str, stream) -> str:
    """將字串轉為目前輸出流可接受的內容。"""
    encoding = getattr(stream, "encoding", None) or "utf-8"
    return text.encode(encoding, errors="replace").decode(encoding, errors="replace")


def write_console_text(text: str, stream=None) -> None:
    """安全寫入終端，遇到不支援字元時自動降級。"""
    target = stream or sys.stdout
    payload = text if text.endswith("\n") else text + "\n"
    try:
        target.write(payload)
    except UnicodeEncodeError:
        target.write(_encode_for_stream(payload, target))
    if hasattr(target, "flush"):
        target.flush()


class SafeStreamHandler(logging.StreamHandler):
    """避免 Windows cp950 等輸出流因特殊字元寫入失敗。"""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            try:
                self.stream.write(msg + self.terminator)
            except UnicodeEncodeError:
                safe_msg = _encode_for_stream(msg, self.stream)
                safe_terminator = _encode_for_stream(self.terminator, self.stream)
                self.stream.write(safe_msg + safe_terminator)
            self.flush()
        except RecursionError:
            raise
        except Exception:
            self.handleError(record)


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
    resolved_level = getattr(logging, level.upper(), logging.INFO)

    if logger.handlers:
        # 已存在的 logger 也要更新等級，LOG_LEVEL 才不會被首次呼叫定終身
        logger.setLevel(resolved_level)
        for existing_handler in logger.handlers:
            existing_handler.setLevel(resolved_level)
        return logger

    logger.setLevel(resolved_level)

    handler = SafeStreamHandler(sys.stdout)
    handler.setLevel(resolved_level)

    formatter = logging.Formatter(
        fmt="[%(asctime)s] [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)

    # 防止日誌重複輸出
    logger.propagate = False

    return logger
