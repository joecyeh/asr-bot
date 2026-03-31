"""Logger 相容性測試。"""

import logging
import sys

from src.logger import get_logger, write_console_text


class Cp950Stream:
    """模擬遇到無法以 cp950 編碼字元時會失敗的輸出流。"""

    encoding = "cp950"

    def __init__(self):
        self.parts = []

    def write(self, text: str) -> None:
        text.encode(self.encoding)
        self.parts.append(text)

    def flush(self) -> None:
        return None


def test_logger_replaces_unencodable_characters(monkeypatch):
    stream = Cp950Stream()
    logger_name = "tests.logger.cp950"

    logging.getLogger(logger_name).handlers.clear()
    monkeypatch.setattr(sys, "stdout", stream)

    logger = get_logger(logger_name)
    logger.info("模型載入完成 ✓")

    output = "".join(stream.parts)
    assert "模型載入完成" in output
    assert "✓" not in output


def test_write_console_text_replaces_unencodable_characters():
    stream = Cp950Stream()

    write_console_text("逐字稿完成 ✓", stream=stream)

    output = "".join(stream.parts)
    assert "逐字稿完成" in output
    assert "✓" not in output
