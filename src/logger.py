"""
Traditional Chinese logging module.

Provides a uniform log format and Traditional Chinese messages.
"""

import logging
import sys


def _encode_for_stream(text: str, stream) -> str:
    """Convert the string into something the current output stream accepts."""
    encoding = getattr(stream, "encoding", None) or "utf-8"
    return text.encode(encoding, errors="replace").decode(encoding, errors="replace")


def write_console_text(text: str, stream=None) -> None:
    """Write to the terminal safely, degrading characters the stream does not support."""
    target = stream or sys.stdout
    payload = text if text.endswith("\n") else text + "\n"
    try:
        target.write(payload)
    except UnicodeEncodeError:
        target.write(_encode_for_stream(payload, target))
    if hasattr(target, "flush"):
        target.flush()


class SafeStreamHandler(logging.StreamHandler):
    """Keeps writes to streams such as Windows cp950 from failing on special characters."""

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
    Get a Traditional Chinese Logger instance.

    Args:
        name: Logger name.
        level: Log level (DEBUG / INFO / WARNING / ERROR).

    Returns:
        logging.Logger: The configured Logger.
    """
    logger = logging.getLogger(name)
    resolved_level = getattr(logging, level.upper(), logging.INFO)

    if logger.handlers:
        # Update the level of an existing logger too, so the first call does not fix
        # LOG_LEVEL for good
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

    # Keep log lines from being printed twice
    logger.propagate = False

    return logger
