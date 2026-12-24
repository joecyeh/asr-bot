"""
nvidia-smi query and formatting.

Used for /status with either engine, so the fields and text live in one place. With
modal, the GPU container takes snapshots and returns only the raw CSV, which the bot
formats with the functions here; with local, the bot queries this machine itself.
The local engine's startup check uses the same query.
"""

import subprocess
from html import escape

_QUERY_FIELDS = "name,memory.used,memory.total,utilization.gpu,temperature.gpu"


class NvidiaSmiNoOutput(RuntimeError):
    """nvidia-smi ran but printed nothing (or exited non-zero)."""


def query_nvidia_smi(timeout_sec: float) -> str:
    """Return nvidia-smi's raw CSV (one row per card); a missing command or a timeout is raised as is."""
    proc = subprocess.run(
        ["nvidia-smi", f"--query-gpu={_QUERY_FIELDS}", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        timeout=timeout_sec,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        raise NvidiaSmiNoOutput("nvidia-smi printed nothing")
    return proc.stdout.strip()


def format_gpu_rows(csv_text: str, name_suffix: str = "", lang: str = "zh") -> str:
    """
    Lay out the output of `query_nvidia_smi` as the /status GPU text, in Traditional
    Chinese or English ("en"); name_suffix goes after the model name.

    Telegram messages are sent as HTML and the model name comes from an external
    program's output, so it is always escaped.
    """
    lines = []
    for row in csv_text.strip().splitlines():
        name, used, total, util, temp = [x.strip() for x in row.split(",")]
        used_gb, total_gb = int(used) / 1024, int(total) / 1024
        pct = int(used) / int(total) * 100
        # Newer drivers report 44.50: show whole degrees, cut off and not rounded. A
        # value that is not a number, such as [N/A], has no point and stays as it is
        temp = temp.split(".")[0]
        if lang == "en":
            lines.append(
                f"GPU: {escape(name)}{name_suffix}\n"
                f"VRAM: {used_gb:.1f} / {total_gb:.1f} GB ({pct:.0f}%)\n"
                f"Usage: {util}% | Temperature: {temp}°C"
            )
        else:
            lines.append(
                f"GPU：{escape(name)}{name_suffix}\n"
                f"VRAM：{used_gb:.1f} / {total_gb:.1f} GB（{pct:.0f}%）\n"
                f"使用率：{util}%｜溫度：{temp}°C"
            )
    return "\n".join(lines)


def read_meminfo_mb(meminfo_path: str = "/proc/meminfo") -> tuple[int, int]:
    """(used, total) MiB; used = MemTotal − MemAvailable (not MemFree: the cache can be reclaimed)."""
    info = {}
    with open(meminfo_path, encoding="utf-8") as f:
        for line in f:
            key, _, rest = line.partition(":")
            if rest.strip():
                info[key] = int(rest.strip().split()[0])  # kB
    return (info["MemTotal"] - info["MemAvailable"]) // 1024, info["MemTotal"] // 1024


def read_used_ram_mb(meminfo_path: str = "/proc/meminfo") -> int:
    """
    Used memory (MiB), for the GPU snapshots in the Modal container.

    Inside the container (gVisor) MemTotal is the whole physical host's, so it cannot
    be the total, but the used amount follows the container's own use (measured
    2026-10: from about 54 MB to about 2.1 GB after allocating 2 GB).
    """
    return read_meminfo_mb(meminfo_path)[0]


def format_ram_line(used_mb: float, total_mb: float, lang: str = "zh") -> str:
    """The /status RAM line: the GPU container's memory (modal) or this machine's (local)."""
    used_gb, total_gb, pct = used_mb / 1024, total_mb / 1024, used_mb / total_mb * 100
    if lang == "en":
        return f"RAM: {used_gb:.1f} / {total_gb:.1f} GB ({pct:.0f}%)"
    return f"RAM：{used_gb:.1f} / {total_gb:.1f} GB（{pct:.0f}%）"
