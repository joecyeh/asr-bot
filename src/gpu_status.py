"""
nvidia-smi 查詢與格式化。

本機 /status 與 Modal 容器內的 GPU 快照共用：容器只回傳原始 CSV，bot 用同一個
格式化函式顯示，兩邊的欄位與文字不會各寫一份而漸漸不一致。
"""

import subprocess
from html import escape

_QUERY_FIELDS = "name,memory.used,memory.total,utilization.gpu,temperature.gpu"


class NvidiaSmiNoOutput(RuntimeError):
    """nvidia-smi 有執行但沒有輸出（或結束碼非 0）。"""


def query_nvidia_smi(timeout_sec: float) -> str:
    """回傳 nvidia-smi 的原始 CSV（每張卡一列）；找不到指令或逾時照原樣拋出。"""
    proc = subprocess.run(
        ["nvidia-smi", f"--query-gpu={_QUERY_FIELDS}", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        timeout=timeout_sec,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        raise NvidiaSmiNoOutput("nvidia-smi 無輸出")
    return proc.stdout.strip()


def format_gpu_rows(csv_text: str, name_suffix: str = "") -> str:
    """
    把 `query_nvidia_smi` 的輸出排成 /status 的 GPU 文字；name_suffix 接在型號後面。

    Telegram 訊息以 HTML 送出，型號來自外部程式輸出，一律 escape。
    """
    lines = []
    for row in csv_text.strip().splitlines():
        name, used, total, util, temp = [x.strip() for x in row.split(",")]
        used_gb, total_gb = int(used) / 1024, int(total) / 1024
        pct = int(used) / int(total) * 100
        lines.append(
            f"🖥️ GPU：{escape(name)}{name_suffix}\n"
            f"📈 VRAM：{used_gb:.1f} / {total_gb:.1f} GB（{pct:.0f}%）\n"
            f"⚙️ 使用率：{util}%｜🌡️ 溫度：{temp}°C"
        )
    return "\n".join(lines)


def read_meminfo_mb(meminfo_path: str = "/proc/meminfo") -> tuple[int, int]:
    """(已用, 總量) MiB；已用 ＝ MemTotal − MemAvailable（不是 MemFree：快取可回收）。"""
    info = {}
    with open(meminfo_path, encoding="utf-8") as f:
        for line in f:
            key, _, rest = line.partition(":")
            if rest.strip():
                info[key] = int(rest.strip().split()[0])  # kB
    return (info["MemTotal"] - info["MemAvailable"]) // 1024, info["MemTotal"] // 1024


def read_used_ram_mb(meminfo_path: str = "/proc/meminfo") -> int:
    """
    已用記憶體（MiB），給 Modal 容器的 GPU 快照用。

    容器（gVisor）裡 MemTotal 是整台實體主機的，不能當總量，但已用量會隨容器自己的
    用量變動（2026-10 實測：配置 2 GB 後從約 54 MB 變成約 2.1 GB）。
    """
    return read_meminfo_mb(meminfo_path)[0]


def format_ram_line(used_mb: float, total_mb: float) -> str:
    """/status 的 RAM 列（本機與遠端共用）。"""
    return f"💾 RAM：{used_mb / 1024:.1f} / {total_mb / 1024:.1f} GB（{used_mb / total_mb * 100:.0f}%）"
