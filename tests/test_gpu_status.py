"""nvidia-smi query and formatting (used for the GPU container snapshots in /status)."""

from types import SimpleNamespace

import pytest

from src import gpu_status


def test_format_gpu_rows_shows_name_vram_util_and_temperature():
    text = gpu_status.format_gpu_rows("NVIDIA L40S, 2048, 46068, 37, 41")
    assert "NVIDIA L40S" in text
    assert "2.0 / 45.0 GB（4%）" in text
    assert "37%" in text
    assert "41°C" in text


def test_format_gpu_rows_formats_each_row():
    text = gpu_status.format_gpu_rows(
        "NVIDIA L40S, 2048, 46068, 37, 41\nNVIDIA A10, 1024, 23028, 5, 30\n"
    )
    assert text.count("GPU：") == 2
    assert "NVIDIA A10" in text


def test_format_gpu_rows_appends_suffix_to_name_line():
    text = gpu_status.format_gpu_rows(
        "NVIDIA L40S, 2048, 46068, 37, 41", name_suffix="（12 秒前更新）"
    )
    assert text.splitlines()[0] == "GPU：NVIDIA L40S（12 秒前更新）"


def test_query_nvidia_smi_returns_raw_csv(monkeypatch):
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(kwargs)
        return SimpleNamespace(returncode=0, stdout="NVIDIA L40S, 2048, 46068, 37, 41\n")

    monkeypatch.setattr(gpu_status.subprocess, "run", fake_run)
    assert gpu_status.query_nvidia_smi(timeout_sec=7) == "NVIDIA L40S, 2048, 46068, 37, 41"
    assert calls[0]["timeout"] == 7


def test_query_nvidia_smi_raises_on_empty_output(monkeypatch):
    monkeypatch.setattr(
        gpu_status.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=1, stdout="")
    )
    with pytest.raises(gpu_status.NvidiaSmiNoOutput):
        gpu_status.query_nvidia_smi(timeout_sec=7)


def test_format_gpu_rows_escapes_the_name_for_html():
    text = gpu_status.format_gpu_rows("GPU <x> & co, 1024, 2048, 1, 2")
    assert "GPU &lt;x&gt; &amp; co" in text


def test_read_meminfo_uses_available_not_free(tmp_path):
    # MemFree and MemAvailable differ on purpose: used memory must be "total − available",
    # not "total − free"
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal: 16384000 kB\nMemFree: 1024000 kB\nMemAvailable: 8192000 kB\n")
    assert gpu_status.read_meminfo_mb(str(meminfo)) == (8000, 16000)
    assert gpu_status.read_used_ram_mb(str(meminfo)) == 8000


def test_format_ram_line():
    assert gpu_status.format_ram_line(6144, 16384) == "RAM：6.0 / 16.0 GB（38%）"


def test_english_gpu_rows_and_ram_line():
    text = gpu_status.format_gpu_rows(
        "NVIDIA L40S, 18636, 46068, 87, 41", name_suffix=" (updated 12 sec ago)", lang="en"
    )
    assert text.splitlines() == [
        "GPU: NVIDIA L40S (updated 12 sec ago)",
        "VRAM: 18.2 / 45.0 GB (40%)",
        "Usage: 87% | Temperature: 41°C",
    ]
    assert gpu_status.format_ram_line(6144, 16384, "en") == "RAM: 6.0 / 16.0 GB (38%)"


@pytest.mark.parametrize(
    "reported, shown", [("44.50", "44"), ("44.99", "44"), ("41", "41"), ("[N/A]", "[N/A]")]
)
def test_temperature_is_shown_without_decimals(reported, shown):
    row = f"NVIDIA L40S, 2048, 46068, 37, {reported}"

    assert f"溫度：{shown}°C" in gpu_status.format_gpu_rows(row)
    assert f"Temperature: {shown}°C" in gpu_status.format_gpu_rows(row, lang="en")
