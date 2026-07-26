import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import main as main_mod


def test_cleanup_stale_cli_tmp(tmp_path):
    """輸出目錄裡超齡的 .transcript_tmp_* 要被清;新檔與無關檔不動。"""
    stale = tmp_path / ".transcript_tmp_dead"
    stale.write_text("x")
    os.utime(stale, (time.time() - 90000, time.time() - 90000))  # 25 小時前

    fresh = tmp_path / ".transcript_tmp_live"
    fresh.write_text("x")

    unrelated = tmp_path / "逐字稿.txt"
    unrelated.write_text("x")

    main_mod._cleanup_stale_cli_tmp(str(tmp_path))

    assert not stale.exists()
    assert fresh.exists()
    assert unrelated.exists()
