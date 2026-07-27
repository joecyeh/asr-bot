import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import main as main_mod


def test_cleanup_stale_cli_tmp_scoped_to_app_dir(tmp_path):
    """清理只碰 App 專屬子目錄:超齡殘檔刪、新檔留、空目錄收掉。"""
    app_dir = tmp_path / main_mod._CLI_TMP_DIRNAME
    app_dir.mkdir()
    stale = app_dir / "transcript_dead"
    stale.write_text("x")
    os.utime(stale, (time.time() - 90000, time.time() - 90000))  # 25 小時前

    main_mod._cleanup_stale_cli_tmp(str(tmp_path))

    assert not stale.exists()
    assert not app_dir.exists()  # 清空後子目錄一併收掉


def test_cleanup_keeps_fresh_and_never_touches_user_files(tmp_path):
    """使用者輸出目錄裡的同前綴檔案(非 App 子目錄內)絕不可刪。"""
    user_file = tmp_path / ".transcript_tmp_notes"  # 使用者自己的檔,超齡
    user_file.write_text("我的筆記")
    os.utime(user_file, (time.time() - 90000, time.time() - 90000))

    app_dir = tmp_path / main_mod._CLI_TMP_DIRNAME
    app_dir.mkdir()
    fresh = app_dir / "transcript_live"
    fresh.write_text("x")

    main_mod._cleanup_stale_cli_tmp(str(tmp_path))

    assert user_file.exists()   # 名字像也不能動:所有權以 App 子目錄為界
    assert fresh.exists()
    assert app_dir.exists()     # 還有活檔,目錄保留
