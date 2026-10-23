import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import main as main_mod


def test_cleanup_stale_cli_tmp_scoped_to_app_dir(tmp_path):
    """Cleanup touches only the App's own subdirectory: stale files deleted, new files kept, empty directory removed."""
    app_dir = tmp_path / main_mod._CLI_TMP_DIRNAME
    app_dir.mkdir()
    stale = app_dir / "transcript_dead"
    stale.write_text("x")
    os.utime(stale, (time.time() - 90000, time.time() - 90000))  # 25 hours ago

    main_mod._cleanup_stale_cli_tmp(str(tmp_path))

    assert not stale.exists()
    assert not app_dir.exists()  # once emptied, the subdirectory is removed too


def test_cleanup_keeps_fresh_and_never_touches_user_files(tmp_path):
    """Files with the same prefix in the user's output directory (outside the App subdirectory) are never deleted."""
    user_file = tmp_path / ".transcript_tmp_notes"  # the user's own file, stale
    user_file.write_text("我的筆記")
    os.utime(user_file, (time.time() - 90000, time.time() - 90000))

    app_dir = tmp_path / main_mod._CLI_TMP_DIRNAME
    app_dir.mkdir()
    fresh = app_dir / "transcript_live"
    fresh.write_text("x")

    main_mod._cleanup_stale_cli_tmp(str(tmp_path))

    assert user_file.exists()   # a similar name is still off limits: ownership is bounded by the App subdirectory
    assert fresh.exists()
    assert app_dir.exists()     # a live file remains, so the directory stays
