"""The weight download pins the MOSS repository to one full commit."""
import os
import re
import subprocess
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

import modal_weights


# Modal warns that a local call sees no Volume; the Volume is a fake here
@pytest.mark.filterwarnings("ignore:The download_weights_remote function is executing locally")
def test_moss_weights_are_downloaded_at_the_pinned_full_commit(monkeypatch):
    calls = []
    hub = types.ModuleType("huggingface_hub")
    hub.snapshot_download = lambda repo_id, **kwargs: calls.append((repo_id, kwargs))
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: None)
    monkeypatch.setattr(modal_weights, "models_volume", types.SimpleNamespace(commit=lambda: None))

    modal_weights.download_weights_remote.local()

    [(repo_id, kwargs)] = calls
    assert repo_id == "OpenMOSS-Team/MOSS-Transcribe-Diarize"
    assert kwargs["local_dir"] == modal_weights.MOSS_WEIGHTS
    # A branch or tag name can be moved to other content; a full commit cannot
    assert re.fullmatch(r"[0-9a-f]{40}", kwargs["revision"])
    assert kwargs["revision"] == modal_weights.MOSS_REVISION
