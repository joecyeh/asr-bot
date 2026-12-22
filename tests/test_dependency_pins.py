"""requirements.txt pins every package, and agrees with the GPU image's main environment."""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import modal_app

_REQUIREMENTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "requirements.txt")


def _specs(lines):
    """
    {normalized package name: (operator, version)}.

    Fails on a line that is not name, operator and version, on an operator other than
    == (certifi: >=), and on a package listed twice.
    """
    specs = {}
    for line in lines:
        match = re.fullmatch(r"([A-Za-z0-9._-]+)(==|>=)([0-9][A-Za-z0-9.+]*)", line)
        assert match, f"no version on this requirement: {line!r}"
        name, operator, version = match.groups()
        name = re.sub(r"[-_.]+", "-", name).lower()
        # certifi keeps a minimum so a newer CA bundle is always accepted
        assert operator == (">=" if name == "certifi" else "=="), f"wrong operator: {line!r}"
        # A second line for the package would replace the first in this dict and hide it
        assert name not in specs, f"listed twice: {line!r}"
        specs[name] = (operator, version)
    return specs


def _requirements():
    with open(_REQUIREMENTS, encoding="utf-8") as f:
        lines = [line.strip() for line in f]
    return _specs(line for line in lines if line and not line.startswith("#"))


def test_requirements_pin_every_package_to_an_exact_version():
    assert _requirements()  # _specs checks every line


def test_packages_shared_with_the_gpu_image_have_the_same_version():
    local = _requirements()
    image = _specs(modal_app.MAIN_ENV_TORCH + modal_app.MAIN_ENV_PACKAGES)
    shared = local.keys() & image.keys()

    assert {"torch", "torchaudio", "silero-vad", "numpy", "soundfile", "opencc-python-reimplemented"} <= shared
    assert {name: local[name] for name in shared} == {name: image[name] for name in shared}


def test_local_gpu_image_installs_the_ffmpeg_build_of_the_gpu_image():
    with open(os.path.join(os.path.dirname(_REQUIREMENTS), "Dockerfile"), encoding="utf-8") as f:
        dockerfile = f.read()
    assert modal_app.FFMPEG_URL in dockerfile and modal_app.FFMPEG_SHA256 in dockerfile
