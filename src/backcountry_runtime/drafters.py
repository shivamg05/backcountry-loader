"""mlx-vlm's speculative drafters without mlx-vlm in the app's environment.

A model's multi-token head or a drafter trained for it (Qwen3.5-9B-MTP-4bit,
z-lab's DFlash drafters) is loaded by mlx-vlm's drafter code; mlx-lm, which an
app runs its model with, cannot load one. Without mlx-vlm the loop search's AI
rebuilt Qwen3.5-9B's head by hand for 12 of its 20 attempts and never ran it.

mlx-vlm itself pulls some 28 packages (a web server, opencv, audio), but its
drafter loader needs only mlx-lm's plus requests and Pillow. So when mlx-vlm
is missing, the newest mlx-vlm is installed without its dependencies, beside
requests and Pillow if those are missing too, into backcountry's own folder
(~/.backcountry/vendor/<python>), which then goes on the import path. The
app's environment is never changed. A result records the mlx-vlm it was
checked with, and its library check compares it as for any other library.
"""

from __future__ import annotations

import importlib
import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

PACKAGE = "mlx-vlm"
BESIDE = {"requests": "requests", "PIL": "Pillow"}   # module -> distribution the loader needs


def vendor_dir() -> Path:
    """Where the drafter code is kept, per Python version (Pillow is compiled)."""
    from .apply import backcountry_home
    return backcountry_home() / "vendor" / f"py{sys.version_info.major}.{sys.version_info.minor}"


def use() -> bool:
    """Put the vendored drafter code on the import path when it is there;
    True when mlx_vlm can be imported."""
    folder = vendor_dir()
    if folder.is_dir() and str(folder) not in sys.path:
        sys.path.append(str(folder))   # after the app's own: an installed mlx-vlm wins
        importlib.invalidate_caches()
    _show_pillow()
    return importlib.util.find_spec("mlx_vlm") is not None


def _show_pillow() -> None:
    """transformers decides once, when an app first imports it (mlx-lm's
    tokenizer does), whether Pillow is installed, and skips its Pillow names
    when it is not. The Pillow fetched here comes later, and mlx-vlm's Gemma 4
    drafter then failed to import (no PILImageResampling), in the job and in
    the app. Give transformers what it sets up when Pillow is there from the
    start; nothing is reloaded."""
    image_utils = sys.modules.get("transformers.image_utils")
    if (image_utils is None or hasattr(image_utils, "PILImageResampling")
            or importlib.util.find_spec("PIL") is None):
        return
    import PIL.Image
    import PIL.ImageOps  # noqa: F401  (transformers imports both)
    checks = sys.modules.get("transformers.utils.import_utils")
    if hasattr(getattr(checks, "is_vision_available", None), "cache_clear"):
        checks.is_vision_available.cache_clear()
    image_utils.PIL = PIL
    image_utils.PILImageResampling = PIL.Image.Resampling


def _installer() -> list[str] | None:
    """uv when it is on this Mac (uv-made environments have no pip), else pip."""
    if uv := shutil.which("uv"):
        return [uv, "pip", "install", "--python", sys.executable, "--quiet"]
    if importlib.util.find_spec("pip") is not None:
        return [sys.executable, "-m", "pip", "install", "--quiet", "--disable-pip-version-check"]
    return None


def ensure() -> str | None:
    """mlx_vlm importable, installing the drafter code when it is missing.
    Returns None when it is, else why not (no installer, no network)."""
    if use():
        return None
    installer = _installer()
    if installer is None:
        return "mlx-vlm is not installed and neither uv nor pip is here to fetch its drafter code"
    folder = vendor_dir()
    folder.mkdir(parents=True, exist_ok=True)
    missing = [dist for module, dist in BESIDE.items() if importlib.util.find_spec(module) is None]
    steps = [[*installer, "--target", str(folder), "--no-deps", PACKAGE]]
    if missing:
        steps.append([*installer, "--target", str(folder), *missing])
    print(f"fetching mlx-vlm's drafter code into {folder} (the app's environment is not changed)", flush=True)
    for step in steps:
        done = subprocess.run(step, capture_output=True, text=True)
        if done.returncode != 0:
            return f"could not fetch mlx-vlm's drafter code: {(done.stderr or done.stdout).strip()[-300:]}"
    if not use():
        return f"mlx-vlm was fetched into {folder} but does not import"
    try:
        importlib.import_module("mlx_vlm.speculative.drafters")
    except Exception as e:  # a dependency the loader gained since
        return f"mlx-vlm's drafter code does not load: {type(e).__name__}: {e}"
    return None
