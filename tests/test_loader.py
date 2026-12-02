"""The loader alone, as an app that ships a result has it: no optimizer installed."""
import importlib
import importlib.util
import json
import pkgutil
import sys
import sysconfig
from pathlib import Path

import backcountry
import backcountry_runtime
from backcountry_runtime import graph_native as graph


def test_every_module_imports_with_the_declared_dependencies():
    for module in pkgutil.walk_packages(backcountry_runtime.__path__, "backcountry_runtime."):
        importlib.import_module(module.name)
    assert {"tune", "apply", "compare", "faster", "generate"} <= set(backcountry.__all__)


def test_a_marked_function_with_no_result_runs_as_written():
    @backcountry.tune
    def add_one(x):
        return x + 1
    assert add_one(1) == 2


def test_the_package_ships_the_extension_built_for_this_mlx_and_python():
    # installing needs no compiler; after a new MLX, run tools/build_graph_native.py
    prebuilt = Path(graph.__file__).parent / "prebuilt"
    tag = graph._library_tag()
    built = json.loads((prebuilt / tag / sys.implementation.cache_tag / "build.json").read_text())
    assert built == graph._identity(tag)
    filename = f"_graph_native{sysconfig.get_config_var('EXT_SUFFIX')}"
    assert graph.prepare() == prebuilt / tag / sys.implementation.cache_tag / filename
