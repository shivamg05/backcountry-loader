"""`@backcountry.tune` marks the function an app calls for one request (write
a reply, make an image, classify a batch), where the app defines it:

    @backcountry.tune
    def generate_text(model, tokenizer, prompt): ...

The app runs as it always does. Once a backcountry job for the function has
finished, its first call installs the kernels the job found into the model
the function uses (install_stored), so the app gets them with no other change;
BACKCOUNTRY_OFF=1 runs it untouched. Under
`backcountry init app.py` each call is recorded (Calls): its arguments, how
long it took and the model parts it called. The search then replays one
recorded call at a time (Request): the user's own function, given the very
arguments the app passed, is the "model" the job traces, checks and times.
Its loop, cache, sampling and post-processing stay the user's own code.
"""

from __future__ import annotations

import contextlib
import copy
import functools
import inspect
import io
import os
import random
import re
import sys
import threading
import time
import types

import mlx.core as mx
import mlx.nn as nn

_handler = None   # set while backcountry records or replays the app
marked: list[tuple[str, str]] = []   # every function marked in this process, as it was defined
# a marked function as a loop target, "<file>:<qualname>": the function this
# process replays or runs there, and where it finds its model (init's PARTS)
_live: dict[str, tuple] = {}
_answers: dict = {}   # while the loop search checks a rewrite: original function -> what answers for it
defined: dict = {}    # every marked function in this process, by name_of: the one init calls when the app does not


def forget():
    """Drop every marked function this process ran, and with them the app
    globals they read (its model): a job's model file calls it as it ends."""
    _live.clear()
    _answers.clear()
    defined.clear()


# -- a request the user gives init, for an app that makes none -------------------

def parameters(fn) -> list[dict]:
    """What init asks for a request to fn: each parameter's name, its default
    (shown) and its annotation, and whether the app has a global of that name
    (its model, its tokenizer), which is then passed and not asked."""
    out = []
    for name, p in inspect.signature(fn).parameters.items():
        if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            continue
        out.append({"name": name, "default": None if p.default is p.empty else repr(p.default),
                    "annotation": None if p.annotation is p.empty else
                    getattr(p.annotation, "__name__", None) or str(p.annotation),
                    "global": p.default is p.empty and name in fn.__globals__
                    and _app_object(fn.__globals__[name])})
    return out


def _app_object(value) -> bool:
    """A global the app loaded for the model's side (the model, its tokenizer or
    processor, an engine holding the model), passed rather than asked. A Gradio
    app's `style = gr.Radio(...)` shares its name with the handler's `style`
    argument, and the radio button was passed where a style name goes."""
    if isinstance(value, nn.Module):
        return True
    if callable(getattr(value, "encode", None)) and callable(getattr(value, "decode", None)):
        return True   # a tokenizer
    held = getattr(value, "__dict__", None)
    return isinstance(held, dict) and any(
        isinstance(v, nn.Module) or (callable(getattr(v, "encode", None)) and callable(getattr(v, "decode", None)))
        for v in held.values())   # an engine, a processor


# -- a server's request: what its handler was given, kept to make it again ------------

TAG = "__backcountry__"


class Sink:
    """What a function sends out instead of returning it (a chat server's
    emit(event), a queue's put(item)): each payload kept, in order, as part of
    its output. original: the app's own callback, still called; one that
    answers (a sampler) is the app's math, not output, and one that fails (it
    writes to a connection that has since closed) is skipped."""

    def __init__(self, original=None):
        self.original, self.sent = original, []

    def __call__(self, *args, **kwargs):
        answer = None
        if self.original is not None:
            try:
                answer = self.original(*args, **kwargs)
            except Exception:
                answer = None
        if answer is None:
            self.sent.append(snapshot(args[0] if len(args) == 1 and not kwargs else [list(args), kwargs]))
        return answer

    def put(self, item, *args, **kwargs):
        self.sent.append(snapshot(item))

    put_nowait = put


def _sink_like(value) -> bool:
    """A callback the function sends its output to (a plain function, a bound
    method, a partial, a lambda), or a queue it puts it in: not the model, the
    tokenizer or an object of the app's that holds them."""
    if isinstance(value, Sink):
        return True
    if isinstance(value, (types.FunctionType, types.BuiltinFunctionType, functools.partial)):
        return True
    if isinstance(value, types.MethodType):
        return not (isinstance(value.__self__, nn.Module) or _app_object(value.__self__))
    put = getattr(value, "put", None)
    return callable(put) and callable(getattr(value, "get", None)) and not isinstance(value, dict) \
        and not inspect.iscoroutinefunction(put)


def _stop_like(value) -> bool:
    """A stop signal (threading.Event, asyncio.Event): anything with is_set()."""
    return callable(getattr(value, "is_set", None)) and callable(getattr(value, "set", None))


def recorded_request(fn, args, kwargs) -> dict | None:
    """The call as data init keeps and the replay makes again: plain values as
    they are; the app's own objects (its model, its server object) by the
    global that holds them; a request object (pydantic, a dataclass) as its
    class and fields; a callback or queue as a fresh one the replay listens on;
    a stop signal as a fresh one, never set. None when an argument is none of these."""
    try:
        bound = inspect.signature(fn).bind(*args, **kwargs)
    except TypeError:
        return None
    inputs = {}
    for name, value in bound.arguments.items():
        if inspect.signature(fn).parameters[name].kind in (inspect.Parameter.VAR_POSITIONAL,
                                                            inspect.Parameter.VAR_KEYWORD):
            return None
        tagged = _tagged(value, fn)
        if tagged is None:
            return None
        inputs[name] = tagged
    return {"function": [fn.__module__, fn.__qualname__], "inputs": inputs}


def _plain_data(value) -> bool:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return True
    if isinstance(value, (list, tuple)):
        return all(_plain_data(v) for v in value)
    if isinstance(value, dict):
        return all(isinstance(k, str) and _plain_data(v) for k, v in value.items())
    return False


def _tagged(value, fn):
    if not isinstance(value, (str, int, float, bool, type(None), list, tuple, dict)):
        for name, held in fn.__globals__.items():
            if held is value and not name.startswith("__"):
                return {TAG: "global", "name": name}
    if _plain_data(value):
        return {TAG: "value", "value": value}
    if _stop_like(value):
        return {TAG: "stop", "kind": f"{type(value).__module__}:{type(value).__qualname__}"}
    if _sink_like(value):
        return {TAG: "sink"}
    import dataclasses
    cls = type(value)
    data = None
    if callable(getattr(value, "model_dump", None)):    # pydantic
        try:
            data = value.model_dump(mode="json")
        except Exception:
            data = None
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        data = dataclasses.asdict(value)
    if data is not None and _plain_data(data):
        return {TAG: "object", "module": cls.__module__, "class": cls.__qualname__, "data": data}
    return None


def _untagged(tagged: dict, fn):
    kind = tagged[TAG]
    if kind == "value":
        return copy.deepcopy(tagged["value"])
    if kind == "global":
        return fn.__globals__[tagged["name"]]
    if kind == "sink":
        return Sink()
    if kind == "stop":
        module, _, qualname = tagged["kind"].partition(":")
        if module == "asyncio.locks":
            import asyncio
            return asyncio.Event()
        return threading.Event()
    cls = _class_of(tagged["module"], tagged["class"], fn)
    if callable(getattr(cls, "model_validate", None)):
        return cls.model_validate(tagged["data"])
    return cls(**tagged["data"])


def _class_of(module: str, qualname: str, fn):
    """A request object's class: the app's own, from the file the replay ran
    (its module name differs between the app's run and the replay's), else the
    library's, imported."""
    held = fn.__globals__
    found = held.get(qualname.split(".")[0])
    for part in qualname.split(".")[1:]:
        found = getattr(found, part, None)
    if isinstance(found, type):
        return found
    import importlib
    found = importlib.import_module(module)
    for part in qualname.split("."):
        found = getattr(found, part)
    return found


def _listening(fn, args, kwargs) -> tuple[tuple, dict, list]:
    """The call with its callbacks and queues listened on (each a fresh Sink,
    the app's own callback still called) and its stop signals fresh and unset;
    and [(parameter, sink)], whose payloads are part of the call's output."""
    try:
        bound = inspect.signature(fn).bind(*args, **kwargs)
    except TypeError:
        return args, kwargs, []
    sinks = []
    for name, value in list(bound.arguments.items()):
        if value is None or isinstance(value, (str, int, float, bool, nn.Module, type)):
            continue
        if _stop_like(value):
            bound.arguments[name] = type(value)()
        elif _sink_like(value):
            sink = Sink(value.original if isinstance(value, Sink) else value)
            bound.arguments[name] = sink
            sinks.append((name, sink))
    return bound.args, bound.kwargs, sinks


def defined_as(function) -> object:
    """A marked function by (module, qualname): a server's request was recorded
    with the app run as __main__, and is made again with it run as an import."""
    function = tuple(function)
    if function in defined:
        return defined[function]
    same = [fn for (_module, qualname), fn in defined.items() if qualname == function[1]]
    if len(same) != 1:
        raise KeyError(function)
    return same[0]


def given_call(fn, answers: dict, folder: str) -> tuple[tuple, dict]:
    """(args, kwargs) for a call of fn from the user's answers (text as typed):
    a global of a parameter's name when it was not asked, its default when
    left empty, else the answer read as a value (parse_value)."""
    kwargs = {}
    for p in parameters(fn):
        text = answers.get(p["name"])
        if isinstance(text, dict) and TAG in text:   # recorded from a server's call, not typed
            kwargs[p["name"]] = _untagged(text, fn)
        elif text not in (None, ""):
            kwargs[p["name"]] = parse_value(text, p["annotation"], folder)
        elif p["global"]:
            kwargs[p["name"]] = fn.__globals__[p["name"]]
        elif p["default"] is None:
            raise ValueError(f"{fn.__qualname__} needs {p['name']}: give it a value")
    return (), kwargs


def parse_value(text: str, annotation: str | None, folder: str):
    """A typed answer as the value a function is given: a file (beside the app,
    or a full path) read by its kind (an image opened unless the parameter is
    annotated as a str or Path, a .json loaded, a .npy loaded, a .txt read); a
    Python literal (a number, a list, a dict, a quoted string) as itself;
    anything else as the text."""
    import ast
    import json
    import os
    path = text if os.path.isabs(text) else os.path.join(folder, text)
    if os.path.isfile(path) and (annotation or "") not in ("str", "Path"):
        ext = os.path.splitext(path)[1].lower()
        if ext in (".png", ".jpg", ".jpeg", ".webp", ".bmp"):
            from PIL import Image
            with Image.open(path) as image:
                return image.convert("RGB")
        if ext == ".json":
            with open(path) as f:
                return json.load(f)
        if ext == ".npy":
            import numpy as np
            return np.load(path)
        if ext == ".txt":
            with open(path) as f:
                return f.read()
        return text
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return text


def marked_target(file: str, qualname: str) -> str:
    """The loop search's name for a marked function: the file defining it and
    its name (a script's functions all live in __main__, so the module says
    nothing)."""
    from pathlib import Path
    return f"{Path(file).resolve()}:{qualname}"


def is_marked(target: str) -> bool:
    return target.partition(":")[0].endswith(".py")


def written_as(fn) -> str:
    """A marked function's own source, the mark left off: what the loop search rewrites."""
    import textwrap
    lines = textwrap.dedent(inspect.getsource(fn)).split("\n")
    while lines and lines[0].lstrip().startswith("@"):
        lines.pop(0)
    return "\n".join(lines)


WRITTEN_AS = "# written as: "   # run.py's second line: the digest of the code it was made from


def digest(source: str) -> str:
    import hashlib
    return hashlib.sha256(source.encode()).hexdigest()[:16]


def live(target: str) -> tuple:
    """(function, locations) for a marked target in this process: registered
    by a model file's build() (request) or by the app's first call."""
    try:
        return _live[target]
    except KeyError:
        raise LookupError(f"{target}: this process has not run that marked function "
                          "(its model file's build() or the app registers it)") from None


def model_finder(target: str):
    """(args, kwargs) -> the model a marked function's call works on, found
    where init saw it (an argument, a global, a library's own holder)."""
    fn, locations = live(target)
    return lambda args, kwargs: resolve(locations[0], fn, args, kwargs) if locations else None


def tune(fn=None, *, apply: bool = True):
    """Mark the function an app calls for one request (see the module doc).
    @backcountry.tune(apply=False) keeps the mark but runs the function untouched."""
    if fn is None:
        return lambda f: tune(f, apply=apply)
    if inspect.iscoroutinefunction(fn) or inspect.isasyncgenfunction(fn):
        # an async route handler (FastAPI's `async def chat(req)`): wrapped, a web framework would get a
        # coroutine back in place of its response, and the app would break. It is left as it is
        import warnings
        warnings.warn(f"@backcountry.tune on {fn.__qualname__}: it is an async function (a route handler), which "
                      "backcountry does not mark; it runs untouched. Mark the plain function it hands one request "
                      "to, the one that runs the model (a server's generate(req, emit, cancel))", stacklevel=2)
        return fn

    @functools.wraps(fn)
    def tuned(*args, **kwargs):
        handler = _handler
        if handler is None:
            if not tuned.__backcountry_checked__:
                tuned.__backcountry_checked__ = True
                if apply:
                    tuned.__backcountry_found__ = install_stored(fn, args, kwargs, loop=True)
            return (tuned.__backcountry_found__ or fn)(*args, **kwargs)
        return handler(fn, args, kwargs)

    tuned.__backcountry_checked__ = False
    tuned.__backcountry_found__ = None   # a faster version of fn a finished job found, once installed
    tuned.__backcountry_tune__ = fn
    marked.append(name_of(fn))
    defined[name_of(fn)] = fn
    return tuned


RESULTS = "backcountry-results"   # beside the file that defines a marked function: its result, to commit or ship


def results_dir(file: str, qualname: str):
    from pathlib import Path
    return Path(file).resolve().parent / RESULTS / qualname


def publish(artifact_dir, model_file):
    """A finished artifact made for a marked function, copied beside the file
    that defines it (backcountry-results/<function>), replacing the last one:
    the app finds it there, and it ships with the code. None otherwise."""
    import shutil
    from pathlib import Path
    made_for = marked_model_file(model_file)
    if made_for is None:
        return None
    dest = results_dir(made_for.get("FILE", made_for["SCRIPT"]), made_for["FUNCTION"][1])
    incoming = dest.with_name(f".{dest.name}.incoming")
    shutil.rmtree(incoming, ignore_errors=True)
    shutil.copytree(artifact_dir, incoming, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.rmtree(dest, ignore_errors=True)
    incoming.rename(dest)
    return dest


def name_of(fn) -> tuple[str, str]:
    return fn.__module__, fn.__qualname__


@contextlib.contextmanager
def handling(handler):
    global _handler
    saved, _handler = _handler, handler
    try:
        yield handler
    finally:
        _handler = saved


# -- a finished job's kernels, in the app -----------------------------------------

def tuned_for(artifact_dir) -> dict | None:
    """What a stored artifact was made for, when it was made for a marked
    function: {"SCRIPT", "FUNCTION", "PARTS"} read from its model file."""
    import json
    from pathlib import Path
    try:
        entry = json.loads((Path(artifact_dir) / "bundle.json").read_text())["entry"]
    except (OSError, ValueError, KeyError):
        return None
    return marked_model_file(Path(artifact_dir) / "model" / entry)


def marked_model_file(path) -> dict | None:
    """{"SCRIPT", "FUNCTION", "PARTS"} of a model file init wrote for a marked
    function, read from its literals (never run); None for any other."""
    import ast
    from pathlib import Path
    try:
        tree = ast.parse(Path(path).read_text())
    except (OSError, ValueError, SyntaxError):
        return None
    found = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) \
                and node.targets[0].id in ("SCRIPT", "FUNCTION", "PARTS", "FILE", "ARGUMENTS", "LEVEL", "SIZES", "KNOBS",
                                       "DIMS", "RANGES", "FIXED", "LOADS", "CWD", "TYPED", "ARGS", "REQUESTS", "LOOP"):
            try:
                found[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                return None
    return found if {"SCRIPT", "FUNCTION", "PARTS"} <= set(found) else None


def call_size(sizes) -> float:
    """How large a call is, from its sizes in their own units ([[name, value,
    unit]]): the sum of their logarithms, so a longer text or more messages
    is larger, whatever the units."""
    import math
    total = 0.0
    for _, value, _ in sizes or []:
        for v in (value if isinstance(value, list) else [value]):
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                total += math.log(max(float(v), 1.0))
    return total


def call_label(made_for: dict, workload: str) -> str:
    """A workload of a marked function's job in the user's terms: which
    recorded call it replays and what that call was given."""
    import re
    if "@" in workload:   # a size of a named dimension (the kernels' job on the model): its own name says it
        return workload
    found = re.search(r"_(\d+)$", workload)
    n = int(found.group(1)) if found else 1
    if made_for.get("SIZES") is not None:
        from .sizes import label
        setting = made_for["SIZES"][n - 1:n]
        if not setting:
            return workload
        return label(setting[0], made_for.get("KNOBS") or []) or "as your app called it"
    given = (made_for.get("ARGUMENTS") or [])[n - 1:n]
    return f"call {n}" + (f" ({given[0]})" if given else "")


def made_for_function(made_for: dict | None, fn, beside: bool = False) -> bool:
    """Whether an artifact was made for this function as it is defined: its
    name and the file it is written in (any script may import it), never
    another function of the same name elsewhere. beside: the artifact sits
    in that file's own backcountry-results folder, so the file's name is
    enough (the project was copied or cloned since: another full path)."""
    from pathlib import Path
    if made_for is None or tuple(made_for["FUNCTION"])[1] != fn.__qualname__:
        return False
    made = Path(made_for.get("FILE", made_for["SCRIPT"]))
    here = Path(fn.__code__.co_filename)
    return made.name == here.name if beside else made.resolve() == here.resolve()


class _Parts(nn.Module):
    """The parts a call reaches, at the addresses a Request held them."""

    def __init__(self, parts):
        super().__init__()
        self.parts = list(parts)


def serving_note(serve: dict | None, search_sizes: dict | None) -> str | None:
    """Where a result's kernels run, in one sentence, for a job over a range
    of sizes (its report's check_optimizations_for and search_sizes): the
    whole range, or only the sizes the search measured when serving the range
    was withdrawn. A size here is what the model's first call reads (MLX-LM
    and MLX-VLM read a prompt up to its last token first, so one token less
    than the prompt). None for a job with no range."""
    serve, named = serve or {}, search_sizes or {}
    dim = serve.get("dim")
    if not dim:
        return None
    searched = [int(n) for n in named.get(dim) or []]
    if serve.get("withdrawn"):
        if not searched:
            return None
        return (f"its kernels run only where the model's first call reads exactly {', '.join(map(str, searched))} "
                f"({dim}); a request of any other size runs as it did before (serving every size was withdrawn: "
                f"{serve['withdrawn']})")
    sizes = serve.get("sizes") or []
    if serve.get("exact"):
        where = f"{dim} = {', '.join(map(str, sizes))}"
    elif len(sizes) == 2:
        where = f"every {dim} from {sizes[0]} to {sizes[1]}"
    else:
        return None
    left = "".join([
        f", except {', '.join(f'{a}-{b}' if a != b else str(a) for a, b in serve['excluded'])}"
        if serve.get("excluded") else "",
        f"; {', '.join(serve['plain_other'])} calls run the model's own code" if serve.get("plain_other") else ""])
    return f"its kernels run at {where} (what the model's first call reads){left}"


def install_stored(fn, args, kwargs, loop: bool = False):
    """On a marked function's first call: the newest stored artifact made for
    this function in this file, installed into the model this call reaches
    (in place: the app keeps its own objects). Returns the artifact's name;
    with loop, the faster version of fn it carries (run.py), or None."""
    import os
    import sys
    import warnings
    from pathlib import Path
    if os.environ.get("BACKCOUNTRY_OFF"):
        return None
    from .apply import apply, artifacts_home
    beside = results_dir(fn.__code__.co_filename, fn.__qualname__)
    home = artifacts_home()
    stored = [d for d in home.iterdir() if (d / "swap_table.json").is_file()] if home.is_dir() else []
    stored = sorted(stored, key=lambda d: (d / "swap_table.json").stat().st_mtime, reverse=True)
    for artifact in ([beside] if (beside / "swap_table.json").is_file() else []) + stored:
        made_for = tuned_for(artifact)
        if not made_for_function(made_for, fn, beside=artifact == beside):
            continue
        try:
            parts = [resolve(location, fn, args, kwargs) for location in made_for["PARTS"]]
            installed = []
            if made_for.get("LEVEL") == "model":  # the model itself was searched (an engine's): its own layers
                apply(parts[0], artifact, _installed=installed)
                installed = [(f"parts.0.{path}" if path else "parts.0", original, wrapper) for path, original, wrapper in installed]
            else:
                apply(_Parts(parts), artifact, _installed=installed)
        except Exception as error:  # the app runs as it is, and says why
            warnings.warn(f"backcountry: {artifact.name} was not installed into {fn.__qualname__}: "
                          f"{type(error).__name__}: {error}", stacklevel=3)
            return None
        # the function's other models, each searched on its own: their kernels, checked with these
        # through the function, are in also/<folder>, each put where the function holds its model
        for other in sorted(p for p in (artifact / "also").glob("*") if (p / "swap_table.json").is_file()):
            more = []
            try:
                made = tuned_for(other)
                apply(resolve(made["PARTS"][0], fn, args, kwargs), other, _installed=more)
            except Exception as error:   # the rest stay installed: each model's kernels stand alone
                warnings.warn(f"backcountry: {artifact.name}/also/{other.name} was not installed into "
                              f"{fn.__qualname__}: {type(error).__name__}: {error}", stacklevel=3)
                continue
            installed += [(f"parts.0.{path}" if path else "parts.0", original, wrapper)
                          for path, original, wrapper in more]
        # a layer inside a part is replaced where the app holds it; a whole
        # part replaced would change only the holder, so it is left out
        whole = [path for path, _, _ in installed if path.count(".") == 1]
        reached = len(installed) - len(whole)
        left = f"; {len(whole)} that replace a whole part are left out" if whole else ""
        found = _stored_loop(artifact, fn, made_for) if loop else None
        layers = f"{reached} optimized layer{'s' if reached != 1 else ''}"
        from .server_loop import state_for
        served = state_for(artifact)   # a batching server's own loop, rewritten (armed at `import backcountry`)
        if served == "installed":
            print(f"backcountry: the loop that runs the model for {fn.__qualname__}'s requests runs a faster "
                  f"version of itself (the same replies) from {artifact}", file=sys.stderr, flush=True)
        elif served is not None:
            warnings.warn(f"backcountry: the faster server loop in {artifact} is not running: {served}", stacklevel=3)
        if not found and not reached and served == "installed":
            return None if loop else artifact.name   # the server's loop alone: said above
        where = ""
        if reached:
            try:   # where those layers' kernels run: a result that serves only a few exact sizes says so
                import json
                stored = json.loads((artifact / "report.json").read_text())
                note = serving_note(stored.get("check_optimizations_for"), stored.get("constants", {}).get("search_sizes"))
                where = f"; {note}" if note else ""
            except (OSError, ValueError, AttributeError):
                pass
        print(f"backcountry: {fn.__qualname__} runs "
              + ("a faster version of itself (the same outputs)" + (f" with {layers}" if reached else "")
                 if found else f"with {layers}")
              + f" from {artifact}{left}{where}. To run it untouched: BACKCOUNTRY_OFF=1, or @backcountry.tune(apply=False); "
              f"to remove it, delete that folder", file=sys.stderr, flush=True)
        return found if loop else artifact.name
    return None


def _stored_loop(artifact, fn, made_for: dict):
    """The faster version of fn an artifact carries (its run.py names the
    marked function), set up to answer for fn on the model it was made for;
    None when it carries none, or it does not load here (the app runs fn)."""
    import importlib.util
    import warnings
    from .functions import target_of
    run = artifact / "run.py"
    text = run.read_text() if run.is_file() else ""
    target = target_of(text)
    if target is None or not is_marked(target):
        return None
    made_from = next((line[len(WRITTEN_AS):].strip() for line in text.split("\n")[1:2] if line.startswith(WRITTEN_AS)), None)
    if made_from is not None and made_from != digest(written_as(fn)):   # its rewrite would answer for older code
        warnings.warn(f"backcountry: {fn.__qualname__} has changed since its faster version in {artifact} was made; "
                      "it runs as written (run `backcountry start` again for one of the new code)", stacklevel=4)
        return None
    # its outputs were checked against fn under one MLX and one set of libraries: under any other
    # (a patch release rounds differently) nothing says they still match, so fn runs as written
    import json
    from .apply import _version_problem, changed_libraries
    bundle = artifact / "bundle.json"
    other = _version_problem(json.loads(bundle.read_text()).get("mlx") if bundle.is_file() else None)
    if not other and (changed := changed_libraries(artifact)):
        other = (f"checked with other library versions ({'; '.join(changed)}): run `backcountry start` again "
                 "under these versions to get the speedup back")
    if other:
        warnings.warn(f"backcountry: the faster {fn.__qualname__} in {artifact.name} is not used ({other}); "
                      f"{fn.__qualname__} runs as written", stacklevel=4)
        return None
    _live[target] = (fn, [tuple(location) for location in made_for["PARTS"]])  # its name where the job ran
    try:
        spec = importlib.util.spec_from_file_location(f"backcountry_loop_{abs(hash(str(artifact)))}",
                                                      artifact / "model_loop.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.answer
    except Exception as error:
        warnings.warn(f"backcountry: the faster {fn.__qualname__} in {artifact.name} did not load "
                      f"({type(error).__name__}: {error}); {fn.__qualname__} runs as written", stacklevel=4)
        return None


# -- the arguments a call was given ---------------------------------------------

def snapshot(value, memo=None, _seen=None):
    """The value as a call of the function found it, kept apart from what the
    call does next: a chat's conversation is the same at every replay. Lists,
    tuples, dicts and sets are copied, and so are objects that keep state
    between calls: the app's own (a Chat whose send() appends to its history
    and its cache) and a library's that hold arrays or a model (MLX-LM's
    KV caches, an engine's prompt cache). MLX arrays are copied for free (the
    same data; a write into a copy, a cache's slice update, stays in it).
    Models, tokenizers and everything else are shared; with memo, the model
    parts in it are memo's copies."""
    seen = {} if _seen is None else _seen
    if id(value) in seen:
        return seen[id(value)]
    if memo is not None and isinstance(value, nn.Module):
        return copy.deepcopy(value, memo)
    if isinstance(value, mx.array):
        return copy.copy(value)
    if isinstance(value, list):
        out = seen[id(value)] = []
        out.extend(snapshot(v, memo, seen) for v in value)
        return out
    if isinstance(value, tuple):
        items = [snapshot(v, memo, seen) for v in value]
        out = seen[id(value)] = type(value)(*items) if hasattr(value, "_fields") else tuple(items)
        return out
    if isinstance(value, dict) and not isinstance(value, nn.Module):
        try:
            out = copy.copy(value)   # a defaultdict keeps its default
            out.clear()
        except Exception:
            out = {}
        seen[id(value)] = out
        for k, v in value.items():
            out[k] = snapshot(v, memo, seen)
        return out
    if isinstance(value, (set, frozenset)):
        return type(value)(value)
    if isinstance(value, (nn.Module, *_LEAVES)) or not hasattr(value, "__dict__"):
        return value
    if not _stateful(value):
        return value
    try:
        out = copy.copy(value)
    except Exception:
        return value
    if out is value or getattr(out, "__dict__", None) is None:
        return value
    seen[id(value)] = out
    for name, child in list(vars(value).items()):
        out.__dict__[name] = snapshot(child, memo, seen)
    return out


def _app_code(cls) -> bool:
    """Whether a class is the app's own code: not Python's, not an installed library's."""
    import sys
    module = getattr(cls, "__module__", None) or ""
    top = module.split(".")[0]
    if top in sys.stdlib_module_names or top in _NOT_LIBRARIES:
        return False
    file = getattr(sys.modules.get(module), "__file__", None) or ""
    return "site-packages" not in file and "dist-packages" not in file


def _stateful(value) -> bool:
    """An object a call may change and a replay must start over from: the
    app's own, a cache (any class named one: MLX-LM's KVCache before its
    first token holds nothing yet), or a library's that holds arrays or a model."""
    cls = type(value)
    return _app_code(cls) or any("Cache" in base.__name__ for base in cls.__mro__) or _holds_state(value)


def _holds_state(value, budget: int = 400) -> bool:
    """Whether a library's object keeps arrays or a model within a few steps
    (a cache, an engine): what a call may change and a replay must start over."""
    frontier, seen = [value], set()
    for _ in range(3):
        following = []
        for item in frontier:
            if id(item) in seen:
                continue
            seen.add(id(item))
            budget -= 1
            if budget < 0:
                return False
            if isinstance(item, (mx.array, nn.Module)):
                return True
            if isinstance(item, (list, tuple)):
                following.extend(item[:64])
            elif isinstance(item, dict):
                following.extend(list(item.values())[:64])
            elif hasattr(item, "__dict__") and not isinstance(item, _LEAVES):
                following.extend(list(vars(item).values())[:64])
        frontier = following
    return False


def _kept(value) -> bool:
    """Whether a global or closure value is state a call may change."""
    if isinstance(value, (nn.Module, *_LEAVES)):
        return False
    if isinstance(value, (list, dict, set)):
        return True
    return hasattr(value, "__dict__") and _stateful(value)


def state_of(fn) -> dict:
    """What the function keeps between calls outside its arguments, as it is
    now: its module's globals that hold a history, a cache or an object with
    state, and its closure's. Copied (snapshot): the app goes on changing its own."""
    state = {}
    for name, value in list(fn.__globals__.items()):
        if not name.startswith("__") and _kept(value):
            state[("global", name)] = snapshot(value)
    for i, cell in enumerate(fn.__closure__ or ()):
        try:
            value = cell.cell_contents
        except ValueError:
            continue
        if _kept(value):
            state[("cell", i)] = snapshot(value)
    for where, owner in _owners(fn):
        for path, name, value in _model_caches(owner):
            state[("held", (where, path, name))] = snapshot(value)
    return state


def _owners(fn):
    """The models the function holds in its module's globals and its closure."""
    for name, value in list(fn.__globals__.items()):
        if not name.startswith("__") and isinstance(value, nn.Module):
            yield ("global", name), value
    for i, cell in enumerate(fn.__closure__ or ()):
        try:
            value = cell.cell_contents
        except ValueError:
            continue
        if isinstance(value, nn.Module):
            yield ("cell", i), value


def _model_caches(model):
    """The caches a model keeps on itself or on a part of it: a dict or list
    under a name that says cache, holding no model part (mflux's prompt_cache:
    a prompt it has encoded is not encoded again, so the second call of the
    same request does less work than the first). (path, name, value) each."""
    seen = set()
    for path, part in model.named_modules():
        if id(part) in seen:
            continue
        seen.add(id(part))
        for name, value in [*part.items(), *vars(part).items()]:
            if "cache" in name.lower() and isinstance(value, (dict, list)) and not isinstance(value, nn.Module) \
                    and not _holds_part(value):
                yield path, name, value


def _holds_part(value, budget: int = 400) -> bool:
    todo = [value]
    while todo and budget > 0:
        budget -= 1
        item = todo.pop()
        if isinstance(item, nn.Module):
            return True
        if isinstance(item, dict):
            todo.extend(item.values())
        elif isinstance(item, (list, tuple)):
            todo.extend(item)
    return False


def _part_at(model, path: str):
    """The part of a model named_modules() calls `path`."""
    part = model
    for step in filter(None, path.split(".")):
        if isinstance(part, (list, tuple)):
            part = part[int(step)]
        elif isinstance(part, dict) and step in part:
            part = part[step]
        else:
            part = getattr(part, step)
    return part


@contextlib.contextmanager
def restored(fn, state):
    """The function's globals and closure as they were in `state` (a fresh
    copy each time: every replay starts from the same conversation), and
    the app's own put back after."""
    missing = object()
    saved = []
    try:
        for (kind, key), value in (state or {}).items():
            if kind == "held":
                (owner_kind, owner_key), path, name = key
                owner = fn.__globals__[owner_key] if owner_kind == "global" else fn.__closure__[owner_key].cell_contents
                part = _part_at(owner, path)
                saved.append((kind, (part, name), getattr(part, name, missing)))
                setattr(part, name, snapshot(value))
            elif kind == "global":
                saved.append((kind, key, fn.__globals__.get(key, missing)))
                fn.__globals__[key] = snapshot(value)
            else:
                cell = fn.__closure__[key]
                saved.append((kind, key, cell.cell_contents))
                cell.cell_contents = snapshot(value)
        yield
    finally:
        for kind, key, value in reversed(saved):
            if kind == "held":
                if value is not missing:
                    setattr(*key, value)
            elif kind == "global":
                if value is missing:
                    fn.__globals__.pop(key, None)
                else:
                    fn.__globals__[key] = value
            else:
                fn.__closure__[key].cell_contents = value


def describe_value(value) -> str:
    if isinstance(value, mx.array):
        return f"array {list(value.shape)} {str(value.dtype).removeprefix('mlx.core.')}"
    if isinstance(getattr(value, "shape", None), tuple) and hasattr(value, "dtype"):  # numpy and its kin
        return f"{type(value).__name__} {list(value.shape)} {value.dtype}"
    if isinstance(value, str):
        return f"text ({len(value)} characters)"
    if isinstance(value, (bool, int, float)) or value is None:
        return repr(value)
    if isinstance(value, (list, tuple)):
        return f"{type(value).__name__} of {len(value)}"
    if _stop_like(value):
        return "a stop signal"
    if _sink_like(value):
        return "a callback"   # the app's own, or the one the replay listens on: the same to the user
    return type(value).__name__


def describe_call(fn, args, kwargs) -> str:
    try:
        bound = inspect.signature(fn).bind(*args, **kwargs)
        items = bound.arguments.items()
    except (TypeError, ValueError):
        items = [*((str(i), a) for i, a in enumerate(args)), *kwargs.items()]
    return ", ".join(f"{name}={describe_value(value)}" for name, value in items)


# -- where the function finds its model -----------------------------------------

_LEAVES = (str, bytes, int, float, bool, type(None), types.ModuleType, type, types.FunctionType,
           types.BuiltinFunctionType, types.MethodType, mx.array)


def _steps(value):
    """(step, child) for each thing a search for a model part looks inside."""
    if isinstance(value, _LEAVES):
        return []
    if isinstance(value, dict):  # an nn.Module is a dict of its children
        return [(("item", k), v) for k, v in value.items()]
    if isinstance(value, (list, tuple)):
        return [(("item", i), v) for i, v in enumerate(value)]
    if type(value).__module__.split(".")[0] == "mlx":
        return []
    try:
        return [(("attr", k), v) for k, v in vars(value).items()]
    except TypeError:
        return []


def roots(fn, args, kwargs):
    """Where a call's model can be: its arguments, then the globals and
    closure the function reads, then the rest of its module's globals."""
    for i, value in enumerate(args):
        yield ("arg", i), value
    for key, value in kwargs.items():
        yield ("kwarg", key), value
    for name, cell in zip(fn.__code__.co_freevars, fn.__closure__ or ()):
        try:
            yield ("closure", name), cell.cell_contents
        except ValueError:  # an empty cell: nothing there to find
            continue
    names = fn.__globals__
    read = [n for n in fn.__code__.co_names if n in names]
    for name in [*read, *(n for n in names if n not in read)]:
        if not name.startswith("__"):
            yield ("global", name), names[name]


def _holds(value, module, trees: dict) -> bool:
    """Whether value is the module or an nn.Module whose tree holds it (at
    any depth: a VAE's decoder.up_blocks[0].resnets[1].norm1)."""
    if value is module:
        return True
    if not isinstance(value, nn.Module):
        return False
    if id(value) not in trees:
        trees[id(value)] = {id(m) for _, m in value.named_modules()}
    return id(module) in trees[id(value)]


def locate(module, fn, args, kwargs, depth: int = 5, budget: int = 50000, trees: dict | None = None):
    """The shortest path from a call's roots to the outermost model that holds
    a part it called, e.g. (("arg", 0), [("attr", "model")]), or None: an app
    that calls a VAE's layers one by one gets the VAE, whose whole tree the
    search then sees."""
    trees = {} if trees is None else trees
    seen = set()
    frontier = []
    for root, value in roots(fn, args, kwargs):
        if _holds(value, module, trees):
            return root, []
        frontier.append((root, [], value))
    for _ in range(depth):
        following = []
        for root, path, value in frontier:
            if id(value) in seen or isinstance(value, nn.Module):  # a model that does not hold it: not inside
                continue
            seen.add(id(value))
            budget -= 1
            if budget < 0:
                return None
            for step, child in _steps(value):
                if _holds(child, module, trees):
                    return root, path + [step]
                following.append((root, path + [step], child))
        frontier = following
    return None


_NOT_LIBRARIES = {"mlx", "numpy", "backcountry", "backcountry.harness", "backcountry_runtime", "backcountry", "builtins"}


def held_at(part, fn, args, kwargs, depth: int = 5, budget: int = 50000) -> list:
    """Every place a call's roots hold this very object, as locate's
    locations: an engine keeps the model the app loaded as engine.model too."""
    found, seen, frontier = [], set(), []
    for root, value in roots(fn, args, kwargs):
        if value is part:
            found.append((root, []))
        elif not isinstance(value, nn.Module):
            frontier.append((root, [], value))
    for _ in range(depth):
        following = []
        for root, path, value in frontier:
            if id(value) in seen:
                continue
            seen.add(id(value))
            budget -= 1
            if budget < 0:
                return found
            for step, child in _steps(value):
                if child is part:
                    found.append((root, path + [step]))
                elif not isinstance(child, nn.Module):
                    following.append((root, path + [step], child))
        frontier = following
    return found


def locate_in_libraries(module, fn, depth: int = 4, budget: int = 50000):
    """Where a library keeps the model it loaded itself (mlx-whisper's
    ModelHolder.model): searched from the attributes of the modules of the
    libraries the function's globals use, through their classes, as
    (("module", "pkg.mod:attribute"), path), or None."""
    import sys
    tops = set()
    for value in fn.__globals__.values():
        name = getattr(value, "__module__", None) if not isinstance(value, types.ModuleType) else value.__name__
        if isinstance(name, str):
            tops.add(name.split(".")[0])
    tops -= _NOT_LIBRARIES | set(sys.stdlib_module_names) | {(fn.__module__ or "__main__").split(".")[0]}

    def inside(value):
        owner = value.__name__ if isinstance(value, types.ModuleType) else getattr(value, "__module__", "")
        return isinstance(owner, str) and owner.split(".")[0] in tops

    frontier, trees = [], {}
    for name, loaded in list(sys.modules.items()):
        if loaded is None or name.split(".")[0] not in tops:
            continue
        for attribute, value in list(vars(loaded).items()):
            if _holds(value, module, trees):
                return ("module", f"{name}:{attribute}"), []
            if isinstance(value, type) and inside(value):
                frontier.append((("module", f"{name}:{attribute}"), [], value))
    seen = set()
    for _ in range(depth):
        following = []
        for root, path, value in frontier:
            if id(value) in seen:
                continue
            seen.add(id(value))
            budget -= 1
            if budget < 0:
                return None
            if isinstance(value, nn.Module):
                continue
            children = [(("attr", k), v) for k, v in vars(value).items() if not k.startswith("__")] \
                if isinstance(value, type) else _steps(value)
            for step, child in children:
                if _holds(child, module, trees):
                    return root, path + [step]
                if isinstance(child, type) and not inside(child):
                    continue
                following.append((root, path + [step], child))
        frontier = following
    return None


def resolve(location, fn, args, kwargs):
    (kind, key), path = location
    if kind == "arg":
        value = args[key]
    elif kind == "kwarg":
        value = kwargs[key]
    elif kind == "closure":
        value = fn.__closure__[fn.__code__.co_freevars.index(key)].cell_contents
    elif kind == "module":
        import sys
        name, _, attribute = key.rpartition(":")
        value = getattr(sys.modules[name], attribute)
    else:
        value = fn.__globals__[key]
    for how, step in path:
        value = value[step] if how == "item" else getattr(value, step)
    return value


# -- what a call returned, as arrays the job compares ---------------------------

def streams(value) -> bool:
    """A result whose work runs while the app reads it: a generator, or any
    iterator an engine hands back (LM Studio's create_generator)."""
    import collections.abc
    return isinstance(value, collections.abc.Iterator) and not isinstance(value, (str, bytes, mx.array))


def held_stream(value):
    """A response that holds its reply as a stream the web server reads after
    the handler returns, the way a server streams a reply: FastAPI and
    Starlette's StreamingResponse (body_iterator, async), Flask's Response
    (response), Django's StreamingHttpResponse. (Its attribute, the stream),
    or None."""
    import collections.abc
    if streams(value) or not hasattr(value, "__dict__") or isinstance(
            value, (list, tuple, dict, mx.array, nn.Module, type, types.ModuleType, types.FunctionType)):
        return None
    for key, item in vars(value).items():
        if streams(item) or isinstance(item, collections.abc.AsyncIterator):
            return key, item
    return None


def read_stream(stream) -> list:
    """Every item of a stream, read to its end; an async one (a web
    framework's) on an event loop of its own, on its own thread when this one
    already runs a loop."""
    import collections.abc
    if not isinstance(stream, collections.abc.AsyncIterator):
        return list(stream)
    import asyncio

    async def collect():
        return [item async for item in stream]
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(collect())
    done = {}

    def run():
        try:
            done["items"] = asyncio.run(collect())
        except BaseException as error:  # raised here, on the caller's thread
            done["error"] = error
    worker = threading.Thread(target=run)
    worker.start()
    worker.join()
    if "error" in done:
        raise done["error"]
    return done["items"]


def arrays_of(value, out=None, depth=0, names=None, path="result"):
    """A call's result as arrays: arrays as they are, text as its bytes,
    numbers as scalars; lists, dicts, dataclasses, named tuples and streams
    opened up. Any other object gives only the arrays and images it holds
    directly (mflux's GeneratedImage: its image), nothing else of it: opening
    an arbitrary object reached a model kit's tokenizer, one array per
    vocabulary string, and that image's other fields include its generation
    time, which differs on every run. names: gets where in the result each
    array came from (result[1].generation_tps), to say which part differs."""
    import dataclasses
    out = [] if out is None else out
    if depth > 6 or value is None:
        return out
    add = lambda array: (out.append(array), names is not None and names.append(path))
    if isinstance(value, mx.array):
        add(value)
    elif isinstance(value, (str, bytes)):
        data = value.encode() if isinstance(value, str) else value
        add(mx.array(list(data), dtype=mx.uint8))
    elif isinstance(value, (bool, int, float)):
        add(mx.array(value))
    elif isinstance(value, dict):
        for key, item in value.items():
            arrays_of(item, out, depth + 1, names, f"{path}[{key!r}]")
    elif isinstance(value, (list, tuple)) or streams(value):
        for i, item in enumerate(value):
            arrays_of(item, out, depth + 1, names, f"{path}[{i}]")
    elif (hasattr(value, "__array__") or hasattr(value, "__array_interface__")) \
            and not isinstance(value, nn.Module):  # numpy, a PIL image
        import numpy as np
        add(mx.array(np.asarray(value)))
    elif (held := held_stream(value)) is not None:   # a server's streaming response: what it streams
        arrays_of(read_stream(held[1]), out, depth + 1, names, f"{path}.{held[0]}")
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        for f in dataclasses.fields(value):
            arrays_of(getattr(value, f.name), out, depth + 1, names, f"{path}.{f.name}")
    elif not isinstance(value, (nn.Module, type, types.ModuleType, types.FunctionType)):
        for key, item in getattr(value, "__dict__", {}).items():
            if isinstance(item, mx.array) or ((hasattr(item, "__array__") or hasattr(item, "__array_interface__"))
                                              and not isinstance(item, (nn.Module, type))):
                arrays_of(item, out, depth + 1, names, f"{path}.{key}")
    return out


def ignore_pattern(name: str) -> str:
    """A number to leave out, as backcountry.yaml lists it: a named field
    (['tokens_per_sec'], .elapsed) in every item of a list, written [*],
    since each size sends it at its own place (the last of 160 events, or of
    256); a bare item of a list (result[2]) by its own place."""
    return re.sub(r"\[\d+\]", "[*]", name) if re.search(r"(\[(['\"]).*\2\]|\.\w+)$", name) else name


def ignored(name: str, patterns) -> bool:
    """Whether the output at `name` is one of the numbers `patterns` leave out."""
    return name in patterns or re.sub(r"\[\d+\]", "[*]", name) in patterns


def numbers_that_vary(runs, names) -> list[str]:
    """What to leave out of a function's outputs, given several runs of the
    same request (each a tuple of arrays, with the name of each): the single
    numbers that were not the same in every run, such as a speed it reports
    beside its answer, as ignore patterns. A field is left out everywhere it
    appears only if it changed everywhere it appears (a speed in the last
    event: yes; token ids where one of 256 flipped: no, the answer itself
    did not repeat). Nothing when the runs returned different amounts, or
    when every output would be left out."""
    if any(list(n) != list(names[0]) for n in names[1:]) or any(len(r) != len(names[0]) for r in runs):
        return []
    varied = {i for i in range(len(names[0]))
              if all(r[i].ndim == 0 for r in runs)
              and not all(r[i].dtype == runs[0][i].dtype and mx.array_equal(r[i], runs[0][i]).item()
                          for r in runs[1:])}
    found = []
    for i in sorted(varied):
        pattern = ignore_pattern(names[0][i])
        covered = {j for j, name in enumerate(names[0]) if ignored(name, [pattern])}
        if pattern not in found and covered <= varied:
            found.append(pattern)
    if found and all(ignored(name, found) for name in names[0]):
        return []
    return found


@contextlib.contextmanager
def _replaying(seed: int = 0):
    """One replayed call: what it prints (stdout and stderr) goes nowhere, and its random draws
    (mx.random, numpy, random) start from the same seed every time, so a
    sampling app gives the same output on every replay."""
    import numpy as np
    np_state, py_state = np.random.get_state(), random.getstate()
    mx.random.seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()), _job_date():
            yield  # an error still raises; prints and progress bars (mflux's) go nowhere
    finally:
        np.random.set_state(np_state)
        random.setstate(py_state)


DATE_ENV = "BACKCOUNTRY_DATE"


@contextlib.contextmanager
def _job_date():
    """Chat templates that write today's date into the prompt (gpt-oss's
    "Current date:", Llama 3's "Today Date:") see the day the job started
    (DATE_ENV, set by the job), so a job running past midnight replays the
    prompt it recorded: gpt-oss's reply took 15% more model calls on the new
    day, and every recorded call stopped matching. Outside a job the real
    date stands."""
    day = os.environ.get(DATE_ENV)
    templates = sys.modules.get("transformers.utils.chat_template_utils")
    if not day or templates is None or not hasattr(templates, "datetime"):
        yield
        return
    real = templates.datetime
    pinned = real.fromisoformat(day).replace(hour=12)

    class Pinned(real):
        @classmethod
        def now(cls, tz=None):
            return pinned if tz is None else pinned.replace(tzinfo=tz)

    templates.datetime = Pinned
    try:
        yield
    finally:
        templates.datetime = real


class NothingReturned(ValueError):
    """A call returned nothing to compare (None, and nothing sent to a callback)."""


class Request(nn.Module):
    """The user's own function and the arguments the app gave it, as the job's
    model: called with an array whose length picks the recorded call (1 is
    the first chosen), it runs that call as the app did and returns its
    result as arrays. Its parts (the model the function reaches) are its
    children, so the job traces and replaces work inside them."""

    def __init__(self, fn, calls, parts, locations, also=None, sizing=None, state=None, ignore=None,
                 settings=None):
        super().__init__()
        self.parts = list(parts)
        # the numbers left out of its outputs (a speed it reports): None until the job finds them
        # (backcountry.yaml's ignore: when listed). One holder shared by every copy, so a list
        # found after copies were made reaches them too
        object.__setattr__(self, "_ignore", ignore if isinstance(ignore, dict)
                           else {"names": None if ignore is None else list(ignore)})
        # what the function kept outside its arguments when each call was recorded (state_of)
        object.__setattr__(self, "_state", list(state or []))
        object.__setattr__(self, "_fn", fn)
        object.__setattr__(self, "_calls", calls)
        # with sizes the job sets (knobs, dims, fixed, tokenizer): each call is the
        # first one remade at the sizes its arrays' lengths give, from the app's own values
        object.__setattr__(self, "_sizing", sizing)
        object.__setattr__(self, "_locations", [tuple(location) for location in locations])
        # every other place the app holds the same part (an engine's own engine.model beside the
        # global model): a copy is put there too, or the engine would run the original
        object.__setattr__(self, "_also", [list(more) for more in (also or [[] for _ in self._locations])])
        object.__setattr__(self, "_content", None)   # (text, offset, seed) while content() is active
        # (knobs, the setting each call was made at) for calls made at listed sizes: content() remakes them
        object.__setattr__(self, "_settings", settings)

    @contextlib.contextmanager
    def content(self, text: str | None = None, offset: int | None = None, seed: int = 0):
        """While active, every call is made on other content: its sized texts
        cut from `text` in place of the app's own, its texts and arrays read
        from `offset` along, and its random draws started from `seed` (the
        function as written and a rewrite of it get the same). How a
        rewritten function is checked on requests the search never made."""
        object.__setattr__(self, "_content", (text, offset, seed))
        try:
            yield self
        finally:
            object.__setattr__(self, "_content", None)

    def _held(self, parts):
        """(location, part) for each place a part is held: init's, then the others."""
        return [(tuple(location), part) for main, more, part in zip(self._locations, self._also, parts)
                for location in [main, *more]]

    def call_at(self, *sizes):
        """(args, kwargs) of the call at the sizes the arrays' lengths give.
        Their values pick where along the app's own text or arrays the call
        starts (zeros: from the start, as the app had it), so the job's
        inputs of other seeds are calls no earlier one made."""
        knobs, dims, fixed, texts = self._sizing
        from . import sizes as sizing
        # looked up for the call, never kept: an app's tokenizer holds its module (its model) through its methods
        tokenizer = sizing.tokenizer_for(self._fn, *self._calls[0]) if texts else None
        setting = dict(fixed)
        for (_, knob, which), size in zip(dims, sizes):
            if which is None:
                setting[knob] = int(size.shape[0])
            else:
                setting.setdefault(knob, [0, 0])[which] = int(size.shape[0])
        first = sizes[0].reshape(-1)
        text, offset, _ = self._content or (None, None, 0)
        if offset is None:
            offset = int(abs(first[0].item()) * 1_000_003) if first.size else 0
        return sizing.apply(self._fn, *snapshot(self._calls[0]), knobs, setting, tokenizer, offset, text)

    def __call__(self, *which):
        index = 0 if self._sizing is not None else which[0].shape[0] - 1
        if self._sizing is not None:
            args, kwargs = self.call_at(*which)
        else:
            args, kwargs = snapshot(self._calls[index])
            if self._content is not None and self._settings is not None:   # the same size, on other content
                from . import sizes as sizing
                knobs, settings = self._settings
                text, offset, _ = self._content
                tokenizer = sizing.tokenizer_for(self._fn, args, kwargs) \
                    if any(knob["kind"] == "text" for knob in knobs) else None
                args, kwargs = sizing.apply(self._fn, args, kwargs, knobs, settings[index], tokenizer,
                                            offset or 0, text)
        state = self._state[min(index, len(self._state) - 1)] if self._state else None
        args, kwargs, sinks = _listening(self._fn, args, kwargs)
        with restored(self._fn, state), self._holding(), _replaying((self._content or (None, None, 0))[2]):
            result = _answers.get(self._fn, self._fn)(*args, **kwargs)
            names = []
            out = arrays_of(result, names=names)
            for name, sink in sinks:   # what it sent out (a chat server's emit), in order
                arrays_of(sink.sent, out, names=names, path=f"{name}(...)")
            if self._ignore["names"] and out:
                kept = [(array, name) for array, name in zip(out, names) if not ignored(name, self._ignore["names"])]
                if not kept:
                    raise ValueError(f"every output of {self._fn.__qualname__} is a number backcountry.yaml's "
                                     "ignore: leaves out, so nothing is left to compare: list only the numbers "
                                     "that change on their own (a speed, a time)")
                out, names = [array for array, _ in kept], [name for _, name in kept]
            object.__setattr__(self, "_names", names)   # where each output came from (check names a differing one)
        if not out:
            raise NothingReturned(f"{self._fn.__qualname__} returned nothing to compare (it returned "
                                  f"{type(result).__name__} and sent nothing to a callback it was given): return what "
                                  "the request produces, or send it out through a callback (emit) as a server does")
        return tuple(out)

    def together(self, calls: list, launch=None, contents: list | None = None) -> list:
        """One call of the function for each entry of calls (what __call__
        takes: arrays whose lengths give the sizes and whose values pick the
        content), all in flight at once, each made on a thread of its own the
        way a server's handlers run: an app that runs requests through its
        model together is replayed as it serves several users. Returns each
        call's outputs in the order given, as plain bytes (watch.Kept) taken
        on the thread that made them. launch(threads): starts the threads
        (default: all at once); it decides the order the requests arrive in.
        contents: for each call, (text, offset, seed) as content() takes them
        (a call made at sizes reads its texts from them), or None."""
        from .watch import _kept
        prepared = []
        for i, which in enumerate(calls):
            given = contents[i] if contents else None
            with (self.content(*given) if given else contextlib.nullcontext()):
                args, kwargs = self.call_at(*which) if self._sizing is not None \
                    else snapshot(self._calls[which[0].shape[0] - 1])
            prepared.append(_listening(self._fn, args, kwargs))
        state = self._state[0] if self._state else None
        results, errors = [None] * len(prepared), []

        def one(i, args, kwargs, sinks):
            try:
                names = []
                out = arrays_of(self._fn(*args, **kwargs), names=names)
                for name, sink in sinks:
                    arrays_of(sink.sent, out, names=names, path=f"{name}(...)")
                skip = self._ignore["names"] or []
                results[i] = [_kept(array) for array, name in zip(out, names) if not ignored(name, skip)]
            except BaseException as error:  # raised below, on the caller's thread
                errors.append(error)
        threads = [threading.Thread(target=one, args=(i, *call), daemon=True, name=f"backcountry-request-{i}")
                   for i, call in enumerate(prepared)]
        with restored(self._fn, state), self._holding(), _replaying():
            if launch is None:
                for thread in threads:
                    thread.start()
            else:
                launch(threads)
            for thread in threads:
                thread.join()
        if errors:
            raise errors[0]
        return results

    @contextlib.contextmanager
    def _holding(self):
        """A model the function reaches through globals (its module's, or a
        library's that keeps its model itself) is this Request's own part for
        the call, and what was there is put back after: a copy runs its own
        model, and the original's call changes nothing."""
        saved = []
        try:
            for location, part in self._held(self.parts):
                if location[0][0] in ("arg", "kwarg") or resolve(location, self._fn, (), {}) is part:
                    continue
                (kind, key), path = location
                cut = len(path)   # a tuple cannot change: the swap goes in where the tuple itself is held
                while cut and isinstance(resolve(((kind, key), path[:cut - 1]), self._fn, (), {}), tuple):
                    cut -= 1
                owner, how, step = _owner(((kind, key), path[:cut]), self._fn)
                current = _get(owner, how, step)
                saved.append((owner, how, step, current))
                _set(owner, how, step, _replaced(current, path[cut:], part))
            yield
        finally:
            for owner, how, step, value in reversed(saved):
                _set(owner, how, step, value)

    def __deepcopy__(self, memo):
        return self.with_parts([copy.deepcopy(part, memo) for part in self.parts])

    def part_at(self, location):
        """The model at `location` (one of this call's parts, or a module
        inside one), as the function holds it."""
        (kind, key), path = location
        for (own_kind, own_key), own_path, part in zip((loc[0] for loc in self._locations),
                                                        (loc[1] for loc in self._locations), self.parts):
            own = [tuple(step) for step in own_path]
            if [own_kind, own_key] == [kind, key] and [tuple(step) for step in path[:len(own)]] == own:
                value = part
                for how, step in path[len(own):]:
                    value = value[step] if how == "item" else getattr(value, step)
                return value
        raise KeyError(f"no part of {self._fn.__qualname__} at {location}")

    def first_call(self, location, names=(), inside=(), sizes=(), whole: bool = False):
        """What the function hands the model at `location` on the first call a
        request makes of it: each named parameter's value (a conversation it
        starts: an object of the app's own, None, a list), and what the model
        itself holds at each (module path, name) of inside, all copied before
        the call changes anything. The function is run once, as the job runs
        it at `sizes`, to see it; nothing is assumed about how it starts one.
        whole: (that, the call's arrays by name, its plain options): the
        function's own inputs to its model at these sizes."""
        from .state import INSIDE, _copy_cache, _inside, _module
        target = self.part_at(location)
        cls = type(target)
        own, original = "__call__" in vars(cls), cls.__call__
        caught = {}
        named = original
        while getattr(named, "_stands_in_for", None) is not None:   # the job's recorder wraps the class's call
            named = named._stands_in_for

        def call(module, *args, **kwargs):
            if module is target and not caught:
                signature = inspect.signature(named)
                bound = signature.bind(module, *args, **kwargs)
                handed = {}
                for name, value in list(bound.arguments.items())[1:]:
                    if signature.parameters[name].kind is inspect.Parameter.VAR_KEYWORD:
                        handed.update(value)   # extra keywords are arguments by name like the rest
                    else:
                        handed[name] = value
                seen = {name: handed.get(name) for name in names}
                caught["_arrays"] = {name: mx.array(value) for name, value in handed.items()
                                     if isinstance(value, mx.array)}
                mx.eval(list(caught["_arrays"].values()))
                caught["_options"] = {name: value for name, value in handed.items()
                                      if name not in names and not isinstance(value, mx.array)}
                if inside:
                    seen[INSIDE] = {f"{path}|{name}": _inside(_module(module, path), name) for path, name in inside}
                caught.update(_copy_cache(seen), _seen=True)
            return original(module, *args, **kwargs)

        # The function runs on the job's own model. What that run leaves in the model (a
        # conversation it keeps in itself, a table a layer makes on first use) is taken out
        # again: the job records the model next, and a model that already held those arrays
        # was recorded differently from one that did not, so a job stopped and resumed (where
        # this run falls at another moment) no longer matched its own saved regions.
        before = _module_arrays(target)
        cls.__call__ = call
        try:
            mx.eval(self(*sizes))
        finally:
            if own:
                cls.__call__ = original
            else:
                del cls.__call__
            for (key, name), value in _module_arrays(target).items():
                was = before.get((key, name), _ABSENT)
                if was is value:
                    continue
                holder = key.module
                if was is _ABSENT:
                    holder.pop(name, None) if name in holder else vars(holder).pop(name, None)
                else:
                    setattr(holder, name, was)
        if not caught.pop("_seen", False):
            raise ValueError(f"{self._fn.__qualname__} did not call its model at {location}")
        arrays, options = caught.pop("_arrays"), caught.pop("_options")
        return (caught, arrays, options) if whole else caught

    def with_parts(self, parts):
        """The same calls of the function with these parts in place of its own,
        at every place it holds them (the kernel search's patched model, for
        the final timing of the faster version with the kernels)."""
        calls = []
        for args, kwargs in self._calls:
            args, kwargs = list(snapshot(args)), snapshot(kwargs)
            for location, part in self._held(parts):
                if location[0][0] in ("arg", "kwarg"):
                    _place(location, args, kwargs, part)
            calls.append((tuple(args), kwargs))
        return Request(self._fn, calls, parts, self._locations, self._also, sizing=self._sizing,
                       state=self._state, ignore=self._ignore, settings=self._settings)


_ABSENT = object()


def _module_arrays(model) -> dict:
    """(module by identity, name) -> value for every array, list of arrays or None a
    model's modules hold (weights included: they are the same objects before
    and after a call, so comparing two of these shows what a call left)."""
    out = {}
    for _path, module in model.named_modules():
        for name, value in [*module.items(), *vars(module).items()]:
            if isinstance(value, mx.array) or value is None or (
                    isinstance(value, (list, tuple)) and value and all(isinstance(v, mx.array) for v in value)):
                out[(_Key(module), name)] = value
    return out


class _Key:
    """A module as a dict key by identity (nn.Module is a dict: unhashable)."""

    def __init__(self, module):
        self.module = module

    def __hash__(self):
        return id(self.module)

    def __eq__(self, other):
        return self.module is other.module


class Arrivals:
    """Several requests made to arrive at an app's model the same way every
    time. Which requests share a model call depends on when each is handed
    over, and a row's last bits can depend on how many rows share its call,
    so a burst left to the threads' timing can give other replies from one
    run to the next. Here the first request is made alone and held at the
    model's first call; the others are made, and once each stands still (it
    has handed its request over and waits for its reply) the model is let
    go: the app's loop then finds the same requests waiting, every time.

    part: the model the function reaches (its calls are counted: rows gets
    the first axis of each one's first input). launch: what
    Request.together starts its threads with; clock: when the model was let
    go; held: False when the model was never called where it could be held."""

    def __init__(self, part):
        self.part, self.rows, self.clock, self.held = part, [], 0.0, True
        self._gate, self._waiting = threading.Event(), threading.Event()
        self._gate.set()
        self._cls, arrivals = type(part), self
        self._own = "__call__" in vars(self._cls)   # a class that inherits its call gets none of its own back
        self._base = base = self._cls.__call__

        def counted(module, *args, **kwargs):
            if module is arrivals.part:
                first = args[0] if args else next(iter(kwargs.values()), None)
                shape = getattr(first, "shape", None)
                arrivals.rows.append(int(shape[0]) if shape else 1)
                if not arrivals._gate.is_set():
                    arrivals._waiting.set()
                    arrivals._gate.wait()
            return base(module, *args, **kwargs)
        self._cls.__call__ = counted

    def close(self):
        self._gate.set()
        if self._own:
            self._cls.__call__ = self._base
        else:
            del self._cls.__call__

    def launch(self, threads, wait: float = 30.0):
        self._gate.clear()
        self._waiting.clear()
        threads[0].start()
        if not self._waiting.wait(wait):
            self.held = False
        for thread in threads[1:]:
            thread.start()
        self._parked(threads[1:])
        self.clock = time.perf_counter()
        self._gate.set()

    @staticmethod
    def _parked(threads, limit: float = 5.0):
        """Wait until each thread stands still: at the same place in its
        code five looks in a row."""
        still, last, end = 0, None, time.monotonic() + limit
        while threads and still < 5 and time.monotonic() < end:
            frames = sys._current_frames()
            now = [(id(frames.get(t.ident)), getattr(frames.get(t.ident), "f_lasti", None)) for t in threads]
            still, last = (still + 1 if now == last else 0), now
            time.sleep(0.005)


def _place(location, args, kwargs, part):
    """Put a copy's own part where its arguments hold the model: every object
    on the way is copied shallowly (a kit holding the model gets a copy whose
    .model is the part), everything else stays shared."""
    (kind, key), path = location
    holder = args if kind == "arg" else kwargs
    holder[key] = _replaced(holder[key], path, part)


def _replaced(value, path, part):
    """`value` with `part` at `path`: each object on the way copied shallowly,
    a tuple (a (model, tokenizer) pair) rebuilt with the new item."""
    if not path:
        return part
    how, step = path[0]
    child = value[step] if how == "item" else getattr(value, step)
    child = _replaced(child, path[1:], part)
    if isinstance(value, tuple):
        items = (*value[:step], child, *value[step + 1:])
        return type(value)(*items) if hasattr(value, "_fields") else type(value)(items)
    value = copy.copy(value)
    if how == "item":
        value[step] = child
    else:
        setattr(value, step, child)
    return value


def _owner(location, fn):
    """(object, "item" | "attr" | "cell", key) holding a part reached
    through globals, a closure or a library module."""
    (kind, key), path = location
    if path:
        return resolve(((kind, key), path[:-1]), fn, (), {}), *path[-1]
    if kind == "closure":
        return fn.__closure__[fn.__code__.co_freevars.index(key)], "cell", None
    if kind == "module":
        import sys
        name, _, attribute = key.rpartition(":")
        return sys.modules[name], "attr", attribute
    return fn.__globals__, "item", key


def _get(owner, how, step):
    if how == "cell":
        return owner.cell_contents
    return owner[step] if how == "item" else getattr(owner, step)


def _set(owner, how, step, value):
    if how == "cell":
        owner.cell_contents = value
    elif how == "item":
        owner[step] = value
    else:
        setattr(owner, step, value)


# -- the two ways backcountry runs the app ----------------------------------------

class Calls:
    """While init runs the app: every call of a marked function, with its
    arguments described, its time and the model parts it called (seen by the
    watch Recorder, which must be installed). The first call of each function
    is then probed: each knob in its arguments (backcountry_runtime.sizes) set
    to another size, the function run once more, and what the model saw
    compared, so init asks only about the knobs that change the work."""

    def __init__(self, recorder, probe: bool = True):
        self.recorder = recorder
        self.calls: list[dict] = []
        self.counts: dict = {}
        self.depth = 0
        self.probe = probe
        self.probed: dict = {}   # function -> the largest call of it probed so far (call_size)

    def __call__(self, fn, args, kwargs):
        if self.depth:  # a marked function inside another: part of the outer call
            return fn(*args, **kwargs)
        name = name_of(fn)
        index = self.counts.get(name, 0)
        self.counts[name] = index + 1
        call = {"fn": fn, "args": args, "kwargs": kwargs, "snapshot": snapshot((args, kwargs)), "name": name,
                "state": state_of(fn),
                "index": index, "described": describe_call(fn, args, kwargs), "before": self._calls_now(),
                "shapes": self._shapes_now(), "caller": threading.get_ident(), "threads": self._threads_now()}
        self.depth = 1
        call["start"] = time.perf_counter()
        try:
            result = fn(*args, **kwargs)
            if streams(result):  # a stream: its work runs while the app reads it
                return self._following(result, call)
            if (held := held_stream(result)) is not None:   # a streaming response: as the server reads it
                key, stream = held
                setattr(result, key, (self._following if streams(stream) else self._following_async)(stream, call))
                return result
            mx.eval(arrays_of(result))
        finally:
            self.depth = 0
        self._record(call, time.perf_counter() - call["start"])
        return result

    def _calls_now(self):
        return {key: part.calls for key, part in self.recorder.parts.items()}

    def _shapes_now(self):
        return {key: (part.calls, dict(part.shapes)) for key, part in self.recorder.parts.items()}

    def _threads_now(self):
        return {key: dict(part.threads) for key, part in self.recorder.parts.items()}

    def _ran_on(self, before) -> set:
        """The threads the model ran on since before (_threads_now)."""
        return {thread for key, part in self.recorder.parts.items()
                for thread, calls in part.threads.items() if calls > before.get(key, {}).get(thread, 0)}

    def _rows(self, before) -> int:
        """The most rows one model call took since before (_shapes_now): the
        first axis of its first input, one row per request in a batch."""
        most = 0
        for key, part in self.recorder.parts.items():
            earlier = before.get(key, (0, {}))[1]
            for (inputs, _options), count in part.shapes.items():
                if count > earlier.get((inputs, _options), 0) and inputs and inputs[0][1]:
                    most = max(most, int(inputs[0][1][0]))
        return most

    def _signature(self, before) -> dict:
        """What the model saw since before: {part and input shapes: calls},
        and each part's call count (a call with a cache records no shapes:
        mlx-vlm's decode steps), so fewer replies show as fewer calls."""
        seen = {}
        for key, part in self.recorder.parts.items():
            calls, earlier = before.get(key, (0, {}))
            name = f"{part.module}.{part.qualname}#{part.instance}"
            if part.calls - calls:
                seen[f"{name} calls"] = part.calls - calls
            for shape, count in part.shapes.items():
                more = count - earlier.get(shape, 0)
                if more:
                    seen[f"{name} {shape!r}"] = more
        return seen

    def _following(self, stream, call):
        """The stream as the app reads it, recorded as one call when it ends:
        the time from the call to its last item, and the parts it ran."""
        try:
            for item in stream:
                self.depth = 1
                yield item
        finally:
            self.depth = 0
            self._record(call, time.perf_counter() - call["start"])

    async def _following_async(self, stream, call):
        """_following for an async stream (a web framework's streaming response)."""
        try:
            async for item in stream:
                self.depth = 1
                yield item
        finally:
            self.depth = 0
            self._record(call, time.perf_counter() - call["start"])

    def _record(self, call, seconds):
        fn, (args, kwargs) = call["fn"], (call["args"], call["kwargs"])
        before = call["before"]
        called = [key for key, part in self.recorder.parts.items() if part.calls > before.get(key, 0)]
        # an engine runs the model on its own threads: what the call made ran elsewhere
        elsewhere = any(t != call["caller"] for key in called for t in self.recorder.parts[key].threads)
        parts, missing, trees = [], [], {}
        for key in called:
            module = self.recorder.objects[key]
            location = locate(module, fn, args, kwargs, trees=trees) or locate_in_libraries(module, fn)
            part = self.recorder.parts[key]
            if location is None:
                missing.append({"class": f"{part.module}.{part.qualname}", "location": None})
            elif all(p["location"] != location for p in parts):  # its layers called one by one: one part
                held = resolve(location, fn, args, kwargs)
                parts.append({"class": f"{type(held).__module__}.{type(held).__qualname__}", "location": location})
        record = {"function": list(call["name"]), "file": fn.__code__.co_filename, "index": call["index"],
                  "arguments": call["described"], "seconds": round(seconds, 4), "parts": parts,
                  "unlocated": missing, "other_threads": elsewhere,
                  "language_model": any(self.recorder.parts[k].language_model for k in called),
                  # a model that keeps a conversation its own way (handed back, changed in place, or in itself)
                  "conversation": any(self.recorder.parts[k].carried or self.recorder.parts[k].returned
                                      or self.recorder.parts[k].inside for k in called),
                  "loads": list(self.recorder.loads)}
        if call["caller"] != threading.main_thread().ident:
            # a server's call (on a thread it handles requests on): the app never makes it again by
            # itself, so the replay makes this request, rebuilt from what it was given
            record["request"] = recorded_request(fn, args, kwargs)
        self.calls.append(record)
        if self.probe and parts:
            knobs, tokenizer = self._knobs(fn, *call["snapshot"])
            # each call's sizes, in the units init asks in: the sizes the app used
            record["sizes"] = [[k["name"], k["value"], k.get("unit")] for k in knobs]
            # probed again when a call is the largest yet: init asks about the call with the most
            # work, wherever the app made it (an agent put its heaviest request first to get it)
            if (size := call_size(record["sizes"])) > self.probed.get(call["name"], -1.0):
                self.probed[call["name"]] = size
                self.recorder.probing = True   # its generations are backcountry's, not the app's requests
                try:
                    record["knobs"] = self._probe(fn, *call["snapshot"], self._signature(call["shapes"]), knobs,
                                                  tokenizer, call["state"])
                    worker = _one_worker(self._ran_on(call["threads"]), call["caller"])
                    if worker is not None:
                        # the model runs on one thread of the app's own (a server's worker, an engine),
                        # which requests are handed to: three at once show whether it runs them together
                        record["together"] = self._together(fn, *call["snapshot"], call["state"],
                                                            self._rows(call["shapes"]), seconds)
                        # the function that runs the model for every request there (its loop): what a
                        # same-output job may rewrite, as it stands waiting for the next request
                        from .server_loop import owner
                        record["loop_owner"] = owner(worker)
                finally:
                    self.recorder.probing = False

    def _together(self, fn, args, kwargs, state, alone: int, seconds: float, count: int = 3) -> dict:
        """count requests at once, each made on a thread of its own the way a
        server's handlers run: the most rows one model call took alone and
        together ("alone": 1, "together": 2 or 3 for a server that batches;
        the same number for one that runs them one after another), or why
        they could not be made at once. Three, not two: a server that takes
        whatever is waiting when it wakes takes the first request alone, and
        only the ones that arrive while it works share a call (a batching
        embedding server sent two showed 1 row and 1 row)."""
        before, errors = self._shapes_now(), []

        def one():
            try:
                a, k = snapshot((args, kwargs))
                mx.eval(arrays_of(fn(*a, **k)))
            except Exception as error:
                errors.append(f"{type(error).__name__}: {error}"[:200])
        threads = [threading.Thread(target=one, daemon=True, name=f"backcountry-request-{i}") for i in range(count)]
        self.depth = 1
        try:
            with restored(fn, state), _replaying():
                for thread in threads:
                    thread.start()
                limit = time.monotonic() + max(60.0, 20 * count * seconds)
                for thread in threads:
                    thread.join(max(0.0, limit - time.monotonic()))
        finally:
            self.depth = 0
        if any(thread.is_alive() for thread in threads):
            return {"alone": alone, "together": alone, "why": f"{count} requests at once did not finish"}
        if errors:
            return {"alone": alone, "together": alone, "why": errors[0]}
        return {"alone": alone, "together": max(alone, self._rows(before))}

    @staticmethod
    def _knobs(fn, args, kwargs):
        """(the call's knobs with their values, text in tokens when a
        tokenizer is reachable, the tokenizer)."""
        from . import sizes
        tokenizer = sizes.tokenizer_for(fn, args, kwargs)
        knobs = sizes.find(fn, args, kwargs)
        for knob in knobs:
            if knob["kind"] == "text":
                knob["value"] = sizes.text_size(knob, fn, args, kwargs, tokenizer)
                knob["unit"] = "tokens" if tokenizer is not None else "characters"
        return knobs, tokenizer

    def _probe(self, fn, args, kwargs, base: dict, knobs: list, tokenizer, state=None) -> list[dict]:
        """Each knob of the call set to its probe size, the function run once,
        and its effect: size (the model's shapes change), more (the same
        shapes, run more or fewer times), same (no change) or fails.

        A probe that differs from the recorded call is also held against the
        call made once more with nothing changed: an app's first call can do
        work its later ones skip (mflux keeps the last prompt's encoding, so
        an image made again with another seed never ran the text encoder,
        and the seed was read as a size). A knob changes the work only when
        its probe differs from both."""
        from . import sizes
        order = {"same": 0, "more": 1, "size": 2}

        def against(seen, reference):
            return "same" if seen == reference else "more" if set(seen) == set(reference) else "size"
        again = None
        for knob in knobs:
            try:
                a, k = sizes.apply(fn, *snapshot((args, kwargs)), [knob], {knob["name"]: sizes.probe_value(knob)},
                                   tokenizer)
                seen = self._measured(fn, a, k, state)
            except Exception as error:  # the model cannot take it at another size
                knob["effect"], knob["why"] = "fails", f"{type(error).__name__}: {error}"[:200]
                continue
            effect = against(seen, base)
            if effect != "same":
                if again is None:
                    try:
                        again = self._measured(fn, *snapshot((args, kwargs)), state)
                    except Exception:  # the call cannot be made twice: the recorded one stands alone
                        again = base
                if order[against(seen, again)] < order[effect]:
                    effect, base_here = against(seen, again), again
                else:
                    base_here = base
            else:
                base_here = base
            knob["effect"] = effect
            knob["signature"] = sorted(seen.items())
            # the parts of the model whose work it changed: width and height
            # change the same ones (their shapes differ: a wide image, a tall one)
            changed = {key for key in set(seen) | set(base_here) if seen.get(key) != base_here.get(key)}
            knob["parts"] = sorted({key.rsplit(" calls", 1)[0].split(" ", 1)[0] for key in changed})
        return knobs

    def _measured(self, fn, args, kwargs, state=None) -> dict:
        """The work of one more call, from the state the recorded call started
        in (a probe neither continues the app's conversation nor changes it)."""
        shapes = self._shapes_now()
        self.depth = 1
        try:
            with restored(fn, state), _replaying():
                mx.eval(arrays_of(fn(*args, **kwargs)))
        finally:
            self.depth = 0
        return self._signature(shapes)


def _one_worker(ran_on: set, caller: int):
    """The one thread of the app's own that ran the model for a call made on
    another thread, when requests can only ever reach the model through it: it
    is still alive after the call (a thread started per request has ended),
    and it is not one of several a pool hands work to. None otherwise: two
    requests at once would then run the model on two threads at once, which
    the app may never do, so they are not tried."""
    if len(ran_on) != 1 or caller in ran_on:
        return None
    thread = next((t for t in threading.enumerate() if t.ident in ran_on), None)
    if thread is None:
        return None
    thread.join(0.2)   # one started for the request that just ended is given time to end
    if not thread.is_alive():
        return None
    target = getattr(thread, "_target", None)
    if getattr(target, "__module__", None) == "concurrent.futures.thread":
        arguments = getattr(thread, "_args", None) or ()
        pool = arguments[0]() if arguments and callable(arguments[0]) else None
        if getattr(pool, "_max_workers", 2) != 1:
            return None
    return thread


class Captured(Exception):
    pass


class Replay:
    """While a model file's build() reruns the app: the arguments of the
    wanted calls of one marked function, then a stop just before the last of
    them runs (the calls before it run, so the app's state is as it was)."""

    def __init__(self, function: tuple[str, str], wanted: list[int]):
        self.function, self.wanted, self.last = tuple(function), set(wanted), max(wanted)
        self.count, self.fn, self.calls, self.depth, self.states = 0, None, {}, 0, {}

    def __call__(self, fn, args, kwargs):
        if self.depth or name_of(fn) != self.function:
            return fn(*args, **kwargs)
        index, self.count = self.count, self.count + 1
        if index in self.wanted:
            self.fn, self.calls[index] = fn, snapshot((args, kwargs))
            self.states[index] = state_of(fn)
        if index == self.last and threading.current_thread() is threading.main_thread():
            raise Captured()
        # on a worker thread (a server's model thread) the stop never reached
        # the app's main code: the server failed the request, and the app with
        # it. There the call runs and the app goes on to its end
        self.depth = 1
        try:
            return fn(*args, **kwargs)
        finally:
            self.depth = 0


def request(script: str, argv: list[str], function, calls: list[int], locations: list,
            arguments: list[str] | None = None, knobs: list | None = None, sizes: list | None = None,
            given: dict | None = None, main: bool = True, cwd: str | None = None,
            typed: list[str] | None = None, dims: list | None = None, fixed: dict | None = None,
            ignore=None) -> Request:
    """A model file's build() for a marked function: rerun the app until it
    makes the last wanted call, and return a Request over the wanted calls
    (in the order given: the first is the one to optimize); with dims, over
    the first call remade at any sizes the job sets (fixed: the knobs with
    one value). given: the
    request the user typed at init for an app that makes none, made once the
    app has run (main=False: without its __main__ block, a server's loop)."""
    import os
    from .watch import run_script
    replay = Replay(function, calls)
    try:
        with handling(replay):
            run_script(script, argv, None, main=main, cwd=cwd, typed=typed)
            if given is not None:  # the request the user gave init, made as init made it
                fn = defined_as(function)
                replay(fn, *given_call(fn, given, os.path.dirname(os.path.abspath(script))))
    except Captured:
        pass
    else:
        if replay.count <= replay.last:   # a call reached on a worker thread runs on (Replay)
            raise RuntimeError(f"{script} made {replay.count} calls of {function[1]}, fewer than recorded "
                               f"({max(calls) + 1}): it must run the way it did when init watched it")
    ordered = [replay.calls[i] for i in calls]
    states = [replay.states[i] for i in calls]
    for index, (call_args, call_kwargs), recorded in zip(calls, ordered, arguments or []):
        now = describe_call(replay.fn, call_args, call_kwargs)
        if now != recorded:
            raise RuntimeError(f"{script} called {function[1]} with other arguments than when init watched it "
                               f"(call {index + 1}: then {recorded}; now {now}). It must make the same calls every "
                               "run: seed any randomness that picks its inputs, then rerun `backcountry init`")
    args, kwargs = ordered[0]
    _live[marked_target(replay.fn.__code__.co_filename, replay.fn.__qualname__)] = (replay.fn, list(locations))
    parts = [resolve(location, replay.fn, args, kwargs) for location in locations]
    if any(part is None for part in parts):
        # a library that loads its model on first use (mlx-whisper's ModelHolder)
        # has none before the call the rerun stopped at: the job held None, put it
        # back for every replay, and each replay loaded the model from disk with
        # no kernel able to reach it. The call is made once, and the model looked for again
        once_args, once_kwargs = snapshot((args, kwargs))
        with restored(replay.fn, states[0]), _replaying():
            replay.fn(*once_args, **once_kwargs)
        parts = [resolve(location, replay.fn, args, kwargs) for location in locations]
        if any(part is None for part in parts):
            raise RuntimeError(f"{function[1]}'s model is not where init found it ({locations}), even after a call")
    made = settings = None
    if sizes is not None:  # the chosen sizes: the first call's own values repeated or cut to each
        from . import sizes as sizing
        texts = any(knob["kind"] == "text" for knob in knobs)
        tokenizer = sizing.tokenizer_for(replay.fn, args, kwargs) if texts else None
        if dims:   # made when the job asks for them, at any size
            made = (knobs, dims, dict(fixed or {}), texts)
            ordered, states = [snapshot((args, kwargs))], states[:1]
        else:
            ordered = [sizing.apply(replay.fn, *snapshot((args, kwargs)), knobs, setting, tokenizer)
                       for setting in sizes]
            states = states[:1] * len(ordered)
            settings = (knobs, list(sizes))
    same = lambda a, b: repr(_plain(a)) == repr(_plain(b))
    also = [[loc for loc in held_at(part, replay.fn, args, kwargs) if not same(loc, location)]
            for location, part in zip(locations, parts)]
    if ignore is None:   # the model file's IGNORE: backcountry.yaml's ignore:, or what the job found
        ignore = sys._getframe(1).f_globals.get("IGNORE")
    return Request(replay.fn, ordered, parts, locations, also, sizing=made, state=states, ignore=ignore,
                   settings=settings)


def _plain(location):
    """A location as nested lists (JSON gives lists, a search gives tuples)."""
    return [list(location[0]), [list(step) for step in location[1]]]
