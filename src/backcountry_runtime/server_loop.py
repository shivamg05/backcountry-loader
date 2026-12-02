"""A batching server's own loop, rewritten: the function that runs the model
for every request on the app's own thread.

In an app that runs several requests through its model together, the marked
function only hands its request to a thread of the app's own (a server's
worker) and waits; the loop that makes the tokens runs there, for everyone.
That function is the one a `keep: same-output` job may rewrite. init finds it
(owner()): the outermost function of the app's own code on the thread the
model ran on, the one that never returns while the server runs.

A rewrite is a function of the same name and arguments, defined alone in its
source (anything it needs is imported inside it), so its code can take the
place of the original's in the same function object: the thread that runs
it, the instance it is bound to and the app's globals it reads stay the app's
own (install()).

That loop is usually running before the first request arrives (started when
the app is imported), and a running loop cannot be changed. So a stored
rewrite is put in place before its thread starts: `import backcountry` (the
line every marked app has, before it builds its server) looks beside the
importing file for results that carry one (backcountry-results/*/server_loop.py)
and arms them; when a thread starts, an armed rewrite whose function is
defined by then (the thread's own target, or found by its name in the module
of that file) takes the function's code. It is installed only when the
function's source is the one the job saw (its digest), its library versions
are the ones the job checked with, and nothing turns it off (BACKCOUNTRY_OFF).
A loop already running when backcountry is imported is left as written; the
marked function's first call says so.
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import os
import sys
import textwrap
import threading
import warnings
from pathlib import Path

FILE = "server_loop.py"            # in a result: the rewritten loop, its header naming what it replaces
HEADER = "# server loop: "         # first line: "<file name>:<qualname>"
WRITTEN_AS = "# written as: "      # second line: the digest of the source it was made from
VERSIONS = "# versions: "          # third line: the libraries it was checked with, as JSON

_armed: list[dict] = []            # rewrites waiting for their function's thread
_installed: dict = {}              # (file, qualname) -> the label of what replaced it
_original_start = None
_lock = threading.RLock()


def digest(source: str) -> str:
    return hashlib.sha256(source.encode()).hexdigest()[:16]


def _app_file(filename: str) -> bool:
    """Whether code in this file is the app's own: not Python's, not an installed library's, not backcountry's."""
    if not filename or filename.startswith("<"):
        return False
    path = os.path.realpath(filename)
    if "site-packages" in path or "dist-packages" in path:
        return False
    if any(path.startswith(os.path.realpath(p) + os.sep) for p in {sys.prefix, sys.base_prefix, sys.exec_prefix}
           if p and os.path.realpath(p) != "/"):
        return False
    here = os.path.dirname(os.path.realpath(__file__))   # backcountry_runtime, beside backcountry
    ours = (here, os.path.join(os.path.dirname(here), "backcountry"))
    return not any(path.startswith(folder + os.sep) for folder in ours)


def source_of(code) -> str:
    """A function's own source (dedented, decorators left off)."""
    lines = textwrap.dedent(inspect.getsource(code)).split("\n")
    while lines and lines[0].lstrip().startswith("@"):
        lines.pop(0)
    return "\n".join(lines).rstrip() + "\n"


def owner(thread) -> dict | None:
    """The function that owns the loop on `thread` (alive, waiting in its
    loop or working): the outermost frame of the app's own code on its stack.
    {"file", "qualname", "name", "line", "digest", "closure"}; None when no
    frame there is the app's own."""
    frame = sys._current_frames().get(thread.ident)
    outermost = None
    while frame is not None:
        if _app_file(frame.f_code.co_filename):
            outermost = frame
        frame = frame.f_back
    if outermost is None:
        return None
    code = outermost.f_code
    try:
        source = source_of(code)
    except (OSError, TypeError):
        return None
    return {"file": code.co_filename, "qualname": getattr(code, "co_qualname", code.co_name), "name": code.co_name,
            "line": code.co_firstlineno, "digest": digest(source),
            # a nested function reading its enclosing function's variables cannot take another's code
            "closure": [name for name in code.co_freevars if name != "__class__"]}


def check_source(source: str, name: str) -> None:
    """A rewrite's source defines exactly one function, `name`, and nothing
    else at the top (its imports go inside it: its code runs with the app's
    globals, where nothing else it defined would be)."""
    tree = ast.parse(source)
    body = [node for node in tree.body
            if not (isinstance(node, ast.Expr) and isinstance(getattr(node, "value", None), ast.Constant))]
    if len(body) != 1 or not isinstance(body[0], (ast.FunctionDef, ast.AsyncFunctionDef)) or body[0].name != name:
        raise ValueError(f"the source must define one function, {name}, and nothing else at the top level "
                         "(import what it needs inside it)")


def compiled(fn, source: str, label: str):
    """The code of the rewrite `source` of `fn`, ready to take its place:
    the same arguments, no variables of an enclosing function."""
    check_source(source, fn.__code__.co_name)
    space: dict = {}
    exec(compile(source, label, "exec"), dict(fn.__globals__), space)
    new = space[fn.__code__.co_name]
    old_code, new_code = fn.__code__, new.__code__
    if old_code.co_freevars or new_code.co_freevars:
        raise ValueError(f"{old_code.co_qualname} reads variables of the function it is defined in "
                         f"({', '.join(old_code.co_freevars or new_code.co_freevars)}): its loop is not rewritten")
    signature = lambda c: (c.co_argcount, c.co_posonlyargcount, c.co_kwonlyargcount,
                           c.co_varnames[:c.co_argcount + c.co_kwonlyargcount], c.co_flags & 0x0C)
    if signature(old_code) != signature(new_code):
        raise ValueError("the rewrite must take the same arguments as the original")
    return new_code.replace(co_name=old_code.co_name, co_qualname=old_code.co_qualname)


def install(fn, source: str, label: str) -> None:
    """The rewrite's code in place of fn's own (every caller of fn, a bound
    method made from it, a thread about to run it, runs the rewrite)."""
    fn.__code__ = compiled(fn, source, label)


def versions_now(modules=("mlx", "mlx_lm", "mlx_vlm")) -> dict:
    """The installed versions of the libraries a loop may lean on (None: not installed)."""
    from importlib import metadata
    found = {}
    for name in modules:
        try:
            found[name] = metadata.version(name.replace("_", "-"))
        except metadata.PackageNotFoundError:
            found[name] = None
    return found


def write(path, entry: dict, source: str, versions: dict) -> None:
    """A rewritten loop as a result stores it: three header lines, then the source."""
    import json
    Path(path).write_text(f"{HEADER}{Path(entry['file']).name}:{entry['qualname']}\n{WRITTEN_AS}{entry['digest']}\n"
                          f"{VERSIONS}{json.dumps(versions, sort_keys=True)}\n{source}")


def read(path) -> dict | None:
    """{"file" (a name), "qualname", "digest", "versions", "source"} of a stored loop, or None."""
    import json
    try:
        head, written, versions, source = Path(path).read_text().split("\n", 3)
        if not (head.startswith(HEADER) and written.startswith(WRITTEN_AS) and versions.startswith(VERSIONS)):
            return None
        name, _, qualname = head[len(HEADER):].strip().rpartition(":")
        return {"file": name, "qualname": qualname, "digest": written[len(WRITTEN_AS):].strip(),
                "versions": json.loads(versions[len(VERSIONS):]), "source": source}
    except (OSError, ValueError):
        return None


def arm(file: str, qualname: str, written: str, source: str, label: str, folder=None) -> dict:
    """Wait for the function `qualname` of `file` (a full path, or a file
    name matched in `folder`) and put the rewrite in place before any
    thread starts running it. Returns the entry: its "installed" turns True
    once in place, "why" says why not (the code changed, it did not compile)."""
    entry = {"file": str(file), "qualname": qualname, "digest": written, "source": source, "label": label,
             "folder": str(folder) if folder else None, "installed": False, "why": None}
    with _lock:
        _armed.append(entry)
        _hook()
    _try(entry)
    return entry


def disarm(entry: dict) -> None:
    with _lock:
        if entry in _armed:
            _armed.remove(entry)


def _hook() -> None:
    global _original_start
    if _original_start is not None:
        return
    _original_start = threading.Thread.start

    def start(self, *args, **kwargs):
        if _armed:
            for entry in list(_armed):
                _try(entry, self)
        return _original_start(self, *args, **kwargs)
    threading.Thread.start = start


def _same_file(filename: str, entry: dict) -> bool:
    if not filename:
        return False
    if entry["folder"] is None:
        return os.path.realpath(filename) == os.path.realpath(entry["file"])
    return Path(filename).name == entry["file"] and \
        os.path.realpath(os.path.dirname(filename)) == os.path.realpath(entry["folder"])


def _function(entry: dict, thread=None):
    """The function object the entry names, if defined by now."""
    candidates = []
    if thread is not None:
        target = getattr(thread, "_target", None)
        candidates.append(getattr(target, "__func__", target))
        run = type(thread).run
        if run is not threading.Thread.run:
            candidates.append(run)
    for fn in candidates:
        code = getattr(fn, "__code__", None)
        if code is not None and getattr(code, "co_qualname", code.co_name) == entry["qualname"] \
                and _same_file(code.co_filename, entry):
            return fn
    if "<locals>" in entry["qualname"]:
        return None
    for module in list(sys.modules.values()):
        if not _same_file(getattr(module, "__file__", None) or "", entry):
            continue
        value = module
        for part in entry["qualname"].split("."):
            value = getattr(value, part, None)
            if value is None:
                break
        value = getattr(value, "__func__", value)
        if getattr(value, "__code__", None) is not None and _same_file(value.__code__.co_filename, entry):
            return value
    return None


def _try(entry: dict, thread=None) -> None:
    with _lock:
        if entry["installed"] or entry not in _armed:
            return
        fn = _function(entry, thread)
        if fn is None:
            return
        _armed.remove(entry)
        try:
            now = digest(source_of(fn.__code__))
        except (OSError, TypeError):
            now = None
        if now != entry["digest"]:
            entry["why"] = (f"{entry['qualname']} has changed since its faster version was made; it runs as written "
                            "(run `backcountry start` again for one of the new code)")
            warnings.warn(f"backcountry: {entry['why']}", stacklevel=3)
            return
        try:
            install(fn, entry["source"], entry["label"])
        except Exception as error:
            entry["why"] = f"its faster version did not load ({type(error).__name__}: {error}); it runs as written"
            warnings.warn(f"backcountry: {entry['qualname']}: {entry['why']}", stacklevel=3)
            return
        entry["installed"] = True
        _installed[(entry["file"], entry["qualname"])] = entry["label"]


def arm_beside(importer: str) -> list[dict]:
    """The stored loops beside the file that imports backcountry
    (backcountry-results/*/server_loop.py), armed when made for a function
    of a file there and the libraries installed here."""
    if os.environ.get("BACKCOUNTRY_OFF") or not importer:
        return []
    folder = Path(importer).resolve().parent
    entries = []
    for path in sorted((folder / "backcountry-results").glob(f"*/{FILE}")):
        stored = read(path)
        if stored is None:
            continue
        label = f"<backcountry faster loop: {path}>"
        if any(e["label"] == label for e in _armed) or label in _installed.values():
            continue
        now = versions_now(stored["versions"])
        if now != stored["versions"]:
            changed = ", ".join(f"{k} {stored['versions'][k]} -> {now[k]}" for k in stored["versions"]
                                if stored["versions"][k] != now[k])
            warnings.warn(f"backcountry: the faster {stored['qualname']} in {path.parent} was checked with other "
                          f"library versions ({changed}); it runs as written"
                          " (run `backcountry start` again under these versions to get the speedup back)", stacklevel=3)
            continue
        entries.append(arm(stored["file"], stored["qualname"], stored["digest"], stored["source"], label,
                           folder=folder))
    return entries


def state_for(result_dir) -> str | None:
    """For a marked function's first call: whether the loop stored in this
    result is running ("installed"), was refused (the reason), or was armed
    too late (its thread started before backcountry was imported); None
    when the result carries none."""
    stored = read(Path(result_dir) / FILE)
    if stored is None:
        return None
    label = f"<backcountry faster loop: {Path(result_dir) / FILE}>"
    if label in _installed.values():
        return "installed"
    for entry in _armed:
        if entry["label"] == label:
            return ("its thread started before `import backcountry` ran, so it runs as written: import "
                    "backcountry before the app starts its server")
    return "not installed (BACKCOUNTRY_OFF, other library versions, or changed code)"
