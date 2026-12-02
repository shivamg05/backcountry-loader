"""Watch an app use its model: run the user's own script and record the model
calls it makes, or run it until it first calls one part of the model and take
that part. Any MLX model, from any library or the user's own code: a part is
any mlx.nn.Module the script calls.

`backcountry init my_app.py` records (record()); the model file it writes
returns the chosen part with capture() and passes the recorded inputs.
"""

from __future__ import annotations

import functools
import inspect
import os
import runpy
import sys
import threading
import time
from dataclasses import dataclass, field

import mlx.core as mx
import mlx.nn as nn


class Captured(Exception):
    def __init__(self, module):
        super().__init__("captured")
        self.module = module


@dataclass
class Part:
    """One part of the model the script called (outermost calls only: a
    transformer, not each of its blocks)."""
    module: str                 # the class's module, e.g. mflux.models.flux2...
    qualname: str               # the class, e.g. Flux2Transformer
    instance: int               # which instance of the class, in the order they were first called
    calls: int = 0
    seconds: float = 0.0
    shapes: dict = field(default_factory=dict)    # (inputs' names, shapes, dtypes; options) -> times called
    inputs: dict = field(default_factory=dict)    # the same key -> the first inputs, in call order
    parameters: list = field(default_factory=list)  # the call's parameter names, in order
    unsupported: str | None = None                # why the engine cannot pass these inputs
    language_model: bool = False                  # an MLX-LM model called with a cache
    threads: dict = field(default_factory=dict)   # thread id -> calls made on it (an engine's worker)
    # a model that keeps a conversation its own way (not an MLX-LM model's cache), as its calls showed:
    objects: list = field(default_factory=list)   # parameters handed an object (neither an array nor a plain option)
    carried: list = field(default_factory=list)   # ... the same object again on the next call (changed in place)
    returned: dict = field(default_factory=dict)  # ... or a value found in the call before's result: parameter -> where
    inside: list = field(default_factory=list)    # (module path, name) the model itself holds that a call changed
    log: list = field(default_factory=list)       # (which watched call of the function, the shapes key), in order
    last: dict = field(default_factory=dict, repr=False)   # what the call before was handed and gave back


def _flatten(value, out):
    if isinstance(value, mx.array):
        out.append(value)
    elif isinstance(value, (list, tuple)):
        for v in value:
            _flatten(v, out)
    elif isinstance(value, dict):
        for v in value.values():
            _flatten(v, out)
    return out


def _outputs(value, out, depth: int = 0):
    """The arrays a call returned, also those held in a result object's
    fields (MLX-VLM's language model returns a dataclass of logits): they are
    evaluated inside the call's timing, or its work is charged to no model."""
    import dataclasses
    if dataclasses.is_dataclass(value) and not isinstance(value, type) and depth < 3:
        for item in dataclasses.fields(value):
            _outputs(getattr(value, item.name), out, depth + 1)
    elif isinstance(value, (list, tuple)):
        for v in value:
            _outputs(v, out, depth)
    elif isinstance(value, dict):
        for v in value.values():
            _outputs(v, out, depth)
    elif isinstance(value, mx.array):
        out.append(value)
    return out


def _plain(value) -> bool:
    """A plain Python option: a flag, a count, a mode name, or a tuple of them."""
    if isinstance(value, (list, tuple)):
        return all(_plain(v) for v in value)
    return value is None or isinstance(value, (bool, int, float, str))


def _where(tree, target, depth: int = 0):
    """Where `target` (by identity) is in a call's result: [1] for result[1],
    ["past"] for a field or key. None when it is not there."""
    if tree is target:
        return []
    if depth > 3 or isinstance(tree, (mx.array, str, bytes)) or tree is None:
        return None
    if isinstance(tree, (list, tuple)):
        items = list(enumerate(tree))
    elif isinstance(tree, dict):
        items = list(tree.items())
    elif hasattr(tree, "__dict__") and not isinstance(tree, nn.Module):
        items = list(vars(tree).items())
    else:
        return None
    for step, item in items:
        found = _where(item, target, depth + 1)
        if found is not None:
            return [step, *found]
    return None


def _held(module) -> dict:
    """(module path, name) -> what identifies the arrays a model holds there
    now: compared across a call, it shows a model that keeps a conversation
    in itself (weights stay the same objects; what it appends to does not)."""
    out = {}
    for path, sub in module.named_modules():
        for name, value in [*sub.items(), *vars(sub).items()]:
            if isinstance(value, mx.array):
                out[(path, name)] = id(value)
            elif value is None or (isinstance(value, (list, tuple)) and value
                                   and all(isinstance(v, mx.array) for v in value)):
                out[(path, name)] = None if value is None else tuple(id(v) for v in value)
    return out


def positional(function, module, args, kwargs):
    """The call's array inputs by parameter name, in the signature's order, and
    its plain options ({"training": False}), or (None, None, why) when an input
    is neither (a cache, a config object)."""
    try:
        signature = inspect.signature(function)
        bound = signature.bind(module, *args, **kwargs)
    except TypeError as error:
        return None, None, f"its call does not bind to its signature ({error})"
    arrays, options = {}, {}
    for name, value in list(bound.arguments.items())[1:]:  # drop self
        if isinstance(value, mx.array):
            arrays[name] = value
        elif _plain(value):
            options[name] = value
        else:
            return None, None, f"its input {name!r} is a {type(value).__name__}, not an array or a plain option"
    if any(p.kind is p.POSITIONAL_ONLY for p in list(signature.parameters.values())[1:]) and options:
        return None, None, "its inputs are positional-only, so its options cannot be passed by name"
    return arrays, options, None


class Recorder:
    """Patches each mlx.nn.Module class the first time one of its instances is
    made, so calls to it are seen; uninstall() puts every class back."""

    def __init__(self, capture: tuple[str, str, int] | None = None):
        self.capture = capture
        self.parts: dict[int, Part] = {}
        self.order: dict[tuple[str, str], list[int]] = {}
        self.loads: list[str] = []     # mlx_lm.load() paths, to name a language model
        # each MLX-LM generation the app ran: tokens read, conversation already in its
        # cache, tokens written (facts of the library call, not guesses about the app's variables)
        self.requests: list[dict] = []
        self.objects: dict[int, object] = {}  # id -> the part itself, to find where a marked function holds it
        self._local = threading.local()
        self._patched: dict[type, object] = {}
        self._init = None

    def install(self):
        self._init = nn.Module.__init__
        recorder = self
        # a compiled step cannot be timed or have its inputs kept from inside
        # (mflux compiles its denoising step): while watching, mx.compile
        # returns the function as it is, so every call runs eagerly
        self._compile = mx.compile

        def compile(fun=None, *args, **kwargs):
            return fun if fun is not None else (lambda f: f)

        mx.compile = compile

        def init(module, *args, **kwargs):
            recorder._init(module, *args, **kwargs)
            recorder._patch(type(module))

        nn.Module.__init__ = init
        try:  # name a language model: MLX-LM's load() is given its id or folder
            import mlx_lm
            import mlx_lm.utils
            for owner in (mlx_lm, mlx_lm.utils):
                original = getattr(owner, "load", None)
                if original is not None and not getattr(original, "_watched", False):
                    owner.load = self._watch_load(original)
                    self._patched[owner] = ("load", original)
        except ImportError:
            pass
        try:   # the module, not the function of the same name mlx_lm exports
            import importlib
            generation = importlib.import_module("mlx_lm.generate")
            original = generation.generate_step
            if not getattr(original, "_watched", False):
                generation.generate_step = self._watch_generation(original)
                self._patched[generation] = ("generate_step", original)
        except ImportError:
            pass
        return self

    def _watch_generation(self, original):
        @functools.wraps(original)
        def generate_step(prompt, model, *args, **kwargs):
            before = _offset(kwargs.get("prompt_cache"))
            limit = kwargs.get("max_tokens", 256)
            row = {"read": int(prompt.size) if hasattr(prompt, "size") else len(prompt), "before": int(before),
                   "wrote": 0, "limit": limit}
            if not getattr(self, "probing", False):   # a marked function's size probe is not a request
                self.requests.append(row)
            steps = original(prompt, model, *args, **kwargs)
            while True:
                self.generating = True   # the model's calls in here are this request's, not a read of their own
                try:
                    step = next(steps)
                except StopIteration:
                    return
                finally:
                    self.generating = False
                row["wrote"] += 1
                yield step
        generate_step._watched = True
        return generate_step

    def _read_outside(self, tokens, cache) -> None:
        """A read of several tokens into a cache outside generation (an app that
        loads a document or a system prompt into the model's memory, often in
        chunks, or runs a decode loop of its own): a request of its own. Chunks
        read one after another into the same cache are one read; the one-token
        calls that follow it are its reply."""
        if getattr(self, "generating", False) or getattr(self, "probing", False):
            return
        before = getattr(self._local, "before", 0)
        last = self.requests[-1] if self.requests else None
        follows = last and last.get("cache") == id(cache) and last["before"] + last["read"] + last["wrote"] == before
        if tokens.shape[-1] < 2:
            if follows:
                last["wrote"] += 1
            return
        if follows and not last["wrote"]:
            last["read"] += int(tokens.shape[-1])
            return
        self.requests.append({"read": int(tokens.shape[-1]), "before": int(before), "wrote": 0, "limit": 0,
                              "cache": id(cache)})

    def _watch_load(self, original):
        @functools.wraps(original)
        def load(path, *args, **kwargs):
            self.loads.append(str(path))
            return original(path, *args, **kwargs)
        load._watched = True
        return load

    def uninstall(self):
        if self._init is not None:
            nn.Module.__init__ = self._init
            mx.compile = self._compile
        for owner, saved in self._patched.items():
            if isinstance(saved, tuple):
                setattr(owner, saved[0], saved[1])
            else:
                owner.__call__ = saved

    def _patch(self, cls):
        for klass in cls.__mro__:
            if klass is nn.Module or klass is object or klass in self._patched or "__call__" not in klass.__dict__:
                continue
            original = klass.__dict__["__call__"]
            self._patched[klass] = original
            klass.__call__ = self._wrap(original)

    def _wrap(self, original):
        recorder = self

        @functools.wraps(original)
        def call(module, *args, **kwargs):
            if getattr(recorder._local, "depth", 0):
                return original(module, *args, **kwargs)
            part = recorder._part(module)
            if recorder.capture and (part.module, part.qualname, part.instance) == tuple(recorder.capture):
                raise Captured(module)
            recorder._local.depth = 1
            recorder._local.before = _offset(kwargs.get("cache"))   # where a cache stood before this call read into it
            # the first calls of a model that is not MLX-LM's: what it holds in itself, before and after
            held = _held(module) if len(part.log) < 6 and not part.module.startswith("mlx_lm.models.") else None
            try:
                mx.eval(_flatten((args, kwargs), []))
                start = time.perf_counter()
                out = original(module, *args, **kwargs)
                mx.eval(_outputs(out, []))
                elapsed = time.perf_counter() - start
            finally:
                recorder._local.depth = 0
            if held is not None:
                # what changed across two calls or more is a conversation the model keeps in itself;
                # what changed once is something it made on first use and kept (a mask, a table)
                now, changes = _held(module), part.last.setdefault("changes", {})
                for place in now:
                    if now[place] != held.get(place, now[place]):
                        changes[place] = changes.get(place, 0) + 1
                        if changes[place] > 1 and list(place) not in part.inside:
                            part.inside.append(list(place))
            recorder._record(part, original, module, args, kwargs, elapsed, out)
            return out

        return call

    def _part(self, module) -> Part:
        if id(module) not in self.parts:
            key = (type(module).__module__, type(module).__qualname__)
            seen = self.order.setdefault(key, [])
            seen.append(id(module))
            self.parts[id(module)] = Part(key[0], key[1], len(seen) - 1)
            self.objects[id(module)] = module
        return self.parts[id(module)]

    def _objects(self, part, original, module, args, kwargs, out):
        """A call handed something that is neither an array nor a plain option
        (a conversation the model keeps its own way): its arrays and options as
        positional() gives them, with what each such parameter was noted on the
        part: the same object as the call before (changed in place), or a
        value the call before returned. None when the call cannot be made by
        parameter name."""
        try:
            signature = inspect.signature(original)
            bound = signature.bind(module, *args, **kwargs)
        except TypeError:
            return None
        # made again by name: not one with positional-only parameters, nor one handed extra
        # positional values. Extra keywords (**kwargs: MLX-VLM's language model takes them) are
        # arguments by name like the rest
        if any(p.kind is p.POSITIONAL_ONLY or (p.kind is p.VAR_POSITIONAL and bound.arguments.get(name))
               for name, p in list(signature.parameters.items())[1:]):
            return None
        handed = {}
        for name, value in list(bound.arguments.items())[1:]:
            kind = signature.parameters[name].kind
            if kind is inspect.Parameter.VAR_KEYWORD:
                handed.update(value)
            elif kind is not inspect.Parameter.VAR_POSITIONAL:
                handed[name] = value
        arrays, options = {}, {}
        for name, value in handed.items():
            if isinstance(value, mx.array):
                arrays[name] = value
            elif _plain(value) and name not in part.objects:
                options[name] = value
            else:
                if name not in part.objects:
                    part.objects.append(name)
                before = part.last.get("handed", {}).get(name)
                if value is not None and before is value:
                    if name not in part.carried:
                        part.carried.append(name)
                elif value is not None and name not in part.returned:
                    where = _where(part.last.get("out"), value)
                    if where is not None:
                        part.returned[name] = where
        part.last["handed"] = {name: handed.get(name) for name in part.objects}
        return arrays, options

    def _record(self, part, original, module, args, kwargs, elapsed, out=None):
        part.calls += 1
        part.seconds += elapsed
        thread = threading.get_ident()
        part.threads[thread] = part.threads.get(thread, 0) + 1
        if part.module.startswith("mlx_lm.models.") and "cache" in kwargs:
            part.language_model = True
        if part.language_model:  # its tokens' shape is what init needs: the prompt lengths and replies
            tokens = args[0] if args and isinstance(args[0], mx.array) else kwargs.get("inputs")
            if isinstance(tokens, mx.array):
                arrays, options = {"inputs": tokens}, {}
                self._read_outside(tokens, kwargs.get("cache"))
            else:
                return
        else:
            arrays, options, why = positional(original, module, args, kwargs)
            if arrays is None or part.objects:
                if arrays is None:
                    part.unsupported = part.unsupported or why   # an engine still cannot pass these inputs
                found = self._objects(part, original, module, args, kwargs, out)
                if found is None:
                    return
                arrays, options = found
            part.last["out"] = out
            part.parameters = list(inspect.signature(original).parameters)[1:]
        key = (tuple((name, tuple(a.shape), str(a.dtype).removeprefix("mlx.core.")) for name, a in arrays.items()),
               repr(options))
        part.shapes[key] = part.shapes.get(key, 0) + 1
        part.log.append((getattr(self, "mark", 0), key))
        if key not in part.inputs:
            # evaluated here, on the calling thread's stream: an engine that runs
            # its model on a worker thread (LM Studio) leaves arrays the main
            # thread cannot evaluate
            part.inputs[key] = [_kept(a) for a in arrays.values()]


@dataclass
class Kept:
    """A recorded input as plain bytes, taken on the thread that ran the model:
    written when the app ends without MLX, whose streams may be gone by then
    (another library's exit handler can run first)."""
    data: bytes
    dtype: str
    shape: tuple


def _offset(cache) -> int:
    """How many tokens a model's cache holds: the first layer that counts them."""
    return next((c.offset for c in cache or [] if isinstance(getattr(c, "offset", None), int)), 0)


def _kept(array: mx.array) -> Kept:
    import numpy as np
    mx.eval(array)
    bits = array.view(mx.uint16) if array.dtype == mx.bfloat16 else array   # numpy has no bfloat16
    return Kept(np.array(bits).tobytes(), str(array.dtype).removeprefix("mlx.core."), tuple(array.shape))


def run_script(script: str, argv: list[str], recorder: Recorder | None, main: bool = True, then=None,
               cwd: str | None = None, typed: list[str] | None = None):
    """Run the script as `python script argv...` would, with the recorder on
    (if one is given). main=False runs it as an import does: its
    `if __name__ == "__main__":` block (a server's loop) is left out. then():
    run after the script, the recorder still on (a request the user gave).
    cwd and typed: the folder it ran in when watched (its relative paths) and
    the lines typed into it, read back as its input, then the end of input."""
    import io
    if cwd and not os.path.isdir(cwd):
        # an app that works on its folder (a git repo it reads a diff from) was watched in one
        # that is gone: the replay cannot run it as it ran
        raise RuntimeError(f"the folder {os.path.basename(script)} ran in when init watched it, {cwd}, no longer "
                           "exists. Run init again from a folder that stays (your project, not a temporary one)")
    saved, saved_stdin, saved_cwd = sys.argv, sys.stdin, os.getcwd()
    sys.argv = [script, *argv]
    if cwd:
        os.chdir(cwd)
    if typed is not None:
        sys.stdin = io.StringIO("".join(f"{line}\n" for line in typed))
    # `python app.py` imports from the app's folder (its own modules); it stays
    # on the path, since a replayed function may import lazily
    folder = os.path.dirname(os.path.abspath(script))
    if folder not in sys.path:
        sys.path.insert(0, folder)
    if recorder is not None:
        recorder.install()
    try:
        try:
            namespace = runpy.run_path(script, run_name="__main__" if main else "__backcountry_app__")
            if not main:   # a server: its startup (where it loads its model) without its serving loop
                start_servers(namespace)
        except SystemExit as end:
            # `sys.exit(main())` with main() returning 0 is how many scripts end:
            # a clean end, not an error (a nonzero code is one, and goes on up)
            if end.code not in (None, 0):
                raise
        if then is not None:
            then()
    finally:
        if recorder is not None:
            recorder.uninstall()
        sys.argv, sys.stdin = saved, saved_stdin
        os.chdir(saved_cwd)


def start_servers(namespace: dict, timeout_s: float = 1200) -> list[str]:
    """Each web app the script defines, started as its server would start it,
    without serving: a FastAPI or Starlette app (any ASGI app) runs its startup
    (lifespan), where such apps load their model. webchat-gemma3 loads Gemma 3
    there, on its worker thread: run without its __main__ block (uvicorn.run)
    it had no model at all. The startup's event loop is kept running (a
    lifespan ends with the process). Returns the names of the apps started."""
    import asyncio
    started_names = []
    for name, app in list(namespace.items()):
        call = getattr(type(app), "__call__", None)
        if name.startswith("_") or call is None or not inspect.iscoroutinefunction(call):
            continue
        try:
            if len(inspect.signature(call).parameters) != 4:   # self, scope, receive, send
                continue
        except (TypeError, ValueError):
            continue
        loop = asyncio.new_event_loop()
        done = threading.Event()
        failed = []

        async def drive(app=app):
            queue = asyncio.Queue()
            await queue.put({"type": "lifespan.startup"})

            async def receive():
                return await queue.get()

            async def send(message):
                if message["type"] == "lifespan.startup.failed":
                    failed.append(message.get("message") or "startup failed")
                if message["type"].startswith("lifespan.startup."):
                    done.set()
            try:
                await app({"type": "lifespan", "asgi": {"version": "3.0", "spec_version": "2.0"}, "state": {}},
                          receive, send)
            except Exception:   # an app without a startup: ASGI servers carry on, and so does the replay
                pass
            finally:
                done.set()

        threading.Thread(target=lambda: loop.run_until_complete(drive()), daemon=True,
                         name=f"backcountry-startup-{name}").start()
        done.wait(timeout_s)
        if failed:
            raise RuntimeError(f"{name}'s startup failed: {failed[0]}")
        started_names.append(name)
    return started_names


def capture(script: str, argv: list[str], part: tuple[str, str, int], cwd: str | None = None,
            typed: list[str] | None = None):
    """Run the script until it first calls `part` (class module, class name,
    instance), and return that module: the script's own loading code builds it.
    A model file's build() for a part watched in the user's app."""
    recorder = Recorder(capture=part)
    try:
        run_script(script, argv, recorder, cwd=cwd, typed=typed)
    except Captured as caught:
        return caught.module
    raise RuntimeError(f"{script} finished without calling {part[1]} (instance {part[2]}): "
                       "it must run the model the way the recording saw")
