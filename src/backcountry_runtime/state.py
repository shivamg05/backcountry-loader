"""A model with a cache, run as one repeatable step over a fixed context.

A workload's context is how many tokens of conversation are already in place
when the call runs. The cache is built the model's own way (make_cache()),
filled once by running the model over that many tokens, and restored after
every call, so every call is the same step: the capture and pairing laws need
that, and the artifact's load() rebuilds the same step. The model file needs
nothing for this beyond mlx-lm's conventions: make_cache() and a cache=
keyword. Imports nothing from the optimizer.
"""
from __future__ import annotations

import copy

import mlx.core as mx
import mlx.nn as nn


class ContextStep(nn.Module):
    """One call of the model over a cache holding `context` tokens, restored
    afterwards so the next call is the same step. generated: the call reads
    generated tokens the way a loop checks guesses, so it runs under
    exact_rows (each token with one-token arithmetic)."""

    def __init__(self, model, cache, context: int, generated: bool = False, tokens=None, form=None):
        super().__init__()
        self.model = model
        self._cache = cache  # underscored: not a parameter, still reachable for the tracer
        self._context = context
        self._generated = generated
        self._tokens = tokens  # the conversation, [batch, context]: filled again for other batch sizes
        self._caches = {}      # batch size -> its filled cache, for calls with another number of requests
        # how the app calls its model and keeps a conversation (Conversation); None: mlx-lm's way.
        # With one, the cache is the conversation's live state (a dict the step holds and puts back
        # after every call) and tokens are the inputs of the app's own reading call, context long.
        object.__setattr__(self, "_form", form)

    def _filled(self, batch: int | None = None):
        """A conversation of this step's length, read the app's own way from
        how the app starts one; batch: that many requests' rows."""
        state = self._form.fresh()
        if self._context:
            fill = self._tokens if batch is None else [mx.repeat(a[:1], batch, axis=0) for a in self._tokens]
            mx.eval(_with_cache_work(self._form.call(self.model, state, fill), state))
            self._form.leave(self.model)
        return state

    def prepare(self, batches) -> None:
        """Fill the conversation for each other batch size calls will use (the
        same history in every request), before any call is recorded: several
        requests at once each need a cache of their own."""
        base = self._base()
        for batch in batches:
            if batch == base or batch in self._caches or self._tokens is None:
                continue
            if self._form is not None:
                self._caches[batch] = self._filled(batch)
                continue
            cache = _make_cache(self.model)
            if self._context:
                tokens = mx.repeat(self._tokens[:1], batch, axis=0)
                mx.eval(_with_cache_work(self.model(tokens, cache=cache), cache))
            self._caches[batch] = cache

    def _base(self):
        """How many requests' rows the conversation was first filled for."""
        if self._tokens is None:
            return None
        return (self._tokens[0] if self._form is not None else self._tokens).shape[0]

    def _cache_for(self, inputs):
        """The filled cache for this call's batch size (its first input's first
        dim), filled now when no call has used that size yet (a bundle's
        fresh-process check builds the step without the job's prepare())."""
        first = inputs[0] if inputs else None
        batch = first.shape[0] if isinstance(first, mx.array) and first.ndim else None
        if batch is not None and batch not in self._caches and self._tokens is not None \
                and batch != self._base():
            self.prepare([batch])
        return self._caches.get(batch, self._cache)

    def _call(self, inputs, cache):
        if self._form is not None:
            return self._form.call(self.model, cache, inputs, step=True)
        if not self._generated:
            return self.model(*inputs, cache=cache)
        from .exact_rows import generating
        with generating(self.model, self._context):
            return self.model(*inputs, cache=cache)

    def __call__(self, *inputs):
        # Copy fields together to preserve aliases between layers. A trim is
        # insufficient for recurrence or a sliding window that overwrote its
        # prefix. Array handles are isolated without eagerly copying buffers.
        cache = self._cache_for(inputs)
        if self._form is not None:
            # the live objects stay (the recorder and installed wrappers hold them by identity);
            # what they held goes back in after the call
            saved = _copy_cache(cache)
            try:
                return _with_cache_work(self._call(inputs, cache), cache)
            finally:
                _put_back(cache, saved)
                self._form.leave(self.model)
        snapshots = _copy_cache([vars(c) for c in cache])
        try:
            return _with_cache_work(self._call(inputs, cache), cache)
        finally:
            # A failure halfway through the layers must not leave the next
            # candidate starting at a different token position.
            for c, saved in zip(cache, snapshots):
                vars(c).clear()
                vars(c).update(saved)


    def sequence(self, inputs, steps: int, *, include_state: bool = False):
        """Advance the cache for `steps` calls with the same supplied tokens.

        This is controlled decode, not generated text: the input tokens are
        held fixed so both models do exactly the same work. Each invocation
        starts from an isolated copy of the saved prefix. Copy setup is part
        of the caller's sequence timing. Every output is evaluated, and all
        outputs are returned so correctness can cover the whole trajectory.
        """
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
            raise ValueError("sequence steps must be a positive integer")
        live = self._cache_for(inputs)
        cache = _copy_cache(live)
        outputs = []
        try:
            for _ in range(steps):
                out = _with_cache_work(self._call(inputs, cache), cache)
                from mlx.utils import tree_map
                out = tree_map(lambda a: mx.reshape(a, a.shape) if isinstance(a, mx.array) else a, out)
                mx.eval(out)
                outputs.append(out)
        finally:
            if self._form is not None:   # a model that keeps the conversation in itself: out of it again
                self._form.leave(self.model)
        if include_state:
            return {"outputs": outputs, "state": _cache_observation(cache)}
        return outputs

    def correctness(self, *inputs):
        """Observe one step and its resulting state without changing the prefix."""
        return self.sequence(inputs, 1, include_state=True)


def _cache_state(cache):
    return getattr(cache, "state", vars(cache))


def _held_state(value):
    """What one entry of a conversation's state holds: an object's own state
    (read through _cache_state, the boundary the recorder watches), each
    object of a list of them the same way, anything else as it is."""
    if isinstance(value, (list, tuple)):
        return [_held_state(item) for item in value]
    if hasattr(value, "__dict__") and not isinstance(value, (mx.array, nn.Module)):
        return _cache_state(value)
    return value


def _with_cache_work(outputs, cache):
    """Evaluating a cached step must also finish its state writes.

    MLX is lazy: a cache-only branch could otherwise disappear when reset
    discards it. Dependencies keep that work in the clock without an extra
    synchronization or changing the model's return structure.
    """
    # The cache's public state exposes live values, excluding unused capacity.
    # Its getter is also a traceable boundary for opaque cache updates.
    pending = [_held_state(v) for v in cache.values()] if isinstance(cache, dict) \
        else [_cache_state(c) for c in cache]
    seen, arrays = set(), []
    while pending:
        value = pending.pop()
        if id(value) in seen:
            continue
        seen.add(id(value))
        if isinstance(value, mx.array):
            arrays.append(value)
        elif isinstance(value, dict):
            pending.extend(value.values())
        elif isinstance(value, (tuple, list)):
            pending.extend(value)
        elif hasattr(value, "__dict__"):
            pending.append(vars(value))
    if not arrays:
        return outputs
    from mlx.utils import tree_map
    return tree_map(lambda a: mx.depends(a, arrays) if isinstance(a, mx.array) else a, outputs)


def _cache_observation(cache):
    """Use logical state, excluding unused KV allocation capacity when exposed.

    mlx-lm provides state/meta_state. Small custom caches without that protocol
    are checked conservatively through their instance fields instead.
    """
    def freeze(value):
        if isinstance(value, mx.array):
            result = mx.reshape(value, value.shape)
            mx.eval(result)
            return result
        if isinstance(value, dict):
            return {key: freeze(item) for key, item in value.items()}
        if isinstance(value, (tuple, list)):
            return type(value)(freeze(item) for item in value)
        if value is None or isinstance(value, (bool, int, float, str)):
            return value
        if hasattr(value, "__dict__"):
            return freeze(vars(value))
        raise TypeError(f"cache state cannot be checked: {type(value).__name__}")

    observations = []
    for item in ([cache] if isinstance(cache, dict) else cache):
        if isinstance(item, dict):   # a Conversation's state: every entry, as it is
            value = item
        elif hasattr(item, "state"):
            value = {"state": item.state, "meta_state": getattr(item, "meta_state", None),
                     "offset": getattr(item, "offset", None)}
        else:
            value = vars(item)
        observations.append(freeze(value))
    return observations


def correctness_call(model, inputs):
    """Include managed cache state only in correctness checks, never clocks."""
    from .inference import LibraryInference
    if isinstance(model, LibraryInference):
        return model.correctness(*inputs)
    managed = getattr(model, "model", None)
    if isinstance(managed, LibraryInference):
        return managed.correctness(*inputs)
    if isinstance(model, ContextStep):
        return model.correctness(*inputs)
    if isinstance(model, ContextSequence):
        return model.step.sequence(inputs, model.steps, include_state=True)
    return model(*inputs)


def sequence_observation(model, inputs, steps):
    """Save every step's result for correctness, including managed final state."""
    from .inference import LibraryInference
    if isinstance(model, LibraryInference):
        return model.correctness(*inputs)
    managed = getattr(model, "model", None)
    if isinstance(managed, LibraryInference):
        return managed.correctness(*inputs)
    if isinstance(model, ContextStep):
        return model.sequence(inputs, steps, include_state=True)
    if isinstance(managed, ContextStep):
        return managed.sequence(inputs, steps, include_state=True)
    if isinstance(model, ContextSequence):
        return model.step.sequence(inputs, steps, include_state=True)
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ValueError("sequence steps must be a positive integer")

    def snapshot(tree):
        if isinstance(tree, mx.array):
            result = mx.array(tree)
            mx.eval(result)
            return result
        if isinstance(tree, dict):
            return {key: snapshot(value) for key, value in tree.items()}
        if isinstance(tree, (list, tuple)):
            return type(tree)(snapshot(value) for value in tree)
        return copy.deepcopy(tree)

    return [snapshot(model(*inputs)) for _ in range(steps)]


def _copy_cache(cache):
    """Copy cache metadata and array handles without changing the live graph.

    MLX indexed writes update an array object's graph. New handles isolate
    these writes while sharing the immutable backing data until it changes.
    Seeding deepcopy's memo also preserves aliases between cache fields.
    Same-shape reshape creates a distinct handle without copying data and
    keeps these copies visible to the precision auditor.
    """
    memo, seen = {}, set()

    def arrays(value):
        if id(value) in seen:
            return
        seen.add(id(value))
        if isinstance(value, mx.array):
            memo[id(value)] = mx.reshape(value, value.shape)
        elif isinstance(value, dict):
            for item in value.values():
                arrays(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                arrays(item)
        elif hasattr(value, "__dict__"):
            arrays(vars(value))

    arrays(cache)
    return copy.deepcopy(cache, memo)


INSIDE = "<inside the model>"   # a Conversation state's entry for what the model keeps in itself


class Conversation:
    """How one app calls its model and where the model keeps a conversation,
    as the app's own calls showed while the job watched them: nothing here is
    a library's convention.

    arrays: the call's array parameters by name, in the order a workload
    gives them. options: its plain ones, as the app set them. carried:
    parameters handed an object the model changes in place. returned:
    parameter -> where in the call's result its next value is ([1]:
    result[1]). inside: where the model itself holds what changes between
    calls ((module path, name) pairs). seed: what the app handed each of
    those parameters on a request's first call, and what the model held then
    under INSIDE.

    A state is a dict of the same entries; call() makes the app's call with
    it and leaves it as the app would hold it for the next call."""

    _trace_internal = True   # the recorder does not walk this: the seed is not the running model's state

    def __init__(self, arrays, options=None, carried=(), returned=None, inside=(), seed=None,
                 step=None, step_options=None, follows=None):
        self.arrays, self.options = list(arrays), dict(options or {})
        # a call on a conversation already read (a reply step) may name other arrays and options
        # than the call that reads a prompt into a new one
        self.step = list(arrays if step is None else step)
        self.step_options = dict(self.options if step_options is None else step_options)
        # options of the reading call that follow its size: name -> (which array, which axis, a, b),
        # the option being a * that axis + b (MLX-VLM's language model is told how many tokens to read)
        self.follows = {name: tuple(rule) for name, rule in (follows or {}).items()}
        self.carried, self.returned = list(carried), {k: list(v) for k, v in (returned or {}).items()}
        self.inside = [tuple(place) for place in inside]
        self.seed = dict(seed or {})

    def fresh(self) -> dict:
        """A conversation as the app starts one."""
        return _copy_cache({name: self.seed.get(name) for name in (*self.carried, *self.returned,
                                                                  *([INSIDE] if self.inside else []))})

    def call(self, model, state: dict, inputs, step: bool = False):
        if self.inside:
            self.settle(model, state)
        held = {name: state[name] for name in (*self.carried, *self.returned)}
        names, options = (self.step, self.step_options) if step else (self.arrays, self.options)
        if not step and self.follows:
            options = {**options, **{name: a * inputs[j].shape[axis] + b
                                     for name, (j, axis, a, b) in self.follows.items()}}
        out = model(**dict(zip(names, inputs)), **options, **held)
        for name, path in self.returned.items():
            value = out
            for step in path:
                value = value[step] if isinstance(step, int) or isinstance(value, dict) else getattr(value, step)
            state[name] = value
        if self.inside:
            state[INSIDE] = {f"{path}|{name}": _inside(_module(model, path), name) for path, name in self.inside}
        return plain_result(out)

    def leave(self, model) -> None:
        """Take the conversation out of a model that keeps it in itself: the
        model as the app has it before a request. Every step does this after a
        call (the conversation stays with the step), so what the model holds
        when the job records it never depends on which call ran last."""
        if self.inside:
            self.settle(model, {INSIDE: self.seed.get(INSIDE) or {f"{path}|{name}": None for path, name in self.inside}})

    def settle(self, model, state: dict) -> None:
        """Put what the model keeps in itself where this state has it."""
        if not self.inside:
            return
        for key, value in (state.get(INSIDE) or {}).items():
            path, _, name = key.partition("|")
            setattr(_module(model, path), name, value)


def saved_read(tokens) -> dict:
    """What a conversation was read from, as arrays to save: mlx-lm's tokens,
    or each input of the app's own reading call (a Conversation's)."""
    return {"tokens": tokens} if isinstance(tokens, mx.array) else {f"read{k}": a for k, a in enumerate(tokens)}


def loaded_read(saved: dict):
    """saved_read's arrays as context_step takes them."""
    return saved["tokens"] if "tokens" in saved else [saved[f"read{k}"] for k in range(len(saved))]


def form_of(definition, model):
    """The Conversation a model file gives for its model (conversation(model)), or None."""
    made = getattr(definition, "conversation", None)
    return made(model) if callable(made) else None


def plain_result(value):
    """A result object's fields as a dict (a model that returns a dataclass):
    the job reads and compares the arrays held in lists, tuples and dicts,
    and would see none in the object."""
    import dataclasses
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {field.name: plain_result(getattr(value, field.name)) for field in dataclasses.fields(value)}
    if isinstance(value, dict):
        return {key: plain_result(item) for key, item in value.items()}
    if type(value) in (list, tuple):
        return type(value)(plain_result(item) for item in value)
    return value


def _module(model, path: str):
    """The module a model holds at `path`: the model's own one where a kernel
    wrapper is installed there or above it (the wrapper runs in its place, but
    what the module keeps in itself is the module's, and its own code reads it)."""
    from .swap import ReplayWrapper, resolve_value
    node = resolve_value(model, path) if path else model
    while issubclass(type(node), ReplayWrapper):
        node = node["wrapped"]
    return node


def _inside(module, name):
    return module[name] if name in module else getattr(module, name, None)


def _put_back(now, was):
    """was's contents in now's own objects: an object, a list or a dict that
    was there before keeps its identity (the recorder and installed wrappers
    hold it) and gets back what it held. Returns what belongs in its place."""
    if now is was or type(now) is not type(was) or isinstance(was, (mx.array, nn.Module, bool, int, float, str)) \
            or was is None:
        return was
    if isinstance(was, list):
        now[:] = [_put_back(a, b) for a, b in zip(now, was)] if len(now) == len(was) else was
        return now
    if isinstance(was, dict):
        kept = {k: _put_back(now[k], v) if k in now else v for k, v in was.items()}
        now.clear()
        now.update(kept)
        return now
    if isinstance(was, tuple) or not hasattr(was, "__dict__"):
        return was
    kept = {k: _put_back(vars(now)[k], v) if k in vars(now) else v for k, v in vars(was).items()}
    vars(now).clear()
    vars(now).update(kept)
    return now


class ContextSequence(nn.Module):
    """An advancing decode workload with a repeatable starting prefix."""

    def __init__(self, step, steps, *, include_state=False):
        super().__init__()
        self.step = step
        self.steps = steps
        self._include_state = include_state

    def __call__(self, *inputs):
        return self.step.sequence(inputs, self.steps, include_state=self._include_state)


class PlainStep(nn.Module):
    """A workload without a conversation in a job that also has one: one
    call of the same model, from no cache. The model is the child named
    model, as under a ContextStep, so a kernel installed for either workload
    is at the same path and serves both."""

    def __init__(self, model, form=None):
        super().__init__()
        self.model = model
        # an app that keeps a conversation its own way (Conversation): each call starts from
        # one as the app starts it, in the same live objects, put back after the call
        object.__setattr__(self, "_form", form)
        if form is not None:
            self._cache = form.fresh()

    def __call__(self, *inputs):
        if self._form is None:
            return self.model(*inputs)
        cache = self._cache
        saved = _copy_cache(cache)
        try:
            return _with_cache_work(self._form.call(self.model, cache, inputs), cache)
        finally:
            _put_back(cache, saved)
            self._form.leave(self.model)


def step_for(step, conversation: bool):
    """The step a workload calls: the job's own for the conversation workload
    (a ContextStep holding the conversation, mlx-lm's generation after it, or
    the model file's run() handed it), and for any other the same kind of
    step on the same model with no conversation: a PlainStep, mlx-lm's
    generation reading the prompt to its first token, run() handed the prompt
    alone. A stateful one is made once per step, so its cache is the same
    object on every call (the recorder and the graph wrappers key on it)."""
    if conversation:
        return step
    if isinstance(step, ContextStep):
        form = vars(step).get("_form")
        if form is None:
            return PlainStep(step.model)
        sibling = vars(step).get("_without_history")   # made once: its live conversation objects are the recorder's
        if sibling is None:
            sibling = PlainStep(step.model, form)
            object.__setattr__(step, "_without_history", sibling)
        return sibling
    from .inference import AppRun, LibraryInference
    if not isinstance(step, (LibraryInference, AppRun)):
        return step
    sibling = vars(step).get("_without_history")
    if sibling is None:
        sibling = (LibraryInference(step.model, steps=1) if isinstance(step, LibraryInference)
                   else AppRun(step.model, step._run))
        object.__setattr__(step, "_without_history", sibling)
    return sibling


def _make_cache(model):
    """The cache the model's own way: mlx-lm's rule, make_cache() when the
    model defines it, else its default cache, one per layer."""
    if callable(getattr(model, "make_cache", None)):
        return model.make_cache()
    try:
        from mlx_lm.models.cache import make_prompt_cache
        return make_prompt_cache(model)
    except (ImportError, AttributeError, TypeError):
        raise TypeError("a workload with a context needs a model that defines make_cache() or "
                        "an mlx_lm model; for any other kind of state, wrap the step in build()")


def context_step(model, context: int, tokens, warm, generated: bool = False, form=None) -> ContextStep:
    """Build the model's cache from a prefix, then exercise a repeatable call.
    form (a Conversation): the app keeps the conversation its own way; tokens
    are then the inputs of its reading call at `context` tokens, a list.

    Reset restores tensors, positions and allocation state together. Empty
    cache allocation and later growth therefore remain part of the workload.
    """
    if form is not None:
        if generated:
            raise TypeError("a call that reads generated tokens is mlx-lm's loop's: not with a conversation "
                            "the app keeps its own way")
        step = ContextStep(model, None, context, False, tokens=list(tokens), form=form)
        step._cache = step._filled()
        mx.eval(step(*warm))
        return step
    cache = _make_cache(model)
    if any(not hasattr(c, "__dict__") for c in cache):
        raise TypeError("this model's cache cannot be restored; provide a cache with Python "
                        "state fields")
    if context:
        mx.eval(_with_cache_work(model(tokens, cache=cache), cache))
    step = ContextStep(model, cache, context, generated, tokens=tokens)
    mx.eval(step(*warm))
    return step
