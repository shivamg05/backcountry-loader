# backcountry-loader

The loader for backcountry results. A result is a folder of verified faster code
for one MLX app on Apple Silicon (Metal kernels and, where found, a faster
version of the function), stored beside the app in `backcountry-results/`.

    pip install backcountry-loader

Mark the function your app calls for one request:

```python
import backcountry

@backcountry.tune
def reply(message, max_tokens=256):
    ...
```

With no result beside the file, the function runs exactly as written. With one,
its first call installs it and says so once:

```
backcountry: reply runs with N optimized layers from backcountry-results/reply; its kernels run at ...
```

`BACKCOUNTRY_OFF=1` runs the app untouched, to compare. A result was checked to
give the same outputs as the original function, and loads only under the MLX
version it was made with.

Also here: `backcountry.apply(model)` to patch a model you hold yourself, and
`backcountry.compare` to time a result against the original.

Results are made by backcountry, the optimizer, a separate commercial package
(sgarg.ma@gmail.com). This package needs nothing else at run time and is
licensed under Apache 2.0.
