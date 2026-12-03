# backcountry

backcountry makes MLX models faster on Apple Silicon without changing their
answers: an AI proposes Metal kernels and faster loops, and a harness keeps only
the ones it has verified to give the same outputs, faster.

`pip install backcountry` from PyPI installs the public part,
[backcountry-loader](https://github.com/shivamg05/backcountry-loader) (Apache
2.0), which is everything an app needs to run a result: mark one function with
`@backcountry.tune`.

The optimizer that makes the results (`backcountry init`, `check`, `start`) is
licensed separately. To try it on your app or model, write to
[sgarg.ma@gmail.com](mailto:sgarg.ma@gmail.com).
