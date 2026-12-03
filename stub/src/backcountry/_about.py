"""What `pip install backcountry` from PyPI gives: the loader, and this note. The optimizer
itself (the `backcountry` command that makes an app faster) is installed from its own index."""

ABOUT = """backcountry makes MLX models faster on Apple Silicon without changing their answers:
an AI proposes Metal kernels and faster loops, and a harness keeps only the ones it has
verified to give the same outputs, faster.

This install is the public part: backcountry-loader, which lets an app run a result
(mark one function with @backcountry.tune). It is free, under Apache 2.0:
  https://github.com/shivamg05/backcountry-loader

The optimizer that makes the results (backcountry init, check, start) is licensed
separately. To try it on your app or model, write to sgarg.ma@gmail.com
"""


def main() -> int:
    print(ABOUT)
    return 0
