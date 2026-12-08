"""``var_scope``: a ContextVar set for the length of a ``with`` block.

A leaf module: it imports nothing from ``orthonym``.
"""

from contextlib import contextmanager


@contextmanager
def var_scope(var, value):
    """Set ``var`` to ``value`` inside the ``with`` block and give it back its earlier value after
    the block, however the block ends."""
    token = var.set(value)
    try:
        yield
    finally:
        var.reset(token)
