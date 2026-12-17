"""The strict linked writer switched off.

Since lane lsox the PIN tier's promotion re-run builds a ring group joined to its parent through an acyclic N or S with
``assembly.strict_ring_prefix.strict_linked_branch_name``, so '2-{[(1,2-dihydropyridazin-4-yl)methyl](methyl)amino}
ethan-1-ol' is pin_verified. With the writer off the same group is a breadth piece again, by construction: the molecule
keeps its name and falls below the PIN. Tests that need 'a name only a breadth producer built' use it that way, so the
witness does not move when a strict producer learns its group. The process memo is cleared on entry and on exit: a
value computed with the writer off must not reach another test.
"""
import contextlib


@contextlib.contextmanager
def linked_writer_off():
    from orthonym.assembly import memo, strict_ring_prefix
    original = strict_ring_prefix.strict_linked_branch_name
    strict_ring_prefix.strict_linked_branch_name = lambda *args, **kwargs: None
    memo.clear_process_cache()
    try:
        yield
    finally:
        strict_ring_prefix.strict_linked_branch_name = original
        memo.clear_process_cache()
