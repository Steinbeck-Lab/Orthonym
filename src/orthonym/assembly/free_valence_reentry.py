"""The substituent groups whose plain '-yl' reading the free-valence gate is taking right now.

``substituent_enumerator._ylidene_from_substituent_name`` builds the '-ylidene' of a decorated group from the group's
own '-yl' name (the free-valence ending is a suffix on the group's parent hydride), and asks the fragment
namer for that name while the namer must not apply the gate to the same group again: it would ask again, without
end. The mark used to be one flag for the thread, so every group named inside that reading was named without the
gate too: the =CH2 of a methylideneamino group inside the group got 'methyl', and the carbene of
CC(=[W])C=C(N)N=C was built as '[4-amino-4-(methylamino)but-3-en-2-ylidene]tungsten', a different compound that the
read-back refused, so the molecule had no name. The mark now names the fragment (the molecule object, its atoms and
its attachment atom): only that fragment is read as '-yl', and a group nested in it keeps the gate.
"""
import threading
from contextlib import contextmanager

_GATE_REENTRY = threading.local()


def _key(mol, frag_atoms, attach_idx) -> tuple:
    return (id(mol), frozenset(int(i) for i in frag_atoms), attach_idx)


def _gate_is_reentrant() -> tuple:
    """The fragments being read as '-yl', outermost first; empty (false) when none. The naming memo keys hold it, so
    a stored answer is reused only under the same marks."""
    return getattr(_GATE_REENTRY, "active", ())


def gate_active_for(mol, frag_atoms, attach_idx) -> bool:
    """True while an outer frame reads this very fragment as '-yl'."""
    return _key(mol, frag_atoms, attach_idx) in _gate_is_reentrant()


#: More nested '-yl' readings than any group has (measured depth 2): a path that re-asks the same fragment on a copy
#: of the molecule (a new object, so a new key) stops here instead of recursing until the interpreter's limit.
MAX_MARKS = 16


def marks_exhausted() -> bool:
    """True when the nested '-yl' readings have reached :data:`MAX_MARKS`; the gate then fails closed."""
    return len(_gate_is_reentrant()) >= MAX_MARKS


@contextmanager
def reading_as_yl(mol, frag_atoms, attach_idx):
    """Mark the fragment as read as '-yl' for the block (a molecule object on the stack keeps its id unique)."""
    before = _gate_is_reentrant()
    _GATE_REENTRY.active = before + (_key(mol, frag_atoms, attach_idx),)
    try:
        yield
    finally:
        _GATE_REENTRY.active = before
