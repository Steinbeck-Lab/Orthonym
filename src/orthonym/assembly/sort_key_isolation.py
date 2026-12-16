"""A chain tie-break sort key named in the PIN tier's promotion re-run leaves no piece record behind.

``perception.chains.find_principal_chain`` orders the substituents of tied chains by their names ("Criteria related
to alphanumerical order of names", the Blue Book). In the PIN tier's promotion re-run (``memo.pin_promotion_var``)
the plain ``name_substituent`` call of that key can reach ``strict_ring_prefix.pin_tier_ring_prefix`` for a fragment
cut at the tie-break's boundary ([CH2-C(=O)] of an acyl on a ring nitrogen), whose breadth name ('2-oxoethyl') was then
recorded (``metrics.provenance.record_breadth_promotion``). The label rule looks for a breadth piece's text in the final
name, so 'N-[2-(2-methylpiperidin-1-yl)-2-oxoethyl]acetamide', every piece of which a strict producer built, was
labelled pin_unverified (and its PIN declined) only because the sort key ran; '...2-oxo-2-(2-phenylpiperidin-1-yl)
ethyl...' kept its PIN because the text is interleaved there.

The sort key is the plain call, run in the sort-key scope (``metrics.provenance._SORT_KEY``): there the breadth and
strict piece records, which decide only the label, are not written. Everything else is as before (the memo, the
fragment cache, the budgets), so the key, the chain chosen and every name are unchanged. A value built there from such
a piece is kept only marked (the naming outside the sort key computes it again and writes the records) or not at all
(``memo.cache_or_compute`` and the other stores), so the real naming never takes a piece without its record. The
ordering namer of the numbering tie-breaks (``substituent_enumerator.name_substituent_for_ordering``) names its sort
keys in the same scope.
"""
import contextlib


@contextlib.contextmanager
def sort_key_scope():
    """The body names a prefix only to order by it: in the PIN promotion re-run it runs in the sort-key scope and leaves
    no piece record (module docstring); elsewhere nothing changes."""
    from ..metrics.provenance import _SORT_KEY
    from .memo import pin_promotion_var
    if not pin_promotion_var.get() or _SORT_KEY.get():
        yield
        return
    token = _SORT_KEY.set(True)
    try:
        yield
    finally:
        _SORT_KEY.reset(token)


def p45_sort_key_name(mol, frag_atoms, attach_idx):
    """``substituent_enumerator.name_substituent(mol, frag_atoms, attach_idx)`` for a chain tie-break sort key, in the
    sort-key scope (:func:`sort_key_scope`)."""
    from .substituent_enumerator import name_substituent
    with sort_key_scope():
        return name_substituent(mol, frag_atoms, attach_idx)
