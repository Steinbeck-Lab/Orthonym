"""The enclosing marks of a name below the PIN label, set to the nesting level the recommendations give them.

 (the Blue Book) nesting order ``{[({})]}``: the level of a counted mark is one more than the highest
level among its counted descendants; the parentheses of added indicated hydrogen and the brackets of fusion, spiro,
ring-assembly and von Baeyer descriptors are not counted /.2,:7465,:7469); consecutive marks of one
level take the next level,:7509). The PIN tier already declines a name that breaks this
(``validation.spelling.checks_marks.enclosing_marks_check``); a name below the PIN was never read by that check, and
many producers compute the level of their own marks, so ~0.2% of the best-effort names shipped with a mark of the wrong
level: '(4-(benzylcarbamoyl)-3-fluorophenyl)...', deep coenzyme-A thioester names with '(' at level 8, '{...}' around a
group whose only inner brackets are a spiro descriptor.

:func:`renest_marks` changes the opening and closing character of each substituent enclosure whose mark is not the
mark of its level, by the same level rule as the check, and nothing else: no token, no locant, no other character.
:func:`renested_row` ships the result only when the check then passes and OPSIN reads the new name to the same
structure as the name it replaces; the label never changes. Anything else: the row as it was.
"""
from __future__ import annotations

import contextvars
from typing import Dict, Optional

#: set while a tiered naming runs (``spelling_offer.name_tiered_with_offer``): its final row is renested
#: (:func:`renested_row`), never the ``name`` calls inside it, whose names its PIN checks still read as built
TIERED_NAMING: contextvars.ContextVar = contextvars.ContextVar("orthonym_tiered_naming", default=False)

_CYCLE = ['(', '[', '{']
_CLOSE = {'(': ')', '[': ']', '{': '}'}


def renest_marks(name: str) -> Optional[str]:
    """``name`` with every substituent enclosure in the mark of its nesting level, or None when nothing changes or the
    name cannot be read lexically (unpaired marks, primes or superscripts written another way)."""
    from ..validation.spelling.lexer import UnbalancedMarksError, enclosures, normalise
    if not name or normalise(name) != name:
        return None
    try:
        encs = enclosures(name)
    except UnbalancedMarksError:
        return None
    level: Dict[int, int] = {}

    def counted_kids(e):
        out = []
        for c in e.children:
            out.extend([c] if c.counted else counted_kids(c))
        return out

    def new_typ(e) -> str:
        return _CYCLE[(lvl(e) - 1) % 3] if e.kind == 'subst' else e.typ

    def lvl(e) -> int:
        if id(e) not in level:
            ks = counted_kids(e)
            v = 1 + max((lvl(k) for k in ks), default=0)
            if e.kind == 'subst':
                first = [k for k in ks if k.start == e.start + 1]
                if first and new_typ(first[0]) == _CYCLE[(v - 1) % 3]:
                    v += 1
            level[id(e)] = v
        return level[id(e)]

    chars = list(name)
    for e in encs:
        if e.kind == 'subst':
            t = new_typ(e)
            chars[e.start], chars[e.end] = t, _CLOSE[t]
    out = ''.join(chars)
    return out if out != name else None


def renested_row(row: dict) -> dict:
    """``row`` with its name in the marks of their levels (:func:`renest_marks`) when the row is below the PIN label,
    its name breaks the nesting order, the new name passes the check and OPSIN reads it to the structure it reads the
    old name to; else ``row`` unchanged. Never raises."""
    try:
        name = row.get('name')
        if not name or row.get('tier') in ('abstain', 'pin_verified', 'TIMEOUT'):
            return row
        from ..errors import is_failure_name
        from ..validation.spelling.checks_marks import enclosing_marks_check
        if is_failure_name(name):
            return row
        failure = enclosing_marks_check(None, name)
        if failure is None or failure.rule != 'P-16.5.4':
            return row
        new = renest_marks(name)
        if new is None or enclosing_marks_check(None, new) is not None:
            return row
        from ..namer import _validity_gate_name_to_smiles
        old_read = _validity_gate_name_to_smiles(name)
        if old_read is None or _validity_gate_name_to_smiles(new) != old_read:
            return row
        out = dict(row)
        out['name'] = new
        if isinstance(out.get('spelling_failures'), list):     # the nesting failure was the old name's
            out['spelling_failures'] = [f for f in out['spelling_failures']
                                        if not (isinstance(f, dict) and f.get('rule') == 'P-16.5.4')]
        return out
    except Exception:  # noqa: BLE001 -- the marks step must never break a naming: the row stands
        return row


def renested_name(name):
    """The caller's own ``name`` result in the marks of their levels (the string API: ``name_compound``,
    ``Orthonym.name``); unchanged inside a tiered naming (:data:`TIERED_NAMING`) and for anything not a str. A name
    that fails the nesting check carries no PIN label (the PIN tier declines it), so it is treated as one below it."""
    if not isinstance(name, str) or TIERED_NAMING.get():
        return name
    return renested_row({'name': name, 'tier': 'systematic_verified'})['name']
