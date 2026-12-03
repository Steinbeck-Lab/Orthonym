"""Spelling check of a 'formamide' parent whose carbon carries a prefix (registered with
:func:`orthonym.validation.pin_spelling.register`).

The one-carbon amide keeps its retained name 'formamide' with substituents on its nitrogen only ('N-methylformamide');
a group on its carbon makes it the amide of another acid. "The suffix 'carboxamide' is always used to name amides with
the -CO-NH2 group attached to a ring, ring system, or to a heteroacyclic parent" (amides, the Blue Book):
'piperidine-1-carboxamide (PIN)', 'hydrazinecarboxamide (PIN)'. So '1-(piperidin-1-yl)formamide' and
'1-(8-fluoro-1,3,4,5-tetrahydro-2H-pyrido[4,3-b]indol-2-yl)formamide' are names of the right molecule that are not the
PIN. The engine's own retained-name writer keeps 'formamide' to names with italic-N prefixes only
(``assembly.composition_primitives.retained_amide_word``); this check reads the shipped name, so a writer that
assembles the parent and its prefixes apart is held to the same rule. Label only: the name is unchanged.
"""
from __future__ import annotations

from typing import Optional

from ..pin_spelling import SpellingFailure, register
from .units import parse_name


@register("P-66.1.1.1.1.3")
def formamide_carbon_prefix_check(mol, name) -> Optional[SpellingFailure]:
    """A prefix with a numeric locant (a group on the carbon) on the parent 'formamide'."""
    try:
        _s, _encs, ps = parse_name(name)
    except Exception:  # noqa: BLE001 -- a name the reader cannot read is not decided here
        return None
    for p in ps:
        if p.unit.encl is not None or (p.parent or "") != "formamide":
            continue
        if any(any(loc[:1].isdigit() for loc in pr.locs) for pr in p.prefixes):
            return SpellingFailure("P-66.1.1.1.1.3", "a group on the carbon of 'formamide': the amide of a ring or "
                                                     "a heteroacyclic parent takes the suffix 'carboxamide'")
    return None
