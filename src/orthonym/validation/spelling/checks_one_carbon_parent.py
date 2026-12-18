"""Spelling check of the locant '1' on a one-carbon amine parent (registered with
:func:`orthonym.validation.pin_spelling.register`).

USER ruling 2026-12-18: a group on the carbon of 'methanamine', 'methanaminium', 'methanimine' or 'methaniminium'
always cites the locant '1', also when the nitrogen is fully substituted. (the Blue Book):
"Numerical locants, including '1' in the case of amines derived from mononuclear parent hydrides, are used to denote
substitution on atoms of the parent hydride and 'N' locants for substitution on the nitrogen atom for amines named by
method (1)"; '1,1-dimethyl-N-phenylsilanimine (PIN)'; '1-hydrazinylmethanamine (PIN)';
'N,1-bis(4-chlorophenyl)methanimine (PIN)'. The book examples that omit it ('cyano-N,N-dimethylmethanamine
N-oxide (PIN)'; '(Z)-N-hydroxy(4-chlorophenyl)(phenyl)methanimine (PIN)') are overruled.

The check reads the structure and the name text only, and decides only when the name and the structure agree on one
parent; it abstains otherwise. It holds the same rule as ``assembly.locant_omission.mononuclear_parent_locant_required``,
so a writer that does not ask that function is caught here. The registry id stays the omission licence it
decides: it never omits this locant.
"""
from __future__ import annotations

import re
from typing import List, Optional, Tuple

from ..pin_spelling import SpellingFailure, register
from .units import parse_name

_PARENT = re.compile(r"methan(?:amin|imin)(?:e|ium)")


def _candidates(mol) -> List[Tuple[int, int]]:
    """(carbon, nitrogen) pairs of a one-carbon chain bonded to an acyclic nitrogen of an amine,
    imine or their cations: the carbon is in no ring and has no acyclic carbon neighbour (that
    carbon would lengthen the chain), the nitrogen is in no ring and not aromatic, and the carbon
    holds no oxo group (an amide)."""
    out = []
    for c in mol.GetAtoms():
        if c.GetSymbol() != "C" or c.IsInRing():
            continue
        if any(n.GetSymbol() == "C" and not n.IsInRing() for n in c.GetNeighbors()):
            continue
        if any(b.GetBondTypeAsDouble() == 2 and b.GetOtherAtom(c).GetSymbol() == "O"
               for b in c.GetBonds()):
            continue
        for n in c.GetNeighbors():
            if n.GetSymbol() == "N" and not n.IsInRing() and not n.GetIsAromatic():
                out.append((c.GetIdx(), n.GetIdx()))
    return out


def _carbon_groups(mol, c_idx: int, n_idx: int) -> int:
    """The number of groups the carbon carries apart from the nitrogen."""
    return sum(1 for x in mol.GetAtomWithIdx(c_idx).GetNeighbors()
               if x.GetIdx() != n_idx and x.GetAtomicNum() > 1)


@register("P-14.3.4.4")
def one_carbon_amine_locant_check(mol, name) -> Optional[SpellingFailure]:
    """The locant '1' of a group on the carbon of 'methanamine', 'methanaminium', 'methanimine' or
    'methaniminium' is cited (see the module text)."""
    try:
        _s, _encs, ps = parse_name(name)
    except Exception:  # noqa: BLE001 -- a name the reader cannot read is not decided here
        return None
    units = [p for p in ps if p.unit.encl is None and _PARENT.fullmatch(p.parent or "")]
    if len(units) != 1 or {"multiplicative", "isotope_or_other"} & set(units[0].notes):
        return None
    unit = units[0]
    # the groups cited on the carbon: a prefix locant that is not an element locant, or none at all
    c_groups = 0
    cites_one = False
    for pr in unit.prefixes:
        numeric = [loc for loc in pr.locs if not loc[:1].isalpha()]
        if pr.locs and not numeric:
            continue                            # cited on the nitrogen only
        c_groups += len(numeric) if numeric else pr.mult
        cites_one = cites_one or "1" in numeric
    if c_groups == 0:
        return None
    if not any(_carbon_groups(mol, c_idx, n_idx) == c_groups for c_idx, n_idx in _candidates(mol)):
        return None
    if not cites_one:
        return SpellingFailure("P-14.3.4.4", f"the locant '1' of the group on the carbon of '{unit.parent}' "
                                               f"is omitted")
    return None
