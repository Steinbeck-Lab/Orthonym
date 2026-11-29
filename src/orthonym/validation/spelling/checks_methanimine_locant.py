"""An N-substituted methanimine name that leaves its one carbon prefix without the locant 1 is no PIN.

 "Citation of locants" (the Blue Book): if any locant is essential, all are cited. The book's PINs of
N-substituted aldimines cite the carbon locant: 'N,1-bis(4-chlorophenyl)methanimine (PIN)' (:26524), '(1E)-1-[...]-N-
[...]methanimine (PIN)' (:50452). A carbon that carries two prefixes has no other position to number:
'(Z)-N-hydroxy(4-chlorophenyl)(phenyl)methanimine (PIN)' (:47666). So 'N-ethyl(furan-2-yl)methanimine' (PIN
'N-ethyl-1-(furan-2-yl)methanimine') is a correct name that is not the PIN.

Read: a one-word name on 'methanimine' with a prefix on N and exactly one top-level prefix without a locant
(multiplier one), and an acyclic C(H)=N carbon in the structure.
"""
from __future__ import annotations

import re

from rdkit import Chem

from ..pin_spelling import SpellingFailure, register
from .models import P10, read_units

#: the methanimine carbon keeps a hydrogen ('(diphenyl)methanimine' is read as one prefix but fills the carbon)
_ALDIMINE = Chem.MolFromSmarts('[CX3H1;!R]=[#7]')


@register('P-14.3.3')
def methanimine_locant_check(mol, name):
    """A failure when ``name`` cites an N locant on methanimine and leaves its single carbon prefix unlocanted."""
    if not name or P10.search(name):
        return None
    name = re.sub(r"\s+N-oxide$", "", name.strip())         # the amine oxide word ('N-chloromethanimine N-oxide (PIN)')
    if ' ' in name or "N'" in name:
        return None
    if mol is None or not mol.HasSubstructMatch(_ALDIMINE):
        return None
    parsed = read_units(name)
    if parsed is None:
        return None
    tops = [p for p in parsed[2] if p.unit.encl is None]
    if len(tops) != 1 or tops[0].parent != 'methanimine' or tops[0].endings:
        return None
    prefixes = tops[0].prefixes
    if not any('N' in (x.locs or ()) for x in prefixes):
        return None
    bare = [x for x in prefixes if not x.locs]
    if len(bare) != 1 or bare[0].mult != 1:
        return None
    return SpellingFailure('P-14.3.3', "an N locant is cited, so the carbon prefix of methanimine takes its locant 1")
