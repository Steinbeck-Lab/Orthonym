"""Spelling check for two identical single rings other than benzene: the parent is the ring with more prefixes, then
the one with the lower locant set (registered with :func:`orthonym.validation.pin_spelling.register`).

The book's criteria related to number and location of substituent groups (the Blue Book) take as the parent the
ring "that has the maximum number of substituents cited as prefixes" (the Blue Book), then the one "that has the
lower locant or set of locants for substituents cited as prefixes" (the Blue Book). :mod:`.checks_twin_ring_parent`
reads two benzene rings; this module reads the other single rings whose numbering the name reader knows (the retained
and Hantzsch-Widman monocycles of :data:`.models.RINGS`, and saturated carbocycles such as 'cyclohexane'), so
'4-methyl-2-[2-methyl-4-(3-methylfuran-2-yl)but-1-en-1-yl]furan' (locant set {2,4}) is no PIN where the other furan
gives {2,3}.

A ring's locants are those of its own numbering (the Blue Book): "The locant '1' is given to a heteroatom that
occurs first in the seniority sequence ... The numbering is then chosen to give lowest locants to heteroatoms considered
as a set" (:data:`.models._SENIOR`); then the substituents. A ring atom with a nonstandard bonding number ('1λ4-thiane')
makes its ring the senior one before these criteria are reached (the Blue Book), so such a molecule is not read.

Read only for a narrow shape, as the benzene check: the molecule has exactly two rings, both isolated, identical and
not bonded to each other, no group that a suffix would express, no charge, isotope or second fragment; the name is one
word on a bare ring parent of that ring. PASS when the name's parent is the ring the two criteria choose, a FAIL when it
is the other, and ABSTAIN when the two rings tie on both criteria (the book's later criteria are not judged here, so a
name chosen by them is not certified by this check either).
"""
from __future__ import annotations

from rdkit import Chem

from ..pin_spelling import ABSTAIN, PASS, SpellingFailure, register
from .checks_twin_ring_parent import _NITRO, _SUFFIXABLE
from .models import P10, RINGS, STEMS, _SENIOR, read_units

_BENZENE = Chem.MolFromSmarts('c1ccccc1')
#: the standard bonding number of a ring atom; a ring atom with another one is not read
_STANDARD_VALENCE = {'C': 4, 'N': 3, 'O': 2, 'S': 2, 'Se': 2, 'Te': 2, 'P': 3, 'As': 3, 'Si': 4, 'B': 3}


def _cycle(mol, ring):
    return next(list(r) for r in mol.GetRingInfo().AtomRings() if set(r) == ring)


def _ring_key(mol, ring) -> str:
    """The ring alone (atoms, bonds, aromaticity), for 'identical'."""
    return Chem.MolFragmentToSmiles(mol, atomsToUse=sorted(ring), canonical=True, isomericSmiles=False)


def _count_and_locants(mol, ring) -> tuple:
    """(number of prefixes, lowest locant set of the prefixes) of the ring under its own numbering."""
    cycle = _cycle(mol, ring)
    n = len(cycle)
    counts = [sum(1 for nb in mol.GetAtomWithIdx(i).GetNeighbors() if nb.GetIdx() not in ring and nb.GetAtomicNum() > 1)
              for i in cycle]
    elems = [mol.GetAtomWithIdx(i).GetSymbol() for i in cycle]
    senior = next((el for el in _SENIOR if el in elems), None)
    best = None
    for start in range(n):
        if senior is not None and elems[start] != senior:
            continue                    # locant 1 to the senior heteroatom
        for step in (1, -1):
            order = [(start + step * k) % n for k in range(n)]
            hetero = sorted(k + 1 for k, pos in enumerate(order) if elems[pos] != 'C')
            by_seniority = tuple(tuple(k + 1 for k, pos in enumerate(order) if elems[pos] == el)
                                 for el in _SENIOR if el in elems)
            locs = tuple(sorted(k + 1 for k, pos in enumerate(order) for _ in range(counts[pos])))
            key = (hetero, by_seniority, locs)
            if best is None or key < best:
                best = key
    return sum(counts), best[2]


def _name_parent(name, size, hetero):
    """(prefix count, locant set) of the top-level unit when it is a bare parent of the twin ring, else None."""
    parsed = read_units(name)
    if parsed is None:
        return None
    tops = [p for p in parsed[2] if p.unit.encl is None]
    if len(tops) != 1:
        return None
    top = tops[0]
    if top.endings or top.hydro or top.repl or top.ih or top.multiplied:
        return None
    par = top.parent or ''
    if par.startswith('cyclo') and par.endswith('ane'):
        n, het = STEMS.get(par[len('cyclo'):-len('ane')]), {}
    else:
        full = (','.join(top.parent_locs) + '-' + par) if top.parent_locs else par
        key = next((k for k in (full, full[:-1]) if k in RINGS), None)    # '1,3-dioxolane' -> '1,3-dioxolan'
        if key is None:
            return None
        n, het, _mancude = RINGS[key]
    if n != size or sorted(het.values()) != hetero:
        return None
    count, locs = 0, []
    for x in top.prefixes:
        if any(not loc.isdigit() for loc in x.locs):
            return None
        count += max(len(x.locs), x.mult)
        locs += [int(loc) for loc in x.locs]
    if count == 1 and not locs and not hetero:
        locs = [1]                      # one prefix on a carbocycle takes no locant ('cyclohexylcyclohexane')
    if len(locs) != count:
        return None
    return count, tuple(sorted(locs))


@register('P-45.2')
def twin_monocycle_parent_check(mol, name):
    """Of two identical single rings other than benzene, the name's parent has the most prefixes, then the lowest
    locant set."""
    if mol is None or not name or ' ' in name.strip() or "'" in name or P10.search(name):
        return None
    nitro = {i for m in mol.GetSubstructMatches(_NITRO) for i in m}
    if len(Chem.GetMolFrags(mol)) != 1 or any((a.GetFormalCharge() and a.GetIdx() not in nitro)
                                              or a.GetNumRadicalElectrons() or a.GetIsotope() for a in mol.GetAtoms()):
        return None
    rings = [set(r) for r in mol.GetRingInfo().AtomRings()]
    if len(rings) != 2 or rings[0] & rings[1] or mol.HasSubstructMatch(_SUFFIXABLE):
        return None
    if any(mol.GetAtomWithIdx(i).GetTotalValence() != _STANDARD_VALENCE.get(mol.GetAtomWithIdx(i).GetSymbol())
           for r in rings for i in r):
        return None                     # a nonstandard bonding number ('1λ4-thiane') or an atom the check does not know
    if any(mol.GetBondBetweenAtoms(i, j) for i in rings[0] for j in rings[1]):
        return None                     # a ring assembly
    if _ring_key(mol, rings[0]) != _ring_key(mol, rings[1]):
        return None
    if any(set(m) == rings[0] for m in mol.GetSubstructMatches(_BENZENE)):
        return None                     # two benzene rings: checks_twin_ring_parent
    hetero = sorted(mol.GetAtomWithIdx(i).GetSymbol() for i in rings[0] if mol.GetAtomWithIdx(i).GetSymbol() != 'C')
    read = _name_parent(name, len(rings[0]), hetero)
    if read is None:
        return None
    count, locs = read
    (n0, s0), (n1, s1) = (_count_and_locants(mol, r) for r in rings)
    if n0 != n1:
        if count == min(n0, n1):
            return SpellingFailure('P-45.2.1', f"the parent ring carries {count} prefixes, the other identical ring "
                                               f"{max(n0, n1)}: the ring with more prefixes is the parent")
        return PASS if count == max(n0, n1) else None
    if count != n0 or locs not in (s0, s1):
        return None
    if s0 == s1:
        ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=False))
        if sorted(ranks[i] for i in rings[0]) == sorted(ranks[i] for i in rings[1]):
            return None                 # the two rings are equivalent: either gives the same name
        return ABSTAIN
    if locs == max(s0, s1):
        return SpellingFailure('P-45.2.2', f"the parent ring has the locant set {','.join(map(str, locs))}, the other "
                                           f"identical ring {','.join(map(str, min(s0, s1)))}: the lower set is the "
                                           f"parent")
    return PASS
