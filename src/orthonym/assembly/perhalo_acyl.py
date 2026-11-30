"""The prefix of a completely and uniformly halogenated alkanoyl chain cites no locant.

 (the Blue Book): "All locants are omitted in compounds or substituent groups in which all substitutable
positions are completely substituted or modified... in the same way. Except for hydrogen atoms attached to chalcogen
atoms... all hydrogen atoms are considered substitutable"; 'heptafluorobutanoic acid (PIN)' (:3017). The free acid is
named so by ``handlers/_handler_shared._l5_prefix_locants_omitted``; an ester, carboxylate, acyl halide or acyl group
of the same chain has no other substitutable hydrogen (the ester oxygen, the carboxylate oxygen and the halide carry
none), so its acid word takes the same unlocanted prefix: 'methyl heptafluorobutanoate'. An amide is not read here: its
N-H atoms are substitutable ('2,2,3,3,3-pentafluoropropanamide').
"""
from __future__ import annotations

import re
from typing import Iterable, Optional

_HALO = {9: 'fluoro', 17: 'chloro', 35: 'bromo', 53: 'iodo'}


def unlocanted_perhalo_prefix(mol, chain: Iterable[int], prefix: Optional[str]) -> Optional[str]:
    """``prefix`` without its locants ('heptafluoro' for '2,2,3,3,4,4,4-heptafluoro') when ``chain`` (the carbon atoms
    of an unbranched alkanoyl chain, the carbonyl carbon included) carries no hydrogen on any carbon and every atom
    bonded to it outside the chain, apart from the carbonyl carbon's own neighbours, is one and the same halogen;
    else ``prefix`` unchanged. Deny by default: a multiple bond in the chain, a charge, a ring atom or a second kind of
    decoration keeps every locant. (An isotopic label is not seen here: the isotope route names the unlabelled skeleton
    and adds its descriptor afterwards, 'methyl heptafluoro(4-13C)butanoate'.)"""
    if not prefix or mol is None:
        return prefix
    atoms = [mol.GetAtomWithIdx(int(i)) for i in chain]
    if len(atoms) < 2 or any(a.GetAtomicNum() != 6 or a.IsInRing() or a.GetIsotope() or a.GetFormalCharge()
                             for a in atoms):
        return prefix
    chain_set = {a.GetIdx() for a in atoms}
    if any(b.GetBondTypeAsDouble() != 1.0 for a in atoms for b in a.GetBonds() if b.GetOtherAtomIdx(a.GetIdx()) in chain_set):
        return prefix                     # an alkenoyl chain is no alkanoyl: its unsaturation locant is cited
    carbonyl = [a for a in atoms if any(nb.GetAtomicNum() == 8 and mol.GetBondBetweenAtoms(
        a.GetIdx(), nb.GetIdx()).GetBondTypeAsDouble() == 2.0 for nb in a.GetNeighbors())]
    if len(carbonyl) != 1:
        return prefix
    halogens = set()
    for a in atoms:
        if a.GetIdx() == carbonyl[0].GetIdx():
            continue
        if a.GetTotalNumHs():
            return prefix
        for nb in a.GetNeighbors():
            if nb.GetIdx() in chain_set:
                continue
            if nb.GetAtomicNum() not in _HALO or nb.GetDegree() != 1 or nb.GetIsotope() or nb.GetFormalCharge():
                return prefix
            halogens.add(nb.GetAtomicNum())
    if len(halogens) != 1:
        return prefix
    word = _HALO[halogens.pop()]
    m = re.fullmatch(r"\d+(?:,\d+)*-([a-z]+" + word + ")", prefix)
    return m.group(1) if m else prefix
