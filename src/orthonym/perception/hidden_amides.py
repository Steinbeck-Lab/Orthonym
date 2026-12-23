"""An acyl group on a ring nitrogen is a pseudoketone, not an amide.

"'Hidden' amides" (the Blue Book): "An N-acyl group attached to a nitrogen atom of a heterocyclic
system is now preferably named as a pseudoketone ... and not as an acyl substituent on the nitrogen"
names acyclic pseudoketones substitutively: '1-(piperidin-1-yl)ethan-1-one (PIN)', '3-methyl-4-
(morpholin-4-yl)-2,2-diphenyl-1-(pyrrolidin-1-yl)butan-1-one'. The perception matched such a group as an
amide, so a substituted acyl chain had no producer. Here every amide or thioamide match that is a hidden amide
(``rules.pseudoketones.is_hidden_amide``) with a carbon on its carbonyl becomes a ketone-class match ``(Cα, C, =X, N)``:
the ketone class (class 16) ranks it, and the chain namers name the acyl chain with the ring as a prefix. A formyl
group (no carbon on the carbonyl) stays as it is (a carbaldehyde); a carbonyl between two nitrogens is no hidden amide.
Only C=O groups, and the molecule keeps the amide reading when a match reads as a thioacyl hidden amide, as a hidden
amide on a spiro ring system, or when it holds a heterone on an aromatic ring: the producers of the ketone reading do not
yet spell those. (A thioacyl on a lactam nitrogen whose ring carbonyl is met first is not read as one: lead.)
"""
from __future__ import annotations

from typing import Dict, List, Tuple

_AMIDE_CLASSES = ("primary_amide", "secondary_amide", "tertiary_amide", "thioamide")
_KETONE_CLASS = {"O": "ketone"}
_KETONE_CLASSES = ("ketone", "thioketone", "selenoketone", "telluroketone")


def as_pseudoketones(mol, results: Dict[str, List[Tuple[int, ...]]]) -> Dict[str, List[Tuple[int, ...]]]:
    """``results`` with every hidden-amide match moved to the ketone class of its chalcogen; unchanged when the
    molecule already holds a heterone (a ketone-class group on an aromatic ring atom): the fused-ring producer that
    then names the molecule drops the added hydrogen of the ring 'one' ('quinazolin-4-one' for 'quinazolin-4(3H)-
    one'), so that case keeps the amide reading (lead)."""
    from ..rules.pseudoketones import _CHALCOGENS, is_hidden_amide
    if any(_heterone(mol, match) for name in _KETONE_CLASSES for match in results.get(name) or ()):
        return results
    found_all = [(m, is_hidden_amide(mol, m)) for name in _AMIDE_CLASSES for m in results.get(name) or ()]
    if any(f is not None and (f[2] != "O" or _in_spiro_system(mol, f[1])) for _m, f in found_all):
        return results      # a thioacyl (its prefix 'alkanethioyl' is not written yet) or a spiro ring nitrogen
    out = None
    for name in _AMIDE_CLASSES:
        keep = []
        for match in results.get(name) or ():
            found = is_hidden_amide(mol, match)
            moved = None
            if found is not None and found[2] in _KETONE_CLASS and found[0] in match:
                carbon, nitrogen, chalcogen = found     # the match's own carbonyl (a ring C=S beside it is no acyl)
                atom = mol.GetAtomWithIdx(carbon)
                others = [nb for nb in atom.GetNeighbors()
                          if nb.GetIdx() != nitrogen and nb.GetSymbol() not in _CHALCOGENS]
                doubled = [nb.GetIdx() for nb in atom.GetNeighbors() if nb.GetSymbol() == chalcogen
                           and mol.GetBondBetweenAtoms(carbon, nb.GetIdx()).GetBondTypeAsDouble() == 2.0]
                if len(others) == 1 and others[0].GetSymbol() == "C" and len(doubled) == 1:
                    moved = (_KETONE_CLASS[chalcogen], (others[0].GetIdx(), carbon, doubled[0], nitrogen))
            if moved is None:
                keep.append(match)
                continue
            if out is None:
                out = {k: list(v) for k, v in results.items()}
            out.setdefault(moved[0], []).append(moved[1])
        if out is not None:
            if keep:
                out[name] = keep
            else:
                out.pop(name, None)
    return out if out is not None else results


def _heterone(mol, match) -> bool:
    """True when the carbonyl carbon of a ketone-class match (the second atom of a four-atom match, else the first)
    is an aromatic ring atom."""
    carbon = match[1] if len(match) == 4 else match[0]
    return mol.GetAtomWithIdx(carbon).GetIsAromatic()


def _in_spiro_system(mol, atom: int) -> bool:
    """True when ``atom`` lies in a ring system holding a spiro junction (two rings that share exactly one atom): the
    ring-yl prefix of such a system with a group on its other nitrogen falls to an 'N-(acyl)' form today (lead)."""
    rings = [set(r) for r in mol.GetRingInfo().AtomRings()]
    system = set().union(*(r for r in rings if atom in r)) if any(atom in r for r in rings) else set()
    grew = True
    while grew:
        grew = False
        for r in rings:
            if r & system and not r <= system:
                system |= r
                grew = True
    inside = [r for r in rings if r <= system]
    return any(len(a & b) == 1 for i, a in enumerate(inside) for b in inside[i + 1:])
