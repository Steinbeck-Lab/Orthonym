"""The walks a branched polyspiro numbering tries (``rules.spiro._build_branched_polyspiro``).

 "Spiro atoms... as low as possible" and "If there is still a choice of numbering, the numbers of
the von Baeyer descriptor are considered in their order of citation. The correct name has the lower numbers at first
point of difference" ('pentaspiro[2.0.2^4.1.1.2^10.0.2^13.1^8.2^3]octadecane (PIN) correct', '...2^13.2^8.1^3...
incorrect', the Blue Book-:10067) choose among ALL numberings. A ring entered through a spiro atom can be walked in
either direction, so such a ring is tried both ways; the walk used to take one direction only (the first neighbour in
the input's atom order) and could miss the PIN numbering. The numberings that tie on the descriptor then go to the
lowest-locant criteria of the spiro numbering (heteroatoms first, "low locants must be attributed to
heteroatoms if there is a choice"; then suffixes and prefixes), as for a dispiro system.

A terminal ring whose atoms are all plain ring CH2 gives the same name either way round, so only the middle rings and the
terminal rings that carry something a locant cites (a heteroatom, a multiple bond, an exocyclic group, a stereocentre,
an isotope, a charge) are tried both ways: an eleven-ring star takes 2 walks, not 1,024.
"""
from __future__ import annotations

from itertools import combinations, product
from typing import Iterator, List, Sequence, Set, Tuple

#: the most rings whose two directions are all tried (2**n walks per start); past it only the input's atom order, as before
MAX_FLIPPED_RINGS = 10


def _cited(mol, atom_idx: int, ring_atoms: Set[int]) -> bool:
    """Whether a locant of the name can cite ``atom_idx``: anything but a plain neutral ring CH2."""
    a = mol.GetAtomWithIdx(atom_idx)
    return (a.GetSymbol() != "C" or a.GetFormalCharge() != 0 or a.GetNumRadicalElectrons() != 0 or a.GetIsotope() != 0
            or str(a.GetChiralTag()) != "CHI_UNSPECIFIED"
            or any(b.GetBondTypeAsDouble() != 1.0 for b in a.GetBonds())
            or any(n.GetIdx() not in ring_atoms and n.GetAtomicNum() > 1 for n in a.GetNeighbors()))


def flippable_rings(mol, all_rings: Sequence[Sequence[int]], spiro_atoms: Set[int], start_ring: int) -> List[int]:
    """The rings (other than ``start_ring``) a walk tries in both directions;  past:data:`MAX_FLIPPED_RINGS`."""
    ring_atoms = {a for r in all_rings for a in r}
    out = [i for i, r in enumerate(all_rings) if i != start_ring and (
        len(set(r) & spiro_atoms) >= 2 or any(_cited(mol, a, ring_atoms) for a in r if a not in spiro_atoms))]
    return out if len(out) <= MAX_FLIPPED_RINGS else []


def walk_starts(neighbors: List[int], flippable: List[int]) -> Iterator[Tuple[int, frozenset]]:
    """(start neighbour, rings walked the other way) for every walk of one start ring."""
    flips = [frozenset(c) for n in range(len(flippable) + 1) for c in combinations(flippable, n)]
    return product(neighbors, flips)


def descriptor_key(descriptor: str) -> Tuple[Tuple[int, int], ...]:
    """The descriptor ('2.0.2^4.1.1') as numbers in citation order, superscripts compared as numbers ('^10' after '^9')."""
    out = []
    for t in descriptor.split("."):
        num, _, sup = t.partition("^")
        out.append((int(num), int(sup) if sup else 0))
    return tuple(out)
