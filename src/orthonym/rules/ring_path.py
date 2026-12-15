"""The atoms of a monocycle in the order of its bonds.

``heterocycles.name_heterocycle`` reads its ring-atom list as the path around the ring (``orient_heterocycle`` numbers
the heteroatoms along it). ``spiro._name_side_ring`` passed the atoms of a set, in set order: for the 1,3-dioxepane of
a spiro acylal that order put the two ring O atoms next to each other, and the side ring was named '1,2-dioxepane', a
peroxide the read-back refused, so the whole molecule had no name. A list that is already a path is returned unchanged.
"""
from typing import Iterable, List


def ring_path(mol, ring_atoms: Iterable[int]) -> List[int]:
    """``ring_atoms`` in bond order, from the first atom given towards its lower-indexed ring neighbour; the list as
    given when it is already a path around the ring, or when the atoms are not one simple ring."""
    atoms = list(ring_atoms)
    n = len(atoms)
    if n < 3 or all(mol.GetBondBetweenAtoms(atoms[i], atoms[(i + 1) % n]) is not None for i in range(n)):
        return atoms
    members = set(atoms)
    adj = {a: sorted(nb.GetIdx() for nb in mol.GetAtomWithIdx(a).GetNeighbors() if nb.GetIdx() in members)
           for a in atoms}
    if any(len(v) != 2 for v in adj.values()):
        return atoms
    order = [atoms[0], adj[atoms[0]][0]]
    while len(order) < n:
        order.append(next(x for x in adj[order[-1]] if x != order[-2]))
    return order if len(set(order)) == n and order[0] in adj[order[-1]] else atoms
