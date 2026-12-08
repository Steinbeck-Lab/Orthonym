"""Small graph walks and ring-list helpers over an RDKit molecule, shared by perception, rules
and assembly.

A leaf module: it imports nothing from ``orthonym``, so any module may import it at module
level without adding an import cycle or changing the import order.
"""

from collections import deque
from typing import List, Set


def bfs_substituent(mol, start_idx: int, exclude) -> List[int]:
    """The atoms of a substituent: every atom reached from ``start_idx`` without entering an atom
    of ``exclude`` (e.g. the ring atoms), in breadth-first order. ``start_idx`` is always the
    first atom of the list, even when it is in ``exclude``."""
    visited = {start_idx}
    queue = deque([start_idx])
    atoms = []
    while queue:
        current_idx = queue.popleft()
        atoms.append(current_idx)
        for neighbor in mol.GetAtomWithIdx(current_idx).GetNeighbors():
            nbr_idx = neighbor.GetIdx()
            if nbr_idx not in visited and nbr_idx not in exclude:
                visited.add(nbr_idx)
                queue.append(nbr_idx)
    return atoms


def bfs_substituent_outside(mol, start_idx: int, exclude) -> List[int]:
    """:func:`bfs_substituent`, except that an atom of ``exclude`` is never collected: the list is
    empty when ``start_idx`` is in ``exclude``."""
    visited = set()
    queue = deque([start_idx])
    atoms = []
    while queue:
        atom_idx = queue.popleft()
        if atom_idx in visited or atom_idx in exclude:
            continue
        visited.add(atom_idx)
        atoms.append(atom_idx)
        for neighbor in mol.GetAtomWithIdx(atom_idx).GetNeighbors():
            nbr_idx = neighbor.GetIdx()
            if nbr_idx not in visited and nbr_idx not in exclude:
                queue.append(nbr_idx)
    return atoms


def atom_sharing_ring_systems(mol) -> List[Set[int]]:
    """The ring systems of ``mol`` as atom sets: rings that share an atom (fused, bridged, spiro)
    are one system. Each system is ``set(ring)`` merged in place (``|=``) with the systems it
    overlaps, in list order, and goes last. That sequence fixes the sets' iteration order, which
    ``perception.rings.get_ring_systems(mol, include_spiro=True)`` builds another way."""
    systems: List[Set[int]] = []
    for ring in mol.GetRingInfo().AtomRings():
        merged = set(ring)
        rest = []
        for system in systems:
            if system & merged:
                merged |= system
            else:
                rest.append(system)
        systems = rest + [merged]
    return systems


def uf_find(parent, x):
    """The root of ``x`` in the union-find forest ``parent`` (a list or dict from each element to its
    parent), halving the path on the way (each visited element is pointed at its grandparent)."""
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def oriented_ring(ring_list: List[int], start_pos: int, direction: int) -> List[int]:
    """``ring_list`` reordered to start at position ``start_pos`` and run in ``direction`` (1 for
    clockwise, -1 for counterclockwise)."""
    n = len(ring_list)
    oriented = []
    for i in range(n):
        idx = (start_pos + i * direction) % n
        oriented.append(ring_list[idx])
    return oriented
