"""The locant of the free valence on a heteromonocycle, over every numbering the Hantzsch-Widman rules allow.

``ring_substituents._get_polycyclic_attachment_locant`` numbered a heteromonocycle from the first heteroatom of top
seniority in the order of the list it was given (a set order on two of its callers) and tried only that atom as
position 1. In a ring with two such atoms the free valence could get a locant that is not the lowest: 1,4-diazepane
joined at a carbon next to N gave '1,4-diazepan-7-yl', not '-5-yl'; the two are the same atom by symmetry, so the
read-back passed and the name shipped as a PIN. Its seniority table also stopped at N. Here every atom of the senior
element may be position 1, in both directions; the heteroatoms take the lowest locants as a set, then in order of
seniority (Table 2.4, the Blue Book), then the free valence takes the lowest locant.
"""
from typing import Iterable, Optional

from ..data.hw_heteroatoms import HETEROATOM_PRIORITY


def hetero_monocycle_attachment_locant(mol, ring_atoms: Iterable[int], attachment_atom: int) -> Optional[int]:
    """The locant of ``attachment_atom`` on the monocycle ``ring_atoms``, or ``None`` when the atoms are not one
    simple ring holding a heteroatom and the attachment."""
    ring = list(ring_atoms)
    members = set(ring)
    if attachment_atom not in members:
        return None
    adj = {a: [nb.GetIdx() for nb in mol.GetAtomWithIdx(a).GetNeighbors() if nb.GetIdx() in members] for a in ring}
    if any(len(v) != 2 for v in adj.values()):
        return None
    het = [a for a in ring if mol.GetAtomWithIdx(a).GetSymbol() != 'C']
    if not het:
        return None

    def rank(a):
        return HETEROATOM_PRIORITY.get(mol.GetAtomWithIdx(a).GetSymbol(), 99)

    top = min(rank(a) for a in het)
    best = None
    for start in sorted(a for a in het if rank(a) == top):
        for nxt in sorted(adj[start]):
            path = [start, nxt]
            while len(path) < len(ring):
                path.append(next(x for x in adj[path[-1]] if x != path[-2]))
            if len(set(path)) != len(ring):
                return None
            loc = {a: i + 1 for i, a in enumerate(path)}
            key = (tuple(sorted(loc[a] for a in het)),
                   tuple(sorted((rank(a), loc[a]) for a in het)),
                   loc[attachment_atom])
            if best is None or key < best:
                best = key
    return best[2]
