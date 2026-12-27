"""Organosiloxanes that ``catenated_hydride_groups`` leaves: groups that start with oxygen or a halogen on the Si atoms,
carbon groups that hold an ether oxygen, and (silyl)oxy leaves on a branched chain.

The parent is the unbranched chain of alternating Si and O atoms, "Heterogeneous parent hydrides composed of alternating
heteroatoms" (the Blue Book): "These parent hydrides are preselected parent hydrides ... and have priority to
receive preferred IUPAC names, as long as they are used to name compounds containing carbon". Silicon is
senior to every atom of the groups read here, "N > P > As > Sb > Bi > Si > ... > O > S > Se > Te > C. This criterion
is applied to select the senior atom in parents and to choose between rings and chains", so a carbon ring or
an ether chain is a prefix ('tert-butyldi(methyl)(oxiranylmethoxy)silane (PIN) (Si is senior to O)'). The
principal chain is the longest one, as it "(a) contains the greater number of heteroatoms of any kind; (b) has the
greater number of skeletal atoms"; a branch of the Si-O tree is a '(silyl)oxy' prefix ('silyloxy (preselected
prefix) (not siloxy)'), and an alkoxysilane is a substituted silane, no ester: only silicic acid is a
functional parent, so an Si with four oxygen neighbours (an ester or anhydride of silicic acid) is left to
the namers of esters.

Scope (``None`` keeps the molecule with the namers it had): one fragment of C, H, Si, O and halogens with at least one
carbon atom; no charge, radical, isotope or stereo element; every O atom has two single bonds to C or Si atoms (no
O-H, no C=O, no O-O, no aromatic O); every halogen has one bond; every Si atom has four single bonds, is in no ring, bonds no Si atom and has at
most three O neighbours; one Si-O-Si tree holds every Si atom; the atoms off its longest path are O-Si leaves.

The 'a' name. An acyclic chain through carbon gets a skeletal replacement name "when four or more heterounits are
present", and "A heterounit is a set of heteroatoms having a name of its own such as ... -SiH2-O-SiH2-,
disiloxane-1,3-diyl". The book counts a named group as one unit wherever it can be formed: it rejects the
'a' names of Si-Si-S-S-Si-Si and Si-Si-O-O-Si-Si because "four heterounits are required", and atom
by atom those runs hold six. It does not say how to split a run in which the Si-O-Si groups overlap (four or more Si
in a row). So ``_max_units`` takes the HIGHEST count over every maximal grouping, and the name is declined when any
chain between two C or Si atoms reaches four units. This count is a decline rule for the shapes read here, not the
book's count of a long chain: a methyl-ended tetrasiloxane is 5 under it, and ``catenated_hydride_groups`` (which runs
first) still names it. The existing reader ``checks_skeletal_chain._run_units`` does not read a run of four or more
heteroatoms, hence this count here.
"""
from __future__ import annotations

import itertools
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

from rdkit import Chem

__all__ = ["name_siloxane_tree"]

_HALOGENS = frozenset({'F', 'Cl', 'Br', 'I'})
_ELEMENTS = frozenset({'C', 'H', 'Si', 'O'}) | _HALOGENS
#: the heterounits from which an acyclic chain through carbon takes an 'a' name
_A_NAME_UNITS = 4
#: the Si atoms of a principal chain from which it holds four units under ``_run_units`` (Si-O-Si-O-Si-O-Si is 5)
_MAX_CHAIN_SILICON = 3
#: the Si atoms of a tree whose longest chain holds at most ``_MAX_CHAIN_SILICON``: a fifth would need a central Si
#: with four O neighbours, which the scope refuses; checked before the pairs of Si atoms are listed
_MAX_TREE_SILICON = 4
#: the Si-O-Si triples ``_run_units`` enumerates the groupings of (a bound on the work, never reached in scope)
_MAX_TRIPLES = 6


def _in_scope(mol) -> bool:
    """True for a molecule of the module docstring's scope (the tree is checked by ``_tree``)."""
    if len(Chem.GetMolFrags(mol)) != 1:
        return False
    atoms = list(mol.GetAtoms())
    if any(a.GetSymbol() not in _ELEMENTS for a in atoms) or not any(a.GetSymbol() == 'C' for a in atoms):
        return False
    if any(a.GetFormalCharge() or a.GetNumRadicalElectrons() or a.GetIsotope()
           or a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED for a in atoms):
        return False
    if any(b.GetStereo() != Chem.BondStereo.STEREONONE for b in mol.GetBonds()):
        return False
    for atom in atoms:
        symbol, bonds = atom.GetSymbol(), atom.GetBonds()
        single = all(b.GetBondType() == Chem.BondType.SINGLE for b in bonds)
        if symbol == 'O' and (len(bonds) != 2 or not single
                              or any(n.GetSymbol() not in ('C', 'Si') for n in atom.GetNeighbors())):
            return False
        if symbol in _HALOGENS and len(bonds) != 1:
            return False                 # a halogen of nonstandard bonding number ('dichloro-λ3-iodanyl')
        if symbol == 'Si' and (atom.IsInRing() or atom.GetTotalDegree() != 4 or not single
                               or any(n.GetSymbol() == 'Si' for n in atom.GetNeighbors())
                               or sum(1 for n in atom.GetNeighbors() if n.GetSymbol() == 'O') >= 4):
            return False
    return True


def _tree(mol) -> Optional[Tuple[Set[int], Set[int], Dict[int, List[int]]]]:
    """The Si atoms, the bridge O atoms (bonded to two Si atoms) and the Si-O adjacency, or None when the bridges do
    not join every Si atom into one tree (several Si-O-Si parts take a multiplicative name, an Si in a carbon group
    is a group this module does not read)."""
    silicon = {a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == 'Si'}
    bridges = {a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == 'O'
               and sum(1 for n in a.GetNeighbors() if n.GetIdx() in silicon) == 2}
    if not bridges or any(mol.GetAtomWithIdx(i).IsInRing() for i in bridges):
        return None
    nodes = silicon | bridges
    adjacency = {i: [n.GetIdx() for n in mol.GetAtomWithIdx(i).GetNeighbors()
                     if n.GetIdx() in nodes and (i in silicon) != (n.GetIdx() in silicon)] for i in nodes}
    seen, stack = set(), [min(silicon)]
    while stack:
        i = stack.pop()
        if i not in seen:
            seen.add(i)
            stack.extend(adjacency[i])
    return (silicon, bridges, adjacency) if seen == nodes else None


def _path(adjacency, start: int, end: int) -> List[int]:
    previous, queue = {start: None}, [start]
    while queue:
        i = queue.pop(0)
        for n in adjacency[i]:
            if n not in previous:
                previous[n] = i
                queue.append(n)
    path = [end]
    while previous[path[-1]] is not None:
        path.append(previous[path[-1]])
    return path


def _principal_chains(silicon, adjacency) -> List[List[int]]:
    """Every longest Si-ended path of the tree, or [] when an atom off such a path is not an O-Si leaf (an Si with
    one bridge whose other Si is on the path)."""
    paths = [_path(adjacency, a, b) for a, b in itertools.combinations(sorted(silicon), 2)]
    longest = max(len(p) for p in paths)
    chains = [p for p in paths if len(p) == longest]
    for chain in chains:
        on = set(chain)
        if any(len(adjacency[i]) != 1 for i in silicon - on):
            return []
    return chains


def _run_units(run: Sequence[str]) -> int:
    """The most heterounits over every maximal grouping of a run of heteroatoms: an Si-O-Si triple is one unit when
    it can be formed, every other heteroatom one. Only short runs reach here (a principal chain of four or more Si is
    declined first), and a run with more than ``_MAX_TRIPLES`` triples counts as an 'a' chain without enumeration."""
    triples = [i for i in range(len(run) - 2) if list(run[i:i + 3]) == ['Si', 'O', 'Si']]
    if len(triples) > _MAX_TRIPLES:
        return _A_NAME_UNITS
    best = len(run) if not triples else 0
    for size in range(1, len(triples) + 1):
        for pick in itertools.combinations(triples, size):
            used: Set[int] = set()
            if any(used & {i, i + 1, i + 2} or used.update({i, i + 1, i + 2}) for i in pick):
                continue
            if all(used & {i, i + 1, i + 2} for i in triples):     # maximal: no free triple is left
                best = max(best, size + len(run) - len(used))
    return best


def _max_units(mol) -> int:
    """The most heterounits on any acyclic chain between two C or Si atoms (halogens are no skeletal atoms), counted
    until ``_A_NAME_UNITS`` is reached. A chain gains units only where it passes heteroatoms, so its ends are taken
    among the Si atoms and the carbon atoms bonded to a heteroatom of the chain."""
    acyclic = {a.GetIdx() for a in mol.GetAtoms() if not a.IsInRing() and a.GetSymbol() not in _HALOGENS
               and a.GetAtomicNum() > 1}
    adjacency = {i: [n.GetIdx() for n in mol.GetAtomWithIdx(i).GetNeighbors() if n.GetIdx() in acyclic]
                 for i in acyclic}
    hetero = {i for i in acyclic if mol.GetAtomWithIdx(i).GetSymbol() != 'C'}
    ends = sorted(i for i in acyclic if mol.GetAtomWithIdx(i).GetSymbol() == 'Si'
                  or (mol.GetAtomWithIdx(i).GetSymbol() == 'C' and any(n in hetero for n in adjacency[i])))
    best = 0
    for start in ends:
        previous, queue = {start: None}, [start]
        while queue:
            i = queue.pop(0)
            for n in adjacency[i]:
                if n not in previous:
                    previous[n] = i
                    queue.append(n)
        for end in ends:
            if end <= start or end not in previous:
                continue
            total, run, i = 0, [], end
            while i is not None:
                symbol = mol.GetAtomWithIdx(i).GetSymbol()
                if symbol == 'C':
                    total += _run_units(run) if run else 0
                    run = []
                else:
                    run.append(symbol)
                i = previous[i]
            best = max(best, total + (_run_units(run) if run else 0))
            if best >= _A_NAME_UNITS:
                return best
    return best


def _branch(mol, start: int, hub: int) -> List[int]:
    """The atoms of the group rooted at ``start`` and bonded to the chain atom ``hub``."""
    seen, stack = {hub}, [start]
    out = []
    while stack:
        i = stack.pop()
        if i in seen:
            continue
        seen.add(i)
        out.append(i)
        stack.extend(n.GetIdx() for n in mol.GetAtomWithIdx(i).GetNeighbors() if n.GetIdx() not in seen)
    return out


def _group_name(mol, start: int, hub: int) -> Optional[str]:
    """The prefix of the group rooted at ``start`` on the chain Si atom ``hub``, or None. A carbon group goes through
    the organyl chokepoint (with the other elements of this scope allowed: none outranks the siloxane parent); a
    group that starts with O or a halogen, a (silyl)oxy leaf included, through the substituent namer and the same
    one-token and stereo filter."""
    from .substituent_purity import _accepted_prefix_token, organyl_prefix_name
    if mol.GetAtomWithIdx(start).GetSymbol() == 'C':
        return (organyl_prefix_name(mol, start, hub)
                or organyl_prefix_name(mol, start, hub, any_element=True))
    from ..assembly.substituent_enumerator import name_substituent
    frag = _branch(mol, start, hub)
    name = name_substituent(mol, set(frag), start)
    if not name or name == 'substituent' or 'unknown' in name:
        return None
    return _accepted_prefix_token(mol, frag, name)


def _chain_name(mol, chain: List[int], groups_of, parent_name) -> Optional[Tuple[tuple, str]]:
    """(numbering key, name) of the chain numbered from its first atom, or None."""
    from ..assembly.naming_utils import alpha_sort_key
    hubs = chain[::2]
    locant = {idx: 2 * k + 1 for k, idx in enumerate(hubs)}
    on = set(chain)
    pairs, slots_full, names = [], True, set()
    for hub in hubs:
        groups = groups_of(hub, on)
        if groups is None:
            return None
        pairs.extend((name, locant[hub]) for name in groups)
        names.update(groups)
        chain_bridges = sum(1 for n in mol.GetAtomWithIdx(hub).GetNeighbors() if n.GetIdx() in on)
        slots_full = slots_full and len(groups) == 4 - chain_bridges
    if not pairs:
        return None
    by_name: Dict[str, List[int]] = {}
    for name, loc in pairs:
        by_name.setdefault(name, []).append(loc)
    cited = tuple(loc for name in sorted(by_name, key=alpha_sort_key) for loc in sorted(by_name[name]))
    key = (-len(pairs), tuple(sorted(loc for _, loc in pairs)), cited)
    parent = parent_name('Si', 'O', len(hubs))
    if (slots_full and len(names) == 1) or (len(hubs) == 2 and len(pairs) == 1):
        from ..assembly.prefix_marks import mononuclear_substituent_block
        block = mononuclear_substituent_block([name for name, _ in pairs], max_count=len(pairs))
    else:
        from .locanted_prefixes import locanted_prefix_block
        block = locanted_prefix_block([(name, str(loc)) for name, loc in pairs])
    return None if block is None else (key, f"{block}{parent}")


def name_siloxane_tree(mol, parent_name: Callable[[str, str, int], str]) -> Optional[str]:
    """The PIN of an organosiloxane of the module docstring's scope, or None. ``parent_name`` is
    ``catenated_hydrides._parent_name`` ('disiloxane', 'trisiloxane')."""
    if mol is None or not _in_scope(mol):
        return None
    tree = _tree(mol)
    if tree is None:
        return None
    silicon, _bridges, adjacency = tree
    if len(silicon) > _MAX_TREE_SILICON:
        return None                      # its longest chain holds four or more Si (see _MAX_TREE_SILICON)
    chains = _principal_chains(silicon, adjacency)
    # a principal chain of four or more Si holds four units (Si-O-Si-O-Si-O-Si is 5): declined before any count
    if not chains or len(chains[0]) // 2 + 1 > _MAX_CHAIN_SILICON or _max_units(mol) >= _A_NAME_UNITS:
        return None
    memo: Dict[Tuple[int, frozenset], Optional[List[str]]] = {}

    def groups_of(hub: int, on: Set[int]) -> Optional[List[str]]:
        key = (hub, frozenset(n.GetIdx() for n in mol.GetAtomWithIdx(hub).GetNeighbors() if n.GetIdx() in on))
        if key not in memo:
            names = []
            for nb in mol.GetAtomWithIdx(hub).GetNeighbors():
                if nb.GetIdx() in on or nb.GetAtomicNum() == 1:
                    continue
                name = _group_name(mol, nb.GetIdx(), hub)
                if name is None:
                    names = None
                    break
                names.append(name)
            memo[key] = names
        return memo[key]

    results = []
    for chain in chains:
        for seq in (chain, chain[::-1]):
            named = _chain_name(mol, seq, groups_of, parent_name)
            if named is None:
                return None
            results.append(named)
    best = min(key for key, _ in results)
    winners = {name for key, name in results if key == best}
    # the last criterion is the alphanumerical order of the prefixes; a tie this key cannot break is declined
    return winners.pop() if len(winners) == 1 else None
