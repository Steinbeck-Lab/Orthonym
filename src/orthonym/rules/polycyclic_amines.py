"""The N-substituted amines of a polycyclic hydrocarbon parent: which nitrogens become the '-amine' suffix, and how
their groups are cited.

An N-substituted amine on the ring system is the principal characteristic group when no senior group is present, and
its groups are N-prefixes of the suffix: 'N-methylnaphthalen-2-amine', on the model of '4-methoxy-N-phenylaniline
(PIN)' (the Blue Book). With two or more amine groups on the parent every N-prefix takes the
locant of its own nitrogen (: "'*N*' locants for substitution on the nitrogen atom for amines named
by method (1). Method (2) is used only for monoamines"), 'N1-methylnaphthalene-1,5-diamine'.
``rules.polycyclics`` reads the substituents as prefixes and chooses the numbering first; this module decides which of
the nitrogen prefixes become the suffix (``amine_suffix_plan``) and which nitrogens anchor the numbering
(``amine_anchor_atoms``), with one reading for both.
"""
from __future__ import annotations

from typing import Dict, List, NamedTuple, Optional, Sequence, Set, Tuple

#: the reason recorded when a polyamine of the ring system is named without the N-locants of every group
_RULE = "P-62.2.4.1.2"
_DETAIL = ("two or more amine groups on the parent: every N-prefix takes the locant of its nitrogen (with a prime on "
           "geminal amines), and the order of the N-locants against the prefix cited first is not settled, or a group "
           "carries a further amine")


class AmineSuffixPlan(NamedTuple):
    """``promote``: ``(position, prefix name, N groups)`` of each nitrogen prefix that becomes the amine suffix;
    ``n_part``: the prefix part of the name with the N-locants (None: the one-amine writer of the caller);
    ``not_pin``: the name built is no PIN."""
    promote: List[Tuple[int, str, List[str]]]
    n_part: Optional[str]
    not_pin: bool


_KEEP = AmineSuffixPlan([], None, False)


def read_amine_nitrogens(mol, core_atoms: Set[int], candidates: Sequence[Tuple[object, int]]
                         ) -> Optional[List[Tuple[object, Tuple[List[str], List[int]]]]]:
    """``[(key, (group names, group atoms))]`` for the candidates ``(key, nitrogen)`` that are amine nitrogens (a nitro
    or diazenyl prefix is no amine and stays a prefix), each read by the suffix namer of the fused rings
    (``_exocyclic_amine_n_substituents``); None when an amine nitrogen is not read (no name for a group): all or none."""
    from .fused_amine_branches import _amine_nitrogens
    from .fused_rings import _exocyclic_amine_n_substituents
    read = []
    for key, n_idx in candidates:
        if not _amine_nitrogens(mol, [n_idx]):
            continue
        got = _exocyclic_amine_n_substituents(mol, n_idx, core_atoms)
        if not got or not got[0]:
            return None
        read.append((key, got))
    return read


def amine_anchor_atoms(mol, core_atoms: Set[int], candidates: Sequence[Tuple[int, int]]) -> Set[int]:
    """The ring atoms of the nitrogen prefixes ``(ring atom, nitrogen)`` that ``amine_suffix_plan`` makes amine
    suffixes: a principal characteristic group takes the lowest locants before any prefix does (
    the Blue Book), so they anchor the numbering. Empty when a nitrogen is not read."""
    return {ring for ring, _got in read_amine_nitrogens(mol, core_atoms, candidates) or ()}


def amine_suffix_plan(mol, core_atoms: Set[int], candidates: Sequence[Tuple[int, str, int]],
                      prefix_groups: Dict[str, List[int]], atom_to_locant: Dict[int, object],
                      fixed: bool) -> AmineSuffixPlan:
    """The nitrogen prefixes ``(position, name, nitrogen)`` that become the amine suffix when an amine is the
    principal characteristic group and no other suffix is cited, with ``prefix_groups`` the prefixes by name
    ('amino' the primary amines). One amine group: its N groups cited with a bare 'N' (the caller's writer). Two or
    more at different positions: the N-locant of each group (``benzene_polyamide.polycyclic_polyamine_prefixes``), the
    name no PIN when that order is undecided, when a group carries a further amine or the core is part of a ring
    assembly (``fused_amine_branches.core_is_the_amine_parent``). Geminal amines take superscripts and primes
    ('N3-ethyl-N′3-methylhexane-3,3-diamine (PIN)', not 'N-ethyl-N′-methyl...'), which this writer
    does not spell: one N-substituted nitrogen keeps the bare 'N' below the PIN; any other case, and a nitrogen whose
    groups have no name, keeps the nitrogen prefixes, a name that is no PIN when it holds two or more amine groups."""
    read = read_amine_nitrogens(mol, core_atoms, [(i, n) for i, (_pos, _nm, n) in enumerate(candidates)])
    amino = list(prefix_groups.get('amino') or ())
    if read is None:
        return AmineSuffixPlan([], None, bool(amino))
    if not read:
        return _KEEP
    promote = [(candidates[i][0], candidates[i][1], list(got[0])) for i, got in read]
    positions = sorted(amino + [pos for pos, _nm, _g in promote])
    if len(positions) == 1:
        return AmineSuffixPlan(promote, None, False)
    if len(set(positions)) == 1 and len(promote) == 1:
        return AmineSuffixPlan(promote, None, True)
    if len(set(positions)) < len(positions):
        return AmineSuffixPlan([], None, True)
    ring_groups = {name: list(locs) for name, locs in prefix_groups.items() if name != 'amino'}
    for pos, name, _groups in promote:
        ring_groups[name].remove(pos)
        if not ring_groups[name]:
            del ring_groups[name]
    by_locant = {pos: groups for pos, _nm, groups in promote}
    from .benzene_polyamide import polycyclic_polyamine_prefixes
    found = polycyclic_polyamine_prefixes(mol, atom_to_locant, positions, by_locant, ring_groups, fixed)
    if found is None:
        return AmineSuffixPlan([], None, True)
    from .fused_amine_branches import core_is_the_amine_parent
    parent = core_is_the_amine_parent(mol, set(core_atoms), [list(got[1]) for _i, got in read], len(positions))
    return AmineSuffixPlan(promote, found[0], found[1] or not parent)


def label_polyamine(name: str, plan: Optional[AmineSuffixPlan]) -> None:
    """Record ``name`` below the PIN when ``plan`` says so."""
    if plan is not None and plan.not_pin:
        from ..metrics.provenance import record_non_pin_label
        record_non_pin_label(name, _RULE, _DETAIL)
