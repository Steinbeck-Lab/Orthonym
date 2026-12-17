"""Which of several equally ranked ester splits the decomposition names the molecule from.

``engine._select_best_bond`` ranks the cleavable bonds by type, an ester among them by its seniority
(``ester_split_rank``: criteria 1 and 2 below), and then by how evenly the split halves the molecule.
Two ester bonds can tie on all three (the two acetates of a diacetate, the two
but-2-enoates of a piperazine bis-enoate, the five acetates of a polyol), and the first of them in
the atom order of the input was cleaved. Every such bond gives a name of the molecule, and the
names differ: ``…-2-methylpiperazin-1-yl}…`` against ``…-3-methylpiperazin-1-yl}…``, ``…-en-1-yl
acetate`` against ``…-en-11-yl acetate``, a butenoate chain against a propenoate chain.

The Blue Book decides between such names. The criteria are applied in this order
(the Blue Book, "SENIORITY OF ACYCLIC CHAINS (THE PRINCIPAL CHAIN)", "
SENIORITY CRITERIA APPLICABLE TO RINGS, RING SYSTEMS, OR ACYCLIC CHAINS", "CRITERIA
RELATED TO ALPHANUMERICAL ORDER OF NAMES"):

1. The acid component of the split: "Systems composed of rings and chains" (1) "Within
   the same class, a ring or ring system has seniority over a chain"; then "The
   principal chain has the greater number of skeletal atoms [criterion (b) in ]".
2. "Polyester names formed by using substitutive nomenclature, and/or multiplicative
   nomenclature, and functional class nomenclature": "seniority of rings, ring systems, and chains; number
   and location of substituents; and alphanumerical order is applied in forming the alcoholic component"
   (``rules.ester_seniority``): the acid component by substituents, then the alcohol component by ring before chain,
   the longest chain through the attachment carbon and substituents ('2-{2-[(acetyloxy)methyl]phenyl}ethyl
   acetate', the ethyl chain senior to the methyl chain).
3. "The senior ring or ring system has the lowest locants for points of attachment
   (if a substituent group)" (``pyridin-2-yl`` before ``pyridin-3-yl``): the alkyl
   component, when the two names cite the same skeleton.
4. "The preferred IUPAC name is the name that is earlier in alphanumerical order ...
   Alphabetic letters are considered first in the order that they appear in the name ... Then, if
   still there is a choice, numerical locants are considered in the order of their appearance in
   the name", then the order of the descriptors R and S.

Only the splits that tie are named and compared; a name is taken from the split that the order
puts first, and every other criterion of ``_select_best_bond`` stays as it was. Criteria 1 and 2 need no name, so
the splits are ranked by them first and only the senior rank is named (the next rank only when none of it gives an
adequate name). At most ``MAX_TIED_SPLITS`` splits are named, rank by rank; a rank named in part (that cap, or the
exploration budget) has not compared every split, and its name is recorded as an uncertified PIN-form name (a name the
order may not put first is not certified as the preferred one). What this does not
model: the heteroatoms of an acid chain, the multiple bonds of the chain,
and the seniority of two different ring skeletons.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

from rdkit import Chem

from ..rules.ester_seniority import ester_seniority_key

#: the most tied splits that are named
MAX_TIED_SPLITS = 6

_ATTACHMENT_RE = re.compile(r"(\d+)(?:\(\d+H\))?-yl$")


def acyl_chain_atoms(mol, acyl_c: int) -> int:
    """The number of skeletal atoms of the longest chain of acyclic carbon atoms that starts at the
    acyl carbon (the carboxyl carbon is the first atom of the chain), 0 for an acyl carbon on a
    ring. The acyclic carbon atoms of a molecule form a forest, so a walk away from the start
    cannot meet itself."""
    atom = mol.GetAtomWithIdx(acyl_c)
    if any(nb.GetAtomicNum() == 6 and nb.IsInRing() for nb in atom.GetNeighbors()):
        return 0

    def depth(a: int, parent: int) -> int:
        longest = 0
        for nb in mol.GetAtomWithIdx(a).GetNeighbors():
            j = nb.GetIdx()
            if j != parent and nb.GetAtomicNum() == 6 and not nb.IsInRing():
                longest = max(longest, depth(j, a))
        return 1 + longest

    return depth(acyl_c, -1)


def _parent_key(mol, bond: Dict) -> Tuple[int, int]:
    """(0 for a ring acid, 1 for a chain acid; minus the skeletal atoms of the acid chain)."""
    acyl_c = bond["acid_atom"]
    chain = acyl_chain_atoms(mol, acyl_c)
    return (0, 0) if chain == 0 else (1, -chain)


def ester_split_rank(mol, bond: Dict) -> tuple:
    """The seniority of the ester split ``bond`` (the smaller is the senior): the acid component, ring before chain and
    the longer chain, then the polyester criteria of ``rules.ester_seniority``
    ``()`` for a bond that is no ester. It is the first two criteria of ``choose_split``."""
    if bond.get("type") != "ester" or "match" not in bond or "acid_atom" not in bond:
        return ()
    return (_parent_key(mol, bond), ester_seniority_key(mol, bond["match"]))


def attachment_locant(name: str) -> int:
    """The locant of the free valence of the alkyl word of an ester name (0 when it is not cited)."""
    found = _ATTACHMENT_RE.search(name.split(" ", 1)[0])
    return int(found.group(1)) if found else 0


def name_order_key(name: str) -> Tuple[str, int, tuple, tuple]:
    """``(letters, locant of the free valence, locants in order of appearance, R/S letters)``: the
    order of criteria 2 and 3 of the module docstring. The letters of a name are compared first
    , so the locant of the free valence is compared only between names that cite the same
    skeleton."""
    from ..rules.benzene import _alphanumerical_name_key
    letters, locants, stereo = _alphanumerical_name_key(name)
    return (letters, attachment_locant(name), locants, stereo)


def _symmetry_classes(mol, bonds: List[Dict]) -> List[Dict]:
    """One bond of each class of bonds that the symmetry of the molecule maps onto each other (they
    give one name), ordered by the canonical ranks of their atoms (not by the input order)."""
    ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=False))
    seen = {}
    for bond in bonds:
        b = mol.GetBondWithIdx(bond["bond_idx"])
        key = tuple(sorted((ranks[b.GetBeginAtomIdx()], ranks[b.GetEndAtomIdx()])))
        seen.setdefault(key, bond)
    return [seen[key] for key in sorted(seen)]


def tied_ester_splits(mol, bonds: List[Dict], best: Dict, balance) -> List[Dict]:
    """The ester bonds that rank with ``best`` on every criterion of ``_select_best_bond`` (one per
    symmetry class), or ``[best]`` when ``best`` is not an ester or stands alone.

    ``balance(mol, bond)`` is the engine's evenness score. An ester whose acid ring carries fewer
    substituents than another of the same skeleton is left out (as the engine does), and
    so is one whose parent roles are swapped when ``best``'s are not (the two names are not of one
    kind)."""
    if best.get("type") != "ester":
        return [best]
    from . import engine
    level = balance(mol, best)
    peers = [b for b in bonds
             if b.get("type") == "ester" and balance(mol, b) == level
             and bool(b.get("roles_swapped")) == bool(best.get("roles_swapped"))
             and not engine._ester_peers_by_parent_substituents(mol, bonds, b)]
    if len(peers) < 2 or not any(b["bond_idx"] == best["bond_idx"] for b in peers):
        return [best]
    return _symmetry_classes(mol, peers)


def choose_split(mol, group: List[Dict], best: Dict, style: str, name_split, adequate, exhausted
                 ) -> Tuple[Dict, Optional[str]]:
    """``(bond, name)`` of the split of ``group`` whose name the criteria of the module docstring put
    first; ``(best, its name)`` when none of them gives an adequate name.

    ``name_split(mol, bond, style)`` names the molecule from a split, ``adequate(name, mol, bond)``
    is the engine's coverage gate and ``exhausted()`` its exploration budget. The splits are taken rank by rank
    (criteria 1 and 2, ``ester_split_rank``); the first rank with an adequate name decides by the name order. When
    that rank was not named in full (the cap, or the budget ended the naming), the name is recorded as an
    uncertified PIN-form name, and so is ``best``'s when no split was adequate and some were never named.

    A split that is not chosen leaves no producer record (the whole-call source and OPSIN verdict its naming wrote,
    ``metrics.provenance.producer_record``): each split is named from the record the comparison started with, and the
    record of the split returned is kept. The name-scoped records (non-PIN fragments and labels) stay, as everywhere:
    they only label a name that carries them."""
    from ..metrics.provenance import producer_record, restore_producer_record
    start = producer_record()
    records: Dict[int, tuple] = {}

    def _name(bond: Dict) -> Optional[str]:
        restore_producer_record(start)
        try:
            name = name_split(mol, bond, style)
        except BaseException:
            restore_producer_record(start)
            raise
        records[bond["bond_idx"]] = producer_record()
        return name

    ranks: Dict[tuple, List[Dict]] = {}
    for bond in group:
        ranks.setdefault(ester_split_rank(mol, bond), []).append(bond)
    named: Dict[int, Optional[str]] = {}
    for rank in sorted(ranks):
        members = ranks[rank]
        left = MAX_TIED_SPLITS - len(named)      # the cap bounds the whole comparison, taken rank by rank
        complete = len(members) <= left
        for bond in members[:max(left, 0)]:
            if named and exhausted():
                complete = False
                break
            named[bond["bond_idx"]] = _name(bond)
        scored = [(name_order_key(named[b["bond_idx"]]), b) for b in members
                  if named.get(b["bond_idx"]) and adequate(named[b["bond_idx"]], mol, b)]
        if scored:
            _, winner = min(scored, key=lambda s: s[0])
            name = named[winner["bond_idx"]]
            restore_producer_record(records[winner["bond_idx"]])
            if not complete:
                from ..metrics.provenance import record_uncertified_pin_name
                record_uncertified_pin_name(name)
            return winner, name
        if len(named) >= MAX_TIED_SPLITS or (named and exhausted()):
            break
    unnamed = any(b["bond_idx"] not in named for b in group)     # the comparison stopped before every split
    if best["bond_idx"] not in named:
        named[best["bond_idx"]] = _name(best)
    restore_producer_record(records[best["bond_idx"]])
    if unnamed and named[best["bond_idx"]]:
        from ..metrics.provenance import record_uncertified_pin_name
        record_uncertified_pin_name(named[best["bond_idx"]])
    return best, named[best["bond_idx"]]
