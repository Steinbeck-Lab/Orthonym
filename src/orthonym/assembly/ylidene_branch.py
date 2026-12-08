"""The prefix of a branch joined to its parent by a double bond: an '-ylidene' group.

A branch whose free valence is double is named with the '-ylidene' ending ('(aminomethylidene)',
'(1-ethoxyethylidene)', 'oxan-4-ylidene'); the '-yl' name of the same atoms describes another molecule. The prefix
builders that read only the branch atoms ask this module first, which hands the branch to the bond-aware gate of
:mod:`orthonym.assembly.substituent_enumerator`.
"""
from __future__ import annotations

import re

from rdkit import Chem

#: the result of :func:`double_bonded_branch_name` for a branch joined by a single bond: the caller goes on
SINGLE = object()


def joined_by_double_bond(mol, attach_atom, parent_atoms) -> bool:
    """A CARBON branch atom joined to the parent by a double bond (the one predicate of the hook and of the
    functional-group filter of ``rules.polyfunctional_parts``)."""
    atom = mol.GetAtomWithIdx(attach_atom)
    return atom.GetSymbol() == "C" and any(
        b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtomIdx(attach_atom) in parent_atoms
        for b in atom.GetBonds())


def whole_branch(mol, attach_atom, parent_atoms) -> set:
    """Every atom reachable from ``attach_atom`` without entering the parent: the branch as one substituent."""
    seen, stack = set(), [attach_atom]
    while stack:
        i = stack.pop()
        if i in seen or i in parent_atoms:
            continue
        seen.add(i)
        stack.extend(nb.GetIdx() for nb in mol.GetAtomWithIdx(i).GetNeighbors())
    return seen


def double_bonded_branch_name(mol, sub_atoms, parent_atoms, attach_atom):
    """``SINGLE`` when ``attach_atom`` is no carbon joined to the parent by a double bond; otherwise the '-ylidene' (or
    '-ylidyne') prefix of the whole branch, or None (the walk then tries its other namers, and the molecule fails
    closed if none names the branch). None too for a part of a branch (another namer owns the rest) and for a token
    that cites the E/Z of the attachment bond inside the prefix: that descriptor takes the parent's chain locant
    ("Chain locants are used when double bonds are 'exo' to the chain", the Blue Book)."""
    if not joined_by_double_bond(mol, attach_atom, parent_atoms):
        return SINGLE
    from .locant_omission import scope_has_isotopic_modification
    if scope_has_isotopic_modification():
        # the isotope route keeps every parent locant in such a scope, so the symmetric-parent spelling would come out
        # '2-[amino(2H)methylidene]...', which does not ask for: such a molecule is left to the
        # callers' own paths, as before
        return SINGLE
    if {int(a) for a in sub_atoms} != whole_branch(mol, attach_atom, set(parent_atoms)):
        return None
    from .substituent_enumerator import name_substituent
    try:
        name = name_substituent(mol, sorted(sub_atoms), attach_atom)
    except Exception:  # noqa: BLE001 -- not nameable here: decline
        return None
    if not name or name == "substituent" or not name.endswith(("ylidene", "ylidyne")):
        return None
    if not one_carbon_prefix_well_formed(name) or re.match(r"\((?:[^)]*,)?1[EZ][,)]", name):
        return None
    return name


def one_carbon_prefix_well_formed(name: str) -> bool:
    """False for a '...methylidene' token that cites a locant outside its enclosing marks or whose prefixes are out
    of alphanumerical order: the decorated-methyl namer behind the gate can spell 'amino-1-(cyanoamino)methyl' and
    'hydroxy(cyanoamino)methyl' (omits every locant of a one-carbon parent; orders the
    prefixes), and such a token is declined, never shipped. Other tokens pass."""
    stem = "methylidyne" if name.endswith("methylidyne") else "methylidene"
    if not name.endswith(stem):
        return True
    body, units, depth, cur = name[: -len(stem)], [], 0, ""
    for ch in body:
        if ch in "([{":
            if depth == 0 and cur:
                units.append(cur)
                cur = ""
            depth += 1
        cur += ch
        if ch in ")]}":
            depth -= 1
            if depth == 0:
                units.append(cur)
                cur = ""
        elif depth == 0 and ch.isdigit():
            return False
    if cur:
        units.append(cur)
    merged = []
    for u in units:
        if merged and merged[-1] in ("di", "tri", "tetra", "bis", "tris", "tetrakis"):
            merged[-1] += u                # 'di(adamantan-1-yl)', 'bis(methylsulfanyl)': one prefix
        else:
            merged.append(u)
    from .naming_utils import alpha_sort_key

    def _key(u):
        # ONE enclosing pair off: '[(triethylsilyl)oxy]' files under 't', not under 'ethyl'
        return alpha_sort_key(u[1:-1] if u[:1] in "([{" and u[-1:] in ")]}" else u)
    keys = [_key(u) for u in merged]
    return keys == sorted(keys)


#: "Names of nonacyl substituent groups derived from carbonic acid" (the Blue Book): "=C=O
#: oxomethylidene (preferred prefix)", "=C=S sulfanylidenemethylidene (preferred prefix) thioxomethylidene"
_CUMULATED_ONE_CARBON = {"O": "oxomethylidene", "S": "sulfanylidenemethylidene"}


def checked_ylidene_token(mol, frag_atoms, attach_idx, token, free_valence):
    """The '-ylidene' token the shared constructor of :mod:`substituent_enumerator` built from the fragment's '-yl'
    name, checked; else None. A carbon that carries a second double bond inside the fragment is no '-yl' parent
    hydride: its '-yl' name is an acyl name ('formyl' for C=O), and swapping the ending spells 'formylidene', which
    the book does not use. The one-carbon =C=O and =C=S groups take the book's prefixes; any other such fragment is
    declined. A malformed one-carbon token is declined too (:func:`one_carbon_prefix_well_formed`)."""
    atom = mol.GetAtomWithIdx(attach_idx)
    frag = {int(a) for a in frag_atoms}
    # a C=C inside the fragment leaves an '-yl' parent hydride ('ethenyl' -> 'ethenylidene', the preferred prefix);
    # a neutral =O or =S makes the '-yl' name an acyl name ('formyl'); other partners keep the swap as before
    inner = [b.GetOtherAtom(atom) for b in atom.GetBonds()
             if b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtomIdx(attach_idx) in frag
             and b.GetOtherAtom(atom).GetSymbol() in ("O", "S") and not b.GetOtherAtom(atom).GetFormalCharge()]
    if inner:
        x = inner[0]
        if (free_valence == 2 and len(inner) == 1 and frag == {attach_idx, x.GetIdx()} and x.GetDegree() == 1
                and x.GetFormalCharge() == 0 and not x.GetIsotope() and not atom.GetIsotope()):
            return _CUMULATED_ONE_CARBON.get(x.GetSymbol())
        return None
    return token if one_carbon_prefix_well_formed(token) else None
