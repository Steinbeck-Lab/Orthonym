"""Functional class names of esters of carbonic acid ('dimethyl carbonate', 'ethyl phenyl carbonate').

Heading "General methodology", the Blue Book: "All preferred IUPAC names for esters are named by
functional class nomenclature". Carbonic acid is a functional parent whose derivatives are not named on formic acid
(heading "Carbonic acid",: "Substitution of formic acid is not recommended for generation of these
names"; 'carbonic acid (PIN)'); its esters are named as those of any acid, the organyl groups as separate
words in alphanumerical order before the anion name ('*O*-ethyl 18*O*-methyl (18O2)carbonate (PIN)';
'bis(oxobismuthanyl) carbonate (PIN)').
"""
from __future__ import annotations

from typing import Optional, Tuple

from rdkit import Chem

#: an acyclic carbonate diester carbon: C(=O) with two O, each bonded to a carbon (match: C, =O, O1, C1, O2, C2)
CARBONATE_DIESTER = Chem.MolFromSmarts("[CX3;!R](=O)([OX2][#6])[OX2][#6]")


def carbonate_unit(mol) -> Optional[Tuple[int, int, int, int, int]]:
    """(carbonate carbon, O1, owner carbon 1, O2, owner carbon 2) of the one acyclic carbonate diester of ``mol``, or
    None when there is none or more than one carbonate carbon."""
    matches = mol.GetSubstructMatches(CARBONATE_DIESTER)
    if len({m[0] for m in matches}) != 1:
        return None
    c, _, o1, c1, o2, c2 = matches[0]
    return c, o1, c1, o2, c2


def name_carbonate_diester(mol, carbon: int, o1: int, o2: int) -> Optional[str]:
    """'<owner words> carbonate' for the neutral molecule ``mol`` whose carbonate carbon is ``carbon`` with ester
    oxygens ``o1``, ``o2``: each owner named as a substituent group, the two words multiplied when they are the same and
    in alphanumerical order otherwise. None when an owner cannot be spelt or the name would not cover every atom."""
    from .phosphorus import _assemble_p_owner_text, _p_ester_owner_group

    if mol is None or sum(a.GetFormalCharge() for a in mol.GetAtoms()):
        return None                     # an ion (a charge-separated neutral group such as a nitro group is read)
    covered = {carbon, o1, o2} | {n.GetIdx() for n in mol.GetAtomWithIdx(carbon).GetNeighbors()}
    tokens, owners = [], []
    for oxygen in (o1, o2):
        owner = _p_ester_owner_group(mol, oxygen, carbon)
        if owner is None:
            return None
        tokens.append(owner[0])
        owners.append(owner[1])
        covered |= set(owner[1])
    if covered != set(range(mol.GetNumAtoms())):
        return None
    if tokens[0] == tokens[1] and _substituted(mol, tokens[0], owners[0], o1):
        # two identical substituted owners take 'bis' (the Blue Book "the multiplicative prefixes
        # 'bis', 'tris', 'tetrakis-', etc. ... are used"): read on the owner's atoms, as the name string alone calls
        # '3-formyl-4-nitrophenyl' unsubstituted
        from ..assembly.naming_utils import apply_enclosing_marks
        return f"bis{apply_enclosing_marks(tokens[0], -1)} carbonate"
    return _assemble_p_owner_text(tokens) + " carbonate"


def _substituted(mol, token: str, atoms, oxygen: int) -> bool:
    """Whether the owner group ``token`` (atoms ``atoms``, bonded to ``oxygen``) carries a substituent prefix."""
    from ..assembly.naming_utils import is_substituted_substituent
    root = [n.GetIdx() for n in mol.GetAtomWithIdx(oxygen).GetNeighbors() if n.GetIdx() in atoms]
    if len(root) != 1 or any(mol.GetAtomWithIdx(i).GetIsotope() for i in atoms):
        return False                    # a labelled owner keeps the multiplier of its name
    try:
        return bool(is_substituted_substituent(token, mol=mol, atoms=atoms, attachment=root[0]))
    except Exception:  # noqa: BLE001 -- an unread owner keeps the multiplier of its name
        return False


__all__ = ["CARBONATE_DIESTER", "carbonate_unit", "name_carbonate_diester"]
