"""The cut bond of a group cut out for a substituent prefix, put back as hydrogen on an atom RDKit cannot mark.

``Chem.MolFragmentToSmiles`` leaves a cut bond to RDKit. An atom of the organic subset is written bare and gets its
hydrogen back when the string is read; an atom with a default valence (Si, Sn, B, Se) is read back as a radical, which
the namers see and treat as an open valence. An element with no default valence in RDKit (thallium, mercury, the
transition metals) is written in brackets with the hydrogen count it had, and the string reads back as a closed
molecule with one bond fewer: ``[Br][Tl]`` for the -Tl(Br)- group of C6F5-Tl-Br, which the namers name
'bromo-λ1-thallane' (TlBr, another compound) and whose prefix is then wrong. A substituent prefix is made from the
group's parent hydride, the group with a hydrogen atom in place of each bond to the rest of the molecule ('H2Tl–
thallanyl (preselected prefix)', the Blue Book), so such an atom gets those hydrogen atoms here.
"""
from typing import Iterable, Optional

from rdkit import Chem

_PT = Chem.GetPeriodicTable()
_ORDER = {Chem.BondType.SINGLE: 1, Chem.BondType.DOUBLE: 2, Chem.BondType.TRIPLE: 3}


def capped_fragment_smiles(mol, sub_atoms: Iterable[int]) -> Optional[str]:
    """The SMILES of ``sub_atoms`` with a hydrogen atom for each cut bond order on an atom whose element has no
    default valence in RDKit and is named by a parent hydride (thallane; ``mononuclear_hydrides._HUB_STEMS``), or
    ``None`` when no such atom has a cut bond (the plain fragment is then exact). A metal named by additive
    nomenclature (mercury, the transition metals) has no parent hydride to cap toward and is left to the plain path.
    A cut dative bond takes no hydrogen; an aromatic cut has no count to restore, and the whole fragment is left to
    the plain path."""
    from ..rules.mononuclear_hydrides import _HUB_STEMS
    keep = set(sub_atoms)
    caps = {}
    for i in keep:
        atom = mol.GetAtomWithIdx(i)
        if _PT.GetDefaultValence(atom.GetAtomicNum()) != -1 or atom.GetSymbol() not in _HUB_STEMS:
            continue
        cut = [b for b in atom.GetBonds()
               if b.GetOtherAtomIdx(i) not in keep and b.GetBondType() != Chem.BondType.DATIVE]
        if not cut:
            continue
        if any(b.GetBondType() not in _ORDER for b in cut):
            return None
        caps[i] = sum(_ORDER[b.GetBondType()] for b in cut)
    if not caps:
        return None
    rw = Chem.RWMol(mol)
    for i, n in caps.items():
        atom = rw.GetAtomWithIdx(i)
        atom.SetNumExplicitHs(atom.GetNumExplicitHs() + n)
        atom.SetNoImplicit(True)
    return Chem.MolFragmentToSmiles(rw, atomsToUse=sorted(keep)) or None
