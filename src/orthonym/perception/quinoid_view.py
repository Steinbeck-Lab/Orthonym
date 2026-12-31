"""The Kekule view of a quinoid ring (lane L-QUINOID).

RDKit perceives an isolated six-membered ring of carbon atoms whose exocyclic double bonds all go to carbon as aromatic
('C=C1C=CC=CC1=C' is read as 'C=c1ccccc1=C'), so a ring writer named it on 'benzene' ('1,2-dimethylidenebenzene'). A ring
atom with an exocyclic double bond is no atom of a mancude benzene ring: the ring is a cyclohexadiene (or a cyclohexene or
a cyclohexane). Larger rings that RDKit reads the same way are left as they are (no row of the named set holds one). "The
prefix 'hydro'", (the Blue Book): the hydro derivatives of benzene take the traditional names
'cyclohexene' and 'cyclohexadiene', 'cyclohexa-1,4-diene (PIN) (not 1,4-dihydrobenzene)'; a carbocycle with an
exocyclic C=C carries an ylidene prefix, '5-methylidenecyclopenta-1,3-diene (PIN)'.

:func:`quinoid_kekule_view` returns the molecule with each such ring in its Kekule form, the aromatic flags cleared on
that ring's atoms and bonds only (every other aromatic ring keeps its flags) and the ring information of the symmetrized
SSSR, as a parse gives it; a molecule without such a ring is returned unchanged (the same object).
``perception.molcache.parse_smiles`` applies it to every molecule it hands out. A caller that sanitizes a molecule again
(``Chem.SanitizeMol``) or parses a SMILES with ``Chem.MolFromSmiles`` gets the aromatic ring back, so the view is partial;
the spelling check ``validation.spelling.checks_quinoid_ring`` keeps the PIN label off a name that spells such a ring
as benzene.
"""
from __future__ import annotations

import logging

from rdkit import Chem

logger = logging.getLogger(__name__)


def quinoid_rings(mol) -> list:
    """The atom sets of the isolated six-membered rings (every atom in one ring only) of carbon atoms all perceived
    aromatic, with one or more exocyclic double bonds that all go to carbon."""
    out = []
    ri = mol.GetRingInfo()
    for ring in ri.AtomRings():
        if len(ring) != 6 or any(ri.NumAtomRings(i) != 1 for i in ring):
            continue
        atoms = [mol.GetAtomWithIdx(i) for i in ring]
        if not all(a.GetAtomicNum() == 6 and a.GetIsAromatic() for a in atoms):
            continue
        members = set(ring)
        partners = [b.GetOtherAtom(a).GetAtomicNum() for a in atoms for b in a.GetBonds()
                    if b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtomIdx(a.GetIdx()) not in members]
        if partners and all(n == 6 for n in partners):
            out.append(members)
    return out


def quinoid_kekule_view(mol):
    """``mol`` with each ring of :func:`quinoid_rings` in its Kekule form (see the module docstring), or ``mol`` itself
    when it has none or the view cannot be built."""
    if mol is None:
        return mol
    rings = quinoid_rings(mol)
    if not rings:
        return mol
    atoms = set().union(*rings)
    try:
        rw = Chem.RWMol(mol)
        Chem.Kekulize(rw, clearAromaticFlags=False)
        for bond in rw.GetBonds():
            i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            if any(i in ring and j in ring for ring in rings):
                bond.SetIsAromatic(False)
            elif bond.GetIsAromatic():
                bond.SetBondType(Chem.BondType.AROMATIC)
        for i in atoms:
            rw.GetAtomWithIdx(i).SetIsAromatic(False)
        out = rw.GetMol()
        out.UpdatePropertyCache(False)
        # a sanitize step drops the computed properties the edit made stale (numArom, _StereochemDone, _CIPRank)
        # before the molecule is cached; the ring information stays that of the parse
        Chem.SanitizeMol(out, Chem.SanitizeFlags.SANITIZE_SYMMRINGS)
    except Exception as exc:  # noqa: BLE001 - a view that cannot be built leaves the parse as it was
        logger.debug("quinoid view not built: %s", exc)
        return mol
    return out


def has_quinoid_ring(smiles) -> bool:
    """True when a fresh parse of ``smiles`` (aromaticity perceived, whatever view a caller holds) has a ring of
    :func:`quinoid_rings`."""
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles else None
    return mol is not None and bool(quinoid_rings(mol))
