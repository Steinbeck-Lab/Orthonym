"""Identical acyclic urea, thiourea, selenourea or carbamate units of a whole molecule, read from the structure alone.

Two or more identical parent structures take a multiplicative name: "Preferred IUPAC multiplicative names"
(the Blue Book): "Multiplicative nomenclature is preferred to substitutive nomenclature for generating preferred
IUPAC names to express multiple occurrences of identical parent structures, other than alkanes when (1) ... (3)".
Urea and carbamic acid are functional parent compounds that may be substituted, so they can be
the identical units; a diol esterified by two carbamic acids takes the functional class
multiplicative name ('ethane-1,2-diyl diacetate (PIN)').

:func:`symmetric_carbonic_units` reads only the shape every such reading needs, and answers None wherever a reader
cannot be sure:

* one fragment, no charge but a nitro group, no radical;
* every carbonic instance -- X=C(N)N with X = O, S or Se, or O=C(N)O-C -- acyclic in its carbon, nitrogen, X and ester
  oxygen; the instances share no atom; no nitrogen of an instance is bonded to N or O outside it (a semicarbazide is a
  hydrazinecarboxamide; a condensed urea is an imidodicarbonic diamide), nor to an acyl carbon (an
  acylurea); all instances of one kind (a urea beside a thiourea or a carbamate: the senior one is the parent);
* every other heteroatom in a group that ranks after these classes or is named only as a prefix (
  ): ether, sulfide, polysulfane, sulfoxide and sulfone, hydroxy and sulfanyl on a carbon that is no acyl
  carbon, a ketone or aldehyde carbonyl, an amine, a nitrile, an imine, a nitro group, a halogen on a carbon that is no
  acyl carbon, and a heteroatom of a ring that has no exocyclic double bond and no charge. Anything else (an acid, an
  ester or amide of another acid, a lactam, a ring urea, a cyanate or thiocyanate, a cation, Si, P, B ...) answers None;
* the carbons of all instances are one class of atoms equivalent with stereo and isotopes kept: "Criteria
  related only to configuration" prints '1-[(2R)-butan-2-yl]-4-({4-[(2S)-butan-2-yl]phenyl}sulfanyl)benzene (PIN) (a
  substitutive name; a multiplicative name is not allowed)', so units equivalent only without their stereo are
  not identical.
"""
from __future__ import annotations

from typing import List, NamedTuple, Optional, Tuple

from rdkit import Chem

#: (kind, SMARTS, index of the carbon); the index of every nitrogen and of the ester oxygen follow from the match
_INSTANCE = (
    ("urea", Chem.MolFromSmarts("[NX3][CX3](=[OX1])[NX3]"), 1),
    ("thiourea", Chem.MolFromSmarts("[NX3][CX3](=[SX1])[NX3]"), 1),
    ("selenourea", Chem.MolFromSmarts("[NX3][CX3](=[SeX1])[NX3]"), 1),
    ("carbamate", Chem.MolFromSmarts("[NX3][CX3](=[OX1])[OX2][#6]"), 1),
)
_HALOGENS = (9, 17, 35, 53)


class CarbonicUnits(NamedTuple):
    kind: str                       # 'urea', 'thiourea', 'selenourea' or 'carbamate'
    instances: Tuple[Tuple[int, ...], ...]   # the atoms of each instance (the carbamate's organyl carbon left out)
    carbons: Tuple[int, ...]        # the carbon of each instance


def _acyl_carbon(atom) -> bool:
    """A carbon doubly or triply bonded to O, S, Se or N that also carries a heteroatom by a single or aromatic bond (an
    acid, ester, amide, amidine, lactam or ring-urea carbon; the carbon of a cyanate or thiocyanate): such a carbon
    makes a group senior to the units or one that the units do not outrank as a prefix."""
    if atom.GetAtomicNum() != 6:
        return False
    double = False
    hetero_single = False
    for b in atom.GetBonds():
        o = b.GetOtherAtom(atom)
        if o.GetAtomicNum() in (1, 6):
            continue
        if b.GetBondType() in (Chem.BondType.DOUBLE, Chem.BondType.TRIPLE) and o.GetAtomicNum() in (7, 8, 16, 34):
            double = True
        else:
            hetero_single = True
    return double and hetero_single


def _covered(atom, instance_atoms) -> bool:
    """A heteroatom outside the instances that belongs to a group junior to the units or named only as a prefix."""
    z = atom.GetAtomicNum()
    if atom.GetFormalCharge():
        return _nitro_atom(atom)
    nbrs = list(atom.GetNeighbors())
    if any(n.GetIdx() in instance_atoms for n in nbrs):
        return False                # a heteroatom bonded to an instance makes another group of it
    if atom.IsInRing():
        return not any(b.GetBondType() == Chem.BondType.DOUBLE and not b.IsInRing() for b in atom.GetBonds()) \
            and not any(_acyl_carbon(n) for n in nbrs)
    carbons = [n for n in nbrs if n.GetAtomicNum() == 6]
    if any(_acyl_carbon(c) for c in carbons):
        return False
    if z in _HALOGENS:
        return len(nbrs) == 1 and len(carbons) == 1
    if z == 8:
        if len(nbrs) == 1:
            b = atom.GetBonds()[0]
            if b.GetBondType() == Chem.BondType.DOUBLE:
                c = nbrs[0]
                return c.GetAtomicNum() == 6 or (c.GetAtomicNum() == 16 and _sulfur_bridge(c))
            return len(carbons) == 1    # C-OH
        return len(nbrs) == 2 and len(carbons) == 2     # C-O-C
    if z == 16:
        if len(nbrs) == 1:
            return len(carbons) == 1 and atom.GetBonds()[0].GetBondType() == Chem.BondType.SINGLE   # C-SH
        return _sulfur_bridge(atom)
    if z == 7:
        bonds = atom.GetBonds()
        if any(b.GetBondType() == Chem.BondType.TRIPLE for b in bonds):
            return len(carbons) == 1    # nitrile
        if any(b.GetBondType() == Chem.BondType.DOUBLE for b in bonds):
            return all(n.GetAtomicNum() == 6 for n in nbrs) and len(nbrs) <= 2     # imine C=N-C or C=NH
        return all(n.GetAtomicNum() == 6 for n in nbrs)     # amine
    return False


def _sulfur_bridge(atom) -> bool:
    """A sulfide, sulfoxide or sulfone S between two carbons, or an S of a polysulfane chain between carbons."""
    heavy = [n for n in atom.GetNeighbors()]
    oxo = [n for n in heavy if n.GetAtomicNum() == 8 and n.GetDegree() == 1]
    rest = [n for n in heavy if n not in oxo]
    if len(rest) != 2 or len(oxo) > 2:
        return False
    if any(atom.GetOwningMol().GetBondBetweenAtoms(atom.GetIdx(), o.GetIdx()).GetBondType() != Chem.BondType.DOUBLE
           for o in oxo):
        return False
    if all(n.GetAtomicNum() == 6 for n in rest):
        return True
    return not oxo and all(n.GetAtomicNum() in (6, 16) for n in rest)     # -S-S- of a polysulfane


def _nitro_atom(atom) -> bool:
    if atom.GetAtomicNum() == 7 and atom.GetFormalCharge() == 1:
        os_ = [n for n in atom.GetNeighbors() if n.GetAtomicNum() == 8]
        return len(os_) == 2 and atom.GetDegree() == 3
    if atom.GetAtomicNum() == 8 and atom.GetFormalCharge() == -1 and atom.GetDegree() == 1:
        return _nitro_atom(atom.GetNeighbors()[0])
    return False


def has_carbonic_instance(mol) -> bool:
    """True when ``mol`` holds a urea, thiourea, selenourea or carbamate group, in a ring or not."""
    return mol is not None and any(mol.HasSubstructMatch(patt) for _k, patt, _i in _INSTANCE)


def symmetric_carbonic_units(mol) -> Optional[CarbonicUnits]:
    """The identical carbonic units of ``mol`` (see the module docstring), or None."""
    units = covered_carbonic_units(mol)
    if units is None:
        return None
    rank = list(Chem.CanonicalRankAtoms(mol, breakTies=False, includeChirality=True, includeIsotopes=True))
    if len(units.carbons) < 2 or len({rank[c] for c in units.carbons}) != 1:
        return None
    return units


def covered_carbonic_units(mol) -> Optional[CarbonicUnits]:
    """The carbonic instances of ``mol`` read as :func:`symmetric_carbonic_units` reads them -- one fragment, one kind,
    acyclic, sharing no atom, no nitrogen on N, O or an acyl carbon, every other heteroatom in a junior or prefix-only
    group -- but not required to be equivalent (the carbamates of one polyol, ``rules.polyol_dicarbamate``), or None."""
    if mol is None or len(Chem.GetMolFrags(mol)) != 1:
        return None
    if any(a.GetNumRadicalElectrons() for a in mol.GetAtoms()):
        return None
    found: List[Tuple[str, Tuple[int, ...], int]] = []
    for kind, patt, ci in _INSTANCE:
        for m in mol.GetSubstructMatches(patt):
            atoms = m[:-1] if kind == "carbamate" else m
            found.append((kind, tuple(atoms), m[ci]))
    if not found:
        return None
    kinds = {k for k, _a, _c in found}
    if len(kinds) != 1:
        return None
    kind = kinds.pop()
    seen = set()
    for _k, atoms, _c in found:
        if seen & set(atoms):
            return None             # instances share an atom (a condensed urea)
        seen |= set(atoms)
    for _k, atoms, _c in found:
        for i in atoms:
            a = mol.GetAtomWithIdx(i)
            if a.IsInRing() or a.GetFormalCharge():
                return None
            if a.GetAtomicNum() == 7:
                for n in a.GetNeighbors():
                    j = n.GetIdx()
                    if j in atoms:
                        continue
                    if n.GetAtomicNum() != 6 or _acyl_carbon(n):
                        return None
    for a in mol.GetAtoms():
        if a.GetIdx() in seen:
            continue
        if a.GetAtomicNum() == 6:
            if _acyl_carbon(a):
                return None         # an acid, ester, amide or amidine carbon outside the units
        elif a.GetAtomicNum() != 1 and not _covered(a, seen):
            return None
    return CarbonicUnits(kind, tuple(a for _k, a, _c in found), tuple(c for _k, _a, c in found))
