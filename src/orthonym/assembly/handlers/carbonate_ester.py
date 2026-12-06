"""carbonate_ester handler: a molecule whose senior class is one ester of carbonic acid gets its functional class name
('dimethyl carbonate', 'ethyl phenyl carbonate'; ``rules.carbonic_ester``).

Perception reads the carbonate carbon as the 'ester' group, so the predicate is structural: the principal group is
'ester' and every ester match is the one carbonate carbon (or a lactone, which is named as a heterocycle). The ester is
the parent only when nothing senior or of the same class stands beside it (Table 4.1, the Blue Book): no
acid, anhydride or other acid ester, no carbamate (the order of the two class 7b acids is not settled here), no
ion, radical or second part. The handler answers for the molecule asked about only (top level, one neutral fragment):
a nested naming of a fragment or of the neutral analogue of an ion needs another parent. Stereo and isotope layers are
left to later work.

A name this handler returns is kept apart from the descriptive fallback of the oxoacid safety floor
(``namer._p4_oxoacid_anhydride_leak_motif``), which vetoes every GENERAL-class name of a molecule with an acyclic
O-C(=O)-O carbon: :func:`claimed` tells the floor which name was built here, for which molecule.
"""
from __future__ import annotations

import logging
from contextvars import ContextVar
from typing import Any, Optional

from rdkit import Chem

from ..name_tree import NameTreeNode, NamingResult

logger = logging.getLogger(__name__)

#: functional groups of a class senior to the esters or of the same class with another acid (Table 4.1)
_DECLINE_GROUPS = frozenset({
    "carboxylic_acid", "peroxy_acid", "thioic_S_acid", "thioic_O_acid", "dithioic_acid", "selenoic_Se_acid",
    "selenoic_O_acid", "diselenoic_acid", "telluroic_Te_acid", "telluroic_O_acid", "ditelluroic_acid", "imidic_acid",
    "hydroximic_acid", "n_substituted_imidic_acid", "imidothioic_acid", "imidoselenoic_acid", "imidotelluroic_acid",
    "hydrazonic_acid", "hydrazonothioic_acid", "hydrazonoselenoic_acid", "hydrazonotelluroic_acid", "carbamic_acid",
    "sulfonic_acid", "sulfonoperoxoic_acid", "sulfonothioic_S_acid", "sulfonimidic_acid", "sulfinic_acid",
    "sulfinimidic_acid", "sulfenic_acid", "selenonic_acid", "seleninic_acid", "telluronic_acid", "tellurinic_acid",
    "phosphonic_acid", "phosphinic_acid", "arsonic_acid", "arsinic_acid", "stibonic_acid", "stibinic_acid",
    "phosphonous_acid", "phosphinous_acid", "arsonous_acid", "arsinous_acid", "stibonous_acid", "stibinous_acid",
    "boronic_acid", "phosphoric_acid", "sulfuric_acid", "nitric_acid", "carbonic_acid", "anhydride",
    "iminoester", "thioester", "selenoester", "telluroester", "pseudoester", "sulfonic_ester", "sulfinic_ester",
    "ring_n_pseudoester", "carbamate", "carbamimidate",
    "phosphonate_diester", "phosphinate_ester", "arsinate_ester", "stibinate_ester", "phosphate_triester",
    "phosphate_diester", "phosphate_monoester", "phosphite_triester", "sulfate_diester", "sulfate_monoester",
})
#: an ester or acid of a noncarbon centre the groups above may not cover (a borinate, a thiocarbamate O or S ester)
_OTHER_ESTER = tuple(Chem.MolFromSmarts(s) for s in (
    "[B,P,As,Sb,$([S,Se,Te]=O)][OX2,SX2][#6]",
    "[#7][CX3](=[S,Se])[OX2,SX2]",
    "[#7][CX3](=O)[SX2]",
    "[CX3](=[NX2])[OX2;!R][#6]",                # an imidic ester, the N substituted too (class 7a)
    "[Si]([OX2][#6])([OX2])([OX2])[OX2]",       # an ester of silicic acid
))
#: an owner carbon that makes the O an anhydride oxygen (acyl, thioacyl, imidoyl, cyanate)
_ACYL_OWNER = Chem.MolFromSmarts("[#6;$(*=[O,S,Se,Te,N]),$(*#N)]")

#: the names this handler returned, by the canonical SMILES (hydrogens removed) of the molecule named (the last few)
_CLAIMS: ContextVar[Optional[dict]] = ContextVar("carbonate_ester_claims", default=None)
_MAX_CLAIMS = 64


def _key(mol: Any) -> Optional[str]:
    try:
        return Chem.MolToSmiles(Chem.RemoveHs(mol))
    except Exception:  # noqa: BLE001 -- an unreadable structure has no key
        return None


def claimed(mol: Any, name: Optional[str]) -> bool:
    """True when ``name`` is the name this handler built for the molecule ``mol``."""
    claims = _CLAIMS.get()
    if not claims or not name or mol is None:
        return False
    key = _key(mol)
    return key is not None and claims.get(key) == name


def _remember(mol: Any, name: str) -> None:
    key = _key(mol)
    if key is None:
        return
    claims = dict(_CLAIMS.get() or {})
    claims[key] = name
    while len(claims) > _MAX_CLAIMS:
        claims.pop(next(iter(claims)))
    _CLAIMS.set(claims)


def _asked_is_this_molecule(mol: Any) -> bool:
    """The molecule of ``features`` is the input the caller asked about: top level, and that input is one neutral
    fragment with as many heavy atoms (not a fragment of it, not the neutral analogue of an ion, not a part of a
    mixture)."""
    from ..fragment_naming import is_top_level_naming, outermost_name_input
    if not is_top_level_naming():
        return False
    asked = outermost_name_input()
    asked_mol = Chem.MolFromSmiles(asked) if asked else None
    if asked_mol is None or len(Chem.GetMolFrags(asked_mol)) != 1 or not _neutral(asked_mol):
        return False                    # a mixture, an ion or a radical
    if any(a.GetIsotope() for a in asked_mol.GetAtoms()):
        return False                    # a labelled molecule named through its unlabelled skeleton
    if any(a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED for a in asked_mol.GetAtoms()) or any(
            b.GetStereo() != Chem.BondStereo.STEREONONE for b in asked_mol.GetBonds()):
        return False                    # a stereo layer, named later through the skeleton without it
    return _key(asked_mol) is not None and _key(asked_mol) == _key(mol)


def _neutral(mol: Any) -> bool:
    """A neutral species with no radical: charge-separated neutral groups such as a nitro group count as neutral
    (``perception.ions.detect_species_type``)."""
    if any(a.GetNumRadicalElectrons() for a in mol.GetAtoms()):
        return False
    if not any(a.GetFormalCharge() for a in mol.GetAtoms()):
        return True
    from ...perception.ions import detect_species_type
    return detect_species_type(mol) == "neutral"


def _is_carbonate_ester(features: Any) -> bool:
    """The senior class of the molecule is one carbonate diester, phase 1 shapes only."""
    mol = getattr(features, "mol", None)
    if mol is None or getattr(features, "principal_group", None) != "ester":
        return False
    from ...rules.carbonic_ester import carbonate_unit
    unit = carbonate_unit(mol)
    if unit is None:
        return False
    carbon, _o1, c1, _o2, c2 = unit
    groups = getattr(features, "functional_groups", {}) or {}
    if any(groups.get(key) for key in _DECLINE_GROUPS):
        return False
    # every ester match is the carbonate carbon or the carbonyl carbon of a lactone (a heterocycle, no ester)
    if any(m[0] != carbon and not mol.GetAtomWithIdx(m[0]).IsInRing() for m in groups.get("ester", [])):
        return False
    if any(mol.HasSubstructMatch(p) for p in _OTHER_ESTER):
        return False
    acyl = {m[0] for m in mol.GetSubstructMatches(_ACYL_OWNER)}
    if c1 in acyl or c2 in acyl:
        return False
    if not _neutral(mol) or any(a.GetIsotope() for a in mol.GetAtoms()):
        return False
    if any(a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED for a in mol.GetAtoms()) or any(
            b.GetStereo() != Chem.BondStereo.STEREONONE for b in mol.GetBonds()):
        return False
    return _asked_is_this_molecule(mol)


def name_carbonate_ester(features: Any, mol: Any = None, style: str = "pin") -> Optional[NamingResult]:
    """Direct-return carbonate-ester handler."""
    from ...rules.carbonic_ester import carbonate_unit, name_carbonate_diester
    from ..candidate_pool import get_current_pool

    unit = carbonate_unit(features.mol)
    if unit is None:
        return None
    carbon, o1, _c1, o2, _c2 = unit
    name = name_carbonate_diester(features.mol, carbon, o1, o2)
    if not name:
        return None
    pool = get_current_pool()
    cand = pool.add(name, "carbonate_ester", features)
    if cand is None:
        return None
    final_name = cand.name
    # a polyol that also holds the ester of another acid ('methyl 2-(nitrosooxy)ethyl carbonate'): a name with one anion
    # and the other ester as a prefix is method (2), no PIN (the Blue Book)
    from ...rules.polyol_mixed_anion import record_mixed_anion_polyol_non_pin
    record_mixed_anion_polyol_non_pin(features.mol, final_name, ("C",))
    _remember(features.mol, final_name)
    return NamingResult(
        name=final_name,
        tree=NameTreeNode(parent_stem=final_name, class_id="carbonate_ester", iupac_section_cite="P-65.6.3.2",
                          fragment_legacy=final_name),
        atom_to_locant_hint=None,
    )


__all__ = ["claimed", "name_carbonate_ester", "_is_carbonate_ester"]
