"""The free N-substituted carbamimidic acids, R2N-C(=NR')-XH (X = O, S, Se): 'N-methylcarbamimidothioic acid'.

The Blue Book retains 'carbamimidic acid' for H2N-C(=NH)-OH as the preferred IUPAC name, substituted on its nitrogen atoms
('N-ethyl-N-methylcarbamimidic acid (PIN)'; the Blue Book), and modifies it by chalcogen
atoms "in the same way as 'carbamic acid'" ('carbamimidothioic acid (PIN)'; the Blue Book).
"Substitution of formic acid is not recommended for generation of these names" (the Blue Book), so
'imino(methylamino)(sulfanyl)methane' is not the PIN. "In preferred IUPAC names, derivatives of carbamimidic acid are
named using the locants N and N′" (the Blue Book), the chalcogen analogues likewise
(the Blue Book).

Perception reads these acids as an 'amidine' with a thiol, a selenol or an OH on its carbon (the OH has no group key);
the carbamic acid handler (``handlers.carbamic_acid``) names them here when that amidine is the principal group, with the
N/N' prefixes of the carbamimidate esters (``handlers.imidate.carbamimidic_n_prefix``). Every limit below declines to
today's name: the handler dispatch goes on to the next handler when this one returns None.
"""
from __future__ import annotations

from typing import Any, Optional

from rdkit import Chem

#: the acid word by the atomic number of the chalcogen of the XH group
STEMS = {8: 'carbamimidic acid', 16: 'carbamimidothioic acid', 34: 'carbamimidoselenoic acid'}
#: the acid group: an amino N, the carbon, an imino N, the XH; no ring atom, no charge
_SITE = Chem.MolFromSmarts('[NX3;+0;!R][CX3;+0;!R](=[NX2;+0;!R])[OX2H1,SX2H1,SeX2H1]')
#: another acid of carbon: a C(=O|S|Se|Te|N)-XH outside the site (a carboxylic, a thio or an imidic acid)
_CARBON_ACID = Chem.MolFromSmarts('[#6](=[#7,#8,#16,#34,#52])[#8,#16,#34,#52;X2H1]')
#: an XH on the central atom of an oxoacid or its ester (phosphoric, phosphonic, sulfuric, sulfonic, boronic ...)
_OXOACID = Chem.MolFromSmarts('[P,As,Sb,S,Se,Te,B][#8,#16,#34,#52;X2H1]')
_NITRO = Chem.MolFromSmarts('[N+](=O)[O-]')
_MULTIPLE = (Chem.BondType.DOUBLE, Chem.BondType.TRIPLE)


def carbamimidic_unit(features: Any) -> Optional[tuple]:
    """``(stem, amino N, carbon, imino N)`` when the principal group of ``features`` is the amidine of the one
    carbamimidic acid group of the molecule and the acid is named here, else None. A test of the structure, and of the
    input the outermost name() call was given (no naming)."""
    if getattr(features, 'principal_group', None) != 'amidine':
        return None
    mol = features.mol
    # one part: a mixture names its parts one at a time (an HX adduct reaches here whole)
    if len(Chem.GetMolFrags(mol)) != 1:
        return None
    matches = mol.GetSubstructMatches(_SITE)
    if len(matches) != 1:
        return None
    amino_n, c_idx, imino_n, x_idx = matches[0]
    core = {amino_n, c_idx, imino_n, x_idx}
    # no nuclide label (a labelled acid is the isotope producer's) and no stereo: neither is built here
    if any(a.GetIsotope() or a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED for a in mol.GetAtoms()):
        return None
    if any(b.GetStereo() != Chem.BondStereo.STEREONONE for b in mol.GetBonds()):
        return None
    # ions are senior to the acids; a charge-separated nitro group is neutral
    if _charged_outside_nitro(mol):
        return None
    for n_idx in (amino_n, imino_n):
        for nb in mol.GetAtomWithIdx(n_idx).GetNeighbors():
            if nb.GetIdx() == c_idx or nb.GetAtomicNum() == 1:
                continue
            # a heteroatom on a nitrogen: an amino N-N is 'hydrazinecarboximidic acid', an imino
            # N-N the 'hydrazono' infix; N-O, N-S, N-P are not built
            if nb.GetAtomicNum() != 6:
                return None
            # an acyl-type carbon (a carbamoyl, an alkoxycarbonyl, a carbamimidoyl, a cyano group) makes a condensed
            # carbonic acid: 'imidodicarbonic acid' ('2-imidodicarbonic acid (PIN)')
            if any(b.GetBondType() in _MULTIPLE and b.GetOtherAtom(nb).GetAtomicNum() not in (1, 6)
                   for b in nb.GetBonds()):
                return None
    # a ring atom perceived aromatic with an exocyclic double bond (a pyrimidinedione, a pyridone, an iminotriazine, in
    # either drawing): the substituent namer writes such a ring prefix without its hydro prefixes ('2,6-dioxopyrimidin-
    # 4-yl' for '2,6-dioxo-1,2,3,6-tetrahydropyrimidin-4-yl'; '1,3-dioxo-1,3-dihydro-2H-isoindol-2-yl (preferred
    # prefix)'), so it is not cited here
    if any(a.GetIsAromatic() and any(b.GetBondType() == Chem.BondType.DOUBLE and not b.GetOtherAtom(a).GetIsAromatic()
                                     for b in a.GetBonds()) for a in mol.GetAtoms()):
        return None
    # Table 4.1: the acid is class 7b and ranks nothing here against another acid: beside any other
    # acid group it names nothing
    for key, found in (getattr(features, 'functional_groups', None) or {}).items():
        if 'acid' in key and any(not set(m) <= core for m in found):
            return None
    for patt in (_CARBON_ACID, _OXOACID):
        if any(not set(m) <= core for m in mol.GetSubstructMatches(patt)):
            return None
    # only the molecule the name() call was asked to name: a component of an adduct, the neutral copy of an anion and a
    # capped fragment keep their names (their parents rank this acid as an amidine); and not the unlabelled copy of a
    # labelled input nor the neutral copy of a zwitterion drawing (the formula test sees neither a nuclide nor a hydron
    # moved between two atoms)
    from .universal_halane import names_the_input
    if not names_the_input(mol) or _input_drawn_otherwise():
        return None
    return STEMS[mol.GetAtomWithIdx(x_idx).GetAtomicNum()], amino_n, c_idx, imino_n


def _charged_outside_nitro(mol) -> bool:
    nitro = {i for m in mol.GetSubstructMatches(_NITRO) for i in (m[0], m[2])}
    return any(a.GetFormalCharge() and a.GetIdx() not in nitro for a in mol.GetAtoms())


def _input_drawn_otherwise() -> bool:
    """True when the outermost name() call names a molecule with a nuclide label or a charge outside nitro groups."""
    from .fragment_naming import outermost_name_input
    outer = outermost_name_input()
    given = Chem.MolFromSmiles(outer) if outer else None
    return given is not None and (any(a.GetIsotope() for a in given.GetAtoms()) or _charged_outside_nitro(given))


def carbamimidic_acid_name(features: Any) -> Optional[str]:
    """'N-methylcarbamimidothioic acid', "N-(2-methylphenyl)-N'-phenylcarbamimidothioic acid", else None: an N-group the
    prefix block cannot name, or a name that does not read back to the input's full InChIKey (a None return lets the
    next handler name the molecule)."""
    unit = carbamimidic_unit(features)
    if unit is None:
        return None
    stem, amino_n, c_idx, imino_n = unit
    from .handlers.imidate import carbamimidic_n_prefix
    prefix = carbamimidic_n_prefix(features.mol, c_idx, imino_n, amino_n)
    if prefix is None:
        return None
    name = prefix + stem
    from ..rules.charged_router import _full_inchikey_rt_ok
    return name if _full_inchikey_rt_ok(features.mol, name) else None
