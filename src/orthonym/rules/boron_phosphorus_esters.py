"""Esters of the boron acids and of the phosphorus(III) acids that carry carbon groups on the centre: borates,
boronates, borinates, phosphonites and phosphinites, named by functional class.

Heading "Esters of mononuclear noncarbon oxoacids" (the Blue Book): "Esters of mononuclear noncarbon acids are
named in the same way as esters of organic acids ... Alkyl groups, aryl groups, etc. are cited as separate words, in
alphanumerical order when more than one, and followed by the name of the appropriate anion": 'methyl
diphenylphosphinite (PIN)', 'phenyl dimethylborinate (PIN)', 'methyl bis(1-hydroxybutan-2-yl)borinate
(PIN)'. Heading "General methodology" of the esters: "All preferred IUPAC names for esters are named
by functional class nomenclature." The names boric acid, boronic acid and borinic acid "are preferred IUPAC names for
deriving the names of the corresponding salts, esters, or anhydrides; or when the hydrogen atom(s) attached to the boron
atom is (are) substituted" ('disodium methylboronate (PIN)').

The carbon groups on the centre are the substituents of one mononuclear centre and are cited as the acids cite them
('methyl(phenyl)phosphinic acid (PIN)'``phosphorus._build_substituent_string``, the writer of the phosphinate
esters). The descriptor of a stereogenic phosphorus stands in front of the anion word, the ester groups before it:
'methyl (S)-[methyl(phenyl)phosphinate] (PIN)' (``phosphorus._acid_word_with_descriptor``).

The producer is asked by ``inorganic_acids.name_inorganic_acid``, a route that names the whole molecule before the
principal characteristic group is chosen. So it names a molecule only when the ester is its senior class: an acid, an
anhydride, another ester (of a carbon acid or of a noncarbon acid, nitrates and nitrites included), an acid halide, an
ion, a zwitterion or a radical anywhere in the molecule, or a second boron or phosphorus atom, and it declines. It names
only the molecule the caller gave, never a piece of it that a nested call names. It
declines too where the class is another one or the name is built elsewhere: a phosphite P(OR)3 (its own producer), an
OH, H, S, N, halogen or cyano group on the centre, a centre in a ring (a cyclic ester is named as a heterocycle,
'1,3,2-dioxaborolane'), an acyl group on the ester oxygen ('acetic dimethylborinic anhydride (PIN)', an
anhydride), an isotopic label, and a stereo unit the name would not express.
"""
from typing import List, Optional, Set

from rdkit import Chem

#: the anion of the ester, by centre and number of carbon groups on it (the acids: boric, boronic, borinic, phosphonous,
#: phosphinous). A phosphite P(OR)3 is named by ``phosphorus.name_phosphate_ester``.
_ANION = {("B", 0): "borate", ("B", 1): "boronate", ("B", 2): "borinate",
          ("P", 1): "phosphonite", ("P", 2): "phosphinite"}

#: the elements a molecule of the class may hold (a metal, arsenic, selenium, ... declines; a second B or P atom is read
#: by the count of centres)
_ELEMENTS = frozenset(("B", "P", "C", "H", "N", "O", "S", "F", "Cl", "Br", "I", "Si"))

#: groups whose charges cancel inside the group (nitro, azide, diazo, isocyanide): no ion
_CHARGE_CANCELLING = tuple(Chem.MolFromSmarts(s) for s in (
    "[N+](=O)[O-]", "[#7]=[N+]=[N-]", "[#7-]-[N+]#N", "[#6]=[N+]=[N-]", "[#6-]-[N+]#N", "[#6]-[N+]#[C-]"))

#: classes at or above these esters, or the acid pseudohalides (class 10, below the esters, whose prefixes are not built
#: here; the perceived principal group reads the acid halides), that the perceived principal group does not always show
#: (Table 4.1, the Blue Book)
_SENIOR_UNSEEN = tuple(Chem.MolFromSmarts(s) for s in (
    # an acid, ester or anhydride of a noncarbon oxoacid (a nitrate or a nitrite in either drawing: 'pentyl nitrite
    # (PIN)')
    "[!#6;!#1](=[O,S,Se,Te,N])[OX2,SX2]",
    "[B,Si,P,As,Sb,S,Se,Te][OX2H1,SX2H1]",       # an acid of a noncarbon centre
    "[#7X3]([OX2H1])[OX2H1]",                    # an azonous acid, "senior to an ester"
    # an acyclic ester, pseudoester or anhydride of a carbon acid (carbonates, carbamates and imidates too); "lactones
    # and other cyclic esters are named as heterocycles", so a ring bond is left to the principal group
    "[CX3](=[O,S,Se,Te,N])!@[OX2,SX2,SeX2,TeX2][!#1]",
    "[SiX4]([OX2,SX2])([OX2,SX2])([OX2,SX2])[OX2,SX2]",    # an ester of silicic acid
    "[F,Cl,Br,I,SX2,SeX2,TeX2]-[OX2]-[#6]",      # an ester of a hypohalous or sulfenic acid (hypofluorite)
    "[#6][OX2,SX2]C#N",                          # a cyanate or thiocyanate (an ester of cyanic acid)
    "[CX3](=[O,S,N])C#N",                        # an acid cyanide (a thioacyl or imidoyl one is read as a nitrile)
))


def _ester_oxygen_ok(o, centre_idx: int) -> bool:
    """The O of an ester group on the centre: two bonds, the other to a carbon that carries no double or triple bond to
    a heteroatom (an acyl or imidoyl group on the O makes an anhydride; an O-C#N a cyanic anhydride). A charge
    is read by ``_one_neutral_part``."""
    if o.GetDegree() != 2:
        return False
    root = next(x for x in o.GetNeighbors() if x.GetIdx() != centre_idx)
    if root.GetSymbol() != "C":
        return False
    return not any(b.GetBondType() in (Chem.BondType.DOUBLE, Chem.BondType.TRIPLE)
                   and b.GetOtherAtom(root).GetAtomicNum() not in (1, 6) for b in root.GetBonds())


def _is_cyano_carbon(c) -> bool:
    """A carbon triple-bonded to a nitrogen: a cyanide on the centre is cited by a replacement infix of the acid
    ('phosphorocyanidite', the Blue Book), not as a carbon group."""
    return any(b.GetBondType() == Chem.BondType.TRIPLE and b.GetOtherAtom(c).GetSymbol() == "N" for b in c.GetBonds())


def _centre_shape(centre):
    """``(carbon neighbours, ester oxygens)`` of an acyclic, three-coordinate B or P with single bonds to carbon groups
    (no cyanide) and O-carbon ester groups only, else None (no ester group at all: no entry of ``_ANION``). A charge or
    a radical is read by ``_one_neutral_part``; three bonds to heavy atoms leave no H on a neutral B or P."""
    if centre.IsInRing() or centre.GetDegree() != 3:
        return None
    c_ligands: List[int] = []
    ester_oxygens: List[int] = []
    for b in centre.GetBonds():
        if b.GetBondType() != Chem.BondType.SINGLE:
            return None
        nb = b.GetOtherAtom(centre)
        if nb.GetSymbol() == "C" and not _is_cyano_carbon(nb):
            c_ligands.append(nb.GetIdx())
        elif nb.GetSymbol() == "O" and _ester_oxygen_ok(nb, centre.GetIdx()):
            ester_oxygens.append(nb.GetIdx())
        else:
            return None
    return c_ligands, ester_oxygens


def _one_neutral_part(mol) -> bool:
    """One part, no isotope label, no radical, no charged atom outside a charge-cancelling group (so no ion and no
    zwitterion), and no element outside ``_ELEMENTS``."""
    if len(Chem.GetMolFrags(mol)) != 1:
        return False
    for a in mol.GetAtoms():
        if a.GetIsotope() or a.GetNumRadicalElectrons():
            return False
        if a.GetSymbol() not in _ELEMENTS:
            return False
    charged = {a.GetIdx() for a in mol.GetAtoms() if a.GetFormalCharge()}
    if charged:
        paired = {i for p in _CHARGE_CANCELLING for m in mol.GetSubstructMatches(p) for i in m}
        if charged - paired:
            return False
    return True


def _ester_is_senior(mol) -> bool:
    """True when no class at or above these esters is in the molecule: the perceived principal group is none or a
    class below the esters (Table 4.1, the Blue Book; the reading of ``principal_group_is_junior_to_esters``,
    which the nitrite and nitrate esters use), and no group of ``_SENIOR_UNSEEN`` is present."""
    from ..assembly.handlers.nitrite_ester import principal_group_is_junior_to_esters
    from ..assembly.strict_ring_prefix import principal_group
    if any(mol.HasSubstructMatch(p) for p in _SENIOR_UNSEEN):
        return False
    return principal_group_is_junior_to_esters(principal_group(mol)[0])


def _branch(mol, start: int, centre_idx: int) -> Set[int]:
    """The atoms reachable from ``start`` without crossing the centre (the centre is acyclic: one branch per bond)."""
    frag: Set[int] = set()
    stack = [start]
    while stack:
        a = stack.pop()
        if a in frag:
            continue
        frag.add(a)
        stack.extend(nb.GetIdx() for nb in mol.GetAtomWithIdx(a).GetNeighbors()
                     if nb.GetIdx() != centre_idx and nb.GetIdx() not in frag)
    return frag


def _token_ok(mol, token, frag, has_stereo: bool) -> bool:
    """A one-word substituent name that expresses exactly the stereo units inside its fragment."""
    from ..errors import is_refusal_sentinel
    from .stereochemistry import (
        count_defined_stereo_in_fragment,
        count_expressed_stereo_descriptors,
    )
    if not token or not isinstance(token, str) or is_refusal_sentinel(token) or " " in token:
        return False
    defined = count_defined_stereo_in_fragment(mol, frozenset(frag)) if has_stereo else 0
    return count_expressed_stereo_descriptors(token) == defined


def name_boron_phosphorus_ester(mol) -> Optional[str]:
    """The functional-class name of the ester of a boron acid or of a phosphorus(III) acid with a carbon group on the
    centre (module docstring): 'phenyl dimethylborinate', 'trimethyl borate', 'dimethyl phenylboronate', 'methyl
    diphenylphosphinite', 'diethyl phenylphosphonite'; None off the class. Reads the molecule only (the CIP labels of
    the stereo check are the one cached perception it writes)."""
    if mol is None:
        return None
    centres = [a for a in mol.GetAtoms() if a.GetSymbol() in ("B", "P")]
    if len(centres) != 1:
        return None
    centre = centres[0]
    shape = _centre_shape(centre)
    if shape is None:
        return None
    c_ligands, ester_oxygens = shape
    anion = _ANION.get((centre.GetSymbol(), len(c_ligands)))
    if anion is None:
        return None
    centre_idx = centre.GetIdx()
    from .charged_router import _is_the_callers_input
    if not _is_the_callers_input(mol):
        # a piece of the caller's molecule named by a nested call (the parent of an N-oxide, the alcohol part of a
        # carboxylic ester, a component of a mixture, the unlabelled form of a labelled one) keeps the name it had:
        # the caller builds its own name from it and reads a substitutive name there
        return None
    if not _one_neutral_part(mol) or not _ester_is_senior(mol):
        return None

    from ..assembly.substituent_enumerator import name_substituent
    from .phosphorus import (
        _assemble_p_owner_text,
        _build_substituent_string,
        _has_stereo,
        _p_ester_owner_group,
    )
    has_stereo = _has_stereo(mol)
    # the branches of an acyclic centre whose neighbours are all C or O cover its one part: no atom is left out
    owners: List[str] = []
    for o_idx in ester_oxygens:
        got = _p_ester_owner_group(mol, o_idx, centre_idx)
        if got is None or not _token_ok(mol, got[0], got[1], has_stereo):
            return None
        owners.append(got[0])
    ligands: List[str] = []
    for c_idx in c_ligands:
        frag = _branch(mol, c_idx, centre_idx)
        try:
            token = name_substituent(mol, frozenset(frag), c_idx, allow_mancude=True)
        except Exception:  # noqa: BLE001 - a producer bug must degrade, not crash
            return None
        if not _token_ok(mol, token, frag, has_stereo):
            return None
        ligands.append(token)
    block = _build_substituent_string(ligands) if ligands else ""
    if block is None:
        return None
    anion_word = block + anion
    if centre.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED:
        anion_word = _centre_descriptor(mol, centre, anion_word)
        if anion_word is None:
            return None
    return f"{_assemble_p_owner_text(owners)} {anion_word}"


def _centre_descriptor(mol, centre, anion_word: str) -> Optional[str]:
    """``anion_word`` with the R/S descriptor of a stereogenic phosphorus in front of it (module docstring); the word
    unchanged when the tagged centre is no stereo unit (two equal groups; RDKit keeps no tag on a planar boron); None
    for a stereogenic centre the labeller gives no R/S."""
    from .phosphorus import _acid_word_with_descriptor
    from .stereochemistry import count_defined_stereo_in_fragment
    worded = _acid_word_with_descriptor(Chem.Mol(mol), centre.GetIdx(), anion_word)
    if worded != anion_word:
        # The book places the descriptor of a phosphorus acid ester for the four-coordinate esters only
        # (the Blue Book); its one three-coordinate ester, 'ethyl (R)-4-nitrobenzene-1-sulfinate (PIN)'
        # (the Blue Book), writes no enclosing marks, so the spelling for a P(III) ester is contested: the
        # name ships below the PIN label.
        from ..metrics.provenance import record_non_pin_label
        record_non_pin_label(worded, rule="P-93.3.3.2", detail="no rule sentence or example gives the descriptor of a "
                             "three-coordinate phosphorus ester; contested spelling")
        return worded
    return anion_word if count_defined_stereo_in_fragment(mol, frozenset((centre.GetIdx(),))) == 0 else None
