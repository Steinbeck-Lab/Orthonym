"""
Salt and zwitterion naming rules per IUPAC 2013.

Handles naming of:
- Salts: Compositional nomenclature (cation + anion as separate words)
- Zwitterions: Internal ion pairs with combined suffixes

IUPAC 2013 References:
- Anion nomenclature
- Cation nomenclature
- Zwitterion nomenclature

Key naming patterns:
- Salts: "cation anion" format (sodium acetate, ammonium chloride)
- Zwitterions: base name with ionic suffixes (2-azaniumylacetate)
- Multiple ions: alphabetized cations before alphabetized anions
- Stoichiometry: multiplicative prefixes for repeated ions (diacetate)
"""

import contextvars
import itertools
import re
from collections import Counter
from typing import Any, Dict, List

import re

from rdkit import Chem

from ..data.ion_retained_names import INORGANIC_CATIONS
from ..data.chain_names import multiplying_prefix
from ..data.multipliers import multiplier_table
from ..errors import is_failure_name
from ..perception.ions import get_ion_sites, parse_salt_fragments
from ..perception.metals import assembly_has_out_of_scope_metal
from .ions import name_anion, name_cation
from .metal_atoms import inorganic_anion_word
from .salt_multiplier import is_unsubstituted_locanted_word
from .ion_order import in_citation_order, ion_citation_key
from ..perception.smarts_cache import compiled as _compiled_smarts

# B2: basic (protonatable) amine nitrogen -- an sp3 N that is not an amide,
# sulfonamide, N-oxide/N-N/N-halide, nitro, or already-charged/aromatic N. Used
# by the [H+]-diamine-hemisalt transform to place a floating proton.
_BASIC_AMINE_N = Chem.MolFromSmarts(
    "[NX3;!$([NX3]=*);!$([NX3][CX3]=[OX1,SX1]);!$([NX3][SX4]);"
    "!$([NX3][#7,#8]);!$([N+]);!$([n])]")


# === VARIABLE-VALENCE METALS (charged-species fix, 169.6 caveat /) ===
# Metals that exhibit more than one common oxidation state and therefore carry a
# Stock oxidation-state numeral in their salt cation word (.4.2.2 /):
# e.g. gold(I) chloride, iron(II/III). FIXED-valence metals (group 1/2, Al, Zn, Ag,
# Sc, Ge, ...) do NOT carry a Stock numeral (sodium chloride, calcium dichloride).
# This restores the 169.6-pre 'gold(I) chloride' that the salt path regressed to
# 'gold chloride' (audit Dim-08 §B Cause 2, with the framing correction).
_VARIABLE_VALENCE_METALS = frozenset({
    "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu",          # 3d transition (variable)
    "Mo", "W", "Tc", "Re", "Ru", "Os", "Rh", "Ir", "Pd", "Pt",  # 4d/5d transition
    "Au", "Hg", "Sn", "Pb", "Tl", "Sb", "Bi", "Ce", "Eu", "Sm", "Yb", "U",
})


def _with_stock_if_variable_valence(frag_mol, word: str) -> str:
    """Append the Stock oxidation-state numeral to a salt cation word IFF the cation
    is a MONATOMIC variable-valence metal (.4.2.2). For a monatomic metal cation
    the oxidation state equals the formal charge. Fixed-valence metals are unchanged."""
    if frag_mol.GetNumHeavyAtoms() != 1:
        return word
    atom = frag_mol.GetAtomWithIdx(0)
    if atom.GetSymbol() not in _VARIABLE_VALENCE_METALS:
        return word
    ox = atom.GetFormalCharge()
    if ox <= 0:
        return word
    try:
        from .organometallics import _to_roman
        return f"{word}({_to_roman(ox)})"
    except (ValueError, ImportError):
        return word


# === STOICHIOMETRIC PREFIXES ===

STOICHIOMETRIC_PREFIXES = multiplier_table(10)


# /: a COMPOSITE ion is multiplied
# with the enclosing multipliers bis/tris/tetrakis (name wrapped in parens),
# NOT the simple di/tri/tetra (which are glued directly onto the name).
COMPLEX_STOICHIOMETRIC_PREFIXES: Dict[int, str] = multiplier_table(10, kind='complex')


# / (avoid-ambiguity): a bare mononuclear-oxoanion word W
# whose SIMPLE-multiplied form ``di<W>`` is ITSELF a real OPSIN word for a
# DIFFERENT, condensed poly species (pyro/di-nuclear). For those the ``di``/``tri``
# multiplier collides — ``diphosphate`` = P2O7 (pyrophosphate), not 2×PO4;
# ``disulfate`` = S2O7; ``dicarbonate`` = C2O5; ``dihydrogen sulfate`` = neutral
# H2SO4 — so a count≥2 salt of W MUST take the enclosing multiplier bis(W)/tris(W).
# Emitting ``di<W>`` names the wrong molecule (then suppresses it, so the
# salt needlessly ABSTAINS even though ``bis(W)`` round-trips).
#
# COMPLETE + EXACT-MATCH set — every entry VERIFIED 2026-08-23 by
# internal notes + a temp dir
# probe_di_collision_complete.py: for each W, opsin_parse("di"+W) returns a SINGLE
# connected RDKit fragment (a distinct condensed species). Probed the full
# candidate universe = every INORGANIC_ANIONS value + every single-word oxoanion
# the salt anion-naming path can emit + controls; controls
# (acetate/chloride/bromide/benzoate/methanesulfonate/…) did NOT collide and are
# absent. ``azanide``/``phosphonate`` also collide as bare words but are covered —
# together with their SUBSTITUTED parents (methylphosphonate, …) — by the retained
# ``endswith`` clause below, so they are deliberately not duplicated here.
# Enclosing forms (bis/tris) RT-verified for every reachable member; the only
# currently-passing count≥2 rows (Al2(SO4)3 → trisulfate, hexasodium trisulfite)
# move to tris(sulfate)/tris(sulfite), both RT-valid → 0 regressions.
_DI_COLLISION_ANIONS = frozenset({
    'amidosulfate', 'borate', 'carbonate', 'chromate', 'germanate',
    'hydrogen sulfate', 'peroxydisulfate', 'phosphate', 'phosphite', 'selenate',
    'selenide', 'selenite', 'silicate', 'sulfate', 'sulfite', 'tellurate',
    'tellurite', 'thiosulfate', 'thiosulfite',
})


# (the Blue Book, under Cationic centers on
# characteristic groups): the cationic suffixes of Table 7.4 -- 'amidium',
# 'carboxamidium', 'imidium', 'carboximidium', 'nitrilium', 'carbonitrilium',
# 'aminium', 'iminium' -- are formed by adding 'ium' to the basic suffix, and
# "These cationic suffixes are used with the multiplying prefixes 'bis', 'tris',
# etc. to denote multiplicity"; 'bis', 'tris' are used
# "before suffixes that are composed of two or more cumulative suffixes", with
# 'bis(ylium)' and 'bis(nitrilium)'. A salt multiplies the whole cation, and the
# Blue Book's one PIN of a multiplied organic cation keeps the derived multiplier:
# 'bis(methanaminium) sulfate (PIN)'. Endings of the cation
# word as the organic cation namer derived it (each covers its 'carbo' form).
_CUMULATIVE_CATION_SUFFIXES = ('aminium', 'iminium', 'amidium', 'imidium',
                               'nitrilium', 'ylium')

# parent cations of the mononuclear parent hydrides ('azanium
# (preselected name)', 'sulfanium', 'chloranium', ...) and 'hydrazinium'
# ('pentamethylhydrazinium (PIN)'). A cation word that ends in one of
# them after some prefix text is a SUBSTITUTED parent cation ('trimethylsulfanium',
# 'diphenyliodanium', 'methylsulfanium'), and "any component
# which is substituted automatically requires use of the multiplicative forms
# 'bis', 'tris', etc.".
_PARENT_CATION_WORDS = (
    'azanium', 'phosphanium', 'arsanium', 'stibanium', 'bismuthanium',
    'oxidanium', 'sulfanium', 'selanium', 'tellanium',
    'fluoranium', 'chloranium', 'bromanium', 'iodanium', 'hydrazinium',
)


def _organic_cation_takes_derived_multiplier(name: str) -> bool:
    """True if an ORGANIC cation word (one the organic cation namer built) takes
    bis/tris/... when the salt multiplies it: a cation named with a cumulative
    cationic suffix ('methanaminium' -> 'bis(methanaminium)',
    ) or a substituted parent cation ('trimethylsulfanium'
    -> 'bis(trimethylsulfanium)'). A cation with a retained name
    plus 'ium' ('anilinium', 'guanidinium'; "Retained names ... are
    modified by adding the suffix 'ium' to the name of the neutral entity") keeps
    'di' (retained names), as the monoatomic cations do ('disodium
    carbonate (PIN)')."""
    if name.endswith(_CUMULATIVE_CATION_SUFFIXES):
        return True
    return any(name.endswith(w) and len(name) > len(w)
               for w in _PARENT_CATION_WORDS)


def _ion_needs_enclosing_multiplier(name: str, *, organic_cation: bool = False) -> bool:
    """True if an ion name must take bis(...)/tris(...) rather than di.../tri...

    Applied to BOTH anion and cation words (called from
    _apply_stoichiometric_prefix, which formats both halves of a salt) —
    hence "ion", not "anion", in the name.

    Orthonym's 0-wrong gate IS OPSIN round-trip, so the trigger set matches
    OPSIN 2.9.0's grammar (probe_salt_spelling.py, 2026-08-23) — STRICTER than
    a naive multiplier predicate that never validates against
    OPSIN and would emit simple `di` for `2-hydroxypropanoate` (OPSIN rejects
    `di2-hydroxypropanoate`). This is a dedicated salt predicate on purpose;
    do NOT reuse the substituent-tuned is_complex_substituent/get_multiplier_prefix
    (see the ⛔ warning in get_multiplier_prefix's docstring, commit b3f6ce7c).

    Composite when the ion name:
      - is a bare mononuclear-oxoanion word whose ``di<name>`` collides with a
        real condensed poly species (``_DI_COLLISION_ANIONS``, e.g. phosphate →
        diphosphate=P2O7), or
      - contains '(' , ')' or a space (already enclosed / multi-word), or
      - contains any digit (a locant; `di<name>` fuses ambiguously), or
      - contains '-' (catches no-digit stereo prefixes: D-/L-), or
      - starts with a multiplier word, or ends with a stem-collision suffix
        where a bare `di-` would fuse into a different word (carried from
        where a bare `di-` would fuse into a different word).
    """
    if name in _DI_COLLISION_ANIONS:
        return True
    if organic_cation and _organic_cation_takes_derived_multiplier(name):
        return True
    if '(' in name or ')' in name or ' ' in name:
        return True
    if any(ch.isdigit() for ch in name):
        return True
    # carve-out (shared primitive): an italicized-led simple ion word
    # ('tert-butoxide') takes the plain multiplier with a hyphen,
    # 'magnesium di-tert-butoxide' (cf. '1,2-di-*tert*-butylbenzene (PIN)',
    # the Blue Book; OPSIN 2.9.0 exact); _apply_stoichiometric_prefix adds
    # the hyphen. j7, TRIAGE g7 C20.
    from ..assembly.naming_utils import italicized_prefix_is_bare
    if italicized_prefix_is_bare(name):
        return False
    if '-' in name:
        return True
    # BREADTH-UNVERIFIED (Milestone C3, salt breadth program): the endswith
    # stem-collision check below was not confirmed against an OPSIN round-trip
    # witness at A1 time -- revisit with an OPSIN-RT check when C3 reaches this area.
    # A word that begins with a multiplying prefix is enclosed (
    # the Blue Book 'di(dodecyl)', 'di(tridecyl)'), and one that is substituted
    # takes bis/tris: 'di' and 'tri' belong to the list as
    # much as 'tetra' does -- 'calcium ditrifluoroacetate', 'calcium
    # didichloroacetate' and 'ditrimethylsulfanium sulfate' shipped pin_verified;
    # 'calcium bis(trifluoroacetate)', 'calcium bis(dichloroacetate)',
    # 'bis(trimethylsulfanium) sulfate' (OPSIN 2.9.0 full-key exact, texts job).
    if name.startswith(('bis', 'tris', 'tetrakis', 'di', 'tri', 'tetra', 'penta',
                        'hexa')):
        return True
    if name.endswith(('azanide', 'phosphinate', 'phosphonate')):
        return True
    # The anion of a mononuclear parent hydride ('azanetriide', 'phosphanetriide',
    # 'sulfanediide'; the Blue Book): 'di' before it reads
    # as the anion of the dinuclear hydride ('diphosphanetriide', of diphosphane),
    # a component "ambiguous if multiplied by ... 'di', 'tri'" (
    #), so it takes 'bis': 'trimagnesium bis(phosphanetriide)'. So does the 'uide' anion of
    # such a hydride: 'diboranuide' reads as an anion of diborane,
    # 'magnesium bis(boranuide)'.
    from .ions import _MONONUCLEAR_ANION_PARENT, _UIDE_STEMS
    for parent, _bonding in _MONONUCLEAR_ANION_PARENT.values():
        stem = parent[:-1]
        if name.startswith(stem) and name[len(stem):] in (
                'ide', 'ediide', 'etriide', 'etetraide', 'uide'):
            return True
    # the 'uide' anion of a mononuclear hydride, substituted or not: 'bis(alumanuide)', 'bis(methylalumanuide)'
    return any(name.endswith(parent[:-1] + 'uide') for parent in _UIDE_STEMS.values())


# === AMINO ACID ZWITTERION PATTERNS ===

# SMARTS for alpha-amino acid zwitterion pattern
ALPHA_AA_ZWITTERION = '[NX4+;H3][CX4][CX3](=[OX1])[OX1-]'

# SMARTS for beta-amino acid zwitterion pattern (2-carbon gap)
BETA_AA_ZWITTERION = '[NX4+;H3][CX4][CX4][CX3](=[OX1])[OX1-]'

# SMARTS for gamma-amino acid zwitterion pattern (3-carbon gap)
GAMMA_AA_ZWITTERION = '[NX4+;H3][CX4][CX4][CX4][CX3](=[OX1])[OX1-]'


# === RETAINED AMINO ACID NAMES ===

# Map canonical SMILES of zwitterion form to trivial name.
# Both chirality variants are included where the canonical SMILES
# differs depending on input notation (e.g., @@ vs @).
RETAINED_AMINO_ACID_ZWITTERIONS = {
    # Glycine zwitterion
    '[NH3+]CC(=O)[O-]': 'glycine',
    # Alanine zwitterion
    'C[C@H]([NH3+])C(=O)[O-]': 'L-alanine',
    'C[C@@H]([NH3+])C(=O)[O-]': 'D-alanine',
    # NOTE (charged B1): the achiral (stereo-UNDEFINED) 'CC([NH3+])C(=O)[O-]'
    # entry mapping to bare 'alanine' was DELETED. Per the Blue Book
    # ("The stereodescriptors 'D' and 'L'"), a bare retained
    # amino-acid name denotes ONLY the defined (L) configuration -- OPSIN's
    # grammar always resolves 'alanine' to the L stereocentre (verified:
    # opsin_parse('alanine') -> an InChIKey), which
    # provably differs from the stereo-undefined input's InChIKey
    # (an InChIKey) -- a different, more specific claim than
    # the input supports. Same defect class already fixed for the NEUTRAL
    # form (see tests/unit/test_amino_acids.py module docstring); the deleted
    # entry now falls through to `_name_amino_acid_zwitterion`'s existing
    # is_bare_standard_aa systematic-name path (0-wrong: a name that does not
    # over-claim stereochemistry).
    # Valine zwitterion
    'CC(C)[C@@H]([NH3+])C(=O)[O-]': 'D-valine',
    'CC(C)[C@H]([NH3+])C(=O)[O-]': 'L-valine',
    # Leucine zwitterion
    'CC(C)C[C@@H]([NH3+])C(=O)[O-]': 'D-leucine',
    'CC(C)C[C@H]([NH3+])C(=O)[O-]': 'L-leucine',
    # Isoleucine zwitterion
    'CC[C@H](C)[C@@H]([NH3+])C(=O)[O-]': 'D-alloisoleucine',
    'CC[C@H](C)[C@H]([NH3+])C(=O)[O-]': 'L-isoleucine',
    # Serine zwitterion
    '[NH3+][C@@H](CO)C(=O)[O-]': 'L-serine',
    '[NH3+][C@H](CO)C(=O)[O-]': 'D-serine',
    # Threonine zwitterion
    'C[C@@H](O)[C@@H]([NH3+])C(=O)[O-]': 'D-allothreonine',
    'C[C@H](O)[C@@H]([NH3+])C(=O)[O-]': 'D-threonine',
    # Proline zwitterion
    'O=C([O-])[C@@H]1CCC[NH2+]1': 'L-proline',
    # Phenylalanine zwitterion
    '[NH3+][C@@H](Cc1ccccc1)C(=O)[O-]': 'L-phenylalanine',
    # Tyrosine zwitterion
    '[NH3+][C@@H](Cc1ccc(O)cc1)C(=O)[O-]': 'L-tyrosine',
    # Tryptophan zwitterion
    '[NH3+][C@@H](Cc1c[nH]c2ccccc12)C(=O)[O-]': 'L-tryptophan',
    # Methionine zwitterion
    'CSCC[C@@H]([NH3+])C(=O)[O-]': 'D-methionine',
    # Histidine zwitterion
    '[NH3+][C@@H](Cc1c[nH]cn1)C(=O)[O-]': 'L-histidine',
    # Glutamic acid zwitterion (one COOH protonated)
    '[NH3+][C@@H](CCC(=O)O)C(=O)[O-]': 'L-glutamic acid',
    # Aspartic acid zwitterion (one COOH protonated)
    '[NH3+][C@@H](CC(=O)O)C(=O)[O-]': 'L-aspartic acid',
    # Beta-alanine zwitterion (beta-amino acid)
    '[NH3+]CCC(=O)[O-]': 'beta-alanine',
    # GABA zwitterion (gamma-aminobutyric acid)
    '[NH3+]CCCC(=O)[O-]': '4-aminobutanoic acid',
    # NOTE (169.6-04): the hardcoded betaine literal entry was DELETED. 'betaine'
    # is NOT OPSIN-parseable (the validity gate suppressed it to 'unknown organic
    # compound'); the route_charged GUARD-4 structured producer now emits the
    # RT-correct (trimethylazaniumyl)acetate. No per-molecule literal.
    # L-Carnitine zwitterion
    'C[N+](C)(C)C[C@H](O)CC(=O)[O-]': 'L-carnitine',
    # DL-Carnitine (racemic)
    'C[N+](C)(C)CC(O)CC(=O)[O-]': 'carnitine',
}


# === SALT NAMING ===

# Inorganic acid anion to hydroacid salt name mapping
_HYDROACID_SALT_NAMES = {
    '[Cl-]': 'hydrochloride',
    '[Br-]': 'hydrobromide',
    '[I-]': 'hydroiodide',
    '[F-]': 'hydrofluoride',
}

# Hydrogen prefix multipliers for partial salts
_HYDROGEN_PREFIXES = {
    1: 'hydrogen',
    2: 'dihydrogen',
    3: 'trihydrogen',
}


def _count_protonated_acid_sites(frag_mol) -> int:
    """Count the number of still-protonated acid -OH sites in a partially
    deprotonated anion — used to insert the ``hydrogen`` / ``dihydrogen`` word in
    an acid-salt name (IUPAC /).

    Counts protonated carboxylic acid groups (-COOH) PLUS residual oxoacid -OH on
    a P/S/Se acid centre (a P/S/Se bearing at least one ``=O``) — the latter for
    the di-/polynuclear noncarbon-oxoacid acid salts (``disodium dihydrogen
    diphosphate``). Deprotonated ``-O(-)`` sites are NOT counted.
    """
    from rdkit.Chem import MolFromSmarts
    count = 0
    acid_pat = MolFromSmarts('[CX3](=O)[OX2H1]')
    if acid_pat:
        count += len(frag_mol.GetSubstructMatches(acid_pat))
    # Residual oxoacid -OH on a P/S/Se centre carrying a =O.
    oxoacid_oh = MolFromSmarts('[OX2H1][#15,#16,#34]=O')
    if oxoacid_oh:
        seen = set()
        for m in frag_mol.GetSubstructMatches(oxoacid_oh):
            seen.add(m[0])                           # the -OH oxygen
        count += len(seen)
    return count


def _acid_oxygen_sites(frag_mol):
    """The anionic atoms of ``frag_mol`` when every one is an acid oxygen (an [O-]
    on an atom that also carries =O: carboxylate, sulfonate, phosphate ...), as
    (O index, centre index) pairs; None otherwise or for a carbon-free anion."""
    if frag_mol is None or not any(a.GetAtomicNum() == 6 for a in frag_mol.GetAtoms()):
        return None
    sites = []
    for a in frag_mol.GetAtoms():
        q = a.GetFormalCharge()
        if q == 0:
            continue
        if q != -1 or a.GetAtomicNum() != 8 or a.GetDegree() != 1:
            return None
        owner = a.GetNeighbors()[0]
        if not any(b.GetBondType() == Chem.BondType.DOUBLE
                   and b.GetOtherAtom(owner).GetAtomicNum() == 8
                   for b in owner.GetBonds()):
            return None
        sites.append((a.GetIdx(), owner.GetIdx()))
    return sites


def _is_polybasic_oxoacid_anion(frag_mol, n_hydrons: int) -> bool:
    """True iff ``frag_mol`` is an organic polycarboxylate: every anionic atom is
    a carboxylate oxygen, with more such sites than ``n_hydrons``, so that the
    hydrons leave at least one site ionized (method (2): "the
    remaining acid hydrogen atom(s)"), and no ester group. An anion of a
    noncarbon oxoacid (a phosphate ester) is named by
    ``_bare_hydrons_on_one_oxoacid_centre``."""
    sites = _acid_oxygen_sites(frag_mol)
    if sites is None:
        return False
    if any(frag_mol.GetAtomWithIdx(c).GetAtomicNum() != 6 for _, c in sites):
        return False
    # A partial ESTER cites its hydrocarbyl groups before 'hydrogen'
    # (the Blue Book); this branch cites none, so it declines.
    ester = Chem.MolFromSmarts('[CX3](=O)[OX2][#6]')
    if ester is not None and frag_mol.HasSubstructMatch(ester):
        return False
    return len(sites) > n_hydrons >= 1


def _bare_hydrons_on_one_oxoacid_centre(mol, anion_frag_atoms, n_hydrons: int):
    """``mol`` with its bare [H+] placed on the anionic oxygens of the ONE
    noncarbon oxoacid centre that carries every anionic site of the anion
    (``[O-]P(=O)([O-])OC`` + H+ -> ``O=P(O)([O-])OC``), those oxygens being
    equivalent, so the placement is forced; None for any other anion. The salt is
    then named like any drawn acid salt: method (2) as it applies to
    esters ("Partial esters of polybasic acids and their salts",
    the Blue Book; "the components present are cited in the order,
    cation, hydrocarbyl group, hydrogen, anion"; "sodium methyl hydrogen
    phosphate (PIN)") and ("potassium hydrogen
    methylphosphonate (PIN)", drawn with a bare H+)."""
    anionic = [i for i in anion_frag_atoms if mol.GetAtomWithIdx(i).GetFormalCharge() < 0]
    if not anionic:
        return None
    centres = set()
    for i in anionic:
        a = mol.GetAtomWithIdx(i)
        if a.GetFormalCharge() != -1 or a.GetAtomicNum() != 8 or a.GetDegree() != 1:
            return None
        owner = a.GetNeighbors()[0]
        if owner.GetAtomicNum() in (1, 6) or not any(
                b.GetBondType() == Chem.BondType.DOUBLE
                and b.GetOtherAtom(owner).GetAtomicNum() == 8 for b in owner.GetBonds()):
            return None
        centres.add(owner.GetIdx())
    if len(centres) != 1 or not (len(anionic) > n_hydrons >= 1):
        return None
    rank = list(Chem.CanonicalRankAtoms(mol, breakTies=True))
    rw = Chem.RWMol(mol)
    for i in sorted(anionic, key=lambda k: rank[k])[:n_hydrons]:
        a = rw.GetAtomWithIdx(i)
        a.SetFormalCharge(0)
        a.SetNoImplicit(True)
        a.SetNumExplicitHs(1)
    for h in sorted((a.GetIdx() for a in mol.GetAtoms()
                     if a.GetAtomicNum() == 1 and a.GetDegree() == 0
                     and a.GetFormalCharge() == 1), reverse=True)[:n_hydrons]:
        rw.RemoveAtom(h)
    out = rw.GetMol()
    try:
        Chem.SanitizeMol(out)
    except Exception:
        return None
    return out


def _fragment_atom_indices(mol, frag_mol):
    """The atom indices of ``mol``'s fragment that is ``frag_mol`` (by canonical
    SMILES), or None."""
    target = Chem.MolToSmiles(frag_mol)
    for idxs, frag in zip(Chem.GetMolFrags(mol, asMols=False, sanitizeFrags=False),
                          Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)):
        if Chem.MolToSmiles(frag) == target:
            return list(idxs)
    return None


#: A free-acid prefix ('carboxy', not 'carboxylato' / 'carboxylate') or an
#: embedded 'hydrogen' in an anion word: the word already expresses acid hydrons.
_ACID_H_IN_WORD_RE = re.compile(r"carboxy(?!l)|sulfo(?!n)|hydrogen")


def _anion_word_expresses_acid_hydrons(word: str) -> bool:
    """True iff the anion word cites acid hydrons itself: a 'carboxy'
    or 'sulfo' prefix (method (1), 'potassium 6-carboxyhexanoate') or an embedded 'hydrogen'
    ('hydrogen carbonate', 'dihydrogen phosphate'). 'propane-1,2,3-tricarboxylate'
    does not: its 'carboxy' is part of the '-carboxylate' suffix."""
    return bool(word) and bool(_ACID_H_IN_WORD_RE.search(word))


def _fully_ionized(frag_mol):
    """``frag_mol`` with every acid -OH that ``_count_protonated_acid_sites``
    counts (-COOH, and -OH on a P/S/Se centre carrying =O) ionized; None when it
    has none or does not sanitize."""
    if frag_mol is None or _count_protonated_acid_sites(frag_mol) == 0:
        return None
    from rdkit.Chem import MolFromSmarts
    rw = Chem.RWMol(frag_mol)
    seen = set()
    for sma in ('[CX3](=O)[OX2H1]', '[#15,#16,#34](=O)[OX2H1]'):
        for m in frag_mol.GetSubstructMatches(MolFromSmarts(sma)):
            o = m[2]
            if o in seen:
                continue
            seen.add(o)
            a = rw.GetAtomWithIdx(o)
            a.SetFormalCharge(-1)
            a.SetNoImplicit(True)
            a.SetNumExplicitHs(0)
    ion = rw.GetMol()
    try:
        Chem.SanitizeMol(ion)
    except Exception:
        return None
    return ion


def _method_2_anion_word_reads_back(frag_mol, word: str) -> bool:
    """True iff ``word`` is the anion word of a method (2) acid salt of
    ``frag_mol``: it cites no acid hydrons itself, and ``'<n>hydrogen <word>'`` --
    what name_salt will write -- reads back to the fragment with its hydrons on the
    same atoms, or on other acid oxygens of equivalent noncarbon oxoacid centres
    (the licence of validation/protonation_identity rule 2 (c);
    the Blue Book)."""
    n_h = _count_protonated_acid_sites(frag_mol) if frag_mol is not None else 0
    if not word or n_h == 0 or _anion_word_expresses_acid_hydrons(word):
        return False
    text = f"{_HYDROGEN_PREFIXES.get(n_h, 'hydrogen')} {word}"
    try:
        from ..validation.opsin_roundtrip import opsin_roundtrip_check
        from ..validation.protonation_identity import (
            _same_oxoacid_hydrons_among_equivalent_centres, protonation_site_verdict)
        smiles = Chem.MolToSmiles(frag_mol)
        rt = opsin_roundtrip_check(smiles, text)
        parsed = rt.get("opsin_smiles") or ""
        if rt.get("passed") is not True or not parsed:
            return False
        if protonation_site_verdict(smiles, parsed) != "mismatch":
            return True
        pm = Chem.MolFromSmiles(parsed)
        return pm is not None and _same_oxoacid_hydrons_among_equivalent_centres(frag_mol, pm)
    except Exception:
        return False


def _fully_ionized_anion_word(frag_mol, style: str) -> str:
    """The method (2) anion word for ``frag_mol``: the ordinary name of its fully
    ionized form, when OPSIN reads it back to that form; '' otherwise."""
    ion = _fully_ionized(frag_mol)
    if ion is None:
        return ''
    from .charged_router import route_charged
    try:
        word = route_charged(ion, style) or name_anion(ion, style)
    except Exception:
        return ''
    return word if word and _ion_fragment_roundtrips(ion, word) else ''


def _protonate_amines_with_h_plus(mol, n_protons: int):
    """ B2: consume ``n_protons`` bare [H+] fragments by protonating that many
    basic amine nitrogens, yielding EVERY reconstructed (charge-balanced) mol
    that results from a distinct choice of which amine site(s) to protonate.

    a review #1 (determinism fix): ``GetSubstructMatches`` returns matches in
    ATOM-INDEX order, which is a PARSE-order artifact -- two SMILES spellings
    of the identical canonical molecule can enumerate the same amine sites in
    different orders, so a single ``[:n_protons]`` slice used to make the
    choice of WHICH amine gets protonated spelling-dependent (two
    identical-canonical-SMILES inputs producing different names, or one
    naming and the spelling-equivalent other abstaining). Fixed two ways:

    (a) Candidate sites are sorted by RDKit CANONICAL ATOM RANK
        (``CanonicalRankAtoms``), not raw atom index. The canonical rank is a
        function of the molecular graph alone, not of input atom order, so
        the sort order -- and therefore which site is tried FIRST -- is
        identical across every spelling of the same molecule.
    (b) This now returns/yields ALL ``n_protons``-sized combinations of
        candidate sites (in that same canonical order), not just the first.
        The caller (``name_salt``) tries them in order and BACKTRACKS to the
        next candidate whenever one fails to produce a nameable+round-
        tripping salt, instead of giving up after the first attempt. Every
        candidate still goes through the full ``name_salt`` recursion (every
        existing fail-closed guard applies) and the top-level OPSIN gate, so
        a mis-placed proton still fails closed (0-wrong preserved) -- this
        only widens the set of placements that get a chance, deterministically.

    Every [H+] MUST be consumed (a leftover proton would leave an unbalanced,
    wrongly-charged species), so this yields nothing when there are fewer
    basic amine sites than protons -- the caller then falls through to the
    fail-closed guard.
    """
    try:
        probe = Chem.RWMol(mol)
        amine_idxs = [m[0] for m in probe.GetSubstructMatches(_BASIC_AMINE_N)]
        h_plus_idxs = [a.GetIdx() for a in probe.GetAtoms()
                       if a.GetAtomicNum() == 1 and a.GetFormalCharge() == 1
                       and a.GetDegree() == 0]
        if len(amine_idxs) < n_protons or len(h_plus_idxs) < n_protons:
            return
        # Canonical-rank order: spelling-invariant (depends on the graph, not
        # on input atom order), so the SAME site(s) are tried first for every
        # spelling of the same molecule.
        ranks = list(Chem.CanonicalRankAtoms(probe, breakTies=True))
        amine_idxs = sorted(amine_idxs, key=lambda i: ranks[i])
        h_plus_idxs = sorted(h_plus_idxs, key=lambda i: ranks[i])[:n_protons]
    except (RuntimeError, ValueError):
        return

    for combo in itertools.combinations(amine_idxs, n_protons):
        try:
            rw = Chem.RWMol(mol)
            for n_idx in combo:
                a = rw.GetAtomWithIdx(n_idx)
                a.SetFormalCharge(1)
                a.SetNumExplicitHs(a.GetTotalNumHs() + 1)
                a.SetNoImplicit(True)
            for h_idx in sorted(h_plus_idxs, reverse=True):
                rw.RemoveAtom(h_idx)
            out = rw.GetMol()
            Chem.SanitizeMol(out)
            yield out
        except (RuntimeError, ValueError):
            continue


def _reattach_protons_to_acids(mol):
    """ (Sub-gap 2): reconstruct the NEUTRAL free acid of an organic oxoanion
    written ionically with bare [H+] protons and no neutral base
    (``dicarboxylate.[H+].[H+]``). Give every deprotonated acid oxygen (``[O-]``)
    its proton back and drop every bare ``[H+]``, yielding the single neutral parent
    acid — or None if the shape is not an all-oxygen anion or does not reconstruct
    cleanly to one organic fragment.

    The placement is FORCED, not searched: a salt is charge-balanced, every ``[H+]``
    is +1 and every acid-oxygen site is -1, so ``#[H+] == #[O-]`` and each proton
    returns to one oxygen. There is no site to choose, so the result is deterministic
    and spelling-invariant. The reconstruction is only a CANDIDATE: the caller names
    it and the top-level validity gate RT-verifies the reconstructed parent
    against the ionic input, so a wrong reconstruction fails closed (0-wrong preserved).
    The oxygen filter admits ANY ``[O-]`` (carboxylate/sulfonate/phosphate, but also an
    alkoxide/phenoxide/enolate), NOT only genuine acid oxygens — the safety is the GATE
    CASCADE, not a guaranteed InChIKey collision: for a true oxoanion the neutral acid
    shares the ionic input's full key and the gate passes; for a bare alkoxide
    (``CC[O-].[H+]`` -> ethanol) the reconstructed neutral does NOT share the key
    (whole skeleton block differs), so the gate returns mismatch -> abstain rather than
    ship. Scoped to keep the halide 0-wrong guard (``[H+].[Cl-]``) intact: every anionic
    site must be OXYGEN (a ``[Cl-]``/``[S-]`` anion returns None), and the neutral parent
    must be a SINGLE, carbon-bearing (organic) fragment.
    """
    try:
        rw = Chem.RWMol(mol)
        h_plus_idxs = [a.GetIdx() for a in rw.GetAtoms()
                       if a.GetAtomicNum() == 1 and a.GetFormalCharge() == 1
                       and a.GetDegree() == 0]
        neg_atoms = [a for a in rw.GetAtoms() if a.GetFormalCharge() < 0]
        if not h_plus_idxs or not neg_atoms:
            return None
        # Every anionic site must be OXYGEN (carboxylate / sulfonate / phosphate
        # oxygen). This is what keeps the branch off the halide 0-wrong guard.
        if any(a.GetAtomicNum() != 8 for a in neg_atoms):
            return None
        # The protons must balance the anionic charge EXACTLY (a leftover proton or
        # an unprotonated site would leave a wrongly-charged species).
        neg_total = -sum(a.GetFormalCharge() for a in neg_atoms)
        if neg_total != len(h_plus_idxs):
            return None
        for a in neg_atoms:
            charge = a.GetFormalCharge()
            a.SetFormalCharge(0)
            a.SetNumExplicitHs(a.GetNumExplicitHs() + abs(charge))
        for h_idx in sorted(h_plus_idxs, reverse=True):
            rw.RemoveAtom(h_idx)
        out = rw.GetMol()
        Chem.SanitizeMol(out)
    except (RuntimeError, ValueError):
        return None
    # A single, neutral, carbon-bearing (organic) parent acid -- never a mixture
    # of free acids and never an inorganic oxoacid (out of this sub-gap's scope).
    if Chem.GetFormalCharge(out) != 0:
        return None
    if len(Chem.GetMolFrags(out)) != 1:
        return None
    if not any(a.GetAtomicNum() == 6 for a in out.GetAtoms()):
        return None
    return out


# -1b: alkali + alkaline-earth (Groups 1-2). A net-0 salt of one of these
# with an organic ion is a binary salt (in scope, name_salt's domain). Any
# OTHER true metal is out of scope by default (coordination complex), and any
# true metal co-present with a carbanion/hydride is organometallic. The
# census OUT predicate (internal notes _review_census5.py) — the 1b
# widening is scoped to exactly the in-scope set.
#: the elements whose one-atom ion the best-effort ion namer below does not name (hydrogen, carbon and the elements of
#: the mononuclear parent hydrides of ``rules.metal_atoms.RADICAL_PARENT_HYDRIDES``)
_ONE_ATOM_NON_METAL_IONS = frozenset({'H', 'C', 'B', 'Si', 'Ge', 'N', 'P', 'As', 'Sb', 'Bi', 'O', 'S', 'Se', 'Te', 'Po',
                                      'F', 'Cl', 'Br', 'I', 'At'})


def _name_organic_ion_best_effort(ion_smiles: str, *,
                                  style: str = 'general',
                                  general_fallback: bool = False,
                                  general_fallback_unverified: bool = False,
                                  allow_aromatic_general: bool = False) -> str:
    """-1b: name a single organic ion fragment (a cation or anion the
    ordinary ``name_cation`` / ``route_charged`` / ``name_anion`` path could not
    name) via a fresh best-effort ``Orthonym`` instance -- the ``adducts.py``
    per-component pattern. Returns the ion word (``...-ium`` / ``...-ide`` /
    ``...-oate``) or ``''`` on failure.

    Cycle-safe: ``ion_smiles`` is a SINGLE charged fragment (no ``.``), so it
    has no cation/anion pair (salt naming requires BOTH a cation and an anion
    fragment) and the fresh instance never re-enters ``name_salt``.

    Gated by the caller: the widening fires ONLY when a best-effort flag is set,
    so the PIN tier (all flags False) is unchanged. On the PIN path this helper
    is never reached (the caller guards on ``_best_effort``).
    """
    if not (general_fallback or general_fallback_unverified
            or allow_aromatic_general):
        return ''
    _ion = Chem.MolFromSmiles(ion_smiles)
    if _ion is not None and _ion.GetNumAtoms() == 1 and _ion.GetAtomWithIdx(0).GetSymbol() in _ONE_ATOM_NON_METAL_IONS:
        # A one-atom ion of hydrogen, carbon or a p-block element is no organic ion: its salt word is the table's
        # (``rules.metal_atoms.inorganic_anion_word``), and the free-ion name of ``rules.metal_atoms.lone_atom_name``
        # ('hydride', 'boranetriylium') would compose what the table leaves out (a hydride beside a metal not admitted
        # to CARBANION_SALTS, INTRODUCTION; a covalent hydride drawn as ions)
        return ''
    try:
        from orthonym.assembly.budget_rescue import name_after_budget_trip
        from orthonym.assembly.fragment_naming import PerfBudgetExceeded, own_hang_budgets
        from orthonym.namer import Orthonym

        # Each ion is a compound of its own and is named with the hang budgets of one
        # compound, as the components of an adduct are (``adducts.name_adduct``): two
        # drug-size macrocyclic anions of one salt that share the budgets of one compound
        # run them out in the second, and the whole drawing abstains (a PubChem 1M salt of
        # three zinc cations and three phthalocyanine anions). "Neutral salts
        # of acids are named by citing the name of the cation(s) followed by the name of
        # the anion", names each ion as a separate word.
        ion_namer = Orthonym(
            style=style,
            general_fallback=general_fallback,
            general_fallback_unverified=general_fallback_unverified,
            allow_aromatic_general=allow_aromatic_general,
        )
        try:
            with own_hang_budgets():
                name = ion_namer.name(ion_smiles)
        except PerfBudgetExceeded:
            # A budget trip (a ``BaseException``) in one ion word is not the end of the salt: the
            # ion is offered what a compound named alone is offered (the rescue, then one run
            # under the PIN ceilings of the von Baeyer analyses, ``assembly.budget_rescue``).
            # An ion neither offer names leaves the trip to unwind as it did.
            name = name_after_budget_trip(ion_namer, ion_smiles)
            if name is None:
                raise
    except Exception:  # never hard-fail a name (matches adducts._name_component)
        return ''
    if not name or is_failure_name(name):
        return ''
    return name


def _anion_word(frag_mol, assembly, style: str, best_effort: bool) -> str:
    """The word of one anion of a salt: the ligand of a metal complex that the scope table admits to
    ``MACROCYCLE`` at the tiers that name ions (``rules/metal_macrocycles.py``), else the chokepoint
    ``route_charged`` and the legacy ``name_anion``."""
    from .acid_salt_anions import name_dicarboxylate_acid_salt_anion, name_sulfonate_acid_salt_anion
    from .charged_router import route_charged
    from .metal_macrocycles import macrocycle_anion_name
    return ((best_effort and macrocycle_anion_name(frag_mol, assembly)) or name_sulfonate_acid_salt_anion(frag_mol)
            or name_dicarboxylate_acid_salt_anion(frag_mol) or route_charged(frag_mol, style) or name_anion(frag_mol, style))


def _ion_fragment_roundtrips(frag_mol, name: str) -> bool:
    """True iff *name* OPSIN-round-trips to *frag_mol*'s FULL isomeric InChIKey.

    Per-component 0-wrong oracle for the salt composer: a cation/anion word is
    trustworthy only if OPSIN parses it back to the exact charged fragment. Used
    to detect a CONFIDENTLY-WRONG ordinary ion name (measured: a fused
    azatetracyclo cage cation named ``tropan-1-ium`` by ``name_cation``, a
    different, smaller ring system) so the best-effort per-component namer can
    replace it instead of being shadowed by the wrong name. Fail CLOSED (no JVM
    / unparseable / any constitution-or-stereo mismatch -> False), so it never
    accepts a wrong ion and never relaxes anything without a working OPSIN.
    """
    if frag_mol is None or not name:
        return False
    try:
        from ..validation.opsin_roundtrip import opsin_roundtrip_check
        from ..validation.protonation_identity import protonation_site_verdict
        smiles = Chem.MolToSmiles(frag_mol)  # canonical, isomeric (stereo kept)
        if not smiles:
            return False
        from ..validation.twin_spellings import opsin_spelling
        rt = opsin_roundtrip_check(smiles, opsin_spelling(name))
        if rt.get("passed") is not True:
            return False
        # The full InChIKey is protonation-blind: '1-ethyl-...-2-oxo-3,3-
        # diphenylpyrrolidinium' (the '-ium' on the lactam N) has the key of the
        # morpholinium cation it was offered for. That name is a different
        # species (bfbf949fe, validation/protonation_identity.py), so it must not
        # shadow the best-effort per-component name that puts the charge where
        # the input has it.
        return protonation_site_verdict(
            smiles, rt.get("opsin_smiles") or "", name) != "mismatch"
    except Exception:  # fail-closed: a probe bug must never accept a wrong ion
        return False


def _labelled_monoatomic_anion_word(frag_mol) -> str:
    """The anion word of a one-atom anion that carries a nuclide label (``[18F-]`` ->
    '(18F)fluoranide', ``[2H-]`` -> 'deuteride'), else ''."""
    if frag_mol is None or frag_mol.GetNumAtoms() != 1:
        return ''
    atom = frag_mol.GetAtomWithIdx(0)
    if not atom.GetIsotope() or atom.GetFormalCharge() >= 0 or atom.GetNumRadicalElectrons():
        return ''
    from .metal_atoms import lone_atom_name_and_basis
    return lone_atom_name_and_basis(frag_mol)[0] or ''


def _labelled_or_table_anion_word(frag_mol, smiles: str, cation_list, systematic_anion_words: dict) -> str:
    """The anion word of a labelled monoatomic anion or of the inorganic anion table, else ''.

    A labelled monoatomic anion ('[18F-]', '[2H-]', '[36Cl-]') takes the name of the lone ion ('(18F)fluoranide',
    'deuteride', '(36Cl)chloranide': and Table 8.1 of ``metal_atoms.lone_atom_name_and_basis``);
    OPSIN reads no nuclide on the class word ('(18F)fluoride'), and the salt's read-back checks the whole name.

    The table word of a one-atom anion of a mononuclear parent hydride ('nitride', 'phosphide', 'carbide') has the
    systematic '-ide' name as its alternative (the Blue Book: 'azanetriide',
    'phosphanetriide', ``ions._name_mononuclear_hydride_anion``), stored in ``systematic_anion_words`` and used by
    :func:`name_salt` when OPSIN reads the table-word salt name back as nothing."""
    if (labelled_word := _labelled_monoatomic_anion_word(frag_mol)):
        return labelled_word
    inorganic_word = inorganic_anion_word(smiles, cation_list)
    if inorganic_word:
        from .ions import _name_mononuclear_hydride_anion
        sys_word = _name_mononuclear_hydride_anion(frag_mol)
        if sys_word:
            systematic_anion_words[inorganic_word] = sys_word
    return inorganic_word or ''


def name_salt(mol, style: str = 'pin', *,
              general_fallback: bool = False,
              general_fallback_unverified: bool = False,
              allow_aromatic_general: bool = False) -> str:
    """
    Name a salt using compositional nomenclature.

    Format: cation_name + space + anion_name
    Example: "sodium acetate", "ammonium chloride"

    Also handles:
    - Neutral organic fragments with inorganic counter-ions (Drug.HCl pattern)
    - H+ fragments merged with anions for hydroacid salt naming
    - Partial salts with "hydrogen" prefix (sodium hydrogen fumarate)

    For multiple cations/anions, order alphabetically.
    For stoichiometry > 1, use multiplier prefixes.

    Args:
        mol: RDKit Mol object (contains disconnected fragments)
        style: 'pin' for preferred names

    Returns:
        Salt name as "cation anion" (separate words)

    Example:
        >>> mol = Chem.MolFromSmiles('[Na+].[O-]C(C)=O')
        >>> name_salt(mol)
        'sodium acetate'
    """
    if mol is None:
        return ''

    # -1b (0-wrong): the best-effort ion widening is scoped to non-metal +
    # alkali/alkaline-earth salts. If the assembly carries an out-of-scope true
    # metal (a bare transition/other metal, or any true metal with a carbanion/
    # hydride = organometallic), clear the best-effort flags so the metal
    # salt keeps today's behavior and never renders as a compositional salt via a
    # best-effort-named organic ion (the platinum(II)-carbanide 0-wrong hazard).
    if ((general_fallback or general_fallback_unverified or allow_aromatic_general)
            and assembly_has_out_of_scope_metal(mol)):
        general_fallback = False
        general_fallback_unverified = False
        allow_aromatic_general = False

    # a phase-a (0-wrong): a salt is, by definition, charge-balanced
    # overall (the cation charges sum to the anion charges sum -- it is a
    # neutral compound). A disconnected-fragment set carrying a NET charge
    # (e.g. ``CC(=O)[O-].[Pd+2]``, net +1: one acetate anion + a bare Pd2+
    # cation) is NOT a neutral salt -- it is an unbalanced ionic assembly / a
    # charged coordination complex (out of the contributor guide's declared scope,
    # organometallics). Naming it with the ordinary "cation anion" salt
    # grammar silently implies balanced stoichiometry the input does not have:
    # measured, this shipped ``palladium(II) acetate``, which OPSIN round-trips
    # to the BALANCED diacetate Pd(OAc)2, not the 1:1 input (a different
    # molecule). Decline structurally here rather than rely on the
    # OPSIN backstop to catch it after the fact (a project rule: that backstop
    # fails OPEN without a JVM). Mirrors the fail-closed guards below
    # (honest '' -> abstain, never a generic literal).
    if Chem.GetFormalCharge(mol) != 0:
        return ''

    frags = parse_salt_fragments(mol)

    # --- Handle H+ fragments: merge with Cl-/Br- for hydroacid salt naming ---
    # H+ is a bare proton fragment (canonical SMILES: '[H+]')
    h_plus_frags = [f for f in frags['cations'] if f['smiles'] == '[H+]']
    other_cation_frags = [f for f in frags['cations'] if f['smiles'] != '[H+]']
    neutrals = frags.get('neutrals', [])

    # Pattern: Organic_neutral.[H+].[Cl-] -> "organic_name hydrochloride"
    # The H+ merges with Cl- to form HCl, and the neutral organic fragment
    # is the main compound being named as a hydrochloride salt.
    if h_plus_frags and not other_cation_frags and neutrals:
        # Check if all anions are simple halide-type
        hydroacid_names = []
        for anion_frag in frags['anions']:
            hydroacid_name = _HYDROACID_SALT_NAMES.get(anion_frag['smiles'])
            if hydroacid_name:
                hydroacid_names.append(hydroacid_name)

        if hydroacid_names and len(hydroacid_names) == len(frags['anions']):
            # All anions are halides -- name as "organic hydrochloride"
            # Pick the largest neutral organic fragment as the main compound
            organic_neutrals = [
                f for f in neutrals if f['mol'].GetNumHeavyAtoms() > 1
            ]
            if organic_neutrals:
                main_frag = max(organic_neutrals,
                                key=lambda f: f['mol'].GetNumHeavyAtoms())
                try:
                    from ..assembly.fragment_naming import name_fragment_recursively
                    organic_name = name_fragment_recursively(main_frag['smiles'])
                    if organic_name:
                        return _hydrohalide_word_name(organic_name, hydroacid_names)
                except (RecursionError, ValueError, RuntimeError):
                    pass

    # B2 ([H+]-diamine hemisalt): a base + organic-acid salt is often written
    # with the proton(s) floating as bare [H+] and the base(s) left NEUTRAL, the
    # acid fully deprotonated (witness 9: 2 amine bases + a fumarate DIANION +
    # 2x[H+]). The hydroacid branch above did NOT fire (the anion is not a halide),
    # so the protons are still orphaned. PROTONATE the basic amine site(s) --
    # consuming one [H+] per site, up to the [H+] budget -- and re-enter name_salt
    # on the reconstructed (charge-balanced) salt, which then routes each cation
    # through the ordinary cation loop. The recursive name_salt + top-level gate
    # verify the result, so a mis-protonation fails closed (0-wrong preserved).
    # a review #1: try EVERY candidate protonation-site combination (in a
    # canonical, spelling-invariant order) and BACKTRACK to the next one if
    # the first fails to name -- never give up after a single try, and never
    # let the choice depend on which N happened to appear first in the input
    # SMILES (identical-canonical-SMILES inputs must give identical output).
    if (h_plus_frags and not other_cation_frags and neutrals
            and frags['anions']):
        for protonated in _protonate_amines_with_h_plus(mol, len(h_plus_frags)):
            recur = name_salt(
                protonated, style, general_fallback=general_fallback,
                general_fallback_unverified=general_fallback_unverified,
                allow_aromatic_general=allow_aromatic_general)
            if recur and not is_failure_name(recur):
                return recur

    # (Sub-gap 2): an organic oxoacid written ionically -- the acid fully
    # deprotonated with its proton(s) floating as bare [H+] and NO neutral base to
    # carry them (e.g. a dicarboxylate DIANION + 2x[H+]). The amine branch above
    # needs a neutral base (absent here), so the protons are still orphaned and the
    # guard below would abstain. REATTACH each proton to its acid oxygen,
    # reconstructing the neutral free acid, and name THAT via the ordinary namer.
    # The top-level gate RT-verifies the emitted name's full InChIKey
    # against the ionic input (identical key), so a wrong reconstruction fails
    # closed. Scoped (in _reattach_protons_to_acids) to all-[H+] cations +
    # all-oxygen anions + single organic parent, so it never touches the halide
    # 0-wrong guard just below.
    if (h_plus_frags and not other_cation_frags and not neutrals
            and frags['anions']):
        neutral_acid = _reattach_protons_to_acids(mol)
        if neutral_acid is not None:
            try:
                from ..assembly.fragment_naming import name_fragment_recursively
                acid_smiles = Chem.MolToSmiles(neutral_acid, canonical=True)
                acid_name = name_fragment_recursively(acid_smiles)
                if acid_name and not is_failure_name(acid_name):
                    return acid_name
            except (RecursionError, ValueError, RuntimeError):
                pass

    # 0-wrong (a review-found): a hydroacid written ionically ([H+].[X-], optionally
    # with water) leaves the proton orphaned unless the hydroacid-merge branch above
    # consumed it (which needs an ORGANIC neutral and RETURNS on success). If any
    # [H+] survives here it would be silently dropped and name_salt would emit an
    # anion-only name (e.g. 'chloride'/'chloride monohydrate') -- a WRONG species
    # (net charge -1). Fail closed. Also closes the pre-existing [H+].[Cl-]->'chloride'
    # default-path 0-wrong bug.
    # method (2) (the Blue Book): an acid salt drawn with its
    # acid hydron(s) as bare [H+] beside the cation(s) of a polybasic oxoacid anion
    # leaves the hydron's site open -- "Method (1) generates preferred IUPAC
    # names, except when the structure of the acid salt is unknown" --
    # and is named like the neutral salt with the word 'hydrogen' between the
    # cation(s) and the anion: 'sodium hydrogen 2-(carboxylatomethyl)benzoate
    # (PIN)', 'potassium sodium hydrogen propane-1,2,3-tricarboxylate
    # (PIN)'. The hydrons are kept (``bare_acid_hydrons``) and cited below.
    # The anion of a noncarbon oxoacid (a phosphate ester, a phosphonate) whose
    # anionic sites all sit on one centre takes the hydron(s) on that centre --
    # its oxygens are equivalent, so the site is forced -- and is named as the
    # drawn acid salt ('sodium methyl hydrogen phosphate').
    bare_acid_hydrons = 0
    if (h_plus_frags and other_cation_frags and not neutrals
            and len(frags['anions']) == 1):
        anion_atoms = _fragment_atom_indices(mol, frags['anions'][0]['mol'])
        placed = (_bare_hydrons_on_one_oxoacid_centre(mol, anion_atoms, len(h_plus_frags))
                  if anion_atoms is not None else None)
        if placed is not None:
            return name_salt(placed, style, general_fallback=general_fallback,
                             general_fallback_unverified=general_fallback_unverified,
                             allow_aromatic_general=allow_aromatic_general)
        if _is_polybasic_oxoacid_anion(frags['anions'][0]['mol'], len(h_plus_frags)):
            bare_acid_hydrons = len(h_plus_frags)
        else:
            return ''
    elif h_plus_frags:
        return ''

    cation_names = []
    anion_names = []
    # the cation words the organic cation namer built (not a metal / element word
    # or a retained inorganic cation), for the multiplier choice below
    organic_cation_names = set()

    # Process cations (excluding H+ fragments already handled above).
    # the cation word is the element name (metal) or 'ammonium'
    # (NH4+). The CATION_WORDS table (data/cation_words.py) is the single source
    # of truth, reusing namer._METAL_NAMES; fall back to the INORGANIC_CATIONS
    # retained-name table and then to organic cation naming for substituted
    # ammoniums / carbenium counter-cations.
    from ..data.cation_words import get_cation_word
    cation_list = other_cation_frags if h_plus_frags else frags['cations']
    for cation_frag in cation_list:
        frag_mol = cation_frag['mol']
        smiles = cation_frag['smiles']

        word = get_cation_word(frag_mol)
        if word:
            # variable-valence metal cations carry the Stock oxidation state
            # (gold(I) chloride); fixed-valence metals (Na/K/Ca/...) do not.
            cation_names.append(_with_stock_if_variable_valence(frag_mol, word))
        elif smiles in INORGANIC_CATIONS:
            cation_names.append(INORGANIC_CATIONS[smiles])
        else:
            # Substituted organic cation (e.g. tetramethylammonium) -> name_cation.
            name = name_cation(frag_mol, style)
            _be = (general_fallback or general_fallback_unverified
                   or allow_aromatic_general)
            # abstain-recovery: name_cation can return a CONFIDENTLY-WRONG
            # name for a complex organic cation (measured: a fused
            # azatetracyclo cage cation -> 'tropan-1-ium', a different, smaller
            # ring system). Being non-empty, that wrong name shadowed the
            # best-effort fallback below (its `if not name:` guard never fired),
            # so ONLY the top-level joined-salt gate caught it and the
            # WHOLE salt abstained -- even though the cation names correctly via
            # the full per-component namer. Under a best-effort flag, verify the
            # ordinary cation name round-trips to THIS fragment; if it does not,
            # replace it with the best-effort per-component name (itself
            # RT-verified by the fresh instance's own gate). Replace ONLY when
            # best-effort yields a verified alternative, so a correct ordinary
            # name is never discarded -- PIN tier + canary salts stay
            # byte-identical (PIN passes all flags False, so `_be` is False).
            if _be and name and not _ion_fragment_roundtrips(frag_mol, name):
                alt = _name_organic_ion_best_effort(
                    smiles, style=style, general_fallback=general_fallback,
                    general_fallback_unverified=general_fallback_unverified,
                    allow_aromatic_general=allow_aromatic_general)
                if alt:
                    name = alt
            if not name:
                # -1b: best-effort fallback for a complex organic cation the
                # ordinary namer cannot build (e.g. a fused-ring azabicyclo-ium).
                # Best-effort-gated -> PIN tier unchanged.
                name = _name_organic_ion_best_effort(
                    smiles, style=style, general_fallback=general_fallback,
                    general_fallback_unverified=general_fallback_unverified,
                    allow_aromatic_general=allow_aromatic_general)
            if name:
                cation_names.append(name)
                organic_cation_names.add(name)
            # Skip unnamed cations rather than using generic 'cation'

    # fail-closed (0-wrong): every cation fragment IN SCOPE for this loop
    # must have produced a name. `cation_list` already excludes H+ fragments
    # that were merged/attempted above, so this cannot fire on the
    # legitimate hydroacid-salt H+ merge -- only on a cation this loop itself
    # could not name (abort-whole:
    # name every fragment or emit nothing).
    if len(cation_names) != len(cation_list):
        return ''

    systematic_anion_words = {}
    # Process anions. / name the ORGANIC anion via the
    # route_charged chokepoint (it owns the parent decision: -oate / -olate /
    # -sulfonate / -ide), falling back to name_anion and the INORGANIC_ANIONS
    # retained table (chloride / sulfate / phosphate — which route_charged does
    # not name). The cation is NOT substituted in (salt = functionalization).
    for anion_frag in frags['anions']:
        frag_mol = anion_frag['mol']
        smiles = anion_frag['smiles']

        if (table_word := _labelled_or_table_anion_word(frag_mol, smiles, cation_list, systematic_anion_words)):
            anion_names.append(table_word)
            continue
        # W3-P10: di-/polynuclear oxoacid anion word ('diphosphate')
        # BEFORE the generic name_anion, which would otherwise emit the neutral acid
        # name ('diphosphoric acid') and collapse the salt to the unsupported fallback.
        from .inorganic_acids import name_polyacid_anion
        poly_anion = name_polyacid_anion(frag_mol)
        if poly_anion:
            anion_names.append(poly_anion)
            continue
        # Organic anion: chokepoint first (the sound parent decision), then the
        # legacy name_anion path on '' (retained carboxylate names etc.).
        _be = (general_fallback or general_fallback_unverified
               or allow_aromatic_general)
        name = _anion_word(frag_mol, mol, style, _be)
        # abstain-recovery (mirrors the cation branch): a confidently-wrong
        # ordinary anion name would shadow the best-effort per-component namer.
        # Under a best-effort flag, verify the ordinary anion name round-trips to
        # THIS fragment; replace with the (RT-verified) best-effort name only
        # when that yields a verified alternative, so a correct ordinary name is
        # never discarded (PIN tier + canary salts stay byte-identical).
        # The anion word of a method (2) acid salt names the FULLY ionized
        # fragment; it is right only where the salt's 'hydrogen' word will cite
        # the hydrons: one anion fragment whose name carries no free-acid prefix.
        _method_2_word_ok = len(frags['anions']) == 1
        if _be and name and not (_ion_fragment_roundtrips(frag_mol, name)
                                 or (_method_2_word_ok
                                     and _method_2_anion_word_reads_back(frag_mol, name))):
            # The anion word of the method (2) acid salt (the salt's 'hydrogen'
            # word cites the hydrons) before the per-component fallback, so the
            # salt keeps a salt name ('disodium dihydrogen methylenebis(phosphonate)').
            word = _fully_ionized_anion_word(frag_mol, style) if _method_2_word_ok else ''
            if word and not _method_2_anion_word_reads_back(frag_mol, word):
                word = ''
            alt = (word
                   or _name_organic_ion_best_effort(
                       smiles, general_fallback=general_fallback,
                       general_fallback_unverified=general_fallback_unverified,
                       allow_aromatic_general=allow_aromatic_general))
            if alt:
                name = alt
        if not name:
            # -1b: best-effort fallback for a complex organic anion the
            # ordinary namer cannot build. Best-effort-gated -> PIN tier unchanged.
            name = _name_organic_ion_best_effort(
                smiles, general_fallback=general_fallback,
                general_fallback_unverified=general_fallback_unverified,
                allow_aromatic_general=allow_aromatic_general)
        if name:
            anion_names.append(name)
        # Skip unnamed anions rather than using generic 'anion'

    # fail-closed (0-wrong): every anion fragment must have produced a
    # name. Silently dropping an unnameable anion (e.g. a chlorosilanolate) and
    # joining only the subset that DID name is a silent atom-drop -- abstain
    # (return '') instead, mirroring the cation-loop guard above (abort-whole
    # -- name every fragment or emit nothing).
    if len(anion_names) != len(frags['anions']):
        return ''

    # a phase Lever A2 (0-wrong preserved): a genuine NEUTRAL fragment
    # reaching this point is unaccounted for. The only two places a neutral
    # fragment is legitimately consumed are the H+-merge hydroacid-salt
    # branch above (which RETURNS directly on success) and -- not
    # applicable here -- a zwitterion, which `parse_salt_fragments`
    # (ions.py:551) buckets by WHOLE-FRAGMENT net formal charge, so a
    # net-neutral zwitterion is a SINGLE fragment with no separate
    # cation/anion entries and never reaches `name_salt` at all (a salt has
    # both `cations` and `anions` non-empty). So any survivor in
    # `neutrals` here is a real extraneous organic/inorganic co-fragment.
    #
    # Previously this ALWAYS aborted (mirroring the cation/anion guards
    # above, an abort-whole guard) -- but that
    # made a recognized water of crystallization (e.g. cetylpyridinium
    # chloride monohydrate, CHEBI:3566) abstain even though the ionic part
    # names cleanly. general nomenclature explicitly allows a
    # water solvate to be folded as a "<name> <mult>hydrate" suffix (BB
    # line 4657/4685: "...monohydrate"), so fold a WATER-ONLY neutral set
    # into that suffix and keep the fail-closed abstain for any OTHER
    # (unrecognized) neutral co-former -- never silently drop it or force
    # a wrong/partial name.
    from .adducts import _HYDRATE_MULTIPLIERS
    solvate_suffix = ''
    if neutrals:
        kinds = [Chem.MolToSmiles(n['mol'], canonical=True) for n in neutrals]
        if any(k != 'O' and k not in _HYDROHALIDE_WORDS for k in kinds):
            return ''  # unrecognized neutral co-former -> fail closed (0-wrong)
        if any(k != 'O' for k in kinds) and not _salt_of_an_organic_base_and_hydrohalogen_acid(frags):
            return ''  # names salts of organic bases with hydrohalogen acids only
        # (the Blue Book): "for salts of hydrohalogen acids only, the unaltered name of the base
        # is followed by hydrofluoride, hydrobromide, hydrochloride, or hydroiodide" ('lysine monohydrochloride',
        #): a traditional method, below the PIN (_with_solvate_suffix); the hydrohalide before the hydrate
        for word in sorted({_HYDROHALIDE_WORDS[k] for k in kinds if k != 'O'}) + (['hydrate'] if 'O' in kinds else []):
            count = sum(1 for k in kinds if (k == 'O') == (word == 'hydrate') and (word == 'hydrate'
                                                                                 or _HYDROHALIDE_WORDS[k] == word))
            prefix = _HYDRATE_MULTIPLIERS.get(count)
            if prefix is None:
                return ''  # a count outside the mono..deca table -> fail closed
            solvate_suffix += ' ' + prefix + word

    # --- Hydrogen prefix for partial salts (IUPAC) ---
    # When an anion fragment still has protonated carboxylic acid groups
    # (-COOH), it is only partially deprotonated. Insert "hydrogen"
    # between cation and anion names.
    # E.g., "sodium hydrogen fumarate" = one Na+ + one COOH + one COO-.
    hydrogen_prefix = ''
    if len(frags['anions']) == 1 and cation_names:
        anion_frag = frags['anions'][0]
        protonated_acids = _count_protonated_acid_sites(anion_frag['mol'])
        # Do NOT insert the method-(2) 'hydrogen' word when the anion name already
        # expresses the acidic hydrogen(s): method (1) organic salts carry a
        # 'carboxy' prefix ('potassium 6-carboxyhexanoate'), and the
        # inorganic acid-anion words already embed 'hydrogen' ('hydrogen carbonate',
        # 'dihydrogen phosphate'). Only a fully-systematic organic
        # '-oate/-dioate' anion takes the separate 'hydrogen' (method 2 general
        # form, e.g. 'sodium hydrogen but-2-enedioate').
        acid_h_expressed = any(_anion_word_expresses_acid_hydrons(a) for a in anion_names)
        # A name that reads back to the anion fragment AS DRAWN already carries
        # its acid hydrons (a 'hydroxy' prefix of a general-tier anion name:
        # '2,4-dihydroxy-2,4-dioxido-1,5-dioxa-2,4-diphosphapenta-1,4-diene');
        # a 'hydrogen' word would count them twice.
        if (protonated_acids > 0 and not acid_h_expressed and len(anion_names) == 1
                and (general_fallback or general_fallback_unverified
                     or allow_aromatic_general)
                and _ion_fragment_roundtrips(anion_frag['mol'], anion_names[0])):
            acid_h_expressed = True
        if protonated_acids > 0 and not acid_h_expressed:
            hydrogen_prefix = _HYDROGEN_PREFIXES.get(
                protonated_acids, 'hydrogen'
            )
        # The bare acid hydrons of a method (2) acid salt (above): the anion is
        # named with every acid site ionized, so its name cannot express them.
        if bare_acid_hydrons:
            if protonated_acids:
                return ''
            hydrogen_prefix = _HYDROGEN_PREFIXES.get(bare_acid_hydrons, '')
            if not hydrogen_prefix:
                return ''

    # Handle stoichiometry - count duplicates
    cation_counts = Counter(cation_names)
    anion_counts = Counter(anion_names)

    # Format cation part with multipliers
    formatted_cations = []
    for name in sorted(cation_counts.keys(), key=ion_citation_key):
        count = cation_counts[name]
        formatted_cations.append(_apply_stoichiometric_prefix(
            name, count, organic_cation=name in organic_cation_names))

    # Format anion part with multipliers
    formatted_anions = []
    for name in sorted(anion_counts.keys(), key=ion_citation_key):
        count = anion_counts[name]
        formatted_anions.append(_apply_stoichiometric_prefix(name, count))

    # Combine: cations first, then hydrogen prefix (if any), then anions
    if hydrogen_prefix and formatted_anions:
        result_parts = formatted_cations + [hydrogen_prefix] + formatted_anions
    else:
        result_parts = formatted_cations + formatted_anions

    result = ' '.join(result_parts)
    if systematic_anion_words and not hydrogen_prefix:
        result = _binary_salt_name_read_back(
            mol, result, formatted_cations, anion_counts, systematic_anion_words)
    result = _charge_fixed_ratio_name(mol, result, cation_counts, anion_counts, hydrogen_prefix, frags,
                                      organic_cation_names)
    named = _with_solvate_suffix(mol, result, solvate_suffix, hydrogen_prefix, frags['anions'])
    return in_citation_order(mol, named, (cation_counts, anion_counts), lambda: name_salt(
        mol, style, general_fallback=general_fallback, allow_aromatic_general=allow_aromatic_general,
        general_fallback_unverified=general_fallback_unverified))


#: an acid group bonded to carbon with its hydron drawn on it: the site of the hydron is known
_ORGANIC_ACID_ANION = Chem.MolFromSmarts('[#6][$([CX3](=O)[OX2H1]),$([SX4](=O)(=O)[OX2H1]),$([SX3](=O)[OX2H1])]')


def _hydrogen_word_of_an_organic_acid(hydrogen_prefix: str, anions) -> bool:
    """True when the word 'hydrogen' (method (2)) stands in the name of the salt of a polybasic ORGANIC acid.

    (the Blue Book): "Method (1) generates preferred IUPAC names, except when the structure of the
    acid salt is unknown": the free acid is cited as a prefix of the anion, 'potassium 6-carboxyhexanoate (PIN)',
    'sodium 3-carboxypropanoate'; the drawing of a salt gives the site of the hydron, so method (2), 'potassium hydrogen
    heptanedioate', is the name of general nomenclature; a hydron written as a fragment of its own, '[K+].[H+].
    [O-]C(=O)CCCCCC(=O)[O-]', has no site: the structure is unknown and method (2) is the PIN, 'sodium hydrogen
    2-(carboxylatomethyl)benzoate (PIN)'. The acid salts of organic derivatives of polybasic INORGANIC
    oxoacids (carbonic acid, methylphosphonic acid) are named by method (2) in a PIN, and their
    acid group is not bonded to carbon: 'sodium hydrogen carbonate (PIN)'."""
    return bool(hydrogen_prefix) and any(
        a['mol'].HasSubstructMatch(_ORGANIC_ACID_ANION) for a in anions)


def _salt_of_an_organic_base_and_hydrohalogen_acid(frags) -> bool:
    """ "salts of organic bases" (the Blue Book), method (3) "for salts of hydrohalogen acids only": every
    cation holds carbon and every anion is a halide ion (review 2026-11-20: 'sodium chloride monohydrochloride',
    'sodium acetate monohydrochloride' are outside the rule)."""
    cations, anions = (frags or {}).get('cations') or [], (frags or {}).get('anions') or []
    return bool(cations and anions) and all(
        any(a.GetSymbol() == 'C' for a in f['mol'].GetAtoms()) for f in cations) and all(
        f['mol'].GetNumAtoms() == 1 and f['mol'].GetAtomWithIdx(0).GetSymbol() in ('F', 'Cl', 'Br', 'I') for f in anions)


def _hydrohalide_word_name(organic_name: str, hydroacid_names) -> str:
    """'<base> hydrochloride' for a base beside a bare hydron and a halide ion, recorded below the PIN.

    The unaltered name of the base followed by 'hydrochloride' is one of the "traditional methods" for a salt of a
    hydrohalogen acid (salts of organic bases, the Blue Book), and 'ethane-1,2-diamine monohydrochloride'
    stands beside the preferred '2-aminoethan-1-aminium chloride (PIN)'. A salt whose site is definite gets its
    preferred name first (``assembly.hx_salt_drawing``). Label only: the name is unchanged."""
    name = f"{organic_name} {' '.join(sorted(hydroacid_names))}"
    from ..metrics.provenance import record_non_pin_label
    record_non_pin_label(name, rule="P-77.1.3",
                         detail="'hydrochloride' after the name of the base is general nomenclature")
    return name


#: the neutral hydrogen halide beside a salt (canonical SMILES) -> its word
_HYDROHALIDE_WORDS = {'F': 'hydrofluoride', 'Cl': 'hydrochloride', 'Br': 'hydrobromide', 'I': 'hydroiodide'}


def _with_solvate_suffix(mol, result: str, solvate_suffix: str, hydrogen_prefix: str = '', anions=()) -> str:
    """``result`` with the water of crystallization cited as the word 'hydrate', labelled below the PIN.

    Organic adducts (the Blue Book): "Solvates, including hydrates, are treated as
    adducts and preferred IUPAC names must use the notation for denoting the proportion of components described
    above. In general nomenclature, hydrates may be named by adding the words 'hydrate' to the name preceded by an
    appropriate numerical prefix". The word 'hydrate' is the general-nomenclature form, and gives
    a mixed organic - inorganic adduct no preferred name. A carbon-free hydrate is labelled the same way (user decision
    2026-11-01; since 2026-11-02 every carbon-free name is below the PIN``namer._is_carbon_free_compound``).
    : "these 'adduct names' are not PINs". Label only: the name is unchanged."""
    name = result + solvate_suffix
    if solvate_suffix and result:
        from ..metrics.provenance import record_non_pin_label
        hydrohalide = any(word in solvate_suffix for word in _HYDROHALIDE_WORDS.values())
        record_non_pin_label(name, rule="P-77.1.3" if hydrohalide else "P-14.8.1",
                             detail="the words 'hydrate' and 'hydrochloride' are general nomenclature, not PINs")
    elif result and _hydrogen_word_of_an_organic_acid(hydrogen_prefix, anions):
        from ..metrics.provenance import record_non_pin_label
        record_non_pin_label(name, rule="P-65.6.2.3.1",
                             detail="method (1), the free acid cited as a prefix of the anion, generates the preferred name")
    return name


#: A cation word that states its charge: an oxidation number '(III)' or a charge
#: number '(3+)' at the end of the word.
_STATED_CHARGE_RE = re.compile(r'\((?:[IVX]+|\d+\+)\)$')


def _anions_of_organic_acids(frags) -> bool:
    """True when every anion of the salt holds carbon and none carries its charge on a carbon: the
    anions of acids, alcohols, thiols and their analogues, not a carbanion
    (an organometallic assembly) and not cyanide."""
    anions = (frags or {}).get('anions') or []
    carbon = False
    for frag in anions:
        for atom in frag['mol'].GetAtoms():
            if atom.GetSymbol() == 'C':
                carbon = True
                if atom.GetFormalCharge() < 0:
                    return False
    return carbon


def _name_without_stated_charges(mol, cation_counts, anion_counts, hydrogen_prefix: str, organic_cations):
    """The salt name with each cation cited by its element name and the anions multiplied, when OPSIN
    reads it back to the input's full InChIKey; else ``None``."""
    bare_counts = {}
    for name, count in cation_counts.items():
        bare = _STATED_CHARGE_RE.sub('', name)
        if bare in bare_counts:
            return None  # two charges of one element: the word would not tell them apart
        bare_counts[bare] = count
    parts = [_apply_stoichiometric_prefix(bare, bare_counts[bare], organic_cation=bare in organic_cations)
             for bare in sorted(bare_counts, key=ion_citation_key)]
    if hydrogen_prefix:
        parts.append(hydrogen_prefix)
    parts += [_apply_stoichiometric_prefix(name, anion_counts[name])
              for name in sorted(anion_counts, key=ion_citation_key)]
    candidate = ' '.join(parts)
    try:
        from ..validation.opsin_roundtrip import opsin_roundtrip_check
        if opsin_roundtrip_check(Chem.MolToSmiles(mol), candidate).get("passed") is True:
            return candidate
    except Exception:  # noqa: BLE001 - keep today's name
        return None
    return None


def _charge_fixed_ratio_name(mol, result: str, cation_counts, anion_counts, hydrogen_prefix: str = '',
                             frags=None, organic_cations=frozenset()) -> str:
    """The name of the salt with the cation words that state a charge handled by the rule of its anions.

    A salt of an acid, an alcohol or a thiol cites the cation by its element name and multiplies the
    anion: Salts, 'germanium tetraacetate (PIN)' (the Blue Book); Neutral salts of
    hydroxy compounds ..., 'lead tetraphenoxide (PIN)'. The book writes no oxidation number or
    charge number in the name of such a salt, so a name that states one ('cobalt(II) octadecanoate') is
    not the PIN: the name without it is shipped when OPSIN 2.9.0 reads it back to the input's full
    InChIKey, and the name with it is recorded as not the PIN when it does not. The salts of an anion
    without carbon keep the name of ``_fixed_ratio_name``."""
    if frags is not None and any(_STATED_CHARGE_RE.search(c) for c in cation_counts) \
            and _anions_of_organic_acids(frags):
        plain = _name_without_stated_charges(mol, cation_counts, anion_counts, hydrogen_prefix, organic_cations)
        if plain is not None:
            return plain
        name = result if hydrogen_prefix else _fixed_ratio_name(mol, result, cation_counts, anion_counts)
        from ..metrics.provenance import record_non_pin_label
        record_non_pin_label(name, rule="P-65.6.2.1",
                             detail="the Blue Book names a salt of an acid, an alcohol or a thiol with the element "
                                    "name of the cation and the multiplied anion, with no oxidation number")
        return name
    return result if hydrogen_prefix else _fixed_ratio_name(mol, result, cation_counts, anion_counts)


def _fixed_ratio_name(mol, result: str, cation_counts, anion_counts) -> str:
    """The binary name without stoichiometric prefixes, when the cation word states
    its charge and OPSIN reads that name back to the input's full InChIKey; else
    ``result``.

    With one cation and one anion, and the cation's charge stated by its oxidation
    or charge number, the ratio of the two ions is fixed by electroneutrality, so
    the prefixes add nothing: 'iron(III) oxide', not 'bis[iron(III)] trioxide',
    whose enclosing marks the stoichiometric prefix needed only because the charge
    number is itself in parentheses. Binary names cite "the name of the cation
    followed by that of the anion" (the Blue Book). A name OPSIN
    2.9.0 reads as another ratio or another species ('copper(I) oxide' reads as
    [Cu-]=O) is not read back and keeps ``result``."""
    if len(cation_counts) != 1 or len(anion_counts) != 1:
        return result
    (cation, n_cat), = cation_counts.items()
    (anion, n_an), = anion_counts.items()
    if (n_cat == 1 and n_an == 1) or not _STATED_CHARGE_RE.search(cation):
        return result
    plain = f"{cation} {anion}"
    if plain == result:
        return result
    try:
        from ..validation.opsin_roundtrip import opsin_roundtrip_check
        if opsin_roundtrip_check(Chem.MolToSmiles(mol), plain).get("passed") is True:
            return plain
    except Exception:  # noqa: BLE001 - keep today's name
        return result
    return result


def _binary_salt_name_read_back(mol, result: str, formatted_cations, anion_counts,
                                systematic_anion_words) -> str:
    """``result`` when OPSIN reads it back to the input's full InChIKey; else the
    same binary name with each one-atom anion cited by its systematic '-ide' name.

    (the Blue Book): salts take "binary names formed by citing the
    name of the cation followed by that of the anion"; the anion of a mononuclear
    parent hydride is named with the suffix '-ide'.
    OPSIN 2.9.0 reads no structure from 'aluminium nitride', 'trimagnesium
    diphosphide' or 'gallium arsenide', and does read 'aluminium azanetriide',
    'trimagnesium bis(phosphanetriide)'. A multiplied hydride anion takes 'bis' and
    parentheses: 'diphosphanetriide' reads as an anion of diphosphane (
    , a component "ambiguous if multiplied by ... 'di', 'tri'"). Tried with the
    stoichiometric prefixes first, then without them (the charges fix the ratio):
    'magnesium phosphanetriide'. The first form OPSIN reads back exactly is used;
    when none is, ``result`` is returned unchanged."""
    try:
        from ..validation.opsin_roundtrip import opsin_roundtrip_check
        smiles = Chem.MolToSmiles(mol)
        if opsin_roundtrip_check(smiles, result).get("passed") is True:
            return result
        from ..assembly.naming_utils import COMPLEX_MULTIPLIERS
        from ..metrics.provenance import record_non_pin_label
        # the ions in citation order, ordered by the word that is cited ('azanetriide formate'); then in the order of
        # the plain strings, which OPSIN reads where it misreads the first ('dialuminium methanetetraide dichloride'),
        # recorded as out of the book's order (``ion_order.in_citation_order``)
        for in_order, anion_key, word_key in ((True, lambda n: ion_citation_key(systematic_anion_words.get(n, n)),
                                               ion_citation_key), (False, None, None)):
            sys_anions = []
            for name in sorted(anion_counts, key=anion_key):
                word = systematic_anion_words.get(name, name)
                count = anion_counts[name]
                if count > 1 and name in systematic_anion_words:
                    sys_anions.append(f"{COMPLEX_MULTIPLIERS[count]}({word})")
                else:
                    sys_anions.append(_apply_stoichiometric_prefix(word, count))
            plain_c = sorted({_strip_stoichiometry(c) for c in formatted_cations}, key=word_key)
            candidates = [
                # the table words without the stoichiometric prefixes ('lithium nitride')
                ' '.join(plain_c + sorted(anion_counts, key=word_key)),
                # the systematic anion names, with the prefixes, then without
                ' '.join(formatted_cations + sys_anions),
                ' '.join(plain_c + sorted((systematic_anion_words.get(n, n) for n in anion_counts), key=word_key)),
            ]
            for cand in candidates:
                if cand != result and opsin_roundtrip_check(smiles, cand).get("passed") is True:
                    if not in_order:
                        record_non_pin_label(cand, rule="P-65.6.2.1", detail="different anions are cited in "
                                             "alphanumerical order; the name in that order does not read back")
                    return cand
    except Exception:  # noqa: BLE001 - keep today's name
        return result
    return result


def _strip_stoichiometry(word: str) -> str:
    """'trimagnesium' -> 'magnesium' (a basic stoichiometric prefix only)."""
    for prefix in sorted(STOICHIOMETRIC_PREFIXES.values(), key=len, reverse=True):
        if prefix and word.startswith(prefix) and len(word) > len(prefix) + 2:
            return word[len(prefix):]
    return word


def _apply_stoichiometric_prefix(name: str, count: int, *,
                                 organic_cation: bool = False) -> str:
    """
    Apply di-, tri-, tetra- prefix for stoichiometry.

    Args:
        name: Base ion name
        count: Number of occurrences
        organic_cation: the name is an organic cation word from the organic
            cation namer (see ``_organic_cation_takes_derived_multiplier``)

    Returns:
        Name with stoichiometric prefix if count > 1

    Example:
        >>> _apply_stoichiometric_prefix('acetate', 2)
        'diacetate'
        >>> _apply_stoichiometric_prefix('sodium', 1)
        'sodium'
        >>> _apply_stoichiometric_prefix('D-gluconate', 2)
        'bis(D-gluconate)'
        >>> _apply_stoichiometric_prefix('methanaminium', 2, organic_cation=True)
        'bis(methanaminium)'
        >>> _apply_stoichiometric_prefix('(2E,4E)-hexa-2,4-dienoate', 3)
        'tri[(2E,4E)-hexa-2,4-dienoate]'
    """
    if count == 1:
        return name

    if _ion_needs_enclosing_multiplier(name, organic_cation=organic_cation):
        if not organic_cation and is_unsubstituted_locanted_word(name):      #
            word = multiplying_prefix(count, table=STOICHIOMETRIC_PREFIXES)
        else:
            word = multiplying_prefix(count, "complex", table=COMPLEX_STOICHIOMETRIC_PREFIXES)
        # (the Blue Book) nesting order {[({[( )]})]}: the mark
        # around the multiplied ion is the next one after the marks the ion name
        # already carries (-.5: indicated hydrogen and fusion / ring
        # assembly brackets ignored, stereodescriptor parentheses counted) --
        # 'calcium bis{2-[4-(2-methylpropyl)phenyl]propanoate}', not
        # 'bis(2-[4-(2-methylpropyl)phenyl]propanoate)'; the shared primitive.
        from ..assembly.naming_utils import apply_enclosing_marks
        return f"{word}{apply_enclosing_marks(name, -1)}"

    prefix = multiplying_prefix(count, table=STOICHIOMETRIC_PREFIXES)
    from ..assembly.naming_utils import multiplier_needs_hyphen
    if multiplier_needs_hyphen(name):
        return f"{prefix}-{name}"          # 'di-tert-butoxide'
    return f"{prefix}{name}"


# === ZWITTERION NAMING ===

def _breaks_a_pin_spelling_rule_with_a_retained_name_at_hand(mol, name: str, style: str) -> bool:
    """True when the ``name`` of ``mol`` breaks a rule of the PIN spelling (the composed betaine
    '4-(N,N-dimethylmethanaminiumyl)(3S)-3-hydroxybutanoate' puts its prefix before the locant of the next) and
    the retained table has a name for the molecule: the wider tiers keep the retained name rather than the misspelt one."""
    if style == 'systematic' or Chem.MolToSmiles(mol, canonical=True) not in RETAINED_AMINO_ACID_ZWITTERIONS:
        return False
    from ..validation.pin_spelling import check_pin_spelling
    return bool(check_pin_spelling(mol, name))


#: True while a part of an ionic mixture is named as drawn (``rules.adducts._zwitterion_drawn_name``): the
#: best-effort neutral-form fallback of :func:`name_zwitterion` is skipped, so the producers that keep the drawn charges
#: name the part. "Ionic centers in the same parent structure" (the Blue Book): zwitterionic compounds
#: "are not considered as neutral compounds"; a mixture name cites the names of its components.
NO_NEUTRAL_ZWITTERION_FALLBACK = contextvars.ContextVar("orthonym_no_neutral_zwitterion_fallback", default=False)


def name_zwitterion(mol, style: str = 'pin') -> str:
    """
    Name a zwitterionic compound.

    IUPAC rules:
    - Anionic centers get lower locants (higher seniority)
    - Cationic suffixes cited BEFORE anionic suffixes
    - Format: base-name-cation_suffix-anion_suffix

    Common zwitterions:
    - Amino acid zwitterions: glycine = 2-ammonioacetate (PIN) or glycine (trivial)

    Args:
        mol: RDKit Mol object with internal positive and negative charges
        style: 'pin' for preferred names

    Returns:
        Zwitterion IUPAC name

    Example:
        >>> mol = Chem.MolFromSmiles('C[N+](C)(C)CC(=O)[O-]')
        >>> name_zwitterion(mol)
        '(trimethylazaniumyl)acetate'
    """
    if mol is None:
        return ''

    # first, at every tier (the maintainers' ruling of 2026-11-01): the anion is the parent and each ammonium group
    # a prefix ('azaniumylacetate', '(2S)-2-azaniumylpropanoate', '(2-azaniumylacetamido)acetate'): (the Blue Book)
    # names a zwitterion on its anion, "Ionization of characteristic groups" gives 'azaniumylacetate glycine
    # zwitterion', and the retained names of Chapter have no PIN. GUARD 4: the
    # route_charged chokepoint owns the anion-is-parent override + the structured (...azaniumyl) cation prefix. This
    # REPLACES the deleted hardcoded "2-azaniumyl{base}" / "betaine" / "ammonio{base}" f-string band-aids
    # (fix-methodology.md: structured, not literal).
    from .charged_router import route_charged
    routed = route_charged(mol, style)
    if routed and not _breaks_a_pin_spelling_rule_with_a_retained_name_at_hand(mol, routed, style):
        return routed

    # The retained zwitterion table ('glycine', 'L-alanine', ...) is the fallback when no name is built: a name of
    # the neutral drawing, no PIN, shipped at the wider tiers (: amino-acid zwitterions + betaines sequenced
    # first). Checked after the route, no longer before it.
    if style != 'systematic':
        canonical = Chem.MolToSmiles(mol, canonical=True)
        if canonical in RETAINED_AMINO_ACID_ZWITTERIONS:
            _retained = RETAINED_AMINO_ACID_ZWITTERIONS[canonical]
            # Decision A: 'L-carnitine' / 'carnitine' have no Blue Book evidence;
            # kept (no RT-exact systematic name at the PIN tier yet) but labelled
            # below pin_verified (data.amino_acids.NON_PIN_AMINO_ACID_NAMES).
            from ..data.amino_acids import record_if_non_pin_amino_acid_name
            record_if_non_pin_amino_acid_name(_retained)
            return _retained

    # charged Slice B (correcting the 4782742f over-reach): the
    # NEUTRAL-form name of a zwitterion is NOT its PIN. (the Blue Book
    # item (e)) makes the IONIC form the PIN — the anion is the parent and
    # each protonated-amine cation is an ``azaniumyl`` prefix — and that form is
    # built by ``route_charged`` GUARD 4 (called just above:
    # ``_name_primary_amine_azaniumyl_zwitterion``). The neutral-form namers below
    # are therefore a BEST-EFFORT-ONLY fallback (a non-PIN but full-InChIKey
    # RT-correct systematic name, reachable only when the azaniumyl PIN could not
    # be constructed). On the DEFAULT / PIN tier the contract is azaniumyl-or-
    # ABSTAIN: returning the neutral name there would ship a non-PIN name on the
    # PIN path (the 4782742f defect: S-methylcysteine zwitterion ->
    # ``(2R)-2-amino-3-(methylsulfanyl)propanoic acid``). Tier read from
    # ``best_effort_ctx`` (the same signal ``charged_router._reenter`` reads;
    # published by the namer, default False -> PIN tier).
    from ..metrics.provenance import best_effort_ctx
    if not best_effort_ctx.get():
        return ''  # DEFAULT / PIN tier: azaniumyl PIN (above) or abstain
    if NO_NEUTRAL_ZWITTERION_FALLBACK.get():
        return ''  # a mixture part named as drawn (``rules.adducts._zwitterion_drawn_name``)

    # --- BEST-EFFORT tier only: non-PIN neutral-form fallback ----------------
    # A net-zero amino-acid-shaped zwitterion neutralizes IN PLACE to the SAME
    # full InChIKey (InChI's mobile-H tautomer perception), so the neutral name
    # still round-trips; it still faces the caller's E1/ gate. This
    # degrades a table/PIN miss to an uglier systematic name rather than to
    # silence (T4: an abstention is a defect), but only above the PIN tier.
    if _is_amino_acid_zwitterion(mol):
        aa_name = _name_amino_acid_zwitterion(mol, style)
        if aa_name:
            return aa_name
    return _name_general_zwitterion(mol, style)


def _is_amino_acid_zwitterion(mol) -> bool:
    """
    Check if molecule is amino acid zwitterion [NH3+]-Cn-[COO-].

    Detects alpha, beta, and gamma amino acid zwitterion patterns
    per IUPAC.

    Args:
        mol: RDKit Mol object

    Returns:
        True if molecule matches alpha/beta/gamma amino acid zwitterion pattern

    Example:
        >>> mol = Chem.MolFromSmiles('[NH3+]CC([O-])=O')
        >>> _is_amino_acid_zwitterion(mol)
        True
        >>> mol = Chem.MolFromSmiles('[NH3+]CCC([O-])=O')
        >>> _is_amino_acid_zwitterion(mol)
        True
    """
    # Check alpha, beta, and gamma patterns
    for smarts in (ALPHA_AA_ZWITTERION, BETA_AA_ZWITTERION, GAMMA_AA_ZWITTERION):
        pattern = _compiled_smarts(smarts)
        if pattern is not None and mol.HasSubstructMatch(pattern):
            return True

    return False


def _name_amino_acid_zwitterion(mol, style: str) -> str:
    """
    Name amino acid zwitterion (e.g., glycine zwitterion).

    Per IUPAC recommendation, amino acid zwitterions may be named as their
    neutral form (e.g., "2-aminoacetic acid" for glycine zwitterion). OPSIN
    parses these neutral-form names correctly, and they are RT-correct at
    connectivity (InChI-L1 ignores charge).

    The structured ionic form ((azaniumyl)…oate) is produced UPSTREAM
    by route_charged GUARD 4 (called first in name_zwitterion); this function is
    only reached when the chokepoint declined, so it returns the neutral form or
    '' (honest-fail) — the carbon-counting "2-azaniumyl{base}" f-string band-aid
    was DELETED (169.6-04, fix-methodology.md).

    Args:
        mol: RDKit Mol object
        style: 'pin' for systematic, others may use trivial

    Returns:
        Neutral amino acid name, or '' on failure (NO carbon-counting fallback).
    """
    # Neutralize and name the neutral form (the neutral-form recommendation).
    neutral_mol = _neutralize_zwitterion(mol)
    if neutral_mol is not None:
        try:
            neutral_smiles = Chem.MolToSmiles(neutral_mol, canonical=True)
            if neutral_smiles:
                # W8 P3 fail-closed veto: the
                # "convenient neutral form" dispensation is licensed ONLY for the
                # monoamino monocarboxylic acids RETAINED IN TABLE 10.4 (the 20
                # canonical STANDARD_AMINO_ACIDS). BB's own example
                # (S-methyl-L-cysteine zwitterion) shows a non-standard /
                # substituted amino acid's zwitterion PIN is the Method-1 ionic
                # form '(2S)-2-azaniumyl-3-(methylsulfanyl)propanoate', NOT the
                # neutral '...oic acid' -- naming it as the plain neutral acid
                # here would silently DROP the ionization state and describe a
                # different (neutral) species than the input. The charged
                # Method-1 engine is a later phase; fail closed rather than emit
                # that wrong-structure leak. Standard AAs (glycine/alanine/...)
                # are unaffected -- their neutral skeleton IS the bare Table 10.4
                # retained name, which explicitly sanctions.
                from ..data.amino_acids import is_standard_amino_acid
                nostereo_smi = Chem.MolToSmiles(
                    neutral_mol, isomericSmiles=False, canonical=True
                )
                nostereo_mol = Chem.MolFromSmiles(nostereo_smi)
                is_bare_standard_aa = nostereo_mol is not None and (
                    is_standard_amino_acid(
                        Chem.MolToSmiles(nostereo_mol, canonical=True)
                    )
                )
                if not is_bare_standard_aa:
                    return ''  # fail closed -- not a Table-10.4 retained AA

                from ..assembly.fragment_naming import name_fragment_recursively
                neutral_name = name_fragment_recursively(neutral_smiles)
                if neutral_name and neutral_name != 'zwitterion':
                    return neutral_name
        except (RecursionError, ValueError, RuntimeError):
            pass

    # Honest-fail (no carbon-counting band-aid): the structured route_charged
    # GUARD-4 path ran first; if both declined there is no valid name here.
    return ''


# === ZWITTERION NEUTRALIZATION HELPERS ===


def _neutralize_zwitterion(mol):
    """
    Neutralize a zwitterion by removing internal charges.

    Handles:
    - Protonated amines ([NH3+] -> NH2): reduce explicit H by charge
    - Quaternary ammonium ([N+](C)(C)(C)C): skip (can't neutralize without
      breaking a bond - not chemically meaningful as neutral)
    - Deprotonated acids ([COO-] -> COOH): increase explicit H by abs(charge)

    Args:
        mol: RDKit Mol object with internal charges

    Returns:
        Neutralized RDKit Mol object, or None on failure
    """
    try:
        rw = Chem.RWMol(mol)
        for atom in rw.GetAtoms():
            charge = atom.GetFormalCharge()
            if charge > 0:
                cur_h = atom.GetNumExplicitHs()
                total_h = atom.GetTotalNumHs()
                if total_h >= charge:
                    # Protonated: remove H to compensate
                    atom.SetFormalCharge(0)
                    atom.SetNumExplicitHs(max(0, cur_h - charge))
                else:
                    # Quaternary (no H to remove): just drop charge
                    # This may create an invalid valence; will be caught by sanitize
                    atom.SetFormalCharge(0)
                    atom.SetNoImplicit(True)
            elif charge < 0:
                atom.SetFormalCharge(0)
                cur_h = atom.GetNumExplicitHs()
                atom.SetNumExplicitHs(cur_h + abs(charge))

        Chem.SanitizeMol(rw)
        return rw.GetMol()
    except Exception:
        return None


def _name_as_neutral(mol, style: str) -> str:
    """
    Try to name a zwitterion by neutralizing it first.

    Strips all internal charges, names the neutral form using the
    standard naming pipeline. This is an acceptable approximation
    per IUPAC for complex zwitterions.

    Args:
        mol: RDKit Mol with zwitterionic charges
        style: Naming style

    Returns:
        Name of the neutral form, or empty string on failure
    """
    neutral = _neutralize_zwitterion(mol)
    if neutral is None:
        return ''

    try:
        neutral_smiles = Chem.MolToSmiles(neutral, canonical=True)
        if not neutral_smiles:
            return ''

        from ..assembly.fragment_naming import name_fragment_recursively
        neutral_name = name_fragment_recursively(neutral_smiles)
        # Guard: never return 'zwitterion' from the neutral naming path
        if neutral_name and neutral_name != 'zwitterion':
            return neutral_name
    except (RecursionError, ValueError, RuntimeError):
        pass

    return ''


# === GENERAL ZWITTERION NAMING ===


def _name_general_zwitterion(mol, style: str) -> str:
    """
    Name a general zwitterion (not amino acid pattern).

    For zwitterions with various functional groups, combines
    the cationic and anionic descriptors. Falls back to naming
    the neutralized form if specific pattern matching fails.

    Args:
        mol: RDKit Mol object
        style: Naming style

    Returns:
        Zwitterion name, or empty string if naming fails.
        Never returns the literal 'zwitterion'.
    """
    sites = get_ion_sites(mol)

    cation_sites = sites.get('cations', [])
    anion_sites = sites.get('anions', [])

    if not cation_sites or not anion_sites:
        # No ionic sites found - cannot name as zwitterion
        return ''

    # Determine the type of cation and anion
    cation_element = cation_sites[0]['element'] if cation_sites else ''
    anion_element = anion_sites[0]['element'] if anion_sites else ''

    # Build name based on ionic sites
    if cation_element == 'N' and anion_element == 'O':
        # Likely amino acid-like or betaine-like
        result = _infer_zwitterion_name(mol, cation_sites, anion_sites)
        if result:
            return result

    # Fallback: neutralize and name the skeleton
    neutral_name = _name_as_neutral(mol, style)
    if neutral_name:
        return neutral_name

    # Honest failure instead of placeholder literal
    return ''


def _infer_zwitterion_name(
    mol,
    cation_sites: List[Dict[str, Any]],
    anion_sites: List[Dict[str, Any]]
) -> str:
    """
    Infer zwitterion name from ion site positions.

    Analyzes the molecular structure to determine appropriate naming.

    Args:
        mol: RDKit Mol object
        cation_sites: List of cation site dictionaries
        anion_sites: List of anion site dictionaries

    Returns:
        Inferred zwitterion name, or empty string on failure.

    169.6-04: the hardcoded ``betaine`` SMARTS literal and the carbon-counting
    ``ammonium {base}`` f-string band-aids were DELETED. The structured
    form is produced UPSTREAM by route_charged GUARD 4 (called first in
    name_zwitterion); this function is only reached when the chokepoint declined,
    so it returns the neutral-form name or '' (honest-fail, fix-methodology.md).
    """
    # Neutralize and name the parent amino compound (the neutral-form
    # recommendation for amino-acid-shaped zwitterions). No literal, no
    # carbon-counting fallback.
    neutral_name = _name_as_neutral(mol, 'pin')
    if neutral_name:
        return neutral_name

    return ''
