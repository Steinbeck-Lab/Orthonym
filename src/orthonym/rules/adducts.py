"""
Adduct / solvate / hydrate nomenclature — Blue Book (Wave-2 P0A).

"Names are formed by citing the names of individual compounds in
the order of the formula connected by long (em) dashes (—). The
proportions of components are indicated after the name by an arabic number
separated by a solidus from other numbers; arabic numbers and the solidus
are placed in parentheses, separated from the name by a space."

"organic components in order as described in inorganic
components...; water (if present), is cited last." General nomenclature:
"hydrates may be named by adding the word 'hydrate' to the name preceded by
an appropriate numerical prefix... Terms such as 'hemi' and 'sesqui' are
also used."

Fail-closed: `name_adduct` returns None unless EVERY component fragment is
fully nameable and every single-heavy-atom fragment is a recognized
inorganic component. Scope: ALL-NEUTRAL fragment sets only — charged
multi-fragment input is owned by the salt/ion routing (dispatch priority
< 800) and never reaches this module.

Breadth Job 2 (best-effort tier only): a disconnected drawing with a metal in it
('CC(N)C(=O)O.CC(N)C(=O)O.[Ni]', six '[C-]#N' with '[Fe+2]') is named as a
mixed organic - inorganic adduct of its components -- a metal atom by its element
name, a metal cation with its charge number, a metal halide or oxide by an additive
name -- and ships only when OPSIN reads the name back to exactly the drawn structure.
Such a name is never a PIN (the Blue Book).
"""

import re
import contextvars
import threading
from typing import Dict, List, Optional, Tuple; from .adduct_component_pin import note_non_pin_component as _note_non_pin_component  # noqa: E702,E501

from rdkit import Chem

from ..data.multipliers import multiplier_table
from ..errors import is_failure_name
from ..perception.graph_utils import atom_sharing_ring_systems as _ring_systems, uf_find
from .adduct_class import component_class_key
# The names of the atom, the ions and the isotopes of a metal are the producer of
# ``rules/metal_atoms.py`` (one home); the adduct components read them from there.
from .metal_atoms import METAL_ELEMENT_NAMES as _METAL_ELEMENT_NAMES
from .metal_atoms import NONMETAL_ELEMENT_NAMES
from .metal_atoms import ammine_component_names
from .metal_atoms import metal_atom_name as _metal_atom_component_name
from .metal_macrocycles import macrocycle_component_names

EM_DASH = "—"

# Single-heavy-atom NEUTRAL molecular components of a adduct, keyed by
# the fragment's element symbol and mapped to the component's own name. Water
# is cited last; the hydracids use the binary names the Blue Book's own
# examples use ("3-[(2S)-1-methylpyrrolidin-2-yl]pyridine—hydrogen
# chloride (1/1)", the Blue Book).
#
# The nonmetal hydrides below (methane/hydrogen sulfide/phosphane) are genuine
# neutral molecular species that occur as adduct partners in the corpus; each
# name was verified OPSIN-parseable in em-dash adduct notation
# ("benzene—methane (1/1)" etc.). Without them a row whose only single-atom
# component is a bare C/S/P declined outright -- a table-miss-degrades-to-
# refusal defect that abstained instead of naming the adduct.
#
# STILL excluded (fail-closed): bare metals (organometallic routing owns them,
# never swallowed here -- except at the best-effort tier, see
# ``rules/metal_atoms.py``) and bare N/ammonia (a bare nitrogen fragment is
# more often a perception artefact than a genuine ammoniate; the exclusion is
# deliberate). Beside a metal admitted to the mechanism ``AMMINE`` of
# ``data/metal_scope.py`` (zinc, the bonded metals, Groups 1 and 2) the nitrogen is
# cited as the component 'ammonia' (``metal_atoms.ammine_component_names``), at the
# tiers that build an adduct of ions (complete and best-effort).
SINGLE_ATOM_COMPONENT_NAMES: Dict[str, str] = {
    "O": "water",
    "F": "hydrogen fluoride",
    "Cl": "hydrogen chloride",
    "Br": "hydrogen bromide",
    "I": "hydrogen iodide",
    "C": "methane",           # -1a: CH4, the dominant nonmetal co-component
    "S": "hydrogen sulfide",  # -1a: H2S
    "P": "phosphane",         # -1a: PH3 (phosphane is the PIN, not phosphine)
}

# The hydrogen components of a mixture and its ammonia, named at the best-effort tier only (the
# call with ``general_fallback_unverified``): dihydrogen and the hydride ion have no heavy atom and
# no name from the single-component pipeline, and bare nitrogen stays out of the PIN table above.
# PubChem holds ~207,000 mixtures with one of them ('[HH].CCO', 'N.CCO', '[Na+].[H-].CCO'). OPSIN
# reads each name back ('ethanol—dihydrogen (1/1)', 'ethanol—sodium(1+)—hydride (1/1/1)'), and the
# whole name ships only when it reproduces the drawn structure (``_parse_reproduces_depiction``).
# gives a mixed organic-inorganic adduct no PIN (the Blue Book).
#: Beside a metal, ammonia is cited by the ``AMMINE`` mechanism of ``data/metal_scope.py``
#: (``metal_atoms.ammine_component_names``) and the hydride ion as that of a
#: hydride salt (``CARBANION_SALTS``): those two are taken from this table only when every true metal
#: of the assembly is admitted to that mechanism (``_hydrogen_components``).
HYDROGEN_COMPONENT_NAMES: Dict[str, str] = {
    "[HH]": "dihydrogen",
    "[H-]": "hydride",
    "N": "ammonia",
}
#: The hydrogen ions and the isotopically modified dihydrogens ("Names for hydrogen atoms and ions", Table
#: 8.1, the Blue Book; nuclide descriptors). OPSIN reads none of these words: an adduct name
#: with one ships through ``validation.hydrogen_word_read_back`` only when it reproduces the drawn structure exactly.
#: Keys are RDKit's canonical SMILES of the fragment.
HYDROGEN_ION_AND_ISOTOPE_NAMES: Dict[str, str] = {
    "[H+]": "hydron", "[1H+]": "proton", "[2H+]": "deuteron", "[3H+]": "triton",
    "[2H-]": "deuteride", "[3H-]": "tritide", "[1H-]": "protide",
    "[2HH]": "(2H1)dihydrogen", "[H][2H]": "(2H1)dihydrogen", "[2H][2H]": "(2H2)dihydrogen",
    "[3HH]": "(3H1)dihydrogen", "[H][3H]": "(3H1)dihydrogen",
    "[3H][3H]": "(3H2)dihydrogen", "[2H][3H]": "(2H1,3H1)dihydrogen",
}
_HYDRIDE_IONS = ("[H-]", "[1H-]", "[2H-]", "[3H-]")

#: set while :func:`_component_adduct_name_once`, the last producer of a mixture name, names the components of a
#: mixture with a tin or lead radical piece: that piece takes its radical name there when the OPSIN in use reads adducts with a radical component
#: (``charged_router._group14_metal_radical_element``). The producers that run before it never see it set, so a
#: mixture named today keeps its name.
_COMPONENT_ADDUCT_SCOPE: contextvars.ContextVar = contextvars.ContextVar("component_adduct_scope", default=False)

#: set while ``rules.isotope_components.labelled_parts_adduct_name`` names an isotope-labelled mixture: a component
#: that carries a nuclide is named as a compound alone (:func:`_name_component_in_fresh_frame`), where the isotope
#: decorator of ``Orthonym.name`` runs (it runs at the top level only), so the part keeps its label. A fresh frame
#: runs in an empty context, so the parts of that part are named as before. Set, it holds a list: the shareable memo
#: entries of the parts named so far, then per labelled part whether its name is free of a non-PIN record
#: (:func:`_noting_pin_record`).
LABELLED_PARTS_ALONE: contextvars.ContextVar = contextvars.ContextVar("labelled_parts_alone", default=False)


def _is_group14_metal_radical_piece(frag) -> bool:
    """True for a component that holds a tin or lead atom with radical electrons."""
    return any(a.GetSymbol() in ("Sn", "Pb") and a.GetNumRadicalElectrons() for a in frag.GetAtoms())


def in_component_adduct_scope() -> bool:
    """True while the last-resort component producer names the components of a mixture."""
    return _COMPONENT_ADDUCT_SCOPE.get()


# Terminal ligands of a mononuclear metal halide / oxide component, keyed by
# (atomic number, bond order to the metal) -> ligand prefix. The prefixes are the
# ones OPSIN 2.9.0 reads in an additive name ('dichloropalladium' ->
# Cl[Pd]Cl, 'trichlorooxovanadium' -> O=[V](Cl)(Cl)Cl); the 2005 ligand spellings
# of the Blue Book ('chlorido', 'iodido') are not read by it, so a name
# built with them could never pass the round trip.
_METAL_HALIDE_OXIDE_LIGANDS: Dict[Tuple[int, float], str] = {
    (9, 1.0): 'fluoro', (17, 1.0): 'chloro', (35, 1.0): 'bromo',
    (53, 1.0): 'iodo', (8, 2.0): 'oxo',
}

_LIGAND_MULTIPLIERS = multiplier_table(6, one='')


def _metal_halide_oxide_component_name(frag_mol) -> Optional[str]:
    """Additive name of a neutral mononuclear metal halide / oxide component, or None.

    'dichloropalladium' for Cl[Pd]Cl (the inorganic component of
    'cycloocta-1,5-diene--dichloropalladium (1/1)'), 'oxovanadium' for O=[V],
    'iodocopper' for [Cu]I: the ligand prefixes in alphanumerical order, each with
    its multiplier, then the element name. Only for a true metal (the Groups 1-12
    metals and the f-block, perception.metals._TRUE_METAL_SYMBOLS_FOR_VETO: a
    Group 13-16 element has a parent hydride and is named substitutively)
    with no charge and at most two hydrogens (cited as 'hydrido' beside the other ligands), whose every other atom
    is an uncharged, hydrogen-free terminal halogen (single bond) or oxygen (double bond) on it.
    """
    from ..perception.metals import _TRUE_METAL_SYMBOLS_FOR_VETO
    metals = [a for a in frag_mol.GetAtoms() if a.GetSymbol() in _METAL_ELEMENT_NAMES]
    if len(metals) != 1 or frag_mol.GetNumAtoms() < 2:
        return None
    metal = metals[0]
    if (metal.GetSymbol() not in _TRUE_METAL_SYMBOLS_FOR_VETO
            or metal.GetFormalCharge() != 0 or metal.GetTotalNumHs() > 2
            or metal.GetIsotope()):
        return None
    counts: Dict[str, int] = {}
    if metal.GetTotalNumHs():
        # a hydrogen on the metal is the 'hydrido' ligand ('chlorohydridoruthenium' for [Cl][RuH], which OPSIN reads
        # as drawn); only beside a halogen ligand, never as a metal hydride alone or an oxo hydride
        counts['hydrido'] = metal.GetTotalNumHs()
    for atom in frag_mol.GetAtoms():
        if atom.GetIdx() == metal.GetIdx():
            continue
        if (atom.GetFormalCharge() != 0 or atom.GetTotalNumHs() != 0
                or atom.GetIsotope() or atom.GetDegree() != 1
                or atom.GetNumRadicalElectrons() != 0):
            return None
        bond = frag_mol.GetBondBetweenAtoms(atom.GetIdx(), metal.GetIdx())
        if bond is None:
            return None
        prefix = _METAL_HALIDE_OXIDE_LIGANDS.get(
            (atom.GetAtomicNum(), bond.GetBondTypeAsDouble()))
        if prefix is None:
            return None
        counts[prefix] = counts.get(prefix, 0) + 1
    if any(n not in _LIGAND_MULTIPLIERS for n in counts.values()) or (
            'hydrido' in counts and not set(counts) & {'fluoro', 'chloro', 'bromo', 'iodo'}):
        return None  # a hydrido ligand only beside a halide one: an oxo hydride keeps the pipeline's 'dihydrido(oxo)'

    ligands = "".join(_LIGAND_MULTIPLIERS[counts[p]] + p for p in sorted(counts))
    return ligands + _METAL_ELEMENT_NAMES[metal.GetSymbol()]


def _is_metal_atom_fragment(frag_mol) -> bool:
    """True iff the fragment is one metal atom (any charge, any hydrogen count)."""
    return (frag_mol.GetNumHeavyAtoms() == 1
            and any(a.GetSymbol() in _METAL_ELEMENT_NAMES
                    for a in frag_mol.GetAtoms()))


#: The metalloids among ``metal_atoms.METAL_ELEMENT_NAMES``: a hydride anion of one of them is no metal atom. A metal
#: that ``data/metal_scope.py`` admits to ``PARENT_HYDRIDE_IONS`` (Al, Ga, In, Tl, Sn, Pb) has its hydride anion named on
#: its parent hydride as well ('alumanuide', user decision 2026-11-18, ``charged_router._parent_hydride_uide_name``)
_METALLOIDS = frozenset({"B", "Si", "Ge", "As", "Sb", "Te"})


def _is_metalloid_hydride_anion(frag_mol) -> bool:
    """True for a one-atom hydride anion of a metalloid ('[BH4-]', '[SiH3-]'): an anion of a parent hydride, named
    by the component pipeline as one ('boranuide', "ANIONS FORMED BY ADDITION OF HYDRIDE IONS",
    the Blue Book, "the suffix 'uide' describes an anion formally derived by adding a hydride ion";
    'silanide'), not by the element name of a metal atom, which gives it none."""
    from ..data.metal_scope import PARENT_HYDRIDE_IONS, has_mechanism
    heavy = [a for a in frag_mol.GetAtoms() if a.GetAtomicNum() > 1]
    return (len(heavy) == 1 and heavy[0].GetTotalNumHs(includeNeighbors=True) > 0 and Chem.GetFormalCharge(frag_mol) < 0
            and (heavy[0].GetSymbol() in _METALLOIDS or has_mechanism(heavy[0].GetSymbol(), PARENT_HYDRIDE_IONS)))


def _ortho_fused_ring_bonds(mol) -> set:
    """The indices of the bonds that lie in an ortho-fused (or ortho- and peri-fused) ring system of ``mol``.

    A ring system is the set of rings joined by shared bonds. It is ortho-fused when it has two rings or more and
    every two of its rings share at most one bond; a pair of rings that shares two bonds or more is bridged (a von
    Baeyer skeleton, norbornadiene), and rings that share one atom only are spiro, so neither is in the result."""
    rings = [set(r) for r in mol.GetRingInfo().BondRings()]
    parent = list(range(len(rings)))

    bridged = set()
    for i in range(len(rings)):
        for j in range(i + 1, len(rings)):
            shared = rings[i] & rings[j]
            if shared:
                parent[uf_find(parent, i)] = uf_find(parent, j)
                if len(shared) > 1:
                    bridged.add(i)
                    bridged.add(j)
    systems: Dict[int, List[int]] = {}
    for i in range(len(rings)):
        systems.setdefault(uf_find(parent, i), []).append(i)
    fused = set()
    for members in systems.values():
        if len(members) > 1 and not any(i in bridged for i in members):
            for i in members:
                fused |= rings[i]
    return fused


def _hantzsch_widman_ring_bonds(mol) -> set:
    """The indices of the bonds of the heteromonocycles of ``mol`` that a Hantzsch-Widman name covers.

    Constructing and numbering Hantzsch-Widman names (the Blue Book): "Unsaturated compounds are those
    having the maximum number of noncumulative double bonds (mancude compounds)": the name of a heteromonocycle of 3
    to 10 members ('indigine', 'azocine') states no double-bond locant. A ring qualifies when it has no atom in
    another ring and at least one atom that is no carbon. A carbocycle is no such ring: it is named with the locants
    of its double bonds ('cycloocta-1,3,5,7-tetraene')."""
    info = mol.GetRingInfo()
    bonds = set()
    for atoms, ring_bonds in zip(info.AtomRings(), info.BondRings()):
        if (3 <= len(atoms) <= 10 and all(info.NumAtomRings(i) == 1 for i in atoms)
                and any(mol.GetAtomWithIdx(i).GetAtomicNum() != 6 for i in atoms)):
            bonds.update(ring_bonds)
    return bonds


def _has_stereo_text(smiles: str) -> bool:
    """A SMILES with a stereocentre or a stereo double bond."""
    return any(ch in smiles for ch in '@/\\')


def _same_up_to_kekule_form(parsed_smiles: str, mol) -> bool:
    """True iff ``parsed_smiles`` is ``mol`` drawn with another Kekule structure of its mancude ring systems.

    A non-aromatic mancude ring system (a pentalene, a phosphapentalene) has more than one drawing of its double
    bonds, and the canonical SMILES of each differs although they are one structure. Maximum number of
    noncumulative double bonds (the Blue Book): "The names of polycyclic fused ring systems are considered to
    correspond to the structure with the maximum number of noncumulative double bonds consistent with the appropriate
    bonding number of the skeletal atoms ... The stated bonding number is used in assigning noncumulative double
    bonds": the name fixes the bonding number of each atom, not where the double bonds sit. Two molecules are one
    structure here when every atom carries the same element, charge, isotope, hydrogen count, radical count AND
    bonding number (the sum of its bond orders, Kekulized, hydrogens counted), and the graphs are equal once the
    order of each ring bond that lies in an aromatic ring (as RDKit perceives it), in an ortho-fused ring system
    (``_ortho_fused_ring_bonds``) or in a heteromonocycle of 3 to 10 members (``_hantzsch_widman_ring_bonds``) is
    erased. With every bonding number fixed the erased orders can differ only by
    moving the double bonds round a ring: a thiophene is never its lambda4-sulfur form, a phosphole never its
    lambda5-phosphorus form. The rule is that of fused and Hantzsch-Widman names; a carbocycle that is not aromatic, a
    spiro ring and a bridged skeleton state their double-bond locants in the name, so 1,2- and
    1,8-dimethylcycloocta-1,3,5,7-tetraene stay two structures. A bond that is no ring bond, a bond to a true metal (Groups 1 to 12 and the f-block: a
    standard InChIKey does not see it either; a Group 13-16 element has a parent hydride, so the indium of an
    'indiginine' ring is no exception) and a stereo layer keep the strict test: a drawing with a stereocentre or a
    stereo double bond is not compared at all."""
    from ..perception.metals import _TRUE_METAL_SYMBOLS_FOR_VETO
    try:
        reread = Chem.MolFromSmiles(parsed_smiles)
        if reread is None or _has_stereo_text(parsed_smiles) or _has_stereo_text(Chem.MolToSmiles(mol)):
            return False

        def _erased(m):
            # every hydrogen a node of the graph, so that the text of the SMILES states each count
            rw = Chem.RWMol(Chem.AddHs(m))
            kekule_bonds = (_ortho_fused_ring_bonds(rw) | _hantzsch_widman_ring_bonds(rw)
                            | {b.GetIdx() for b in rw.GetBonds() if b.GetIsAromatic()})
            Chem.Kekulize(rw, clearAromaticFlags=True)
            bonding = {a.GetIdx(): int(round(sum(b.GetBondTypeAsDouble() for b in a.GetBonds())))
                       for a in rw.GetAtoms()}
            for a in rw.GetAtoms():
                a.SetNoImplicit(True)
                a.SetNumExplicitHs(0)
                a.SetIsAromatic(False)
                a.SetAtomMapNum(a.GetNumRadicalElectrons() * 100 + bonding[a.GetIdx()])
            for b in rw.GetBonds():
                if (b.GetIdx() in kekule_bonds and b.GetBondType() in (Chem.BondType.SINGLE, Chem.BondType.DOUBLE)
                        and b.GetBeginAtom().GetSymbol() not in _TRUE_METAL_SYMBOLS_FOR_VETO
                        and b.GetEndAtom().GetSymbol() not in _TRUE_METAL_SYMBOLS_FOR_VETO):
                    b.SetBondType(Chem.BondType.SINGLE)
                b.SetIsAromatic(False)
            return Chem.MolToSmiles(rw, canonical=True)
        return _erased(reread) == _erased(mol)
    except Exception:
        return False


def _parse_reproduces_depiction(name: str, mol) -> bool:
    """True iff OPSIN reads ``name`` back to exactly the drawn structure.

    Equal canonical isomeric SMILES: the same fragments with the same atoms,
    bonds, formal charges, hydrogen counts, isotopes and stereo. This is stricter
    than an equal standard InChIKey, which does not see where a charge or a
    mobile hydrogen sits (a zwitterion and its neutral form share one key), and it
    is what a name for a disconnected ionic depiction has to prove: OPSIN balances
    the charges of an adduct's components itself ('triethylphosphanium--copper
    monoiodide (1/1)' reads back as [Cu+]I). A name OPSIN cannot read, or an
    unavailable OPSIN, fails closed.
    """
    from orthonym.namer import _same_canonical_smiles
    try:
        parsed = _adduct_opsin_read(name)
        if not parsed:
            return False
        if _same_canonical_smiles(parsed, Chem.MolToSmiles(mol)):
            return True
        if _same_up_to_kekule_form(parsed, mol):
            return True
        # Dihydrogen is written '[HH]' (one atom with one hydrogen) by RDKit and '[H][H]' by OPSIN:
        # the two graphs are compared with every hydrogen an atom.
        if not any(fm.GetNumHeavyAtoms() == 0 for fm in Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)):
            return False
        reread = Chem.MolFromSmiles(parsed)
        return reread is not None and (Chem.MolToSmiles(Chem.AddHs(reread))
                                       == Chem.MolToSmiles(Chem.AddHs(mol)))
    except Exception:
        return False


# The elements of a part that may be read back by its key (``_parts_reproduce_depiction``): the organic nonmetals.
_KEYED_PART_ELEMENTS = frozenset({'H', 'C', 'N', 'O', 'P', 'S', 'Se', 'F', 'Cl', 'Br', 'I'})


def _parts_reproduce_depiction(name: str, mol) -> bool:
    """True iff OPSIN reads ``name`` back part by part to the drawn parts, a mobile H or a charge-separated drawing
    inside one metal-free part aside.

    Each part of a adduct is a compound of its own, and its name is verified alone to its full standard
    InChIKey (``_name_component``). The parts pair one to one: a part that holds a metal or only one heavy atom must
    be drawn exactly as read, and so must a part with an element outside ``_KEYED_PART_ELEMENTS`` (OPSIN balances the charges of such parts itself: '[Cu+]I', '[Ge]' read as '[Ge+]',
    'N.Cl' against '[NH4+].[Cl-]'); any other part must have the drawn part's standard InChIKey and net charge ('C[P+](=O)[O-]' read as
    'CP(=O)=O', a guanidine tautomer). The key does not see a protonation site or a radical: the namer's exit gate
    (``_shipped_name_round_trip``) still checks those on the whole name.
    """
    from orthonym.namer import _same_canonical_smiles
    try:
        parsed = _adduct_opsin_read(name)
        reread = Chem.MolFromSmiles(parsed) if parsed else None
        if reread is None or _has_stereo_text(parsed):
            return False

        def _parts(m):
            exact, keyed = [], []
            for fm in Chem.GetMolFrags(m, asMols=True):
                if fm.GetNumHeavyAtoms() <= 1 or any(a.GetSymbol() not in _KEYED_PART_ELEMENTS
                                                     for a in fm.GetAtoms()):
                    exact.append(Chem.MolToSmiles(fm))
                else:
                    key = Chem.MolToInchiKey(fm)
                    if not key:
                        return None
                    keyed.append((key, Chem.GetFormalCharge(fm), Chem.MolToSmiles(fm)))
            return sorted(exact), sorted(keyed)
        drawn, read = _parts(mol), _parts(reread)
        if drawn is None or read is None or len(drawn[0]) != len(read[0]):
            return False
        if not all(_same_canonical_smiles(a, b) for a, b in zip(drawn[0], read[0])):
            return False
        return [k[:2] for k in drawn[1]] == [k[:2] for k in read[1]]
    except Exception:
        return False


def _whole_name_ships(name: str, mol) -> bool:
    """False when the exit gate of a general tier would refuse ``name`` for the drawn ``mol``: its whole-name round trip
    (``namer._shipped_name_round_trip``: the full key, the radical graph, the protonation sites, the double bonds the key
    does not see) fails and no reader of the general tier verifies it (``twin_spellings.general_tier_twin_round_trip``:
    the hydrogen-word reader, the component-order twin, ...). A part read back by its key alone
    (``_parts_reproduce_depiction``) can carry its charge on another atom ('methylcarbamothioate' is read as the O-anion
    of an S-anion drawing). Unavailable OPSIN is no failure here."""
    from orthonym.namer import _shipped_name_round_trip
    from orthonym.validation.twin_spellings import general_tier_twin_round_trip
    try:
        smiles = Chem.MolToSmiles(mol)
        return (_shipped_name_round_trip(name, smiles) != "failed"
                or general_tier_twin_round_trip(name, smiles) is not None)
    except Exception:  # noqa: BLE001 -- no verdict: the gate decides, as before
        return True


def split_components(mol) -> Optional[List[Tuple[str, int]]]:
    """Split a multi-fragment mol into deduped (canonical_smiles, count).

    Returns None for single-fragment input or when RDKit cannot split /
    sanitize the fragments (fail-closed).
    """
    if mol is None:
        return None
    try:
        frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
    except Exception:
        return None
    if len(frags) < 2:
        return None
    counts: Dict[str, int] = {}
    order: List[str] = []
    for frag in frags:
        smi = Chem.MolToSmiles(frag, canonical=True)
        if smi not in counts:
            counts[smi] = 0
            order.append(smi)
        counts[smi] += 1
    return [(smi, counts[smi]) for smi in order]


def _naming_context() -> tuple:
    """The ambient state a nested naming of one component reads, for the key of a memo hit: the four
    tier context variables, the tier of the request and the ceilings of the von Baeyer analyses
    (``cage_caps``), the depth of the naming session, the N-acyl refusal scope of the decomposition
    engine, the last-resort scope of the thioperoxol twin and whether the perf and analysis budgets
    are armed (a disarmed budget never trips, so a naming under it can give a name that an armed one
    does not). The memo itself is scoped to one
    top-level naming (``assembly.memo``) and keys the PIN-promotion, book-form and isotope scopes
    apart (``memo._ck``)."""
    from orthonym.assembly.fragment_naming import _fragment_guard, _session_depth
    from orthonym.decomposition.engine import nacyl_float_refusing
    from orthonym.metrics.provenance import (
        allow_aromatic_general_ctx,
        best_effort_ctx,
        best_effort_request_ctx,
        full_coverage_ctx,
        general_fallback_ctx,
    )
    from orthonym.validation.thioperoxol_twin import last_resort_active

    from .vonbaeyer_universal import cage_caps
    return (general_fallback_ctx.get(), best_effort_ctx.get(), allow_aromatic_general_ctx.get(),
            full_coverage_ctx.get(), best_effort_request_ctx.get(), cage_caps(), _session_depth(),
            nacyl_float_refusing(), last_resort_active(), in_component_adduct_scope(),
            getattr(_fragment_guard, 'perf_budget', None) is not None,
            getattr(_fragment_guard, 'analysis_budget', None) is not None)


def _name_component(frag_smi: str, style: str, *,
                    general_fallback: bool = False,
                    allow_aromatic_general: bool = False,
                    general_fallback_unverified: bool = False,
                    charged_ok: bool = False,
                    ions_ok: bool = False,
                    single_atom_names: Optional[Dict[str, str]] = None,
                    own_names: Optional[Dict[str, str]] = None) -> Optional[str]:
    """Name ONE component fragment, or None (fail-closed): ``_name_component_once``, once per
    top-level naming for the same component, flags and ambient state (``_naming_context``).

    The late recovery, its clean fall-through and the namings of the sub-mixtures of a drawing build
    the adduct of the same components again and again (340 namings of 9 distinct components for one
    PubChem 1M drawing of seven, 27 s of its 55 s). A hit returns the name the first naming gave and
    replays the provenance it recorded (``nested_memo``); a trip (``PerfBudgetExceeded``) is never
    stored. A one-atom component, and one that ``own_names`` names, are not memoised (a table read).
    """
    def once():
        return _name_component_once(
            frag_smi, style, general_fallback=general_fallback,
            allow_aromatic_general=allow_aromatic_general,
            general_fallback_unverified=general_fallback_unverified, charged_ok=charged_ok,
            ions_ok=ions_ok, single_atom_names=single_atom_names, own_names=own_names)

    clean_parts = LABELLED_PARTS_ALONE.get()
    if clean_parts is not False and "[" in frag_smi and _has_label(frag_smi):
        return _name_component_in_fresh_frame(lambda: _noting_pin_record(once, clean_parts))     # not memoised
    from orthonym.assembly.fragment_naming import hang_budget_trips
    from orthonym.assembly.nested_memo import cached_nested_call, renaming_state
    trips = hang_budget_trips()
    retry_allowed = getattr(_FRESH_FRAME, "allowed", False)
    _FRESH_FRAME.allowed = False        # the namings below this component are not the last producer's own
    try:
        memoised = not ((own_names or {}).get(frag_smi) or frag_smi.count(".") or len(frag_smi) < 4)
        key = (frag_smi, style, general_fallback, allow_aromatic_general, general_fallback_unverified,
               charged_ok, ions_ok, _naming_context(), renaming_state()) if memoised else None
        name = cached_nested_call("adduct_component", key, once, replay_budgets=False) if memoised else once()
        if (name is not None or not retry_allowed or not general_fallback_unverified
                or getattr(_FRESH_FRAME, "active", False) or hang_budget_trips() != trips
                or (_heavy_atoms(frag_smi) > _FRESH_FRAME_MAX_HEAVY_ATOMS and not _has_exotic_centre(frag_smi)
                    and not getattr(_FRESH_FRAME, "uncapped", False))):
            return name
        if memoised:     # the retry is memoised too, its None included: a repeat of the producer names it once
            return cached_nested_call("adduct_component_fresh_frame", key,
                                      lambda: _name_component_in_fresh_frame(once), replay_budgets=False)
        return _name_component_in_fresh_frame(once)
    finally:
        _FRESH_FRAME.allowed = retry_allowed


_FRESH_FRAME = threading.local()

#: the largest component the fresh-frame retry names again: the parts the nested rescues refuse are small ions and
#: radicals ('O=P[O-]', '[Si]O[Si]', tributylstannylium: 3-13 heavy atoms); a large component that fails nested
#: fails alone too, and naming it again costs a whole search (measured: 105 of 106 slow PubChem rows hit the cap)
_FRESH_FRAME_MAX_HEAVY_ATOMS = 15


#: the elements of an organic component whose charged or radical atom the nested producers name as well
_COMMON_ELEMENTS = frozenset({"C", "N", "O", "S", "P", "Se", "F", "Cl", "Br", "I", "H"})


def _has_exotic_centre(smiles: str) -> bool:
    """True when a component larger than the fresh-frame cap has a charged atom outside ``_COMMON_ELEMENTS``
    ('tricyclohexylstannylium', a bis(acyloxy)alumanylium), or a radical one (a boron radical) when the OPSIN in use
    reads an adduct with a radical component (``opsin_capabilities.radical_adduct_enabled``; without it no name of
    the mixture reads back, so the retry would be spent for nothing). The producers that name such a centre run for
    the caller's whole input only, so the component, which they name alone, is refused nested; a large component
    without one that fails nested fails alone too (2026-11-18 sizing without the cap: 10 of the 12 large components
    the retry named have one, 28 of the 29 rows it slowed by more than 15 s have none). Measured with this gate
    (trace, 2026-11-18, the 19 rows of the 550-row panel the retry touched): on OPSIN main 13 rows named through it
    (8 a radical centre only, 3 a charged one, 2 both) and 2 rows slowed, no name either way; on OPSIN 2.9.0 the 3
    charged rows named, the radical retries named nothing."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    exotic = [a for a in mol.GetAtoms() if a.GetSymbol() not in _COMMON_ELEMENTS]
    if any(a.GetFormalCharge() for a in exotic):
        return True
    if not any(a.GetNumRadicalElectrons() for a in exotic):
        return False
    from orthonym.opsin_capabilities import radical_adduct_enabled
    return radical_adduct_enabled()


def _has_label(smiles: str) -> bool:
    mol = Chem.MolFromSmiles(smiles)
    return mol is not None and any(a.GetIsotope() for a in mol.GetAtoms())


def _heavy_atoms(smiles: str) -> int:
    mol = Chem.MolFromSmiles(smiles)
    return mol.GetNumHeavyAtoms() if mol is not None else 0


def _noting_pin_record(once, clean_parts: list):
    """``once()`` inside the fresh frame of a labelled part; appends to ``clean_parts`` whether its name is free of a
    non-PIN record of its own naming (``metrics.provenance.name_carries_non_pin_part``), which the empty context of
    the frame would otherwise drop (``rules.isotope_components.labelled_parts_adduct_name`` reads it). The naming
    starts with the shareable memo entries of the labelled parts named before it (``assembly.memo.shareable_entries``:
    the names of nested ``name_compound`` calls, a pure function of their key), kept in the first item of
    ``clean_parts``: two large parts of one mixture name their common substituents once."""
    from orthonym.assembly.memo import recording_scopes, seeded_scopes, shareable_entries
    from orthonym.metrics.provenance import get_provenance, name_carries_non_pin_part
    with seeded_scopes(dict(clean_parts[0])), recording_scopes() as made:
        name = once()
    shareable_entries(made, into=clean_parts[0])
    clean_parts.append(bool(name) and not name_carries_non_pin_part(get_provenance(), name))
    return name


def _name_component_in_fresh_frame(once):
    """In the last producer of a mixture name (:func:`_component_adduct_name_once`, whose strict read-back decides
    what ships) a small component (or a large one with an exotic centre, :func:`_has_exotic_centre`) that
    :func:`_name_component` leaves without a name is named once more as a fresh
    outermost naming (``fragment_naming.name_in_fresh_frame``), unless that naming tripped a hang budget. The
    producers before it keep their names: their read-back compares the standard InChIKey, which does not see where a
    proton sits.

    Two rescues refuse a piece of the caller's input on purpose, because "the outer name is built from theirs"
    (``universal_halane.names_the_input`` in ``late_charged_name``, and the top-level-only rescues of
    ``Orthonym.name``), and a context variable of the caller withholds the lambda-convention names of a part such
    as '[Si]O[Si]'. A component of a mixture is a compound of its own whose name the mixture name cites ("Names are
    formed by citing the names of individual compounds", "Mixed organic – inorganic adducts",
    the Blue Book), so it is offered what a compound named alone is offered. The whole name still ships only
    when it reads back to the drawing."""
    from orthonym.assembly.fragment_naming import name_in_fresh_frame
    _FRESH_FRAME.active = True
    try:
        return name_in_fresh_frame(once)
    finally:
        _FRESH_FRAME.active = False


def _name_component_once(frag_smi: str, style: str, *,
                    general_fallback: bool = False,
                    allow_aromatic_general: bool = False,
                    general_fallback_unverified: bool = False,
                    charged_ok: bool = False,
                    ions_ok: bool = False,
                    single_atom_names: Optional[Dict[str, str]] = None,
                    own_names: Optional[Dict[str, str]] = None) -> Optional[str]:
    """Name ONE component fragment, or None (fail-closed).

    Single-heavy-atom fragments come ONLY from the table above
    (``single_atom_names``: that table and the ammonia of an ammine, when the caller has it).
    A multi-atom fragment that ``own_names`` holds takes that name in place of the one the fresh
    instance gives (the macrocyclic anion of ``rules/metal_macrocycles.py``); the name passes the
    same parseability gate below.
    Multi-atom fragments go through the full single-component pipeline via
    a FRESH Orthonym instance (the audit fresh-instance pattern,
    same as routing/dispatch_table._handle_multi_component_neutral), so the
    per-fragment OPSIN validity gate stays ON in production.

    : ``general_fallback`` / ``allow_aromatic_general`` (default False ->
    byte-identical PIN behaviour) select the ``complete`` tier for the
    per-component namer, so a component nameable only by the general engine
    (e.g. a silyl-heteroarene, a von-Baeyer polyene cage) is named rather than
    dropping the whole adduct to a fail-closed abstention. Charge/single-atom
    scope is unchanged: a charged fragment still refuses here (P5 owns charged).
    """
    frag_mol = Chem.MolFromSmiles(frag_smi)
    if frag_mol is None:
        return None
    is_charged = Chem.GetFormalCharge(frag_mol) != 0
    if is_charged and not charged_ok:
        return None  # charged fragments belong to the salt/ion router
    # -1d: a multi-atom charged ion (charged_ok) is named as a substitutive
    # ion word (…-ium / …-ide) by the fresh best-effort instance below, exactly as
    # a neutral multi-atom fragment. A single charged atom (a bare ion) stays out
    # of the single-atom table and refuses.
    #
    # Breadth Job 2 (``ions_ok``, best-effort tier only): a one-atom metal
    # component takes its element name ('nickel', 'iron(2+)'), and a one-atom
    # charged non-metal ('[NH2-]' -> 'azanide') is named by the fresh instance
    # below like any other ion.
    if frag_mol.GetNumHeavyAtoms() == 0 and (single_atom_names or {}).get(frag_smi):
        # a hydrogen-only fragment of the table ('[HH]'); any other one goes to the pipeline below as
        # before ('[H][H]' is 'molecular hydrogen' there)
        return single_atom_names[frag_smi]
    if frag_mol.GetNumHeavyAtoms() == 1:
        if ions_ok and _is_metal_atom_fragment(frag_mol) and not _is_metalloid_hydride_anion(frag_mol):
            return _metal_atom_component_name(frag_mol)
        if not (ions_ok and is_charged):
            return None if is_charged else (single_atom_names or SINGLE_ATOM_COMPONENT_NAMES).get(
                Chem.MolToSmiles(frag_mol, canonical=True))
    from orthonym.namer import Orthonym  # lazy: avoid import cycle
    if ions_ok and _metal_halide_oxide_component_name(frag_mol) is not None:
        # Breadth Job 2: a metal halide / oxide the single-component pipeline
        # has no name for (it abstains on Cl[Pd]Cl, O=[V], [Cu]I).
        return _metal_halide_oxide_component_name(frag_mol)
    from orthonym.assembly.fragment_naming import PerfBudgetExceeded
    from orthonym.validation.thioperoxol_twin import embedded_name
    component_namer = None
    try:
        with embedded_name():
            name = (own_names or {}).get(frag_smi)
            if not name:
                component_namer = Orthonym(
                    style=style, general_fallback=general_fallback,
                    allow_aromatic_general=allow_aromatic_general,
                    general_fallback_unverified=general_fallback_unverified)
                name = component_namer.name(frag_smi)
    except PerfBudgetExceeded:
        # The caller gave this component the hang budgets of one compound
        # (``own_hang_budgets``) and they ran out in its main path. It is offered what a compound
        # named alone is offered (``assembly.budget_rescue``: the rescue, then one run under the
        # PIN ceilings of the von Baeyer analyses), so one heavy component no longer ends the whole
        # adduct. A component neither offer names leaves the trip to unwind to the frame that owns
        # the assembly's budgets, as before.
        name = None
        if component_namer is not None:
            from orthonym.assembly.budget_rescue import name_after_budget_trip
            with embedded_name():
                name = name_after_budget_trip(component_namer, frag_smi)
        if name is None:
            raise
    except Exception:
        return None
    if not name or not isinstance(name, str) or name.startswith("unknown"):
        return None
    if "not supported" in name:
        return None  # descriptive refusal placeholders are not names
    # Fail-closed OPSIN-parseability gate on the COMPONENT name itself.
    # In production the per-instance validity gate already rejects
    # OPSIN-unparseable names (returns 'unknown...' above); but the unit
    # suite disables that gate module-wide (conftest
    # _opsin_validity_gate_state), which would otherwise let a
    # semantically-wrong-but-nonempty component name (e.g. the HEAD name
    # '2-amino-1-anilinoethanamide' for NCC(=O)Nc1ccc(OCC)cc1, which OPSIN
    # cannot parse) propagate into an adduct name. Re-assert parseability
    # here so the adduct assembler is self-contained and fails closed on an
    # unparseable component in EVERY context. 'unavailable' (no JAR / transient
    # OPSIN error) is not a rejection, so the component stays; the production
    # gate then checks the whole adduct name and fails CLOSED on 'unavailable'
    # (TRIAGE g7 C01).
    #
    # Claims conformance part 2 (2026-09-27): a component OPSIN rejects is refused
    # unless it is an exact-match list name (namer._is_exact_match_list_name), the
    # same rule as for a whole shown name. 594f8a788 had let a component with a
    # pseudoasymmetric (lowercase r/s) descriptor through when the stripped-form
    # round trip plus the centres labeller agreed ('(1R,3r,5S)-tropan-3-yl
    # 1H-indole-3-carboxylate' for tropisetron); OPSIN 2.9.0 reads no r/s, so the
    # salt name built on it could not be read back either, and at the default
    # tier it shipped on the stereo-stripped branch.
    return _note_non_pin_component(frag_smi, style, _passes_component_gate(frag_smi, name), general_fallback or allow_aromatic_general or general_fallback_unverified)  # noqa: E501 -- a component below the PIN keeps the adduct below it


def _passes_component_gate(frag_smi: str, name: str) -> Optional[str]:
    """``name`` unless OPSIN rejects it and it is no exact-match list name (the gate of
    :func:`_name_component_once`); None otherwise."""
    from orthonym.namer import _is_exact_match_list_name, _validity_gate_status
    from orthonym.validation.twin_spellings import opsin_spelling
    if (_validity_gate_status(opsin_spelling(name)) == "rejected"
            and not _is_exact_match_list_name(frag_smi, name)):
        return None
    return name


def _component_bucket(frag_mol, frag_smi: str) -> int:
    """/citation buckets: 0 organic, 1 inorganic, 2 water."""
    if frag_smi == "O":
        return 2  # "water (if present), is cited last"
    if any(a.GetAtomicNum() == 6 for a in frag_mol.GetAtoms()):
        return 0  # "organic compounds precede inorganic compounds"
    return 1


def _principal_group_parent_key(frag_mol, pg_matches) -> tuple:
    """The key of the parent structure that carries the principal characteristic group of a component
    (smaller = more senior): a ring system before a chain (the Blue Book), the rings
    by -(g) (``bridged_fused_pin.selection.p44_2_1_key``: a heterocycle, one with
    nitrogen, more rings, more atoms ...). A principal group on a chain, or on none, is ``(1,)``."""
    from orthonym.rules.bridged_fused_pin.selection import p44_2_1_key
    touched = set()
    for match in pg_matches:
        for idx in match:
            touched.add(idx)
            touched.update(nb.GetIdx() for nb in frag_mol.GetAtomWithIdx(idx).GetNeighbors())
    bearing = [system for system in _ring_systems(frag_mol) if system & touched]
    if not bearing:
        return (1,)
    return (0, min(p44_2_1_key(frag_mol, system) for system in bearing))


_N_OXIDE = Chem.MolFromSmarts('[#7+]-[OX1-]')
_NITRO_N = Chem.MolFromSmarts('[N+](=O)[O-]')


def _is_n_oxide_component(frag_mol) -> bool:
    """An amine, imine or ring N-oxide (N+-O-, a nitro group aside). (the Blue Book) places amine and imine
    oxides "with zwitterions in the order of compound classes", and the zwitterions (class 5 of
    the Blue Book) are senior to the acids and to every other class a neutral component carries: such a component
    is cited first ('1-methylpiperidine 1-oxide—methanesulfonic acid (1/1)')."""
    nitro = {m[0] for m in frag_mol.GetSubstructMatches(_NITRO_N)}
    return any(m[0] not in nitro and sum(nb.GetAtomicNum() == 8 for nb in frag_mol.GetAtomWithIdx(m[0]).GetNeighbors()) == 1
               for m in frag_mol.GetSubstructMatches(_N_OXIDE))     # one O on the N: no azinic acid N(O)OH


def _organic_ion_or_radical(frag_smi: str) -> bool:
    """A component with carbon that is an ion or a radical (classes 1 to 4 of senior to the zwitterions): the
    citation order does not rank those, so an N-oxide is not moved ahead of them."""
    m = Chem.MolFromSmiles(frag_smi)
    return m is not None and any(a.GetAtomicNum() == 6 for a in m.GetAtoms()) and (
        Chem.GetFormalCharge(m) != 0 or any(a.GetNumRadicalElectrons() for a in m.GetAtoms()))


def sort_components(components: list) -> list:
    """``components`` (tuples whose first item is a component SMILES) in the citation order."""
    n_oxide_first = not any(_organic_ion_or_radical(t[0]) for t in components)
    return sorted(components, key=lambda t: component_sort_key(t[0], n_oxide_first))


def component_sort_key(frag_smi: str, n_oxide_first: bool = True) -> tuple:
    """Deterministic citation order for one component.

    (bucket, seniority index, -number of principal groups, parent key, -heavy_atoms,
    canonical_smiles): organic components ordered by the seniority of the class of their
    principal characteristic group ("cited in the order of seniority of classes (see
    )"); within a class the component with more principal groups and then the
    senior parent ring system (:func:`_principal_group_parent_key`) comes first, which is how
    'benzene-1,2,3-triol—quinolin-8-ol (1/2)' and '1H-indole-2-carboxylic acid—3,5-dinitrobenzoic
    acid (1/1)' are cited ("in the order of seniority of classes"); components without a
    suffix-capable PCG (hydrocarbons, N-heterocycles-as-π-bases) rank after all PCG-bearing
    organics, ties by descending size then canonical SMILES -- reproduces every Blue Book
    example (coronene—trinitrobenzene big-first; benzene—pyridine resolved form).
    """
    frag_mol = Chem.MolFromSmiles(frag_smi)
    if frag_mol is None:  # unreachable behind split_components; belt+braces
        return (3, 0, 0, (2,), 0, frag_smi)
    bucket = _component_bucket(frag_mol, frag_smi)
    from orthonym.perception.functional_groups import detect_functional_groups
    from orthonym.rules.seniority import SENIORITY_ORDER, get_principal_group, seniority_index
    seniority = len(SENIORITY_ORDER)
    n_groups, parent_key = 0, (2,)
    if bucket == 0:
        try:
            pg, pg_matches = get_principal_group(frag_mol, detect_functional_groups(frag_mol))
            from orthonym.rules.seniority import ring_amidine_class
            pg = ring_amidine_class(frag_mol, pg, pg_matches)     # a ring C=N 'amidine' is an amine or a heterocycle
            if pg is not None and pg in SENIORITY_ORDER:
                seniority = seniority_index(pg, frag_mol, pg_matches)
                n_groups = len(pg_matches)
                parent_key = _principal_group_parent_key(frag_mol, pg_matches)
            else:
                parent_key = component_class_key(frag_mol)
        except Exception:
            pass  # no PCG -> ranks after PCG-bearing organics
        if n_oxide_first and _is_n_oxide_component(frag_mol):
            seniority -= 10000      # a zwitterion class: before every suffix class; N-oxides keep their order among them
    return (bucket, seniority, -n_groups, parent_key, -frag_mol.GetNumHeavyAtoms(), _unlabelled_smiles(frag_mol),
            frag_smi)


def _unlabelled_smiles(frag_mol) -> str:
    """The canonical SMILES of ``frag_mol`` without its nuclide labels: the order of the components does not see a
    label ("Alphanumerical order", the Blue Book: "the principles of alphanumerical order do not include
    ... isotopic or stereochemical descriptors"), so a labelled component sorts where its unlabelled skeleton does."""
    if not any(a.GetIsotope() for a in frag_mol.GetAtoms()):
        return Chem.MolToSmiles(frag_mol)
    bare = Chem.Mol(frag_mol)
    for atom in bare.GetAtoms():
        atom.SetIsotope(0)
    return Chem.MolToSmiles(Chem.RemoveHs(bare, sanitize=False))


# "an appropriate numerical prefix, such as 'mono','di', 'tri'"
_HYDRATE_MULTIPLIERS = multiplier_table(10, one="mono")


def _hydrate_word_form(named: List[Tuple[str, int]],
                       water_index: int) -> Optional[str]:
    """General-nomenclature '<components> <prefix>hydrate', or None.

    Defined ONLY when every non-water component shares one count p; the
    prefix encodes the reduced water:parent ratio w/p — n/1 -> mono/di/
    tri/..., 1/2 -> hemi, 3/2 -> sesqui (the Blue Book
    pairs (2/2/3) with 'sesquihydrate'). Anything else returns None and
    the caller emits the always-valid proportion notation instead.
    """
    from math import gcd
    water_count = named[water_index][1]
    others = [nc for i, nc in enumerate(named) if i != water_index]
    if not others:
        return None  # water-only input is not a hydrate of anything
    parent_counts = {count for _name, count in others}
    if len(parent_counts) != 1:
        return None
    parent_count = parent_counts.pop()
    g = gcd(water_count, parent_count)
    w, p = water_count // g, parent_count // g
    if p == 1:
        prefix = _HYDRATE_MULTIPLIERS.get(w)
    elif p == 2 and w == 1:
        prefix = "hemi"
    elif p == 2 and w == 3:
        prefix = "sesqui"
    else:
        prefix = None
    if prefix is None:
        return None
    base = EM_DASH.join(name for name, _count in others)
    return f"{base} {prefix}hydrate"


#: the hydrogen cations of ``HYDROGEN_ION_AND_ISOTOPE_NAMES`` (Table 8.1)
_HYDRON_WORDS = frozenset({"hydron", "proton", "deuteron", "triton"})


def _hydrogen_components(mol) -> Dict[str, str]:
    """The entries of ``HYDROGEN_COMPONENT_NAMES`` that ``mol`` may take: dihydrogen always; ammonia and the
    hydron words when the assembly holds no true metal (beside a metal, ammonia comes from the ``AMMINE`` mechanism,
    ``metal_atoms.ammine_component_names``, and a hydron from the producers of that drawing); the hydride ion when
    every true metal is admitted to ``CARBANION_SALTS`` (a metal the table does not admit is never composed with a
    hydride)."""
    from ..data.metal_scope import CARBANION_SALTS, has_mechanism
    from ..perception.metals import _TRUE_METAL_SYMBOLS_FOR_VETO
    metals = {a.GetSymbol() for a in mol.GetAtoms() if a.GetSymbol() in _TRUE_METAL_SYMBOLS_FOR_VETO}
    names = {"[HH]": HYDROGEN_COMPONENT_NAMES["[HH]"]}
    names.update({smi: word for smi, word in HYDROGEN_ION_AND_ISOTOPE_NAMES.items()
                  if word.endswith("dihydrogen")})                              # the isotopic dihydrogens
    if not metals:
        names["N"] = HYDROGEN_COMPONENT_NAMES["N"]
        names.update({smi: word for smi, word in HYDROGEN_ION_AND_ISOTOPE_NAMES.items() if word in _HYDRON_WORDS})
    if all(has_mechanism(m, CARBANION_SALTS) for m in metals):
        names["[H-]"] = HYDROGEN_COMPONENT_NAMES["[H-]"]
        names.update({smi: HYDROGEN_ION_AND_ISOTOPE_NAMES[smi] for smi in _HYDRIDE_IONS[1:]})
    return names


def isotopes_only_in_hydrogen_components(mol) -> bool:
    """True when every isotope label of the multi-component ``mol`` sits in a hydrogen-only component that
    :data:`HYDROGEN_ION_AND_ISOTOPE_NAMES` names ('[2H][2H]' -> '(2H2)dihydrogen', '[2H+]' -> 'deuteron'): the
    adduct name carries the label in that component's word, so the isotope decorator (``rules.isotopes``), which
    writes descriptors into the name of the unlabelled skeleton, has nothing to place."""
    try:
        frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
    except Exception:
        return False
    if len(frags) < 2:
        return False
    labelled = [f for f in frags if any(a.GetIsotope() for a in f.GetAtoms())]
    return bool(labelled) and all(
        f.GetNumHeavyAtoms() == 0 and Chem.MolToSmiles(f) in HYDROGEN_ION_AND_ISOTOPE_NAMES for f in labelled)


def _zero_metal_named(ordered, named, frag_mols) -> Optional[List[Tuple[str, int]]]:
    """The components of the adduct name with each neutral metal atom cited with the oxidation number zero
    ('iridium(0)'), or None when the assembly has no charged component or no neutral metal atom. A reader balances
    the charges of the components itself: OPSIN reads 'zinc—benzenide (1/2)' as zinc(2+) and 'zinc(0)—benzenide
    (1/2)' as the neutral atom that is drawn. Only the metals that ``data/metal_scope.py`` admits to
    ``ZERO_VALENT``."""
    if not any(Chem.GetFormalCharge(fm) != 0 for fm in frag_mols.values()):
        return None
    from ..data.metal_scope import ZERO_VALENT, has_mechanism
    zeroed, changed = [], False
    for (smi, _count), (name, count) in zip(ordered, named):
        fm = frag_mols[smi]
        if (_is_metal_atom_fragment(fm) and fm.GetAtomWithIdx(0).GetFormalCharge() == 0 and name.isalpha()
                and has_mechanism(fm.GetAtomWithIdx(0).GetSymbol(), ZERO_VALENT)):
            name, changed = f"{name}(0)", True
        zeroed.append((name, count))
    return zeroed if changed else None


def _zero_metal_drawn_name(ordered, named, frag_mols, mol, style: str, flags: Optional[dict]) -> Optional[str]:
    """The adduct name of :func:`_zero_metal_named` when OPSIN reads it as drawn (``_parse_reproduces_depiction``);
    tried only after the name without the zero fails to reproduce the drawing, so a name that ships today keeps its
    spelling. Else, at the tiers
    that respell components (``flags``), the same components with the spellings OPSIN reads beside the zero metal
    (``_readable_spellings``): OPSIN neutralises an acid anion beside a bare metal ('acetate—cobalt(0) (2/1)' reads
    as acetic acid) and reads the oxido form as drawn ('1-oxido-1-oxoethane—cobalt(0) (2/1)'); None otherwise."""
    zeroed = _zero_metal_named(ordered, named, frag_mols)
    if zeroed is not None:
        name = _drawn_or_respelled(ordered, zeroed, mol, style, flags)
        if name is not None:
            return name
    if flags is None:
        return None
    # at the respelling tiers: a component of a covalently bonded metal cited with its oxidation number, which OPSIN
    # keeps uncharged ('oxomolybdenum(II)', ``rules.adduct_stock_number``)
    from .adduct_stock_number import stock_numbered
    stocked = stock_numbered(ordered, zeroed or named, frag_mols)
    return _drawn_or_respelled(ordered, stocked, mol, style, flags) if stocked is not None else None


def _drawn_or_respelled(ordered, named, mol, style: str, flags: Optional[dict]) -> Optional[str]:
    """The adduct name of ``named`` when OPSIN reads it as drawn; else, with ``flags``, the same components with the
    spellings OPSIN reads beside one another (``_readable_spellings``) when that name reads as drawn; else None."""
    name = _assemble_adduct_name(named)
    if _parse_reproduces_depiction(name, mol):
        return name
    if flags is None:
        return None
    respelled = _readable_spellings(ordered, named, style, flags)
    if respelled == named:
        return None
    name = _assemble_adduct_name(respelled)
    return name if _parse_reproduces_depiction(name, mol) else None


def _stock_numbered_when_misread(ordered, named, frag_mols, mol, style: str, flags: dict) -> Optional[str]:
    """The adduct name with the oxidation numbers of its covalently bonded metals (``rules.adduct_stock_number``) when
    OPSIN reads the name without them as another compound (another full InChIKey: a charged metal) and the numbered
    name reads as drawn; else None. A name that reads back to the drawing's full key ships as before."""
    from .adduct_stock_number import stock_numbered
    stocked = stock_numbered(ordered, named, frag_mols)
    if stocked is None:
        return None
    try:
        parsed = _adduct_opsin_read(_assemble_adduct_name(named))
    except Exception:
        return None
    if parsed is not None and _full_key(parsed) == _full_key(Chem.MolToSmiles(mol)):
        return None
    return _drawn_or_respelled(ordered, stocked, mol, style, flags)


def _assemble_adduct_name(named: List[Tuple[str, int]]) -> str:
    """names joined by em-dash; proportions '(n/m/...)' appended
    'separated from the name by a space'. Proportions are ALWAYS cited in
    the PIN form, including (1/1) (BB: 'benzene—pyridine (1/1)')."""
    names = EM_DASH.join(name for name, _count in named)
    proportions = "/".join(str(count) for _name, count in named)
    return f"{names} ({proportions})"


def _mixture_smiles(components: List[Tuple[str, int]]) -> str:
    """The SMILES of ``components`` [(canonical SMILES, count), ...] as one mixture."""
    return ".".join(smi for smi, count in components for _ in range(count))


def _full_key(smiles: Optional[str]) -> Optional[str]:
    """The full standard InChIKey of ``smiles``, or None."""
    if not smiles:
        return None
    try:
        m = Chem.MolFromSmiles(smiles)
        return Chem.MolToInchiKey(m) if m is not None else None
    except Exception:
        return None


def _adduct_opsin_read(name: str) -> Optional[str]:
    """OPSIN's SMILES of the adduct name ``name``, or of its component-order twin when OPSIN rejects ``name`` and
    the OPSIN in use reads adducts with a radical component (``validation.twin_spellings.component_order_twin``: a
    leading radical word is read as a prefix); None otherwise. The validity gate checks that twin again."""
    from orthonym.namer import _validity_gate_name_to_smiles
    parsed = _validity_gate_name_to_smiles(name)
    if parsed is None:
        from orthonym.opsin_capabilities import radical_adduct_enabled
        from orthonym.validation.twin_spellings import component_order_twins
        for twin in (component_order_twins(name) if radical_adduct_enabled() else []):
            parsed = _validity_gate_name_to_smiles(twin)
            if parsed is not None:
                break
    if parsed is None:  # a hydrogen word OPSIN does not read ('benzene—hydron (1/1)')
        from orthonym.validation.hydrogen_word_read_back import read_back_with_hydrogen_words
        parsed = read_back_with_hydrogen_words(name)
    return parsed


def _reads_back_as(name: str, expected_smiles: str) -> bool:
    """True iff OPSIN reads ``name`` (or its component-order twin, ``_adduct_opsin_read``) to exactly
    ``expected_smiles`` (equal RDKit canonical isomeric SMILES). Fail-closed on no parse or no OPSIN."""
    from orthonym.namer import _same_canonical_smiles
    try:
        parsed = _adduct_opsin_read(name)
        if not parsed:
            return False
        if _same_canonical_smiles(parsed, expected_smiles):
            return True
        # the hydrogen-word reader writes every hydrogen as an atom, and OPSIN writes dihydrogen '[H][H]' where RDKit
        # writes '[HH]': the two graphs are compared with every hydrogen an atom (as ``_parse_reproduces_depiction``)
        drawn, reread = Chem.MolFromSmiles(expected_smiles), Chem.MolFromSmiles(parsed)
        return (drawn is not None and reread is not None
                and Chem.MolToSmiles(Chem.AddHs(drawn)) == Chem.MolToSmiles(Chem.AddHs(reread)))
    except Exception:
        return False


def _component_spellings(frag_smi: str, primary: str, style: str, flags: dict):
    """The other spellings of one adduct component (``_component_spellings_once``), once per
    top-level naming for the same component, first name, flags and ambient state
    (``_naming_context``); a hit replays the provenance the first run recorded."""
    from orthonym.assembly.nested_memo import cached_nested_call, renaming_state
    key = (frag_smi, primary, style, tuple(sorted(flags.items())), _naming_context(),
           renaming_state())
    return list(cached_nested_call(
        "adduct_component_spellings", key,
        lambda: tuple(_component_spellings_once(frag_smi, primary, style, flags)),
        replay_budgets=False))


def _component_spellings_once(frag_smi: str, primary: str, style: str, flags: dict):
    """The other spellings of one adduct component, best first, as (rank, name):
    1 -- the λ-convention name of a divalent or trivalent radical component (``rules.lambda_component``),
    1 -- the engine's late general-engine recovery name
    (``Orthonym._engine_recovery_spelling``), 2 -- the universal floor's verified
    spelling (``t4_coverage._verified_universal_floor``), 2 -- in a best-effort request, a carbon-free anion's name
    on its anionic parent hydride (``rules.hetero_group_anions``), after the floor's. Each reads back by
    itself to the component's full InChIKey (``verify_or_none``) and differs from
    ``primary`` and from the other. A one-atom component has no other spelling but its λ name.
    Best-effort tier only (the caller gates). Never raises: a spelling that runs its hang
    budgets out is left out."""
    from orthonym.validation.reconstruct import verify_or_none
    out: List[Tuple[int, str]] = []
    seen = {primary}
    # a divalent or trivalent radical component, one atom ('λ2-stannane') or more: its λ-convention name
    # ('dimethyl-λ2-silane'), which OPSIN reads as an adduct component in any position where it reads no
    # radical one (``rules.lambda_component``): the first other spelling where the OPSIN in use reads no radical
    # adduct component (2.9.0), the last one otherwise, so it never displaces a spelling that ships there
    from .lambda_component import lambda_component_name
    from orthonym.opsin_capabilities import radical_adduct_enabled
    lam_spelling = None
    try:
        lam = lambda_component_name(frag_smi)
        if lam and lam not in seen and verify_or_none(lam, frag_smi) is not None:
            seen.add(lam)
            lam_spelling = (2, lam) if radical_adduct_enabled() else (1, lam)
    except Exception:
        pass
    if lam_spelling is not None and lam_spelling[0] == 1:
        out.append(lam_spelling)
    frag = Chem.MolFromSmiles(frag_smi)
    if frag is None or frag.GetNumHeavyAtoms() < 2:
        return out + ([lam_spelling] if lam_spelling is not None and lam_spelling[0] == 2 else [])
    from orthonym.assembly.fragment_naming import PerfBudgetExceeded, own_hang_budgets
    from orthonym.namer import Orthonym
    # Another spelling is an optional offer, and each one is built with the hang budgets of one
    # compound: a spelling whose analysis runs them out is no spelling (the component keeps its
    # first name), where the trip would end the whole adduct.
    try:
        with own_hang_budgets():
            eng = Orthonym(style=style, **flags)._engine_recovery_spelling(frag_smi)
    except (Exception, PerfBudgetExceeded):
        eng = None
    try:
        if eng and eng not in seen and verify_or_none(eng, frag_smi) is not None:
            seen.add(eng)
            out.append((1, eng))
    except Exception:
        pass
    try:
        from orthonym.assembly.t4_coverage import _verified_universal_floor
        with own_hang_budgets():
            floor = _verified_universal_floor(frag, Chem.MolToSmiles(frag))
    except (Exception, PerfBudgetExceeded):
        floor = None
    if floor and floor not in seen:
        seen.add(floor)
        out.append((2, floor))
    # a carbon-free anion, in a best-effort request: its name on the anionic parent hydride (
    # ``rules.hetero_group_anions``: 'chlorooxidanide' for hypochlorite), which OPSIN keeps charged inside an adduct
    # name, where it reads the '-ite' / '-ate' word as the neutral acid ('3-methylpentane—hypochlorite (1/1)' -> HOCl
    # beside the alkane). Offered after every other spelling, so a mixture that another spelling repairs keeps its name;
    # each spelling of the anion in the producer's order ('sulfinooxidanide' before the group named by the substituent
    # namers, ``hetero_group_chalcogenide_spellings``), so a join the first does not repair keeps the next.
    from orthonym.metrics.provenance import best_effort_request_ctx
    if (best_effort_request_ctx.get() and Chem.GetFormalCharge(frag) < 0
            and not any(a.GetSymbol() == "C" for a in frag.GetAtoms())):
        try:
            from .hetero_group_anions import hetero_group_chalcogenide_spellings
            with own_hang_budgets():
                hydrides = hetero_group_chalcogenide_spellings(frag, style)
            for hydride in hydrides:
                if hydride not in seen and verify_or_none(hydride, frag_smi) is not None:
                    seen.add(hydride)
                    out.append((2, hydride))
        except (Exception, PerfBudgetExceeded):
            pass
    if lam_spelling is not None and lam_spelling[0] == 2:
        out.append(lam_spelling)
    return out


#: At most this many OPSIN read-backs of trial adduct names per adduct in
#: ``_readable_spellings`` (the PubChem-1M mixtures it names needed at most 18);
#: past it the adduct is left as the engine built it and the caller's gates decide.
_READBACK_TRIALS = 64
#: At most this many components re-spelled together to repair one join.
_MAX_RESPELLED = 3


def _readable_spellings(ordered: List[Tuple[str, int]],
                        named: List[Tuple[str, int]], style: str,
                        flags: dict) -> List[Tuple[str, int]]:
    """Component spellings whose adduct name OPSIN reads back
    (``_readable_spellings_once``), once per top-level naming for the same components, names, flags
    and ambient state (``_naming_context``): an adduct that no spelling repairs spends its whole
    read-back budget (``_READBACK_TRIALS``) on every build of it. A hit replays the provenance the
    first run recorded."""
    from orthonym.assembly.nested_memo import cached_nested_call, renaming_state
    key = (tuple(ordered), tuple(named), style, tuple(sorted(flags.items())), _naming_context(),
           renaming_state())
    out = list(cached_nested_call(
        "adduct_readable_spellings", key,
        lambda: tuple(_readable_spellings_once(ordered, named, style, flags)),
        replay_budgets=False))
    return named if out == list(named) else out  # "unchanged" is the list the caller passed


def _lambda_spellings_allowed(ordered: List[Tuple[str, int]]) -> bool:
    """Whether a radical component may take its λ name in ``_readable_spellings_once``: always where the OPSIN in use
    reads no radical adduct component (2.9.0); with OPSIN main only beside a second radical component, as one radical
    component is read last (``readable_component_order``) and keeps the name it ships today."""
    from orthonym.opsin_capabilities import radical_adduct_enabled
    if not radical_adduct_enabled():
        return True
    radicals = 0
    for smi, _count in ordered:
        frag = Chem.MolFromSmiles(smi)
        if frag is not None and frag.GetNumAtoms() > 1 and any(a.GetNumRadicalElectrons() for a in frag.GetAtoms()):
            radicals += 1
    return radicals >= 2


def _readable_spellings_once(ordered: List[Tuple[str, int]],
                        named: List[Tuple[str, int]], style: str,
                        flags: dict) -> List[Tuple[str, int]]:
    """Component spellings whose adduct name OPSIN reads back.

    (the Blue Book, "Names are formed by citing the names of
    individual compounds in the order of the formula connected by long (em)
    dashes"). OPSIN reads the em dash as a hyphen and parses greedily across it,
    so two correct component names can fuse into one word it cannot build and the
    adduct fails its read-back although every component reads back alone:
    'benzene—2-aminopyridine' ('benzene-2-amin...'), 'triphenylene—benzene'
    ('tri(phenylene)benzene'), '...tetraazacyclododecane—formic acid',
    '...cyclohepta-1,3-diene—methanol' (the conjunctive '...dienemethanol'); with
    three two-word components ('ethyl ...propanoate', 'tert-butyl ...carbamate',
    'carbon dioxide') in eight it also splits the words wrongly.

    ``named`` is returned unchanged when its adduct name already reads back to the
    input's full InChIKey, so no name that ships today changes (the caller's
    full-key gates refuse every other reading; OPSIN can read fused words as a
    different set of components). Otherwise the components are added left to right
    in the same citation order; where the adduct up to component k does not read
    back to exactly those components, other spellings (``_component_spellings``:
    rank 1 the engine's recovery name, rank 2 the universal floor's) are tried for
    components 0..k: the engine recovery spellings before any floor spelling, then
    one re-spelled component before two (at most ``_MAX_RESPELLED``), then the
    largest component first (the most heavy atoms; then the one nearest the
    failing join). A small compound thus keeps its name ('carbon dioxide', 'formic
    acid', 'methanol', whose other spellings are the floor's '1,3-dioxapropa-1,2-
    diene', '1,3-dioxaprop-1-ene', '1-oxaethane') whenever re-spelling a large
    neighbour repairs the join. The proportions and the order never change. When nothing reads back
    within ``_READBACK_TRIALS`` OPSIN reads, ``named`` is returned and the caller's
    gates decide as before. Each component's spellings are built with its own hang
    budgets (``fragment_naming.own_hang_budgets``), like its first name."""
    counts = [c for _s, c in ordered]
    whole = _assemble_adduct_name(named)
    try:
        parsed = _adduct_opsin_read(whole)
    except Exception:
        parsed = None
    expected = _mixture_smiles(ordered)
    if parsed is not None and _full_key(parsed) == _full_key(expected):
        return named  # reads back already: unchanged
    from itertools import combinations, product

    from orthonym.assembly.fragment_naming import own_hang_budgets
    pools: Dict[int, List[Tuple[int, str]]] = {}

    lambda_ok = _lambda_spellings_allowed(ordered)

    def pool(i: int) -> List[Tuple[int, str]]:
        """[(rank, spelling)] of component i, its first name (rank 0) first."""
        if i not in pools:
            with own_hang_budgets():
                spellings = _component_spellings(ordered[i][0], named[i][0], style, flags)
                if not lambda_ok:
                    from .lambda_component import lambda_component_name
                    lam = lambda_component_name(ordered[i][0])
                    spellings = [sp for sp in spellings if sp[1] != lam]
                pools[i] = [(0, named[i][0])] + spellings
        return pools[i]

    heavy = [Chem.MolFromSmiles(smi).GetNumHeavyAtoms() for smi, _c in ordered]
    memo: Dict[Tuple[str, ...], bool] = {}
    reads = [0]

    def reads_back(names: List[str]) -> Optional[bool]:
        """Whether the adduct of ``names`` (components 0..len-1) reads back to
        exactly those components; None once the read-back budget is spent."""
        key = tuple(names)
        if key not in memo:
            if reads[0] >= _READBACK_TRIALS:
                return None
            reads[0] += 1
            k = len(names)
            memo[key] = _reads_back_as(
                _assemble_adduct_name(list(zip(names, counts[:k]))),
                _mixture_smiles(ordered[:k]))
        return memo[key]

    def repair(chosen: List[str], k: int) -> Optional[List[str]]:
        """``chosen[:k+1]`` with 1..``_MAX_RESPELLED`` of its components re-spelled
        so that every prefix from the first re-spelled one up to k reads back."""
        # the largest components first, then the ones nearest the join
        order = sorted(range(k + 1), key=lambda i: (-heavy[i], k - i))
        for max_rank in (1, 2):
            for n in range(1, min(_MAX_RESPELLED, k + 1) + 1):
                for positions in combinations(order, n):
                    options = []
                    for i in positions:
                        alts = [sp for r, sp in pool(i)
                                if 1 <= r <= max_rank and sp != chosen[i]]
                        if not alts:
                            break
                        options.append(alts)
                    else:
                        for picks in product(*options):
                            trial = list(chosen[:k + 1])
                            for i, sp in zip(positions, picks):
                                trial[i] = sp
                            # the whole join first: a trial almost always fails there, and one read then
                            # settles it where the prefixes from the re-spelled component on would each cost one
                            ok = True
                            for j in [k] + list(range(max(min(positions), 1), k)):
                                r = reads_back(trial[:j + 1])
                                if r is None:
                                    return None
                                if not r:
                                    ok = False
                                    break
                            if ok:
                                return trial
        return None

    chosen = [n for n, _c in named]
    for k in range(1, len(ordered)):
        r = reads_back(chosen[:k + 1])
        fixed = None if r is None or r else repair(chosen, k)
        if r is None or (not r and fixed is None):
            # no repair: at best-effort the start is held for the tier's last offer, the complete tier's search
            # (``assembly.spent_adduct_offer``); the caller's gates decide as before
            from orthonym.assembly.spent_adduct_offer import hold_spent_adduct
            hold_spent_adduct(ordered, named, style, flags, expected)
            return named
        if fixed is not None:
            chosen = fixed + chosen[k + 1:]
    # Labels: a spelling from the engine recovery or the floor is a general-engine
    # name, never a PIN (``name_tiered`` labels the adduct systematic_verified,
    # as for any general-engine name, and a PIN-path adduct carrying it below PIN).
    _alt = [n for i, n in enumerate(chosen) if n != named[i][0]]
    if _alt:
        from orthonym.metrics.provenance import record_non_pin_fragment, record_source
        record_source("general_engine")
        for n in _alt:
            record_non_pin_fragment(n)
    return list(zip(chosen, counts))


def _label_mixed_adduct(name: str, ordered: List[Tuple[str, int]]) -> None:
    """Record that the name of an adduct of an organic component with an inorganic one or with water is no PIN.

    "Mixed organic - inorganic adducts" (the Blue Book): "Although organic components are preferred
    IUPAC names, preferred IUPAC names cannot be assigned to mixed adducts because preferred IUPAC names have not yet
    been determined for inorganic components." "Retained names": the names 'water', 'hydrogen
    chloride' and the like "are used in these recommendations but their use as preferred IUPAC names is deferred
    pending publication of recommendations for the selection of preferred inorganic names; thus, no PIN label will be
    assigned in names including them ": a hydrate carries no PIN label either."""
    buckets = {_component_bucket(Chem.MolFromSmiles(smi), smi) for smi, _count in ordered}
    if 0 in buckets and (1 in buckets or 2 in buckets):
        from orthonym.metrics.provenance import record_non_pin_label
        if 1 in buckets:
            record_non_pin_label(name, rule="P-14.8.2",
                                 detail="a mixed organic - inorganic adduct has no preferred IUPAC name")
        else:
            record_non_pin_label(name, rule="P-21.1.1.2",
                                 detail="the name 'water' carries no PIN label (its use as a preferred name is deferred)")


def _element_word(atom) -> Optional[str]:
    """The element name of a bare neutral atom, with the nuclide symbol of an isotope in parentheses before it
    ('iron', '(57Fe)iron'); None for an atom that carries hydrogen or a charge."""
    if atom.GetFormalCharge() != 0 or atom.GetTotalNumHs() != 0:
        return None
    symbol = atom.GetSymbol()
    word = _METAL_ELEMENT_NAMES.get(symbol) or NONMETAL_ELEMENT_NAMES.get(symbol)
    if word is None:
        return None
    isotope = atom.GetIsotope()
    return f"({isotope}{symbol}){word}" if isotope else word


def _gated_hydrogen_components(mol) -> Dict[str, str]:
    """The hydrogen components and the ammonia that ``mol`` may take: dihydrogen, the hydride ion beside metals
    admitted to ``CARBANION_SALTS`` and ammonia beside no metal or beside metals admitted to ``AMMINE``
    (``_hydrogen_components``, ``metal_atoms.ammine_component_names``): a metal the table does not admit is never
    composed with a hydride or an ammonia."""
    return {**_hydrogen_components(mol), **ammine_component_names(mol)}


def _hydride_component_word(smi: str, frag, gated: Dict[str, str]) -> Optional[str]:
    """The name of a neutral one-atom component that carries hydrogen, beside the bare atoms of an element set
    ('[AlH3].[Fe]' -> 'alumane—iron (1/1)'): the name of the table ('water', 'methane'), a hydrogen
    component or ammonia that ``gated`` admits (``_gated_hydrogen_components``), or the name of the mononuclear
    parent hydride ('alumane', 'stannane': ``rules.mononuclear_hydrides``); None otherwise."""
    atom = frag.GetAtomWithIdx(0)
    if atom.GetFormalCharge() != 0 or atom.GetTotalNumHs() == 0:
        return None
    if smi in SINGLE_ATOM_COMPONENT_NAMES:
        return SINGLE_ATOM_COMPONENT_NAMES[smi]
    if smi in HYDROGEN_COMPONENT_NAMES:
        return gated.get(smi)
    from .mononuclear_hydrides import name_mononuclear_hydride
    return name_mononuclear_hydride(frag)


def _element_set_name(components: List[Tuple[str, int]], frag_mols, mol) -> Optional[str]:
    """The name of a drawing of two or more different bare atoms and nothing else (an alloy or an element set,
    ``[Fe].[Ni]``): the element names joined by em dashes in alphanumerical order, with the proportions,
    'iron—nickel (1/1)'; a one-atom hydride beside at least one bare atom takes the name of that hydride
    (``_hydride_component_word``: 'alumane—iron (1/1)'); None for any other drawing, and for a name that OPSIN does not read back to exactly the
    drawn atoms (``_parse_reproduces_depiction``). A neutral atom takes its element name here, never the radical
    name of its parent hydride ('chlorine', not 'chloranyl'): the components of an adduct are cited by "the names
    of individual compounds" ("Mixed organic – inorganic adducts", the Blue Book), and OPSIN 2.9.0
    reads no 'chloranyl'. The Blue Book does not name inorganic adducts: "In this subsection, only adducts formed
    from organic compounds are considered. Inorganic adducts are discussed in ref. 12,.5." ("Organic
    adducts"). The name is the best-effort tier's (the caller's ``general_fallback_unverified``) and is
    recorded as no PIN: a compound without carbon has a preselected name at most ("PRESELECTED NAMES",
    ), and an inorganic adduct has no PIN either."""
    words, bare = [], False
    gated = _gated_hydrogen_components(mol)
    for smi, count in components:
        frag = frag_mols[smi]
        if frag.GetNumAtoms() != 1:
            return None
        word = _element_word(frag.GetAtomWithIdx(0))
        bare = bare or word is not None
        if word is None:
            word = _hydride_component_word(smi, frag, gated)
        if word is None:
            return None
        words.append((word, count))
    if not bare:
        return None
    # alphanumerical order of the element names; a nuclide symbol in front does not count
    name = _assemble_adduct_name(sorted(words, key=lambda w: (w[0].split(")")[-1], w[0])))
    if not _parse_reproduces_depiction(name, mol):
        return None
    from orthonym.metrics.provenance import record_non_pin_label
    record_non_pin_label(name, rule="P-14.8.1",
                         detail="an adduct of elements is an inorganic adduct (IR-5.5), which has no preferred IUPAC name")
    return name


def name_adduct(mol, canonical_smiles: Optional[str] = None,
                style: str = "pin", *,
                general_fallback: bool = False,
                allow_aromatic_general: bool = False,
                general_fallback_unverified: bool = False) -> Optional[str]:
    """:func:`_name_adduct_body`; when it names nothing, a drawing of one-atom components with at least one bare atom
    is named as an element set at the best-effort tier (``_element_set_name``: 'iron—nickel (1/1)', 'alumane—iron
    (1/1)'). After the body, so that no adduct it names changes ('zinc—water (1/1)'). The name ships in the order of
    its components that OPSIN reads (:func:`readable_component_order`)."""
    name = _name_adduct_any(mol, canonical_smiles, style, general_fallback=general_fallback,
                            allow_aromatic_general=allow_aromatic_general,
                            general_fallback_unverified=general_fallback_unverified)
    return readable_component_order(name, mol) if name else name


def _name_adduct_any(mol, canonical_smiles: Optional[str] = None,
                     style: str = "pin", *,
                     general_fallback: bool = False,
                     allow_aromatic_general: bool = False,
                     general_fallback_unverified: bool = False) -> Optional[str]:
    name = _name_adduct_body(mol, canonical_smiles, style, general_fallback=general_fallback,
                             allow_aromatic_general=allow_aromatic_general,
                             general_fallback_unverified=general_fallback_unverified)
    if name is not None or not general_fallback_unverified:
        return name
    components = split_components(mol)
    if components is None or len(components) < 2:
        return None
    frag_mols = {smi: Chem.MolFromSmiles(smi) for smi, _ in components}
    if any(fm is None for fm in frag_mols.values()):
        return None
    return (_element_set_name(components, frag_mols, mol)
            or _component_adduct_name(components, frag_mols, mol, style))


def readable_component_order(name: str, mol) -> str:
    """``name``, or a spelling of the same components that OPSIN reads when OPSIN rejects ``name``.

    1. A hydrogen deuteride or tritide component takes its binary name ('hydrogen deuteride', from the anion names
       'deuteride' and 'tritide' of "Names for hydrogen atoms and ions", Table 8.1, the Blue Book) in
       place of its nuclide name '(2H1)dihydrogen', which no OPSIN reads; OPSIN 2.9.0 and main
       read the binary name in any position. Carbon-free, so no PIN either way.
    2. OPSIN reads a radical component of an adduct name ('-yl', '-ylidene', 'nitroso', and 'dihydrogen' as well)
       only as the LAST component; anywhere else it reads it as a prefix of the next one ("believes there to be 1
       components but 2 ratios were given": 'stannylidene—tin (1/1)' fails, 'tin—stannylidene (1/1)' reads). Such a
       name passes the gates today through its order twin (``validation.twin_spellings.component_order_twins``) and
       shipped in the class order no reader reads ("Organic adducts", cites the components "in the
       order of seniority of classes", radicals first). An adduct name is no PIN ("General organic method
       for naming Lewis adducts", "these 'adduct names' are not PINs"), and the order of its
       components carries no structure, so the name may ship with one component moved to the end: the first such
       move, in component order. The class order (and water cited last) is kept whenever OPSIN reads
       it. Only where the OPSIN in use reads adducts with a radical component
       (``opsin_capabilities.radical_adduct_enabled``; OPSIN 2.9.0 reads none in any order).

    A spelling ships only when OPSIN reads it, it reproduces the drawn structure (``_parse_reproduces_depiction``)
    and the round-trip compare of the shipped name accepts it (``Orthonym._rt_match``); else ``name`` ships as
    before. The label records of ``name`` carry over to the shipped spelling."""
    from orthonym.opsin_capabilities import radical_adduct_enabled
    m = _ADDUCT_ORDER.fullmatch(name)
    if m is None:
        return name
    parts, ratio = m.group("body").split(EM_DASH), m.group("ratio").split("/")
    if len(parts) != len(ratio):
        return name
    words = [_READABLE_HYDROGEN_WORDS.get(p, p) for p in parts]
    orders = [list(range(len(parts)))] if words != parts else []
    if radical_adduct_enabled() and len(parts) <= _MAX_REORDERED:
        orders += [[i for i in range(len(parts)) if i != k] + [k] for k in range(len(parts) - 1)]
    if not orders:
        return name
    from orthonym.namer import Orthonym, _validity_gate_name_to_smiles
    if _validity_gate_name_to_smiles(name) is not None:
        return name
    drawn = Chem.MolToSmiles(mol) if mol is not None else None
    for order in orders:
        twin = (EM_DASH.join(words[i] for i in order) + " (" + "/".join(ratio[i] for i in order) + ")")
        read = _validity_gate_name_to_smiles(twin)
        if (read is not None and _parse_reproduces_depiction(twin, mol)
                and (drawn is None or Orthonym._rt_match(drawn, read, False))):
            from orthonym.metrics.provenance import record_derived_non_pin_label
            return record_derived_non_pin_label(name, twin) or twin
    return name


#: the hydrogen components whose nuclide name no OPSIN reads, with the binary name OPSIN reads in an adduct name
_READABLE_HYDROGEN_WORDS = {"(2H1)dihydrogen": "hydrogen deuteride", "(3H1)dihydrogen": "hydrogen tritide"}
#: an adduct name: components joined by em dashes, then the proportions
_ADDUCT_ORDER = re.compile(r"(?P<body>[^—]+(?:—[^—]+)+) \((?P<ratio>\d+(?:/\d+)+)\)")
#: the most components whose orders are read (each move is one OPSIN read)
_MAX_REORDERED = 8


def _one_atom_component_word(smi: str, frag, gated: Dict[str, str], style: str = "pin") -> Optional[str]:
    """The name of a component with at most one heavy atom: the table ('water'), a hydrogen component or
    ammonia that ``gated`` admits, a bare atom or a monoatomic ion ('sodium(1+)': ``metal_atoms.lone_atom_name``), a
    mononuclear parent hydride ('silane') or a closed-shell one-atom ion (:func:`_closed_ion_word`);
    None otherwise."""
    if smi in SINGLE_ATOM_COMPONENT_NAMES:
        return SINGLE_ATOM_COMPONENT_NAMES[smi]
    if smi in HYDROGEN_COMPONENT_NAMES:
        return gated.get(smi)
    from .metal_atoms import lone_atom_name_and_basis
    name, on_parent_hydride = lone_atom_name_and_basis(frag)
    if name and on_parent_hydride and frag.GetAtomWithIdx(0).GetFormalCharge():
        return None             # a one-atom p-block ion keeps the adduct name of its drawing, never 'boranetriylium'
    return (name or _hydride_component_word(smi, frag, gated) or _closed_ion_word(smi, frag, style)
            or _radical_hydride_word(smi, frag, style))


def _closed_ion_word(smi: str, frag, style: str) -> Optional[str]:
    """The word of a closed-shell one-atom ion that no word above names: an anion the lone-atom namer leaves to the
    anion classes ('[Br-]' -> 'bromide', ``metal_atoms.lone_atom_name_and_basis``) or an ion that carries hydrogen
    ('[NH4+]' -> 'azanium'). It is the name the single-component pipeline gives the ion alone at the best-effort tier,
    as for every other component of the mixture ("Names are formed by citing the names of individual compounds",
    "Mixed organic – inorganic adducts", the Blue Book). None for a neutral or radical atom; the whole
    name still ships only when it reads back to the drawing."""
    if frag.GetNumAtoms() != 1:
        return None
    atom = frag.GetAtomWithIdx(0)
    if not atom.GetFormalCharge() or atom.GetNumRadicalElectrons():
        return None
    word = _name_component(smi, style, general_fallback=True, allow_aromatic_general=True,
                           general_fallback_unverified=True, charged_ok=True, ions_ok=True)
    return None if not word or is_failure_name(word) else word


def _radical_hydride_word(smi: str, frag, style: str) -> Optional[str]:
    """The word of a neutral one-atom component with radical electrons ('[PbH2]' -> 'plumbylidene'
    "Specific method and retained names", the Blue Book) when the OPSIN in use reads adducts with a radical
    component (``opsin_capabilities.radical_adduct_enabled``), else its λ name ('λ2-plumbane'): the name a fresh best-effort instance gives the
    piece alone, through the component gate. :func:`_name_component` cannot give it: a neutral one-atom part takes
    only the table word there."""
    if frag.GetNumAtoms() != 1:
        return None
    atom = frag.GetAtomWithIdx(0)
    if atom.GetFormalCharge() or not atom.GetNumRadicalElectrons():
        return None
    from orthonym.opsin_capabilities import radical_adduct_enabled
    if not radical_adduct_enabled():
        # OPSIN 2.9.0 reads no radical component; it reads the λ-convention name of the atom ('λ2-plumbane',
        # ``rules.lambda_component``) as an ordinary one
        from .lambda_component import lambda_component_name
        lam = lambda_component_name(smi)
        return _passes_component_gate(smi, lam) if lam else None
    from orthonym.namer import Orthonym  # lazy: avoid import cycle
    from orthonym.validation.thioperoxol_twin import embedded_name
    try:
        with embedded_name():
            word = Orthonym(style=style, general_fallback=True, allow_aromatic_general=True,
                            general_fallback_unverified=True).name(smi)
    except Exception:
        return None
    if not word or not isinstance(word, str) or is_failure_name(word) or "not supported" in word:
        return None
    return _passes_component_gate(smi, word)


def _component_adduct_name(components: List[Tuple[str, int]], frag_mols, mol, style: str) -> Optional[str]:
    """The last name of a mixture at the best-effort tier, after :func:`_name_adduct_body` and the element set:
    every component named alone (a component of more than one heavy atom by the single-component pipeline at the
    best-effort tier, charged ones included; one of at most one heavy atom by :func:`_one_atom_component_word`),
    cited in the order (``component_sort_key``) with the proportions. "Names are formed by citing the names of
    individual compounds" ("Mixed organic – inorganic adducts", the Blue Book). The name ships only when
    OPSIN reads it back to exactly the drawn structure, charges and hydrogens included
    (``_parse_reproduces_depiction``; a reader that balances the charges of the components fails it), and it is no
    PIN ("preferred IUPAC names cannot be assigned to mixed adducts"). None for a mixture of one component
    only, or when a component has no name."""
    if len(components) < 2:
        return None
    from ..validation.radical_identity import radical_profile
    from orthonym.opsin_capabilities import radical_adduct_enabled
    if radical_profile(mol) and not radical_adduct_enabled() and not _radicals_have_lambda_names(components):
        return None             # OPSIN 2.9.0 reads no adduct with a radical component, even with -r, but the λ name
    from orthonym.assembly.nested_memo import cached_nested_call, renaming_state
    key = (Chem.MolToSmiles(mol), style, _naming_context(), renaming_state())
    return cached_nested_call("component_adduct", key,
                              lambda: _component_adduct_name_once(components, frag_mols, mol, style),
                              replay_budgets=False)


def _radicals_have_lambda_names(components: List[Tuple[str, int]]) -> bool:
    """True when every component with an unpaired electron has a λ-convention name (``rules.lambda_component``); a
    bare atom ('[Pb]', the element 'lead') is named by its element name."""
    from .lambda_component import lambda_component_name
    for smi, _count in components:
        frag = Chem.MolFromSmiles(smi)
        if frag is None:
            return False
        if frag.GetNumAtoms() == 1 and not frag.GetAtomWithIdx(0).GetTotalNumHs():
            continue
        if any(a.GetNumRadicalElectrons() for a in frag.GetAtoms()) and not lambda_component_name(smi):
            return False
    return True


def _component_adduct_name_once(components: List[Tuple[str, int]], frag_mols, mol, style: str) -> Optional[str]:
    """:func:`_component_adduct_name` once per naming. A mixture with a tin or lead radical piece is named in the
    component-adduct scope (:func:`in_component_adduct_scope`) when the OPSIN in use reads adducts with a radical
    component; the scope keys the memos apart (``assembly.memo._ck``), so only such mixtures name their pieces again."""
    from orthonym.opsin_capabilities import radical_adduct_enabled
    scoped = (any(_is_group14_metal_radical_piece(frag_mols[smi]) for smi, _count in components)
              and radical_adduct_enabled())
    token = _COMPONENT_ADDUCT_SCOPE.set(scoped)
    allowed = getattr(_FRESH_FRAME, "allowed", False)
    _FRESH_FRAME.allowed = True     # a thread attribute: the fresh frame clears the context variables
    try:
        return _component_adduct_words_and_name(components, frag_mols, mol, style)
    finally:
        _FRESH_FRAME.allowed = allowed
        _COMPONENT_ADDUCT_SCOPE.reset(token)


def _best_effort_request() -> bool:
    """True in a best-effort request (``provenance.best_effort_request_ctx``): the only tier where a zwitterion part
    alone takes its neutral-form name (``salts.name_zwitterion``), so the only tier the rename below acts in. The
    flags passed down to a nested mixture naming are not the request's tier (a complete-tier request reached the
    widened path with the best-effort flags)."""
    from orthonym.metrics.provenance import best_effort_request_ctx
    return bool(best_effort_request_ctx.get())


def _protons_where_drawn(name: str, mol) -> bool:
    """False when OPSIN's reading of ``name`` puts a hydron on another atom than the drawing does: the namer's exit
    gate (``namer._shipped_name_round_trip``, ``validation.protonation_identity``) refuses such a name, so the mixture
    path tries the zwitterion parts as drawn (:func:`_zwitterion_drawn_name`) before it."""
    from orthonym.validation.protonation_identity import protonation_site_verdict
    parsed = _adduct_opsin_read(name)
    return bool(parsed) and protonation_site_verdict(Chem.MolToSmiles(mol), parsed, name) != "mismatch"


def _zwitterion_drawn_name(ordered, named, mol, style: str) -> Optional[str]:
    """The mixture name with each multi-atom part of true zwitterion character renamed as drawn, when it reproduces
    the drawing exactly (``_parse_reproduces_depiction``); else None (the caller goes on as before).

    The part alone is named in its neutral form at best-effort (``salts.name_zwitterion``'s fallback, the same
    standard InChIKey), and inside the mixture that name fails the namer's exit gate, which checks where the protons
    sit ('[Li+].CC(C)(C)C(C1=[NH+]C2=C(C=CC=C2[O-])C=C1)C(C)(C)C': 26 rows of the join-failure census). Here the part
    is named once more as a fresh outermost naming (own memo scope) with that fallback off
    (``salts.NO_NEUTRAL_ZWITTERION_FALLBACK``): "Ionic centers in the same parent structure"
    (the Blue Book), zwitterionic compounds "are not considered as neutral compounds", and the mixture cites
    the names of its components."""
    from orthonym.assembly.fragment_naming import name_in_fresh_frame
    from orthonym.perception.ions import _has_true_zwitterion_character
    from .salts import NO_NEUTRAL_ZWITTERION_FALLBACK
    redo = []
    for i, (smi, _count) in enumerate(ordered):
        part = Chem.MolFromSmiles(smi)
        if part is not None and part.GetNumHeavyAtoms() > 1 and _has_true_zwitterion_character(part):
            redo.append(i)
    if not redo:
        return None
    from orthonym.assembly.fragment_naming import _fragment_guard, hang_budget_trips
    from orthonym.assembly.nested_memo import cached_nested_call, renaming_state
    renamed = list(named)
    for i in redo:
        smi = ordered[i][0]

        def once(smi=smi):
            token = NO_NEUTRAL_ZWITTERION_FALLBACK.set(True)   # set inside: the fresh frame starts an empty context
            try:
                return _name_component_once(smi, style, general_fallback=True, allow_aromatic_general=True,
                                            general_fallback_unverified=True, charged_ok=True, ions_ok=True)
            finally:
                NO_NEUTRAL_ZWITTERION_FALLBACK.reset(token)

        def fresh():
            # a hang trip inside counts for nothing outside (the retry ladders of the caller read the count), and
            # its word is not used: the call then leaves the naming as if it had not run
            trips = hang_budget_trips()
            word = name_in_fresh_frame(once)
            if hang_budget_trips() != trips:
                _fragment_guard.hang_budget_trips = trips
                return None
            return word
        # memoised, its None included: the cascade asks the mixture once per tier (review of rm7: 4 renames of a
        # part that names nothing, 1.5 s -> 3.4 s)
        word = cached_nested_call("adduct_zwitterion_as_drawn", (smi, style, _naming_context(), renaming_state()),
                                  fresh, replay_budgets=False)
        if not word or is_failure_name(word):
            return None
        renamed[i] = (word, renamed[i][1])
    name = _assemble_adduct_name(renamed)
    return name if name != _assemble_adduct_name(named) and _parse_reproduces_depiction(name, mol) else None


def _component_word(smi: str, style: str) -> Optional[str]:
    """The name of one multi-atom component in the last producer, with the hang budgets of one compound."""
    from orthonym.assembly.fragment_naming import own_hang_budgets
    with own_hang_budgets():
        return _name_component(smi, style, general_fallback=True, allow_aromatic_general=True,
                               general_fallback_unverified=True, charged_ok=True, ions_ok=True)


def _large_plain_component(smi: str) -> bool:
    """A component over the fresh-frame cap without an exotic centre: the last producer retries it in the fresh frame
    (``_FRESH_FRAME.uncapped``) only once every other component of the mixture has a name. A part that only the
    top-level producers name ('O-[2,5-di(decyl)phenyl] phosphorodithioate', '[bis(3-methylphenyl)phosphanyl]
    sulfanide') is "named as a compound of its own" (the Blue Book), and a mixture with another part
    left unnamed spends no retry (2b plan, -complete.md: 29 of 420 rows slowed by more than 15 s without it).
    Only for a mixture named by the outermost ``name()`` (``name_scope_depth``): a producer that names the pieces of
    one molecule as a mixture (the hydrazone cut of ``composer._name_oxime_or_hydrazone``) gets no such retry, and
    not after a part tripped a hang budget."""
    return _heavy_atoms(smi) > _FRESH_FRAME_MAX_HEAVY_ATOMS and not _has_exotic_centre(smi)


def _component_adduct_words_and_name(components: List[Tuple[str, int]], frag_mols, mol, style: str) -> Optional[str]:
    """The words of the components of at most one heavy atom first (cheap; any one without a name ends it), then the
    names of the others, then the read-back of the whole name."""
    ordered = sort_components(components)
    gated = _gated_hydrogen_components(mol)
    words: Dict[str, str] = {}
    for smi, _count in ordered:
        frag = frag_mols[smi]
        if frag.GetNumHeavyAtoms() <= 1:
            word = _one_atom_component_word(smi, frag, gated, style)
            if not word:
                return None
            words[smi] = word
    from orthonym.assembly.fragment_naming import hang_budget_trips, name_scope_depth
    put_aside: List[str] = []
    for smi, _count in ordered:
        if smi in words:
            continue
        trips = hang_budget_trips()
        word = _component_word(smi, style)
        if (not word and _large_plain_component(smi) and name_scope_depth() <= 1
                and hang_budget_trips() == trips):
            put_aside.append(smi)     # every other component is named first, so no large retry is spent in vain
            continue
        if not word or is_failure_name(word):
            return None
        words[smi] = word
    for smi in put_aside:
        uncapped = getattr(_FRESH_FRAME, "uncapped", False)
        _FRESH_FRAME.uncapped = True
        try:
            word = _component_word(smi, style)
        finally:
            _FRESH_FRAME.uncapped = uncapped
        if not word or is_failure_name(word):
            return None
        words[smi] = word
    named = [(words[smi], count) for smi, count in ordered]
    name = _assemble_adduct_name(named)
    if not _parse_reproduces_depiction(name, mol):
        # a bare metal word takes the charge that balances the ions beside it ('ethanol—palladium—hydron' reads Pd2+):
        # the neutral atom drawn is cited with its oxidation number zero, as in the adduct body
        name = _zero_metal_drawn_name(ordered, named, frag_mols, mol, style, dict(
            general_fallback=True, allow_aromatic_general=True, general_fallback_unverified=True))
        if name is None:   # last: a radical component cited last, the only order OPSIN reads
            from .adduct_radical_last import radical_last_for_refused
            name = radical_last_for_refused(ordered, named, frag_mols, mol)
        if name is None and _best_effort_request():   # then other spellings of its components
            from .adduct_drawn_respelling import drawn_respelling
            name = drawn_respelling(ordered, named, mol, style, dict(
                general_fallback=True, allow_aromatic_general=True, general_fallback_unverified=True))
        if name is None:
            return None
    from orthonym.metrics.provenance import record_non_pin_label
    record_non_pin_label(name, rule="P-14.8.2",
                         detail="a mixture named by its components has no preferred IUPAC name")
    return name


def _name_adduct_body(mol, canonical_smiles: Optional[str] = None,
                      style: str = "pin", *,
                      general_fallback: bool = False,
                      allow_aromatic_general: bool = False,
                      general_fallback_unverified: bool = False) -> Optional[str]:
    """Name an all-neutral multi-component input per or None.

    Fail-closed refusals (return None; the dispatch cascade then falls
    through to the honest 'unknown organic compound'):
      * fewer than 2 DISTINCT components (identical-only sets are not
        adducts — the dispatch handler keeps the frozen space-join there);
      * no multi-atom component at all;
      * any single-heavy-atom fragment outside SINGLE_ATOM_COMPONENT_NAMES
        (bare metals -> organometallic routing, never swallowed here);
      * any charged fragment (salt/ion routing owns charged input);
      * ANY component the single-component pipeline cannot name.

    : ``general_fallback`` / ``allow_aromatic_general`` (default False ->
    byte-identical PIN output) select the ``complete`` tier for the
    per-component namer (see :func:`_name_component`), so a multi-fragment
    input whose only unnameable part was a general-engine-only component
    (silyl-heteroarene, von-Baeyer polyene cage, ...) is named under
    ``complete`` instead of abstaining. All other scope (charge / single-atom /
    proportion assembly / ordering) is unchanged.
    """
    components = split_components(mol)
    if components is None or len(components) < 2:
        return None
    frag_mols = {smi: Chem.MolFromSmiles(smi) for smi, _ in components}
    if any(fm is None for fm in frag_mols.values()):
        return None
    # Breadth Job 2: the mixed organic-inorganic widening runs at the best-effort
    # tier only (the Blue Book: no PIN for a mixed organic-inorganic
    # adduct), and only for an assembly with an inorganic component: a metal atom,
    # or a charged component with one heavy atom (e.g. '[Cl-]', '[OH-]', '[NH4+]',
    # '[S-2]'), which the single-component pipeline names ('chloride',
    # 'hydroxide', 'azanium') like any other ion. The
    # whole name must then reproduce the drawn charges
    # (``_parse_reproduces_depiction`` below). Any other assembly is named exactly
    # as before.
    _ions_ok = bool(general_fallback_unverified) and (
        any(a.GetSymbol() in _METAL_ELEMENT_NAMES for a in mol.GetAtoms())
        or any(fm.GetNumHeavyAtoms() == 1 and Chem.GetFormalCharge(fm) != 0
               for fm in frag_mols.values()))
    # The ammonia of an ammine complex of a metal that the scope table admits (an unverified call only).
    _ammine = ammine_component_names(mol) if _ions_ok else {}
    _hydrogens = _hydrogen_components(mol) if general_fallback_unverified else {}
    _single_atoms = {**SINGLE_ATOM_COMPONENT_NAMES, **_hydrogens, **_ammine}
    # The macrocyclic anion of a complex of a metal that the scope table admits (an unverified call only).
    _macrocycles = macrocycle_component_names(mol) if _ions_ok else {}
    _has_metal_atom = _ions_ok and any(
        _is_metal_atom_fragment(fm) for fm in frag_mols.values())
    if not _has_metal_atom and not any(
            fm.GetNumHeavyAtoms() >= 2 for fm in frag_mols.values()):
        return None
    if all(_is_metal_atom_fragment(fm) for fm in frag_mols.values()):
        return None  # metal atoms only: not a mixed adduct
    # -1d: under best-effort, a net-charged multi-fragment assembly composes
    # as a -notation adduct of its (charged) ion components -- 'cation—anion
    # (1/1)' (measured 65% RT_FULL, 0 wrong). OPSIN preserves the net charge when a
    # cation IS present, but it PROTONATES a lone anion (e.g. 'acetate—water (1/1)'
    # -> neutral acetic acid), so 0-wrong is delivered by the full-InChIKey
    # /general-fallback gate (namer.py), NOT by OPSIN or this producer -- the
    # charge-mismatch cases are emitted here and SUPPRESSED downstream. PIN tier
    # keeps the charge refusal. Out-of-scope metal assemblies are EXCLUDED (0-wrong:
    # never render a coordination complex / organometallic).
    _best_effort = (general_fallback or general_fallback_unverified
                    or allow_aromatic_general)
    from ..perception.metals import assembly_has_out_of_scope_metal
    _out_of_scope_metal = assembly_has_out_of_scope_metal(mol)
    # Breadth Job 2: at the best-effort tier the charged components of a metal
    # assembly are named too; the name then has to reproduce the drawn charges
    # exactly (``_parse_reproduces_depiction`` below).
    _charged_ok = _best_effort and (_ions_ok or not _out_of_scope_metal)
    _widened = False
    for smi, fm in frag_mols.items():
        _charged = Chem.GetFormalCharge(fm) != 0
        if _charged and not _charged_ok:
            return None
        if fm.GetNumAtoms() == 1 and fm.GetAtomWithIdx(0).GetSymbol() == 'H' and smi not in _hydrogens:
            # a hydrogen atom or ion is a component only through ``_hydrogen_components``: a hydride beside a metal the
            # table does not admit to CARBANION_SALTS makes the assembly organometallic for that metal (
            # INTRODUCTION), and a stray hydrogen atom is no component of a adduct, although each has a name
            # alone ('hydride', 'hydrogen': rules.metal_atoms.lone_atom_name)
            return None
        if _charged and _out_of_scope_metal:
            _widened = True
        if (fm.GetNumHeavyAtoms() == 1
                and smi not in _single_atoms):
            if not (_ions_ok and (_charged or _is_metal_atom_fragment(fm))):
                return None
            _widened = True
        if smi in _ammine or smi in _hydrogens:
            _widened = True  # the name must reproduce the drawn structure exactly
        if _ions_ok and _metal_halide_oxide_component_name(fm) is not None:
            _widened = True
    ordered = sort_components(components)
    named: List[Tuple[str, int]] = []
    # Each component is a compound of its own and is named with the hang
    # budgets of one compound (``own_hang_budgets``), not with what is left of the
    # whole assembly's.
    from orthonym.assembly.fragment_naming import own_hang_budgets
    for smi, count in ordered:
        with own_hang_budgets():
            component_name = _name_component(
                smi, style, general_fallback=general_fallback,
                allow_aromatic_general=allow_aromatic_general,
                general_fallback_unverified=general_fallback_unverified,
                charged_ok=_charged_ok, ions_ok=_ions_ok,
                single_atom_names=_single_atoms, own_names=_macrocycles)
        if component_name is None:
            return None  # fail-closed: never drop or placeholder a component
        named.append((component_name, count))
    if general_fallback or general_fallback_unverified:
        # The tiers that name general-engine components (valid, complete, best-effort):
        # spellings whose adduct name OPSIN can read back (``_readable_spellings``);
        # unchanged when the name already reads back, so no name that ships today changes.
        # Each respelled component reads back to its own full InChIKey (``verify_or_none``) and
        # the whole adduct name still passes the full-InChIKey gates of the tier.
        named = _readable_spellings(ordered, named, style, dict(
            general_fallback=general_fallback,
            allow_aromatic_general=allow_aromatic_general,
            general_fallback_unverified=general_fallback_unverified))
    if _widened:
        _name = _assemble_adduct_name(named)
        if not _parse_reproduces_depiction(_name, mol):
            _name = _zero_metal_drawn_name(ordered, named, frag_mols, mol, style, dict(
                general_fallback=general_fallback, allow_aromatic_general=allow_aromatic_general,
                general_fallback_unverified=general_fallback_unverified)
                if general_fallback or general_fallback_unverified else None)
            parts_only = None   # a name read back part by part: the whole-name checks of the exit gate still apply
            if _name is None and _parts_reproduce_depiction(_assemble_adduct_name(named), mol):
                _name = parts_only = _assemble_adduct_name(named)
            if _best_effort_request() and (_name is None or not _protons_where_drawn(_name, mol)):
                _name = _zwitterion_drawn_name(ordered, named, mol, style) or _name   # today's name stays first
            if _name is None:   # last: a radical component cited last, the only order OPSIN reads
                from .adduct_radical_last import radical_last_for_refused
                _name = radical_last_for_refused(ordered, named, frag_mols, mol)
            # then other spellings of the components (``adduct_drawn_respelling``), in a best-effort request
            if _best_effort_request() and (
                    _name is None or _name == parts_only and not _whole_name_ships(_name, mol)):
                from .adduct_drawn_respelling import drawn_respelling
                _name = drawn_respelling(ordered, named, mol, style, dict(
                    general_fallback=general_fallback, allow_aromatic_general=allow_aromatic_general,
                    general_fallback_unverified=general_fallback_unverified)) or _name
            if _name is None:
                return None
        _label_mixed_adduct(_name, ordered)
        return _name
    if _ions_ok and general_fallback_unverified:
        stocked = _stock_numbered_when_misread(ordered, named, frag_mols, mol, style, dict(
            general_fallback=general_fallback, allow_aromatic_general=allow_aromatic_general,
            general_fallback_unverified=general_fallback_unverified))
        if stocked is not None:
            _label_mixed_adduct(stocked, ordered)
            return stocked
    if style == "general":
        water_indices = [i for i, (smi, _c) in enumerate(ordered)
                         if smi == "O"]
        if water_indices:
            word = _hydrate_word_form(named, water_indices[0])
            if word is not None:
                return word
    _name = _assemble_adduct_name(named)
    from orthonym.assembly.drawn_adduct_offer import drawn_adduct_active
    if drawn_adduct_active() and not _parse_reproduces_depiction(_name, mol):
        # the pass of the last offer for a molecule the exit gate left without a name (``drawn_adduct_offer``): the
        # parts' other spellings, as in a mixture that must reproduce its drawing
        from .adduct_drawn_respelling import drawn_respelling
        _name = drawn_respelling(ordered, named, mol, style, dict(
            general_fallback=general_fallback, allow_aromatic_general=allow_aromatic_general,
            general_fallback_unverified=general_fallback_unverified)) or _name
    _label_mixed_adduct(_name, ordered)
    return _name
