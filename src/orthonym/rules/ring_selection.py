"""
Ring system type classification, scoring, and selection per IUPAC.

Provides the foundation for correct principal ring system selection.
Implements:
- type hierarchy (RingSystemType enum)
- general criteria (ring_system_score tuple)
- Principal ring system selection (select_principal_ring_system)

These are pure functions that can be tested independently before integration.

Reference: IUPAC 2013 Blue Book, (Selection of Preferred Ring System)
"""

import contextvars
from enum import IntEnum
from typing import List, Optional, Set, Tuple

from rdkit import Chem

from ..perception.rings import (
    get_ring_systems,
    get_spiro_atoms,
)

# ============================================================================
# Ring System Type Hierarchy
# ============================================================================


class RingSystemType(IntEnum):
    """type hierarchy. Lower value = more senior.

    IUPAC 2013
    1. Spiro ring systems
    2. Cyclic phane parent hydrides
    3. Fused ring systems
    4. Bridged fused ring systems
    5. Von Baeyer ring systems
    6. Linear phane parent hydrides
    7. Ring assemblies

    MONOCYCLIC is not in but needed as fallback for simple rings.
    """
    SPIRO = 1           #
    CYCLIC_PHANE = 2    # (stub)
    FUSED = 3           #
    BRIDGED_FUSED = 4   #
    VON_BAEYER = 5      #
    LINEAR_PHANE = 6    # (stub)
    RING_ASSEMBLY = 7   #
    MONOCYCLIC = 8      # Simple monocyclic (not in hierarchy)


# ============================================================================
# Heteroatom Seniority for
# ============================================================================

# Higher value = more senior. Used negated in scoring tuple so min() wins.
# ring selection uses heteroatom order plus halogens.
# Expanded per IUPAC 2013 errata (BBerrors.html) to include all 20 elements
# that can appear as heteroatoms in ring systems.
_HETEROATOM_SENIORITY = {
    'N': 20,     # Most senior heteroatom per
    'F': 19,     # Halogen (ring comparison)
    'Cl': 18,    # Halogen
    'Br': 17,    # Halogen
    'I': 16,     # Halogen
    'O': 15,     # Group 16
    'S': 14,
    'Se': 13,
    'Te': 12,
    'P': 11,     # Group 15
    'As': 10,    # Per errata
    'Sb': 9,
    'Bi': 8,
    'Si': 7,     # Group 14
    'Ge': 6,
    'Sn': 5,
    'Pb': 4,
    'B': 3,      # Group 13
    'Al': 2,
    'Ga': 1,
}

# Seniority order for term-by-term variety comparison.
# Tuple position i represents the count of element _HETEROATOM_VARIETY_ORDER[i].
# Negated counts so min() selects ring with MORE of senior element.
_HETEROATOM_VARIETY_ORDER = [
    'F', 'Cl', 'Br', 'I', 'O', 'S', 'Se', 'Te', 'N',
    'P', 'As', 'Sb', 'Bi', 'Si', 'Ge', 'Sn', 'Pb', 'B', 'Al', 'Ga'
]


# ============================================================================
# Ring System Type Classification
# ============================================================================


def classify_ring_system_type(
    mol: Chem.Mol,
    ring_system_atoms: Set[int]
) -> RingSystemType:
    """Classify a ring system into its type.

    Reuses existing detection functions from the codebase, operating on a
    sub-molecule built from the ring system atoms when necessary.

    Classification priority (same as _classify_complex_ring in composer.py):
    1. Spiro junction detected -> SPIRO
    2. Fused core + extra bridges -> BRIDGED_FUSED
    3. Ortho-fused or ortho-peri-fused -> FUSED
    4. Bicyclo or polycyclic bridged -> VON_BAEYER
    5. Fallback -> MONOCYCLIC

    Args:
        mol: RDKit Mol object (full molecule)
        ring_system_atoms: Set of atom indices belonging to this ring system

    Returns:
        RingSystemType enum value
    """
    if not ring_system_atoms:
        return RingSystemType.MONOCYCLIC

    ri = mol.GetRingInfo()
    atom_rings = ri.AtomRings()

    # Count how many SSSR rings are fully contained in this system
    contained_rings = [
        ring for ring in atom_rings
        if set(ring).issubset(ring_system_atoms)
    ]
    num_rings = len(contained_rings)

    if num_rings <= 1:
        # Single ring or no rings -> check for spiro (spiro connects 2 rings
        # but with include_spiro=True they become one system)
        # A spiro system has a spiro atom shared by exactly 2 rings
        spiro_atoms = get_spiro_atoms(mol)
        spiro_in_system = spiro_atoms & ring_system_atoms
        if spiro_in_system:
            return RingSystemType.SPIRO
        return RingSystemType.MONOCYCLIC

    # Multiple rings in this system -- build a sub-molecule for detection
    sub_mol = _build_submol(mol, ring_system_atoms)
    if sub_mol is None:
        return RingSystemType.MONOCYCLIC

    # Check for spiro first (shared single atom between two rings)
    spiro_atoms_in_system = get_spiro_atoms(mol)
    spiro_in_system = spiro_atoms_in_system & ring_system_atoms
    if spiro_in_system:
        return RingSystemType.SPIRO

    # a phase.A +: Cyclophane classification fires after spiro and
    # before bridged-fused (hierarchy: SPIRO=1 < CYCLIC_PHANE=2 < FUSED=3).
    # Source: 155-internal notes; ring_selection.py:48 enum.
    # NOTE (root-cause-only): narrow exception scope to ImportError
    # only -- circular-import-safe lazy import idiom (matches multiplicative.py
    # lazy-import pattern). Runtime errors from is_cyclophane MUST bubble up;
    # do NOT swallow them. is_cyclophane already returns False (not raises) for
    # non-cyclophane mol per topology gate, so the try/except handles
    # ONLY the bootstrap ImportError case.
    try:
        from .phane import is_cyclophane
    except ImportError:
        pass
    else:
        if is_cyclophane(mol):
            all_systems = get_ring_systems(mol)
            if any(ring_system_atoms == s for s in all_systems):
                return RingSystemType.CYCLIC_PHANE

    # Classification priority (adapted from _classify_complex_ring in composer.py):
    # 1. bridged-fused (detect_bridged_fused) FIRST
    # 2. bicyclo (is_bicyclo_system) -- pure 2-ring bridged
    # 3. classify_fused_system 'bridged-fused' -- catches cases missed by
    #    detect_bridged_fused (e.g., benzonorbornadiene). Must come BEFORE
    #    is_polycyclic_system because that function would catch these as VB.
    # 4. polycyclic-bridged (is_polycyclic_system) -- tricyclo+ pure VB
    #    Must come after bridged-fused checks to avoid misclassification.
    # 5. fused (ortho-fused/ortho-peri-fused)

    from .bicyclo import is_bicyclo_system
    from .bridged_fused import detect_bridged_fused
    from .fused_rings import classify_fused_system
    from .polycyclic import is_polycyclic_system

    # Step 1: Check bridged-fused via the dedicated detector
    try:
        if detect_bridged_fused(sub_mol):
            return RingSystemType.BRIDGED_FUSED
    except Exception:
        pass

    # Step 2: Check bicyclo (2-ring bridged)
    # This catches norbornane, bicyclo[2.2.2]octane, etc. BEFORE the
    # classify_fused_system check which incorrectly flags them.
    try:
        if is_bicyclo_system(sub_mol):
            return RingSystemType.VON_BAEYER
    except Exception:
        pass

    # Step 3: Get classify_fused_system result
    fused_type = 'not-fused'
    try:
        fused_type = classify_fused_system(sub_mol)
    except Exception:
        pass

    # Step 3b: Check for bridged-fused via classify_fused_system
    # This catches systems like benzonorbornadiene where detect_bridged_fused
    # misses but classify_fused_system correctly identifies 'bridged-fused'.
    # Pure VB systems (norbornane) are already caught at step 2.
    if fused_type == 'bridged-fused':
        return RingSystemType.BRIDGED_FUSED

    # Step 4: Check polycyclic bridged (tricyclo+)
    try:
        if is_polycyclic_system(sub_mol):
            return RingSystemType.VON_BAEYER
    except Exception:
        pass

    # Step 5: Check fused (ortho-fused or ortho-peri-fused)
    if fused_type in ('ortho-fused', 'ortho-peri-fused'):
        return RingSystemType.FUSED

    # Multi-ring but doesn't match any specific type
    # Could be ring assembly or monocyclic fallback
    return RingSystemType.MONOCYCLIC


# The ring-system types beside which a fused ring system keeps its own class (fused_class_by_ring_system).
_FUSED_BESIDE_VON_BAEYER = frozenset({RingSystemType.FUSED, RingSystemType.VON_BAEYER, RingSystemType.MONOCYCLIC})


def fused_class_by_ring_system(mol: Chem.Mol) -> str:
    """``fused_rings.classify_fused_system`` of ``mol``, asked of its ring systems when the molecule holds several.

    Read on the whole molecule, the two rings of a separate von Baeyer system (norbornane, quinuclidine) share three
    atoms and make it 'bridged-fused', so a fused ring system beside it is not routed as fused, unlike its monocycle
    twin ('N-cyclohexyl-9-methyl-9H-purin-6-amine' against 'N-(bicyclo[2.2.1]heptan-2-yl)-9-methyl-9H-purin-6-amine').
    A von Baeyer system is not a fused ring system: when the whole molecule reads 'bridged-fused', every
    one of its ring systems is fused, von Baeyer or a monocycle and one is fused, the class is that of the fused
    system(s), and the von Baeyer system counts like a monocycle. Any other ring system (a spiro system, which
    ``classify_ring_system_type`` names before it looks for a bridge, as the spiro cage of notoamide) keeps the whole
    molecule's answer, and so does every other case. The ring systems are typed on
    copies of ``mol``: ``classify_ring_system_type`` perceives the rings of the molecule it is given again
    (``phane.is_cyclophane``), and the caller's ring information must stay as it is."""
    from .fused_rings import classify_fused_system
    whole = classify_fused_system(mol)
    if whole != 'bridged-fused':
        return whole
    systems = get_ring_systems(mol)
    if len(systems) < 2:
        return whole
    types = [classify_ring_system_type(Chem.Mol(mol), system) for system in systems]
    if RingSystemType.FUSED not in types or not set(types) <= _FUSED_BESIDE_VON_BAEYER:
        return whole
    subs = [_build_submol(mol, system) for system, kind in zip(systems, types) if kind == RingSystemType.FUSED]
    kinds = {classify_fused_system(sub) for sub in subs if sub is not None}
    if 'ortho-peri-fused' in kinds:
        return 'ortho-peri-fused'
    return 'ortho-fused' if 'ortho-fused' in kinds else whole


def _build_submol(mol: Chem.Mol, atom_indices: Set[int]) -> Optional[Chem.Mol]:
    """Build an RWMol sub-molecule from a subset of atoms.

    Creates a new molecule containing only the specified atoms and the
    bonds between them. Preserves atom properties (element, aromaticity,
    formal charge, etc.) and bond properties (type, aromaticity).

    Args:
        mol: Source RDKit Mol object
        atom_indices: Set of atom indices to include

    Returns:
        New RDKit Mol object, or None on failure
    """
    if not atom_indices:
        return None

    try:
        rw = Chem.RWMol()
        # Map old atom index -> new atom index
        old_to_new = {}

        # Add atoms
        for old_idx in sorted(atom_indices):
            old_atom = mol.GetAtomWithIdx(old_idx)
            new_idx = rw.AddAtom(Chem.Atom(old_atom.GetAtomicNum()))
            new_atom = rw.GetAtomWithIdx(new_idx)
            new_atom.SetIsAromatic(old_atom.GetIsAromatic())
            new_atom.SetFormalCharge(old_atom.GetFormalCharge())
            new_atom.SetNoImplicit(old_atom.GetNoImplicit())
            new_atom.SetNumExplicitHs(old_atom.GetNumExplicitHs())
            old_to_new[old_idx] = new_idx

        # Add bonds
        seen_bonds = set()
        for old_idx in atom_indices:
            for bond in mol.GetAtomWithIdx(old_idx).GetBonds():
                begin = bond.GetBeginAtomIdx()
                end = bond.GetEndAtomIdx()
                if begin in atom_indices and end in atom_indices:
                    bond_key = (min(begin, end), max(begin, end))
                    if bond_key not in seen_bonds:
                        seen_bonds.add(bond_key)
                        new_begin = old_to_new[begin]
                        new_end = old_to_new[end]
                        rw.AddBond(new_begin, new_end, bond.GetBondType())
                        new_bond = rw.GetBondBetweenAtoms(new_begin, new_end)
                        if new_bond is not None:
                            new_bond.SetIsAromatic(bond.GetIsAromatic())

        # Sanitize
        try:
            Chem.SanitizeMol(rw)
        except Exception:
            # If sanitization fails, try without kekulization
            try:
                Chem.SanitizeMol(
                    rw,
                    Chem.SanitizeFlags.SANITIZE_ALL
                    ^ Chem.SanitizeFlags.SANITIZE_KEKULIZE
                )
            except Exception:
                pass

        return rw.GetMol()
    except Exception:
        return None


# ============================================================================
# Ring System Scoring (General Criteria)
# ============================================================================


def _spiro_fusion_count(mol: Chem.Mol, system_atoms: Set[int]) -> int:
    """number of spiro fusions in this ring system (spiro atoms
    that lie within the system). 0 for a non-spiro system. Deterministic
    (depends only on the atom set, not SMILES order)."""
    return len(get_spiro_atoms(mol) & set(system_atoms))


# Fixed width for the spiro-atom locant tuple term (padded with a high sentinel
# so tuples stay length-comparable and a non-spiro / shorter set never spuriously
# wins the "lower locant" tier). No real spiro system exceeds this many atoms.
_SPIRO_LOCANT_WIDTH = 8
_SPIRO_LOCANT_SENTINEL = 10 ** 6


def _is_saturated_monocyclic_spiro(mol: Chem.Mol, system_atoms: Set[int]) -> bool:
    """criterion (b): the system is a spiro system whose every
    component ring is a SATURATED MONOCYCLE (no ring multiple/aromatic bonds).
    Deterministic (atom-set only)."""
    spiro_in = get_spiro_atoms(mol) & set(system_atoms)
    if not spiro_in:
        return False
    ri = mol.GetRingInfo()
    rings_in = [set(r) for r in ri.AtomRings() if set(r) <= set(system_atoms)]
    if not rings_in:
        return False
    # each ring must be a monocycle (no fused edge = shares >=2 atoms with another
    # ring in the same system) and fully saturated.
    for i, ra in enumerate(rings_in):
        for j, rb in enumerate(rings_in):
            if i != j and len(ra & rb) >= 2:
                return False  # fused component, not monocyclic
    for bond in bonds_of(mol):
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if a in system_atoms and b in system_atoms and (bond.GetIsAromatic()
                or bond.GetBondType() in (Chem.BondType.DOUBLE, Chem.BondType.TRIPLE)):
            return False
    return True


def _spiro_atom_locant_set(mol: Chem.Mol, system_atoms: Set[int]) -> Tuple[int, ...]:
    """the spiro-atom locant set (increasing, fixed-width padded).
    Uses the deterministic spiro numbering (get_spiro_numbering /
    _get_polyspiro_numbering, both CanonicalRankAtoms-tiebroken). Returns an
    all-sentinel tuple for a non-spiro system (so it never wins the tier).
    Spelling-independent."""
    spiro_in = sorted(get_spiro_atoms(mol) & set(system_atoms))
    pad = [_SPIRO_LOCANT_SENTINEL] * _SPIRO_LOCANT_WIDTH
    if not spiro_in:
        return tuple(pad)
    try:
        from .spiro import _get_polyspiro_numbering, get_spiro_numbering
        if len(spiro_in) == 1:
            numbering = get_spiro_numbering(mol, spiro_in[0])
        else:
            numbering = _get_polyspiro_numbering(mol, set(spiro_in))
    except Exception:
        return tuple(pad)
    if not numbering:
        return tuple(pad)
    locs = sorted(numbering[a] for a in spiro_in if a in numbering)
    if len(locs) != len(spiro_in):
        return tuple(pad)
    out = (locs + pad)[:_SPIRO_LOCANT_WIDTH]
    return tuple(out)


import re as _re
from ..perception.molcache import atoms_of, bonds_of, cached_by_key

# Fixed width for the fusion-descriptor letter / number terms. Padded with a
# high sentinel so a system WITH (lower) descriptor letters/numbers wins the tie
# and tuples stay length-comparable.
_FUSION_LETTER_WIDTH = 8
_FUSION_LETTER_SENTINEL = 999
_FUSION_NUMBER_WIDTH = 8
_FUSION_NUMBER_SENTINEL = 10 ** 6


def _fused_system_name(mol: Chem.Mol, system_atoms: Set[int]) -> Optional[str]:
    """Deterministically produce the fused-ring name of ``system_atoms`` (the
    sub-system) so its von-Baeyer-style fusion descriptor can be parsed. Returns
    None when the system is not a nameable fused ring system. Depends only on the
    atom set (the underlying namers are spelling-independent by design)."""
    ri = mol.GetRingInfo()
    rings_in = [set(r) for r in ri.AtomRings() if set(r) <= set(system_atoms)]
    if len(rings_in) < 2:
        return None  # monocyclic / non-fused -> no fusion descriptor
    if get_spiro_atoms(mol) & set(system_atoms):
        return None  # a spiro system has no fusion descriptor (its components are named by)
    try:
        from .spiro import _name_fused_component
        rings = [list(r) for r in rings_in]
        named = _name_fused_component(mol, rings)
    except Exception:
        return None
    if named is None:
        return None
    return named[0]


def _fusion_descriptor_letters(mol: Chem.Mol, system_atoms: Set[int]) -> Tuple[int, ...]:
    """criterion (c): the fused system's italic fusion-descriptor
    LETTERS, compared as a set (lower letters = senior). Returns a fixed-width
    tuple of letter ordinals (a>=1), padded with a sentinel. ``()``-equivalent
    (all sentinel) when the system has no explicit fusion descriptor (retained
    names like quinoline/isoquinoline, or non-fused). Spelling-independent."""
    pad = (_FUSION_LETTER_SENTINEL,) * _FUSION_LETTER_WIDTH
    name = _fused_system_name(mol, system_atoms)
    if not name:
        return pad
    # fusion descriptors carry italic letters inside the bracket, e.g. furo[3,2-b]
    letters = sorted(
        ord(m.group(1)) - ord('a') + 1
        for m in _re.finditer(r"-([a-z])\]", name)
    )
    if not letters:
        return pad
    out = (letters + list(pad))[:_FUSION_LETTER_WIDTH]
    return tuple(out)


def _fusion_descriptor_numbers(mol: Chem.Mol, system_atoms: Set[int]) -> Tuple[int, ...]:
    """criterion (d): the fused system's fusion-descriptor NUMBERS
    (attachment locants inside the bracket, in citation order; lower = senior).
    Returns a fixed-width tuple padded with a sentinel; all-sentinel when no
    explicit descriptor. Spelling-independent (deterministic namer)."""
    pad = (_FUSION_NUMBER_SENTINEL,) * _FUSION_NUMBER_WIDTH
    name = _fused_system_name(mol, system_atoms)
    if not name:
        return pad
    nums: List[int] = []
    # descriptor numbers appear as "[2,3-c]" (and multi-attachment "[3,2-b:...]")
    for m in _re.finditer(r"\[([0-9,]+)-[a-z]", name):
        for tok in m.group(1).split(','):
            if tok.isdigit():
                nums.append(int(tok))
    if not nums:
        return pad
    out = (nums + list(pad))[:_FUSION_NUMBER_WIDTH]
    return tuple(out)


_P25_8_HET_LOCANT_WIDTH = 8
_P25_8_SENTINEL = 10 ** 6


def _p25_8_component_rank(mol: Chem.Mol, system_atoms: Set[int]) -> Tuple[int, ...]:
    """criterion (e): the senior ring COMPONENT per. Two
    fused systems that tie on all prior criteria are separated by the seniority
    of their (base) component. The sub-criterion that distinguishes e.g.
    quinoline (N at locant 1) from isoquinoline (N at 2) is the HETEROATOM
    LOCANT SET in the component's own numbering (lower = senior). Returns a
    fixed-width tuple (lower = senior), all-sentinel when not resolvable so the
    term is INERT (fail-safe: never introduces a spelling-dependent difference).
    Deterministic (the component namer is spelling-independent)."""
    pad = (_P25_8_SENTINEL,) * _P25_8_HET_LOCANT_WIDTH
    ri = mol.GetRingInfo()
    rings_in = [set(r) for r in ri.AtomRings() if set(r) <= set(system_atoms)]
    if len(rings_in) < 2:
        return pad  # monocyclic / non-fused -> no component seniority tiebreak
    # any heteroatom present? if not, the (e) heteroatom-locant tiebreak is inert
    if not any(mol.GetAtomWithIdx(i).GetAtomicNum() != 6 for i in system_atoms):
        return pad
    try:
        from .spiro import _name_fused_component
        named = _name_fused_component(mol, [list(r) for r in rings_in])
    except Exception:
        return pad
    if named is None:
        return pad
    _name, a2l = named

    def _base_int(v):
        # CP2 widened the fused-component locant map to also carry lettered
        # fusion locants ('4a') and (int, primes) tuples. This -criterion
        # het-locant tiebreak must use the BASE integer of each (as it did pre-CP2,
        # when the map was coerced to int upstream) so a heteroatom on a ring-fusion
        # carbon still contributes its number -- not be silently dropped by an
        # int-only filter. Returns None only for a locant with no integer part.
        if isinstance(v, int):
            return v
        if isinstance(v, tuple) and v and isinstance(v[0], int):
            return v[0]
        if isinstance(v, str):
            digits = ''.join(c for c in v if c.isdigit())
            return int(digits) if digits else None
        return None

    het_locs = sorted(
        b for i in a2l
        if i in system_atoms and mol.GetAtomWithIdx(i).GetAtomicNum() != 6
        for b in (_base_int(a2l[i]),)
        if b is not None
    )
    if not het_locs:
        return pad
    out = (het_locs + list(pad))[:_P25_8_HET_LOCANT_WIDTH]
    return tuple(out)


def _bridged_fused_prebridge_metrics(
    mol: Chem.Mol, system_atoms: Set[int]
) -> Tuple[int, int, int, int]:
    """criteria (a),(b),(c),(n) — the cheaply + deterministically
    computable subset of the 14 bridged-fused tiebreakers:
      (a) more rings, (b) more ring atoms, (c) fewer heteroatoms,
      (n) more noncumulative double bonds — scoped to the bridged-fused system.
    Criteria (d)-(m) need the full bridge parse (attachment locants, composite/
    dependent-bridge classification) and are DEFERRED (fail-closed): the scorer
    never emits a spelling-dependent difference for them (p5_bridged engine).
    Returns (0,0,0,0) for a non-bridged-fused system so the term is inert
    elsewhere. Deterministic (atom-set only)."""
    zero = (0, 0, 0, 0)
    try:
        from .bridged_fused import detect_bridged_fused
    except ImportError:
        return zero
    sub = _build_submol(mol, system_atoms)
    if sub is None:
        return zero
    try:
        if not detect_bridged_fused(sub):
            return zero
    except Exception:
        return zero
    ri = mol.GetRingInfo()
    num_rings = sum(1 for r in ri.AtomRings() if set(r) <= set(system_atoms))
    num_ring_atoms = len(system_atoms)
    num_hetero = sum(
        1 for i in system_atoms if mol.GetAtomWithIdx(i).GetAtomicNum() != 6
    )
    num_double = 0
    for bond in bonds_of(mol):
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if a in system_atoms and b in system_atoms:
            if bond.GetIsAromatic() or bond.GetBondType() == Chem.BondType.DOUBLE:
                num_double += 1
    # (a) more rings, (b) more atoms, (n) more double bonds -> negate for min();
    # (c) FEWER heteroatoms -> keep positive so fewer sorts first.
    return (-num_rings, -num_ring_atoms, num_hetero, -num_double)


def ring_system_score(
    mol: Chem.Mol,
    system_atoms: Set[int]
) -> tuple:
    """Memoised per (mol object, ring-system atom set) within one naming call (Lever E,
    2026-09-12). The key also carries what the score reads from the live molecule (element,
    aromatic flag and charge of the system's atoms; type and aromatic flag of its bonds), so an
    in-place edit forces a recompute. See :func:`_ring_system_score_impl` for the scoring."""
    sys_atoms = tuple(sorted(system_atoms))
    sset = system_atoms if isinstance(system_atoms, (set, frozenset)) else set(system_atoms)
    atoms = atoms_of(mol)
    sig_atoms = tuple((atoms[i].GetAtomicNum(), atoms[i].GetIsAromatic(), atoms[i].GetFormalCharge()) for i in sys_atoms)
    sig_bonds = tuple((int(b.GetBondType()), b.GetIsAromatic()) for b in bonds_of(mol)
                      if b.GetBeginAtomIdx() in sset and b.GetEndAtomIdx() in sset)
    return cached_by_key(mol, "ring_selection.score", (sys_atoms, mol.GetNumAtoms(), sig_atoms, sig_bonds),
                         lambda: _ring_system_score_impl(mol, system_atoms))


def _ring_system_score_impl(
    mol: Chem.Mol,
    system_atoms: Set[int]
) -> tuple:
    """Score a ring system for principal ring system selection.

    Returns a scoring tuple where ALL values are arranged so that
    ``min()`` selects the most senior ring system.

    IUPAC General criteria are applied BEFORE type
    hierarchy. Type hierarchy is a tiebreaker within the
    same general criteria class. unsaturation is a FURTHER
    tiebreaker, applied only after type seniority (so e.g.
    spiro > phane > fused stays senior to a mere double-bond difference).

    Tuple ordering (39 elements; Tasks 12-17 + the pre-bridge
    metrics append.x tiebreakers AFTER the tier so they only
    break within-type ties):
    - [0] -has_heteroatom: heterocyclic preferred (negated)
    - [1] -has_nitrogen: N-containing preferred (negated)
    - [2] -senior_heteroatom_rank: most senior heteroatom (negated)
    - [3] -num_rings: more rings = senior (negated)
    - [4] -num_skeletal_atoms: more atoms = senior (negated)
    - [5] -num_heteroatoms: more heteroatoms = senior (negated)
    - [6..25] heteroatom_variety_tuple: term-by-term comparison
              (20 elements: -count_N, -count_F, -count_Cl, -count_Br, -count_I,
               -count_O, -count_S, -count_Se, -count_Te, -count_P, ...)
    - [26] type_rank: type hierarchy (tiebreaker, lower = senior)
    - [27] -num_multiple_bonds: max ring multiple bonds (negated)
    - [28] -num_double_bonds: then max double bonds (negated)
    - [29] -spiro_fusions: more spiro fusions = senior (negated)
    - [30] -sat_monocyclic_spiro: all-sat-monocyclic (negated)
    - [31] spiro-atom locant set: lower locants (nested tuple)
    - [32] fusion-descriptor letters: lower letters (nested tuple)
    - [33] fusion-descriptor numbers: lower numbers (nested tuple)
    - [34] component rank: senior component (nested tuple;
           het-locant set — quinoline<isoquinoline)
    - [35..38] bridged-fused pre-bridge metrics (a,b,c,n):

    The unsaturation tier (S1, V21.1) breaks the among-equal-carbocycle
    tie that previously made ``C1CCCCC1c1ccccc1`` resolve to the arbitrary
    list-order winner ``phenylcyclohexane``; benzene now wins on unsaturation
    -> ``cyclohexylbenzene``. Appended AFTER type_rank so it can
    never override type seniority. RDKit reports benzene bonds as
    AROMATIC, so the counter must treat AROMATIC as multiple (a naive
    DOUBLE-only count gives benzene zero).

    Args:
        mol: RDKit Mol object
        system_atoms: Set of atom indices in this ring system

    Returns:
        Tuple suitable for comparison with min() to select most senior
    """
    if not system_atoms:
        return (
            (0, 0, 0, 0, 0, 0) + (0,) * len(_HETEROATOM_VARIETY_ORDER)
            + (999, 0, 0, 0, 0)
            + ((_SPIRO_LOCANT_SENTINEL,) * _SPIRO_LOCANT_WIDTH,)
            + ((_FUSION_LETTER_SENTINEL,) * _FUSION_LETTER_WIDTH,)
            + ((_FUSION_NUMBER_SENTINEL,) * _FUSION_NUMBER_WIDTH,)
            + ((_P25_8_SENTINEL,) * _P25_8_HET_LOCANT_WIDTH,)
            + (0, 0, 0, 0)
        )

    # 1. Type rank
    type_rank = int(classify_ring_system_type(mol, system_atoms))

    # 2-7. Analyze atoms in the system
    has_heteroatom = False
    has_nitrogen = False
    senior_heteroatom_rank = 0
    num_heteroatoms = 0
    heteroatom_counts = {}  # element -> count

    for idx in system_atoms:
        atom = mol.GetAtomWithIdx(idx)
        symbol = atom.GetSymbol()
        if symbol != 'C':
            has_heteroatom = True
            num_heteroatoms += 1
            heteroatom_counts[symbol] = heteroatom_counts.get(symbol, 0) + 1
            if symbol == 'N':
                has_nitrogen = True
            rank = _HETEROATOM_SENIORITY.get(symbol, 0)
            if rank > senior_heteroatom_rank:
                senior_heteroatom_rank = rank

    # Number of SSSR rings fully contained in this system
    ri = mol.GetRingInfo()
    num_rings = sum(
        1 for ring in ri.AtomRings()
        if set(ring).issubset(system_atoms)
    )

    # Number of skeletal atoms
    num_skeletal_atoms = len(system_atoms)

    # unsaturation (aromatic-aware): count ring bonds that are
    # DOUBLE / TRIPLE / AROMATIC. RDKit kekulizes benzene to AROMATIC bonds,
    # so AROMATIC must count as multiple or an aromatic ring scores zero.
    num_multiple_bonds = 0
    num_double_bonds = 0
    for bond in bonds_of(mol):
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if a not in system_atoms or b not in system_atoms:
            continue
        bt = bond.GetBondType()
        if bond.GetIsAromatic() or bt in (Chem.BondType.DOUBLE, Chem.BondType.TRIPLE):
            num_multiple_bonds += 1
            if bond.GetIsAromatic() or bt == Chem.BondType.DOUBLE:
                num_double_bonds += 1

    # heteroatom variety -- term-by-term comparison by seniority
    # Build tuple: (-count_of_N, -count_of_F, ..., -count_of_P)
    # Negated so min() selects ring with MORE of the most-senior element
    heteroatom_variety_tuple = tuple(
        -heteroatom_counts.get(elem, 0)
        for elem in _HETEROATOM_VARIETY_ORDER
    )

    # (Task 12): number of spiro fusions (more = senior). Appended
    # AFTER the unsaturation tier so it only breaks a WITHIN-spiro tie
    # and never overrides type/unsaturation seniority. Deterministic (atom-set
    # only), so it introduces no spelling dependence.
    spiro_fusions = _spiro_fusion_count(mol, system_atoms)
    # (Task 13): (b) all-saturated-monocyclic-spiro preferred,
    # then the lower spiro-atom locant set. Applied AFTER the Task-12 spiro-
    # fusion term ("applied successively"). Both are deterministic.
    sat_mono = _is_saturated_monocyclic_spiro(mol, system_atoms)
    spiro_locants = _spiro_atom_locant_set(mol, system_atoms)

    # General criteria applied BEFORE type hierarchy
    return (
        -int(has_heteroatom),               # heterocyclic preferred
        -int(has_nitrogen),                 # N-containing preferred
        -senior_heteroatom_rank,            # most senior heteroatom
        -num_rings,                         # more rings = senior
        -num_skeletal_atoms,                # more atoms = senior
        -num_heteroatoms,                   # more heteroatoms
        *heteroatom_variety_tuple,          # 20 elements, term-by-term
        type_rank,                          # type hierarchy (tiebreaker)
        -num_multiple_bonds,                # max ring multiple bonds
        -num_double_bonds,                  # then max double bonds
        -spiro_fusions,                     # more spiro fusions
        -int(sat_mono),                     # sat-monocyclic-spiro
        spiro_locants,                      # lower spiro-atom locants
        _fusion_descriptor_letters(mol, system_atoms),  # fusion letters
        _fusion_descriptor_numbers(mol, system_atoms),  # fusion numbers
        _p25_8_component_rank(mol, system_atoms),        # component
        *_bridged_fused_prebridge_metrics(mol, system_atoms),  # (a,b,c,n)
    )


# ============================================================================
# Principal Ring System Selection
# ============================================================================


def _ylidene_linked_parent_ring(
    mol: Chem.Mol,
    ring_systems: List[Set[int]],
) -> Optional[Tuple[int, int, int, int, int]]:
    """Find the one methine carbon that links two ring systems by '=' and '-' (ylidene linkage).

    Detects a single exocyclic methine/methanediyl carbon that is double-bonded
    into exactly ONE ring system and single-bonded into exactly ONE OTHER ring
    system (and bonded to nothing else heavy). Returns ``(double_ring_index,
    single_ring_index, linker_atom, double_side_atom, single_side_atom)``; the
    caller decides which ring is the parent. The double-bonded ring is the parent
    unless decides otherwise (``select_principal_ring_system``); the other
    ring + the methine carbon form the ylidene substituent (benzylidene
    for a bare phenyl).

    This is the choice between two ring systems that TIE on only
    (``select_principal_ring_system`` consults it after the scoring, among the
    tied systems): a linker never overrules ring seniority.

    Fail-closed: returns None (no override) unless there is exactly one such
    linking carbon connecting exactly two of the given ring systems, with the
    two rings distinct and the double/single sides unambiguous. Any other shape
    (>2 rings involved, branching on the methine, no double bond, ring-directly-
    bonded-ring) leaves the score selector in charge.
    """
    def _ring_of(atom_idx: int) -> Optional[int]:
        for i, sysset in enumerate(ring_systems):
            if atom_idx in sysset:
                return i
        return None

    matches: List[Tuple[int, int, int, int, int]] = []
    for atom in atoms_of(mol):
        if atom.GetSymbol() != 'C' or atom.IsInRing():
            continue
        if atom.GetFormalCharge() != 0:
            continue
        heavy = [n for n in atom.GetNeighbors() if n.GetAtomicNum() > 1]
        # exactly two heavy neighbours: one via '=' into a ring, one via '-'
        # into a different ring (a bare =CH- or =C< methine bridging two rings).
        if len(heavy) != 2:
            continue
        dbl_ring = None
        sgl_ring = None
        dbl_atom = sgl_atom = -1
        ok = True
        for n in heavy:
            nb = mol.GetBondBetweenAtoms(atom.GetIdx(), n.GetIdx())
            r = _ring_of(n.GetIdx())
            if r is None:
                ok = False
                break
            if nb.GetBondTypeAsDouble() == 2.0:
                if dbl_ring is not None:
                    ok = False
                    break
                dbl_ring, dbl_atom = r, n.GetIdx()
            elif nb.GetBondTypeAsDouble() == 1.0:
                if sgl_ring is not None:
                    ok = False
                    break
                sgl_ring, sgl_atom = r, n.GetIdx()
            else:
                ok = False
                break
        if not ok or dbl_ring is None or sgl_ring is None:
            continue
        if dbl_ring == sgl_ring:
            continue
        matches.append((dbl_ring, sgl_ring, atom.GetIdx(), dbl_atom, sgl_atom))

    # Exactly one unambiguous ylidene linker between two distinct rings.
    if len(matches) != 1:
        return None
    return matches[0]


def _ylidene_sides_identical(mol: Chem.Mol, linker: int, dbl_atom: int, sgl_atom: int) -> bool:
    """True when the two ring sides of a ring=CH-ring linker are the same group.

    Cuts the linker carbon out, caps each side's attachment atom with a dummy atom, and compares the
    canonical isomeric SMILES of the two pieces. Equal pieces mean the two candidate parents carry the same
    prefixes at the same locants, so cannot choose between them. Any failure returns False.
    """
    try:
        rw = Chem.RWMol(mol)
        for a in (dbl_atom, sgl_atom):
            d = rw.AddAtom(Chem.Atom(0))
            rw.AddBond(a, d, Chem.BondType.SINGLE)
        rw.RemoveAtom(linker)
        cut = rw.GetMol()
        Chem.SanitizeMol(cut)
        pieces = Chem.GetMolFrags(cut, asMols=True, sanitizeFrags=True)
        if len(pieces) != 2:
            return False
        a, b = (Chem.MolToSmiles(p) for p in pieces)
        return a == b
    except Exception:
        return False


def _principal_group_matches(mol: Chem.Mol) -> Optional[List[Tuple[int, ...]]]:
    """The atom tuples of the principal characteristic groups of ``mol``, ``[]`` when it has none,
    None when they cannot be read."""
    try:
        from ..perception.functional_groups import detect_functional_groups
        from .seniority import get_principal_group
        name, matches = get_principal_group(mol, detect_functional_groups(mol))
    except Exception:  # noqa: BLE001 -- unreadable groups: the caller does not decide
        return None
    return [tuple(m) for m in matches] if name else []


def _is_appended_suffix_atom(mol: Chem.Mol, atom_idx: int, match: Tuple[int, ...]) -> bool:
    """True when ``atom_idx`` of a principal group, outside the ring, is the atom a suffix is appended with
    ('carboxylic acid', 'carboxamide', 'carbonitrile', 'carbaldehyde', 'sulfonic acid'): it is multiply bonded
    to a heteroatom of the group, or it is S or P. A carbon with single bonds only (-CH2-OH) is a chain that
    carries the group."""
    at = mol.GetAtomWithIdx(atom_idx)
    if at.GetSymbol() in ('S', 'P'):
        return True
    return any(b.GetBondType() in (Chem.BondType.DOUBLE, Chem.BondType.TRIPLE)
               and b.GetOtherAtomIdx(atom_idx) in match
               and mol.GetAtomWithIdx(b.GetOtherAtomIdx(atom_idx)).GetSymbol() != 'C'
               for b in at.GetBonds())


def _suffix_attachment(mol: Chem.Mol, match: Tuple[int, ...], rings: List[Set[int]]) -> Optional[Tuple[int, int]]:
    """``(index of the ring, ring atom)`` a principal group is cited at, ``(-1, -1)`` when it is not a suffix of
    either ring (it touches neither, or a chain carries it: '-CH2-OH' makes the chain the parent, the ring a
    prefix), None when it touches a ring in a way this does not read (two ring atoms). The ring atom is the one
    in the group ('-ol', '-amine', '-one') or the one the appended suffix atom is bonded to ('-carboxylic
    acid')."""
    for k, ring in enumerate(rings):
        inside = [a for a in match if a in ring]
        if len(inside) == 1:
            return k, inside[0]
        if len(inside) > 1:
            return None
    for k, ring in enumerate(rings):
        hits = set()
        for a in match:
            for nb in mol.GetAtomWithIdx(a).GetNeighbors():
                if nb.GetIdx() in ring and nb.GetIdx() not in match:
                    if not _is_appended_suffix_atom(mol, a, match):
                        return -1, -1
                    hits.add(nb.GetIdx())
        if len(hits) == 1:
            return k, next(iter(hits))
        if len(hits) > 1:
            return None
    return -1, -1


def _carbocyclic_monocycle(mol: Chem.Mol, ring_atoms: Set[int]) -> Optional[List[int]]:
    """The atoms of ``ring_atoms`` in the order round the ring when it is one ring of carbon atoms (any bond
    orders, not fused or bridged, no heteroatom), else None. Its numbering is free but for the groups it
    carries: gives the lowest locants to the principal characteristic groups before any 'ene'."""
    ring_info = mol.GetRingInfo()
    rings = [r for r in ring_info.AtomRings() if set(r) <= ring_atoms]
    if len(rings) != 1 or set(rings[0]) != ring_atoms:
        return None
    cyc = list(rings[0])
    if any(mol.GetAtomWithIdx(a).GetSymbol() != 'C' for a in cyc):
        return None
    return cyc


def _saturated_monocycle(mol: Chem.Mol, ring_atoms: Set[int]) -> Optional[List[int]]:
    """The atoms of ``ring_atoms`` in the order round the ring when it is a saturated carbocyclic monocycle (no
    ring double bond, no heteroatom, not aromatic, not fused or bridged), else None."""
    cyc = _carbocyclic_monocycle(mol, ring_atoms)
    if cyc is None:
        return None
    n = len(cyc)
    if any(mol.GetAtomWithIdx(a).GetIsAromatic() for a in cyc):
        return None
    for k in range(n):
        bond = mol.GetBondBetweenAtoms(cyc[k], cyc[(k + 1) % n])
        if bond is None or bond.GetBondType() != Chem.BondType.SINGLE:
            return None
    return cyc


def _suffix_locants(mol: Chem.Mol, ring_atoms: Set[int], suffix_atoms: List[int]) -> Optional[Tuple[int, ...]]:
    """The lowest set of locants a carbocyclic monocycle gives to the ring atoms its principal groups are cited at
    (first, "Lowest set of locants", the Blue Book: the sets compare term by term in
    increasing order), or None when the ring is not one ring of carbon atoms (fused, bridged, a heteroatom)."""
    cyc = _carbocyclic_monocycle(mol, ring_atoms)
    if cyc is None:
        return None
    n = len(cyc)
    where = [cyc.index(a) for a in suffix_atoms]
    return min(tuple(sorted(((j - start) * step) % n + 1 for j in where))
               for start in range(n) for step in (1, -1))


def _ring_stereo_specified(mol: Chem.Mol, ring_atoms: Set[int]) -> bool:
    """True when a ring atom has a specified configuration or a ring bond a specified E/Z or cis/trans one
    (criterion (l): the senior ring has one or more stereogenic centres, and the criteria of
    and the CIP rules 4 and 5 compare their configurations)."""
    if any(mol.GetAtomWithIdx(a).GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED for a in ring_atoms):
        return True
    specified = (Chem.BondStereo.STEREOE, Chem.BondStereo.STEREOZ, Chem.BondStereo.STEREOCIS,
                 Chem.BondStereo.STEREOTRANS)
    return any(b.GetStereo() in specified for b in mol.GetBonds()
               if b.GetBeginAtomIdx() in ring_atoms and b.GetEndAtomIdx() in ring_atoms)


def _numbered_locants(mol: Chem.Mol, ring_atoms: Set[int], suffix_atoms: List[int],
                      group_atoms: Set[int]) -> Optional[Tuple[Tuple[int, ...], Tuple[int, ...]]]:
    """``(suffix locants, prefix locants)`` of a saturated carbocyclic monocycle under its lowest numbering, or None.

    The ring has no 'ene', no hydro prefix and no heteroatom, so its numbering is free but for the groups:
    gives the lowest locants to the principal characteristic groups first (``suffix_atoms``, the
    ring atoms the suffix is cited at), and then to all the detachable prefixes together; the
    sets compare term by term in increasing order, "Lowest set of locants" (the Blue Book). A
    heavy neighbour outside the ring is one prefix group, a gem pair counts twice; the atoms of the principal
    groups (``group_atoms``) are the suffix, not prefixes. None when the ring is not such a monocycle (fused,
    bridged, aromatic, a heteroatom, a ring double bond), which this function cannot number."""
    cyc = _saturated_monocycle(mol, ring_atoms)
    if cyc is None:
        return None
    n = len(cyc)
    groups = [sum(1 for nb in mol.GetAtomWithIdx(a).GetNeighbors()
                  if nb.GetIdx() not in ring_atoms and nb.GetIdx() not in group_atoms)
              for a in cyc]
    where = [cyc.index(a) for a in suffix_atoms]
    best = None
    for start in range(n):
        for step in (1, -1):
            def loc(j):
                return ((j - start) * step) % n + 1
            key = (tuple(sorted(loc(j) for j in where)),
                   tuple(sorted(loc(j) for j in range(n) for _ in range(groups[j]))))
            if best is None or key < best:
                best = key
    return best


#: 0, or while the OTHER ring of a ring=CH-ring tie is offered as the parent (``assembly.default_tier_offer.other_tie_ring_row``):
#: 1 below the PIN (``decided`` False: the tie is not decided by the criteria of the book), 2 as the name that builds
#: without that record (the label of the tier lowers what it cannot verify in full)
OFFER_OTHER_TIE_RING: "contextvars.ContextVar[int]" = contextvars.ContextVar("orthonym_offer_other_tie_ring", default=0)


def _ylidene_tie_parent(mol: Chem.Mol, ring_systems: List[Set[int]], tied: List[int]):
    """:func:`_ylidene_tie_choice`, or, while the other ring is offered, the other ring."""
    chosen = _ylidene_tie_choice(mol, ring_systems, tied)
    offer = OFFER_OTHER_TIE_RING.get()
    if chosen is None:
        return None
    if not offer:
        from ..assembly.default_tier_offer import note_tie_ring
        note_tie_ring()
        return chosen
    link = _ylidene_linked_parent_ring(mol, ring_systems)
    dbl, sgl = (tuple(sorted(ring_systems[i])) for i in link[:2])
    return (sgl if chosen[0] == dbl else dbl), offer == 2


def _ylidene_tie_choice(mol: Chem.Mol, ring_systems: List[Set[int]], tied: List[int]):
    """``(parent ring, decided)`` for two ring systems that tie on and are joined by one =CH- linker;
    None when there is no such linker.

    "Unsymmetrical substituent groups having terminal atoms with different types of free
    valencies" (the Blue Book): the two rings are the parent structure of the name; ring seniority
    has already tied, so the criteria that follow decide, in the order the book applies them (each
    one only if the earlier ones tie):

    * the parent has the maximum number of principal characteristic groups (the suffix of
      the name), so the ring that carries more of them is the parent, before any criterion of or
    * the two sides being the same group (the same atoms, groups and configurations, and the same labels on the
      parents, if any), every criterion below ties and "Criteria related to alphanumerical
      order of names" decides: "The preferred IUPAC name is the name that is earlier in alphanumerical
      order": '-ylidenemethyl' is earlier than '-ylmethylidene' ('i' before 'm' after the common 'cyclohexyl'),
      so the single-bonded ring is the parent: '(cyclohexylidenemethyl)cyclohexane'. This is the criterion that
      example (2) applies to '(hydroxycyclohexyl)ethylidene' and
      '(hydroxycyclohexylidene)ethyl'; there the order falls the other way round ('e' of 'ethylidene' before
      'i' of 'ylidene'), so the parent is not the same ring;
    * "SENIORITY CRITERIA APPLICABLE TO RINGS, RING SYSTEMS, OR ACYCLIC CHAINS"
      , criterion (h): "The senior ring, ring system, or principal chain has the
      lower locants for characteristic groups cited as a suffix": 'cyclohexane-1,2-diol' is senior to
      'cyclohexane-1,3-diol' (the book's 'octane-1,7-diol (PIN) is senior to octane-1,8-diol (PIN)'),
      so the ring whose principal groups take the lower locants under its own numbering is the parent, before
      worked out for rings of carbon atoms in one ring (:func:`_suffix_locants`), the criteria below
      deciding other rings (fused, bridged, hetero) as they always have;
    * criterion (k) comes before as well: the senior parent structure (the
      ring with its principal groups) has the greater number of isotopically modified atoms (.1,: 'two 2H
      atoms are senior to one 14C'), then the greater number of nuclides of higher atomic number (.2), of higher
      mass number (.3), then the lowest locants for the modified atoms (.4), for the nuclides of higher atomic
      number (.5) and of higher mass number (.6); :func:`ring_tie_isotopes.senior_ring_by_isotopes`. Parents with
      the same labels go on to the criteria below;
    * "The preferred IUPAC name is based on the senior parent structure that has the maximum
      number of substituents cited as prefixes": the ring with more exocyclic groups, not counting the atoms of
      the principal groups, which are the suffix, is the parent
      ('1-(cyclohexylidenemethyl)-4-methylcyclohexane', as '1-methyl-4-(phenoxymethyl)benzene (PIN) [not
      [(4-methylphenyl)methoxy]benzene; the PIN parent structure has more substituents]');
    * "the senior parent structure that has the lower locant or set of locants for
      substituents cited as prefixes": '1-methyl-3-[(4-methylcyclohexylidene)methyl]cyclohexane' (locants 1,3),
      not '1-methyl-4-[(3-methylcyclohexyl)methylidene]cyclohexane' (1,4); the locants of the prefixes only,
      the ring numbered suffix first (:func:`_numbered_locants`): '4-[(2-hydroxy-3-methylcyclohexyl)
      methylidene]-2-methylcyclohexan-1-ol' (2,4), not '2-[(4-hydroxy-3-methylcyclohexylidene)methyl]-6-
      methylcyclohexan-1-ol' (2,6); worked out for saturated carbocyclic monocycles;
    * with equal locant sets and different groups, on the locants in the order of citation of
      the two names and then on their letters, which :func:`ring_tie_names.senior_ring_by_names` works
      out from the names of the prefixes of each ring ('1-[(4-ethylcyclohexyl)methylidene]-4-methylcyclohexane',
      'ethylc' before 'ethylm', not '1-ethyl-4-[(4-methylcyclohexylidene)methyl]cyclohexane'); and
      (nonstandard bonding numbers and isotopic modification of substituents), which come between the two,
      leave it undecided where a prefix has one, and so does criterion (l) of (
      "has one or more stereogenic centers") where a ring has a specified configuration (not worked out;
      and count and locate the groups and decide such rings as they always have);

    ``decided`` is False where a criterion that this function does not work out would decide (a ring that is
    not a saturated carbocyclic monocycle, a principal group on two ring atoms, labels (k) cannot compare: on a
    principal group, or on a ring that is not such a monocycle, or a labelled molecule that cannot be read; a
    stereo-specified ring for the names step, a prefix without a name, names that tie down to the numerals of
    or a string of letters that is the start of the other); the double-bonded ring is returned, as
    before, and the caller keeps the name below the PIN."""
    link = _ylidene_linked_parent_ring(mol, ring_systems)
    if link is None or link[0] not in tied:
        return None
    dbl_i, sgl_i, linker, dbl_atom, sgl_atom = link
    dbl, sgl = tuple(sorted(ring_systems[dbl_i])), tuple(sorted(ring_systems[sgl_i]))
    if sgl_i not in tied:
        return dbl, True
    matches = _principal_group_matches(mol)
    if matches is None:
        return dbl, False
    rings = [set(ring_systems[dbl_i]), set(ring_systems[sgl_i])]
    suffix: List[List[int]] = [[], []]
    atts = [_suffix_attachment(mol, m, rings) for m in matches]
    if None in atts:
        return dbl, False
    for at in atts:
        if at[0] >= 0:
            suffix[at[0]].append(at[1])
    group_atoms = {a for m, at in zip(matches, atts) for a in m if at[0] >= 0}
    if len(suffix[0]) != len(suffix[1]):
        return (dbl if len(suffix[0]) > len(suffix[1]) else sgl), True
    parents = [rings[k] | {a for m, at in zip(matches, atts) if at[0] == k for a in m} for k in (0, 1)]
    from .ring_tie_isotopes import senior_ring_by_isotopes

    def _by_isotopes():
        return senior_ring_by_isotopes(mol, rings, parents, [_saturated_monocycle(mol, r) for r in rings],
                                       suffix, group_atoms)
    if _ylidene_sides_identical(mol, linker, dbl_atom, sgl_atom):
        verdict, senior = _by_isotopes()           # the sides are alike but for the labels, if any
        if verdict == "unknown":
            return dbl, False
        return (sgl, True) if verdict == "tie" else ((dbl, sgl)[senior], True)
    if suffix[0]:
        where = [_suffix_locants(mol, rings[k], suffix[k]) for k in (0, 1)]
        if None not in where and where[0] != where[1]:
            return (dbl if where[0] < where[1] else sgl), True
    verdict, senior = _by_isotopes()
    if verdict == "unknown":
        return dbl, False
    if verdict == "decided":
        return (dbl, sgl)[senior], True
    def _exo(sy):
        rset = set(sy)
        return sum(1 for a in rset for nb in mol.GetAtomWithIdx(a).GetNeighbors()
                   if nb.GetIdx() not in rset and nb.GetIdx() not in group_atoms)
    exo_d, exo_s = _exo(ring_systems[dbl_i]), _exo(ring_systems[sgl_i])
    if exo_s != exo_d:
        return (sgl if exo_s > exo_d else dbl), True
    num_d = _numbered_locants(mol, rings[0], suffix[0], group_atoms)
    num_s = _numbered_locants(mol, rings[1], suffix[1], group_atoms)
    if num_d is not None and num_s is not None and num_d[1] != num_s[1]:
        return (sgl if num_s[1] < num_d[1] else dbl), True
    if num_d is not None and num_s is not None:
        if any(_ring_stereo_specified(mol, r) for r in rings):
            return dbl, False
        from .ring_tie_names import senior_ring_by_names
        cycles = [_saturated_monocycle(mol, r) for r in rings]
        senior = senior_ring_by_names(mol, rings, cycles, suffix, group_atoms)
        if senior is not None:
            return (dbl, sgl)[senior], True
    return dbl, False


def _is_carbon_fused_system(mol, atoms: Set[int]) -> bool:
    """True iff ``atoms`` form an all-carbon ring system of >=2 fused rings
    (a triterpene/steroid-type aglycone core). Used ONLY by the best-effort
    glycoside-parent preference in :func:`select_principal_ring_system`."""
    ri = mol.GetRingInfo()
    n_rings = sum(1 for r in ri.AtomRings() if set(r) <= set(atoms))
    if n_rings < 2:
        return False
    return all(mol.GetAtomWithIdx(a).GetSymbol() == 'C' for a in atoms)


def _is_monosaccharide_ring(mol, atoms: Set[int]) -> bool:
    """True iff ``atoms`` form a single pyranose/furanose-like ring: one ring,
    exactly one ring oxygen, no other ring heteroatom, and >=2 exocyclic
    hydroxy / hydroxymethyl groups (a stereo-defined OR generic sugar). Used ONLY
    by the best-effort glycoside-parent preference."""
    ri = mol.GetRingInfo()
    aset = set(atoms)
    rings = [r for r in ri.AtomRings() if set(r) <= aset]
    if len(rings) != 1 or len(aset) not in (5, 6):
        return False
    ring_o = [a for a in aset if mol.GetAtomWithIdx(a).GetSymbol() == 'O']
    if len(ring_o) != 1:
        return False
    if any(mol.GetAtomWithIdx(a).GetSymbol() not in ('C', 'O') for a in aset):
        return False
    # count exocyclic -OH / -CH2OH on the ring carbons
    oh = 0
    for a in aset:
        at = mol.GetAtomWithIdx(a)
        if at.GetSymbol() != 'C':
            continue
        for nb in at.GetNeighbors():
            if nb.GetIdx() in aset:
                continue
            if nb.GetSymbol() == 'O' and nb.GetTotalNumHs() >= 1:
                oh += 1
            elif (nb.GetSymbol() == 'C' and nb.GetTotalNumHs() == 2
                  and any(x.GetSymbol() == 'O' and x.GetTotalNumHs() >= 1
                          for x in nb.GetNeighbors())):
                oh += 1  # -CH2OH
    return oh >= 2


def ring_assembly_outranks(mol: Chem.Mol, chosen_system: Set[int]) -> bool:
    """True when a ring assembly of ``mol`` is senior, as one ring system, to ``chosen_system``.

    (the Blue Book): "Seniority criteria for ring assemblies are based on the
    appropriate criteria for rings and ring systems given in ", so an assembly stands in the seniority of
    ring systems as one system whose rings and skeletal atoms are the sums of its components
    (``assembly.complex_ring_group.assembly_units``); with equal criteria the type order of
    puts the fused ring system before the ring assembly, as the printed pair
    'benzo[8]annulene (PIN) > 1,1'-biphenyl (PIN) [fused ring system (c) > ring assembly (g)]'
    shows. '[1,1'-biphenyl]' (2 rings, 12 skeletal atoms) is senior to naphthalene (2 rings, 10 skeletal atoms)
    by "The senior ring or ring system has the greater number of skeletal atoms", so the
    parent of a naphthalene with a biphenylyl group is the biphenyl and not the naphthalene. The score of each
    assembly is compared with the score of the chosen system; a tie is not senior.

    The caller decides whether (a principal characteristic group, a chain) leaves the choice to."""
    from ..assembly.complex_ring_group import assembly_units, ring_groups
    groups = ring_groups(mol)
    if len(groups) < 3:                       # an assembly of two rings has no other ring system beside it
        return False
    chosen_score = ring_system_score(mol, set(chosen_system))
    for unit in assembly_units(mol, groups):
        members = [g for g in groups if g <= unit]
        # an assembly with a ring system outside it to compete with (a molecule that is one assembly is named
        # as such before this is asked)
        if len(members) > 1 and len(members) < len(groups) and ring_system_score(mol, set(unit)) < chosen_score:
            return True
    return False


def _named_on_a_spiro_system(name: str) -> bool:
    """True when the parent of ``name`` (its top-level unit) is a spiro system ('...-1,5-dioxaspiro[5.5]undecane'); a
    name that falls back to another ring system cites the spiro system as a prefix only."""
    from ..validation.spelling.models import read_units
    parsed = read_units(name)
    return parsed is not None and any(p.unit.encl is None and p.parent and "spiro" in p.parent for p in parsed[2])


def record_junior_ring_parent(features, name: str) -> None:
    """Take the PIN label away from ``name``, a name the ring cascade built on the principal ring system of ``features``,
    when a ring assembly that the name cites as a prefix is senior to that parent.

    a ring assembly is one ring system in the seniority of ring systems, and the parent of a molecule with
    no principal characteristic group (and no chain as the parent) is the senior ring or ring system:
    '[1,1'-biphenyl]' (2 rings, 12 atoms) is senior to naphthalene (2 rings, 10 atoms). The cascade takes no assembly as
    one unit, so '2-([1,1'-biphenyl]-4-yl)naphthalene' is a valid systematic name and not the PIN (:func:`ring_assembly_outranks`).
    Only the molecule that is named, not a part of it, and only a name that cites an assembly: a name that splits an
    assembly into its parts is the case of the spelling check (``validation.spelling.checks_assembly``), which
    already decides it."""
    if (len(features.ring_systems) < 2 or features.principal_group or features.principal_group_atoms
            or features.chain_is_parent):
        return
    from ..assembly.fragment_naming import is_top_level_naming
    from ..validation.spelling.checks_assembly import count_assembly_texts
    if not is_top_level_naming() or not count_assembly_texts(name):
        return
    chosen = select_principal_ring_system(features.mol, features.ring_systems)
    if not chosen:
        return
    # features.ring_systems splits a spiro system into its rings, but a spiro system is one ring system for "...
    # (d) has the greater number of rings", and on a tie "Polycyclic systems ... (a) spiro ring
    # system" comes before "(g) ring assembly". A spiro system strictly senior to every ring system and
    # assembly of the molecule (complex_ring_group.senior_spiro_core) that the name is built on is the right parent, even
    # where another ring system outranks each of its rings: no assembly is senior to it. Otherwise the parent is the
    # whole ring group of the chosen atoms.
    from ..assembly.complex_ring_group import ring_groups, senior_spiro_core
    if senior_spiro_core(features.mol, features) is not None and _named_on_a_spiro_system(name):
        return
    system = set(chosen).union(*(g for g in ring_groups(features.mol) if g & set(chosen)))
    if ring_assembly_outranks(features.mol, system):
        from ..metrics.provenance import record_non_pin_label
        record_non_pin_label(
            name, rule="P-44.2.2.2.7",
            detail="a ring assembly of the molecule is senior to the ring system the name is built on (P-44.2.1.6)")


def junior_ring_parent_of_input_is_not_a_pin(handler):
    """``handler`` (the general handler), with the PIN label taken from a name it builds on a single ring that a ring
    assembly of the molecule outranks (:func:`record_junior_ring_parent`, the record the tier-A ring handler applies):
    "... The senior ring or ring system: ... (d) has the greater number of rings" (the Blue Book), and
    ring assemblies stand in that seniority as ring systems. Lane L-ASSEMBLYPARENT. Only for the
    molecule asked for (``assembly.universal_halane.names_the_input``: a dispatch test names a derived skeleton, such as
    a ring without its peroxol, and its name is a substring of the right PIN) and only for a ring parent (a chain parent
    is not compared with ring systems)."""
    import functools

    @functools.wraps(handler)
    def wrapped(features, mol=None, style="pin"):
        result = handler(features, mol, style)
        if result is not None and result.name and not getattr(features, "principal_chain", None):
            from ..assembly.universal_halane import names_the_input
            if names_the_input(features.mol):
                record_junior_ring_parent(features, result.name)
        return result
    return wrapped


def _aromatic_heterocycle(mol, system) -> bool:
    atoms = [mol.GetAtomWithIdx(a) for a in system]
    return all(a.GetIsAromatic() for a in atoms) and any(a.GetAtomicNum() != 6 for a in atoms)


def _most_prefixes_then_canonical(mol, ring_systems, tied, exo_count) -> int:
    """Of tied aromatic heterocycles that ``ring_tie_locants`` leaves tied, the one with the most substituent
    groups cited as prefixes ("the maximum number of substituent groups cited as prefixes",
    the Blue Book), then the one whose atoms come first in the canonical ranking. The tie used to fall to
    ``tied[0]``, the order of the input atoms, so the parent changed with the SMILES spelling (two pyridines,
    one of which carries four prefixes); ranks without broken ties are the same for every spelling. When every
    tied system carries as many prefixes the criterion does not decide and ``tied[0]`` stays (another parent of
    the same count names the molecule alike, but at up to twice the cost: two pyrroles of a peptide dimer). The exocyclic bonds of a
    carbocycle or a saturated heterocycle are not its prefixes alone (the ring of an anilide, a glycoside's
    pyranose), so those keep ``tied[0]``."""
    counts = {i: exo_count(ring_systems[i]) for i in tied}
    most = max(counts.values())
    if min(counts.values()) == most:
        return tied[0]      # equal counts: does not decide, and the choice stays as it was
    cands = [i for i in tied if counts[i] == most]
    if len(cands) == 1:
        return cands[0]
    ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=False))
    return min(cands, key=lambda i: (sorted(ranks[a] for a in ring_systems[i]), i))


def select_principal_ring_system(
    mol: Chem.Mol,
    ring_systems: List[Set[int]],
    principal_group_atoms=None,
) -> Tuple[int, ...]:
    """Select the most senior ring system from a list of candidates.

    Uses ring_system_score() to compare candidates. The system with the
    minimum score tuple is the most senior (hierarchy).

    Args:
        mol: RDKit Mol object
        ring_systems: List of sets, each set contains atom indices in
                      one ring system (from get_ring_systems())

    Returns:
        Tuple of sorted atom indices of the most senior ring system,
        or empty tuple if no ring systems provided
    """
    if not ring_systems:
        return ()

    if len(ring_systems) == 1:
        return tuple(sorted(ring_systems[0]))

    # tail (glycoside convention, best-effort only): a GLYCOSIDE names its
    # AGLYCONE as the parent and every sugar as a glycosyloxy substituent
    # (/ the natural-product convention), even though strict makes
    # a heterocyclic sugar ring senior to an all-carbon ring system. When exactly
    # one all-carbon FUSED ring system (>=2 rings) competes with ONLY
    # monosaccharide-like rings (a single ring, exactly one ring O, no other ring
    # heteroatom, bearing >=2 exocyclic hydroxy/CH2OH -- i.e. a pyranose/furanose),
    # prefer the carbon core so the sugars become substituents. GATED on the
    # best-effort context so the PIN default is byte-identical (the 1652 gate is
    # untouched); round-trip is the 0-wrong net. Verified: #11/#12 saponins
    # name FULL-InChIKey only via this preference.
    try:
        from ..metrics.provenance import best_effort_ctx
        if best_effort_ctx.get():
            carbon_fused = [sy for sy in ring_systems
                            if _is_carbon_fused_system(mol, sy)]
            # A glycosylated large carbon core (triterpene/steroid, >=3 fused
            # carbon rings) that is strictly the largest ring system present, with
            # at least one bona-fide monosaccharide ring attached, is an aglycone:
            # prefer it as parent so every sugar (and the aglycone's own small
            # O-rings) becomes a substituent. The >=3-ring + largest + sugar-present
            # trident keeps this to the glycoside class.
            if len(carbon_fused) == 1:
                core = carbon_fused[0]
                others = [sy for sy in ring_systems if sy is not core]
                core_rings = sum(
                    1 for r in mol.GetRingInfo().AtomRings()
                    if set(r) <= set(core))
                if (others and core_rings >= 3
                        and len(core) >= max(len(sy) for sy in others)
                        and any(_is_monosaccharide_ring(mol, sy)
                                for sy in others)):
                    return tuple(sorted(core))
    except Exception:  # pragma: no cover - a hint must never break selection
        pass

    # the senior parent bears the principal characteristic group, and
    # that outranks the ring-type hierarchy scored below. ``ring_system_
    # score`` takes only the ring atoms, so it cannot honour the optional
    # ``principal_group_atoms`` hint supplies it. POSITIVE EVIDENCE only -- the
    # override fires ONLY when EXACTLY ONE ring system bears the group, so an
    # absent, empty, or ambiguous hint falls through to the unchanged scoring
    # (every pre-existing caller passes no hint -> byte-identical). A ring system
    # "bears" the group when a group atom is in it OR is bonded to it (covers a
    # ring-form suffix and an appended suffix like a ring -carboxylic acid).
    if principal_group_atoms:
        pg_atoms: Set[int] = set()
        for m in principal_group_atoms:
            if isinstance(m, int):
                pg_atoms.add(m)
            else:
                try:
                    pg_atoms.update(int(a) for a in m)
                except TypeError:
                    pass
        n_atoms = mol.GetNumAtoms()
        pg_atoms = {a for a in pg_atoms if 0 <= a < n_atoms}
        if pg_atoms:
            bearing = []
            for sy in ring_systems:
                sset = set(sy)
                if any(a in sset
                       or any(nb.GetIdx() in sset
                              for nb in mol.GetAtomWithIdx(a).GetNeighbors())
                       for a in pg_atoms):
                    bearing.append(sy)
            if len(bearing) == 1:
                return tuple(sorted(bearing[0]))

    # Score each ring system and select the one with minimum score
    scores = [ring_system_score(mol, sy) for sy in ring_systems]
    best_score = min(scores)
    tied = [i for i, s in enumerate(scores) if s == best_score]
    if len(tied) > 1:
        # W2E-D2 (/): of ring systems that TIE on the one
        # on the double-bond side of a lone =CH- linker is the parent and the other
        # ring + the methine is its ylidene substituent (benzylidene,
        # '(cyclohexylmethylidene)cyclohexane'). Only a TIE is decided here: the
        # linker never overrules ring seniority, which the Blue Book applies
        # to the two rings alone -- '(cyclohexylidenemethyl)benzene (PIN) [not
        # (phenylmethylidene)cyclohexane; benzene is senior to cyclohexane (see
        #)]' ("Unsymmetrical substituent groups having
        # terminal atoms with different types of free valencies", the Blue Book).
        # The override used to run BEFORE the scoring because the ring-ylidene
        # substituent of the senior ring had no producer (now
        # ``ring_ylidene_carrier.ring_on_chain_substituent_name``).
        _ylidene_parent = _ylidene_tie_parent(mol, ring_systems, tied)
        if _ylidene_parent is not None:
            if not _ylidene_parent[1]:
                from ..metrics.provenance import record_general_ring_prefix
                record_general_ring_prefix()      # the criteria beyond are not worked out: below the PIN
            return _ylidene_parent[0]
        # A1: when >=2 candidate parent rings TIE on the
        # ring-system score, the senior parent is the one carrying the MAXIMUM
        # number of substituents cited as prefixes (the Blue Book, "
        # the maximum number of substituent groups cited as prefixes"; worked
        # examples). Before this the tie fell to list order
        # (ring_systems[0]) -- a non-preferred parent for e.g. a carotenoid/terpene
        # of two carbocycles joined by a chain (the 3- vs 4-substituent ring).
        # NARROWED to NON-AROMATIC ALL-CARBON tied rings: the aromatic ring path
        # already resolves and a ring with skeletal heteroatoms (a
        # glycoside's pyranose) is owned by conventions where an exocyclic-bond
        # count is not the prefix count. Blast-radius measured (0 name changes / 0
        # RT-regressions on pubchem_2000+a dev split+chebi_5000): the narrowing fires
        # only on the intended carbocyclic-tie class. Deterministic + input-
        # invariant. See internal notes
        def _eligible(sy):
            return all(mol.GetAtomWithIdx(a).GetAtomicNum() == 6
                       and not mol.GetAtomWithIdx(a).GetIsAromatic() for a in sy)
        def _exo_count(sy):
            rset = set(sy)
            return sum(1 for a in rset
                       for nb in mol.GetAtomWithIdx(a).GetNeighbors()
                       if nb.GetIdx() not in rset)
        elig = [i for i in tied if _eligible(ring_systems[i])]
        if len(elig) > 1 and len(elig) == len(tied):
            best_idx = max(elig, key=lambda i: _exo_count(ring_systems[i]))
        else:
            from .ring_tie_locants import senior_by_prefix_locants    # (heteroaromatic monocycles)
            best_idx = senior_by_prefix_locants(mol, ring_systems, tied)
            if best_idx is None:
                best_idx = (_most_prefixes_then_canonical(mol, ring_systems, tied, _exo_count)
                            if all(_aromatic_heterocycle(mol, ring_systems[i]) for i in tied) else tied[0])
    else:
        best_idx = tied[0]

    return tuple(sorted(ring_systems[best_idx]))


def select_principal_ring_system_with_groups(features) -> Tuple[int, ...]:
    """``select_principal_ring_system`` of the molecule, then a ring system with more principal
    characteristic groups than the senior one is the parent instead (``parent_selection.
    ring_system_with_most_groups``)."""
    senior = select_principal_ring_system(features.mol, features.ring_systems)
    groups = getattr(features, 'principal_group_atoms', None)
    if senior and groups and len(features.ring_systems) >= 2:
        from .parent_selection import ring_system_with_most_groups
        richer = ring_system_with_most_groups(
            features.mol, features.ring_systems, senior, groups, getattr(features, 'principal_group', None))
        # a sugar ring is left to the glycoside convention of ``select_principal_ring_system`` (the aglycone is the
        # parent and the sugar a glycosyloxy prefix), which this rule does not overrule
        if richer and not _is_monosaccharide_ring(features.mol, richer):
            return tuple(sorted(richer))
    if senior and len(features.ring_systems) >= 2:
        lower = _tied_cycloalkane_with_lower_locants(features.mol, features.ring_systems, senior, groups)
        if lower is not None:
            return lower
    return senior


def _cycloalkane_ring(mol, system) -> Optional[List[int]]:
    """The atoms of ``system`` in ring order when it is one saturated all-carbon monocycle, else None."""
    rings = [r for r in mol.GetRingInfo().AtomRings() if set(r) == set(system)]
    if len(rings) != 1 or len(system) != len(rings[0]):
        return None
    ring = list(rings[0])
    if any(mol.GetAtomWithIdx(a).GetAtomicNum() != 6 or mol.GetAtomWithIdx(a).GetIsAromatic() for a in ring):
        return None
    if any(mol.GetBondBetweenAtoms(ring[i], ring[(i + 1) % len(ring)]).GetBondTypeAsDouble() != 1.0
           for i in range(len(ring))):
        return None
    return ring


def _cycloalkane_parent_key(mol, ring, group_atoms) -> tuple:
    """``(suffix locants, prefix locants)`` of the cycloalkane ``ring`` as the parent, the lowest over its
    numberings: the principal characteristic groups first, then every other substituent bond."""
    members = set(ring)
    suffix, prefix = [], []
    for pos, a in enumerate(ring):
        for nb in mol.GetAtomWithIdx(a).GetNeighbors():
            if nb.GetIdx() in members:
                continue
            (suffix if (a in group_atoms or nb.GetIdx() in group_atoms) else prefix).append(pos)
    n = len(ring)
    best = None
    for start in range(n):
        for step in (1, -1):
            loc = {(start + step * k) % n: k + 1 for k in range(n)}
            key = (tuple(sorted(loc[p] for p in suffix)), tuple(sorted(loc[p] for p in prefix)))
            if best is None or key < best:
                best = key
    return best


def _tied_cycloalkane_with_lower_locants(mol, ring_systems, senior, group_atoms) -> Optional[Tuple[int, ...]]:
    """Two or more identical saturated carbocyclic monocycles that each carry the same number of principal
    characteristic groups and substituent bonds tie on every criterion before the parent is the ring whose
    prefixes take the lower locants. ``## `` (the Blue Book) "The preferred IUPAC name is based on
    the senior parent structure that has the lower locant or set of locants for substituents cited as prefixes";
    '2-[(4-carboxycyclohexyl)methyl]cyclohexane-1-carboxylic acid (PIN) [not 4-[(2-carboxycyclohexyl)methyl]...;
    the substituent locant '2' is lower than '4' ]'. None when the senior
    ring is not such a ring, no other ring ties with it, or the lowest key is shared."""
    group_atoms = {a for match in (group_atoms or ()) for a in (match if isinstance(match, (tuple, list, set, frozenset))
                                                              else (match,))}
    ring = _cycloalkane_ring(mol, senior)
    if ring is None:
        return None

    def _shape(r):
        key = _cycloalkane_parent_key(mol, r, group_atoms)
        return len(r), len(key[0]), len(key[1])

    candidates = [r for r in (_cycloalkane_ring(mol, sy) for sy in ring_systems) if r is not None]
    tied = [r for r in candidates if _shape(r) == _shape(ring)]
    if len(tied) < 2:
        return None
    keys = [_cycloalkane_parent_key(mol, r, group_atoms) for r in tied]
    best = min(keys)
    if keys.count(best) != 1:
        return None
    return tuple(sorted(tied[keys.index(best)]))

