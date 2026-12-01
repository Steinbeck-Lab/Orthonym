"""
Polycyclic aromatic hydrocarbon (PAH) naming rules.

Handles identification and naming of common polycyclic aromatics:
- Bicyclic: naphthalene
- Tricyclic: anthracene, phenanthrene, fluorene, acenaphthene, acenaphthylene
- Tetracyclic: pyrene, chrysene, tetracene, triphenylene, tetraphene, benzo[c]phenanthrene
- Pentacyclic: pentacene, perylene, benzo[pqr]tetraphene
- Hexacyclic+: coronene

Also coordinates with fused_rings module for fused heterocyclic systems.

IUPAC 2013 Rules (Blue Book Section:
- PAH numbering is FIXED by IUPAC standard
- Use retained names as parent
- Substituents are named with their IUPAC locant position
- Numbering is NOT reoriented based on substituents (unlike benzene)

Key difference from benzene:
- Benzene substituent numbering uses lowest locants
- PAH numbering is fixed to the standard IUPAC orientation

PAH Classification:
- Ortho-fused: linear PAHs like naphthalene, anthracene, tetracene, pentacene
- Peri-condensed: PAHs with interior atoms like pyrene, perylene, coronene

Integration with fused_rings.py:
- This module handles carbocyclic PAHs (naphthalene, anthracene, etc.)
- fused_rings.py handles fused heterocycles (indole, quinoline, etc.)
- This module can delegate to fused_rings for heterocyclic detection

Name check: this module, polycyclics.py (plural), names fused polycyclic aromatic
hydrocarbons by their retained names and FIXED numbering. The von Baeyer namer for
bridged and caged ring systems is polycyclic.py (singular), with
rules/polycyclic_von_baeyer.py as a thin wrapper around its VonBaeyerAnalyzer.
"""

import weakref
from collections import defaultdict, deque
from typing import Any, Dict, List, NamedTuple, Optional, Set, Tuple

from rdkit import Chem

from ..assembly.naming_utils import _join_multiplied_suffix

from ..assembly.naming_utils import (
    alpha_sort_key,
    format_substituent_prefix,
    get_suffix_multiplier_prefix,
)
from ..data.multipliers import multiplier_table
from ..data.polycyclic_data import (
    POLYCYCLIC_DATA,
    get_polycyclic_by_smiles,
    is_polycyclic_aromatic,
)
from .hydrocarbon_series import (
    identify_series as _identify_series,
    parse_series_name,
    series_entry as _series_entry,
    series_ring_system_atoms as _series_ring_system_atoms,
)
from .locants import compare_locant_sets as _compare_locant_sets  #
from .fused_amide_suffix import cites_n_prefixes, n_substituted_carboxamide
from .benzene_polyamide import polycyclic_polyamide_prefixes as _polyamide_prefixes
from ..perception.smarts_cache import compiled as _compiled_smarts
from ..data.locant_text import render_locants


def _pah_entry(pah_name: str) -> Optional[Dict[str, Any]]:
    """The entry of a PAH: its ``POLYCYCLIC_DATA`` row, or, for a member of the open
    hydrocarbon series of that no row lists (octacene, a pentadecaphenylene),
    the entry ``rules/hydrocarbon_series.py`` builds from the rule."""
    entry = POLYCYCLIC_DATA.get(pah_name)
    return entry if entry is not None else _series_entry(pah_name)

# C5 giant-cage scope guard (identify_polycyclic): no entry in POLYCYCLIC_DATA
# exceeds ~10 fused rings (max cataloged num_atoms is 40, a cata-fused chain -- see
# internal notes). A fullerene (C60/C70/
#...) is an all-carbon mancude cage with 20-40+ SSSR rings and an automorphism group
# so large that matching a cataloged PAH SMARTS against it enumerates a combinatorial
# number of automorphic matches (measured 63.1s on C70). Fullerenes are explicitly
# out-of-scope (project the contributor guide Scope section); decline fast rather than spin. The
# threshold sits far above any cataloged/realistic substituted-PAH ring count and far
# below a fullerene's, so no in-scope molecule can trip it.
_GIANT_CAGE_RING_THRESHOLD = 20

# Perf (2026-08-28): pre-compile the PAH SMARTS + sort by size ONCE at import.
# identify_polycyclic used to sort POLYCYCLIC_DATA and Chem.MolFromSmarts on EVERY
# call (~34 SMARTS compiles/call — the dominant self-time). Behaviour is identical:
# same patterns, same largest-first order, same first-match read.
_COMPILED_PAH = [
    (name, data, Chem.MolFromSmarts(data['smarts']))
    for name, data in sorted(POLYCYCLIC_DATA.items(),
                             key=lambda x: x[1]['num_atoms'], reverse=True)
]
_COMPILED_PAH = [(n, d, p) for n, d, p in _COMPILED_PAH if p is not None]

# Per-mol memoization: identify_polycyclic is a pure function of the molecule
# (ring info + substructure matches + canonical SMILES; no context/env). Keyed by
# the RDKit Mol; returns an immutable str/None so no copy is needed. A distinct Mol
# object for the same structure simply misses (correctness preserved).
_POLY_CACHE: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()
_POLY_MISS = object()


def identify_polycyclic(mol) -> Optional[str]:
    cached = _POLY_CACHE.get(mol, _POLY_MISS)
    if cached is not _POLY_MISS:
        return cached
    result = _identify_polycyclic_impl(mol)
    try:
        _POLY_CACHE[mol] = result
    except TypeError:
        pass
    return result


def _identify_polycyclic_impl(mol) -> Optional[str]:
    """
    Identify if a molecule is a (possibly substituted) polycyclic aromatic.

    This function checks if the molecule's core structure matches a known PAH.
    It uses substructure matching to find PAH cores in substituted molecules.

    Args:
        mol: RDKit Mol object

    Returns:
        PAH name if identified, None otherwise

    Examples:
        >>> mol = Chem.MolFromSmiles('c1ccc2ccccc2c1') # naphthalene
        >>> identify_polycyclic(mol)
        'naphthalene'
        >>> mol = Chem.MolFromSmiles('Cc1ccc2ccccc2c1') # 2-methylnaphthalene
        >>> identify_polycyclic(mol)
        'naphthalene'
    """
    # C5: an all-carbon giant cage (fullerene) is out-of-scope and would spin
    # in the substructure-matching loop below -- decline fast (see module docstring
    # on _GIANT_CAGE_RING_THRESHOLD above). A member of the open series of
    # (rules/hydrocarbon_series.py) is read from the ring graph, never matched with a
    # pattern, and no atom of one lies in three rings, so it is not a cage: an
    # icosacene has 20 rings and is named.
    if mol.GetRingInfo().NumRings() >= _GIANT_CAGE_RING_THRESHOLD and all(
        atom.GetSymbol() == 'C' for atom in mol.GetAtoms()
    ):
        giant_series = _identify_series(mol)
        return giant_series.name if giant_series is not None else None

    # First, try exact canonical match (unsubstituted PAH)
    canonical_smiles = Chem.MolToSmiles(mol, canonical=True)
    if is_polycyclic_aromatic(canonical_smiles):
        result = get_polycyclic_by_smiles(canonical_smiles)
        if result:
            return result['name']

    # Try substructure matching for substituted PAHs. Patterns are pre-compiled
    # and pre-sorted largest-first at import (see _COMPILED_PAH); this loop used to
    # re-sort + Chem.MolFromSmarts all ~34 patterns on every call.
    table_hit: Optional[str] = None
    # The fused ring components (rings merged on shared atoms). Every atom of a PAH pattern
    # lies on one of its rings and the rings are fused, so a match lies inside ONE
    # component; the coverage veto below accepts it only when that component is exactly
    # the core. A pattern whose size no component has is therefore never accepted, and is
    # skipped unmatched: a fullerene derivative (a 60+ atom component) made every pattern
    # search its cage, minutes per call, for a veto that was certain.
    components = []
    for ring in mol.GetRingInfo().AtomRings():
        rs = set(ring)
        merged = [c for c in components if c & rs]
        for c in merged:
            components.remove(c)
        components.append(rs.union(*merged) if merged else rs)
    component_sizes = {len(c) for c in components}
    for pah_name, pah_data, pattern in _COMPILED_PAH:
        if pah_data['num_atoms'] not in component_sizes:
            continue
        # C5: only matches[0] is ever read below -- bound the search so a
        # highly-symmetric giant cage cannot enumerate a combinatorial number of
        # automorphic matches (measured 63.1s on a C70 fullerene before the scope
        # guard above; this cap is behaviour-preserving for every other call site).
        matches = mol.GetSubstructMatches(pattern, maxMatches=1, uniquify=True)
        if matches:
            # Verify that all atoms in the match are aromatic or expected sp3
            # (for fluorene, acenaphthene which have methylene bridges)
            match_atoms = set(matches[0])

            # Count how many atoms in the molecule are in the core
            # vs how many are substituents
            total_atoms = mol.GetNumAtoms()
            core_atoms = len(match_atoms)

            # If the core matches and we have substituents, this is the PAH
            if core_atoms == pah_data['num_atoms']:
                # Coverage veto (Wave-2 completion; replaces the loose 0.6
                # majority ratio): the fused ring COMPONENT containing the
                # matched core must BE exactly the core. Any extra RING atom
                # fused/bridged onto the core (the 1,4-epoxynaphthalene O, a
                # spiro ring, a larger uncataloged polycycle) means the parent
                # is NOT this PAH -- naming it core+substituents DROPS the
                # extra ring atoms (a wrong name the RT gate had to suppress).
                # Ring systems connected only by single bonds
                # (1-phenylnaphthalene) are separate components and pass.
                # IUPAC (e): greater number of skeletal ring atoms.
                covered = set()
                for c in components:
                    if c & match_atoms:
                        covered |= c
                if covered != match_atoms:
                    continue  # Skip, try smaller PAH or return None
                table_hit = pah_name
                break

    # The open series of (rules/hydrocarbon_series.py): a member no table row lists
    # is recognised from the ring graph. The senior parent ring system wins: (d) "has
    # the greater number of rings", then (e) "the greater number of skeletal atoms"
    # (the Blue Book); one equal in both keeps the table's name, which the series spells
    # the same way.
    series_hit = _identify_series(mol)
    if series_hit is None:
        return table_hit
    if table_hit is None:
        return series_hit.name
    table_size = (POLYCYCLIC_DATA[table_hit]['num_rings'], POLYCYCLIC_DATA[table_hit]['num_atoms'])
    return series_hit.name if (series_hit.rings, len(series_hit.atoms)) > table_size else table_hit


def series_attachment_locant(mol, pah_name: str, attachment_atom: int) -> Optional[int]:
    """The locant of a free valence on a member of the open hydrocarbon series of
    (``rules/hydrocarbon_series.py``), or ``None`` for any other ring system.

     gives the free valence the lowest locant the numbering allows, so every numbering
    the series' symmetry offers is tried (``get_polycyclic_iupac_locants`` with the attachment
    atom as the substituent). The numbering is the rule's, not a peripheral-order guess
    (``_map_pah_atoms_to_iupac``), which cannot number a polyacene past naphthalene."""
    spec = parse_series_name(pah_name)
    if spec is None or spec.series == 'alene':
        return None     # a polyalene's locants depend on its drawing, see hydrocarbon_series
    numbering = get_polycyclic_iupac_locants(
        mol, pah_name, substituent_atoms={attachment_atom})
    locant = numbering.get(attachment_atom) if numbering else None
    return locant if isinstance(locant, int) else None


def get_polycyclic_core_atoms(mol, pah_name: str) -> Optional[Set[int]]:
    """
    Get the atom indices that form the PAH core.

    Args:
        mol: RDKit Mol object
        pah_name: Name of the PAH (e.g., 'naphthalene')

    Returns:
        Set of atom indices forming the PAH core, or None if no match
    """
    if pah_name not in POLYCYCLIC_DATA:
        # a member of the open series of: its ring system is the core
        return _series_ring_system_atoms(mol, pah_name)

    pah_data = POLYCYCLIC_DATA[pah_name]
    smarts = pah_data['smarts']
    pattern = _compiled_smarts(smarts)

    if pattern is None:
        return None

    matches = mol.GetSubstructMatches(pattern)
    if matches:
        return set(matches[0])

    return None


# Fix 2: FG keys for which a primary amine (-NH2) on a PAH is the
# molecule-level principal characteristic group. When the seniority layer has
# already chosen one of these as features.principal_group, no group senior to
# the amine is present, so the amine is expressed as the '-amine' SUFFIX
# (anthracen-2-amine) and its ring carbon claims the lowest locant via the PCG
# tier / (c)). Using the authoritative principal_group avoids
# re-deriving seniority here and is fail-safe: any senior group (acid/-ol/...)
# makes principal_group != amine, so the amine stays the 'amino' prefix.
#
# `secondary_amine`/`tertiary_amine` added 2026-07-31: an N-SUBSTITUTED amine is
# still an amine and still requires it as the suffix
# (`N-phenylnaphthalen-1-amine`, on the model of:21610
# `4-methoxy-N-phenylaniline (PIN)`). Excluding them left the PAH path shipping
# `1-anilinonaphthalene` -- a parent hydride with NO suffix for the senior
# characteristic group -- and abstaining outright on `CNc1cccc2ccccc12`. The
# `not suffix_groups` guard on the promotion is unchanged, so any senior group
# still keeps the amine a prefix.
_PAH_AMINE_PRINCIPAL_KEYS = frozenset({
    'aromatic_amine', 'primary_amine', 'secondary_amine', 'tertiary_amine',
})

# Phase C Task 10 /: the principal-group keys under which a ring
# hydroxy on a polycyclic parent must be expressed as the `-ol` SUFFIX rather than a
# `hydroxy` PREFIX. MEASURED with a call-trace validated on two known positives
# (`Nc1cccc2ccccc12` -> naphthalen-1-amine, `OC(=O)c1cccc2ccccc12` ->
# naphthalene-1-carboxylic acid): a ring-OH PAH arrives with
# `principal_group == 'phenol'` and the substituent named `'hydroxy'`.
#
# Deliberately NARROW — `'phenol'` only, not the generic alcohol keys. A PAH bearing a
# side-chain alcohol (`primary_alcohol`, …) has its OH on an exocyclic carbon, where
# promoting a RING substituent would be wrong. Widen only on a measurement, never on a
# guess.
_PAH_OL_PRINCIPAL_KEYS = frozenset({'phenol'})
#: the hydroxy compounds and chalcogen analogues class 17): a ring -OH/-SH of this class is never a bare prefix
_ALCOHOL_CLASS_KEYS = frozenset({'phenol', 'alcohol', 'primary_alcohol', 'secondary_alcohol', 'tertiary_alcohol', 'thiol'})


def _promoted_amine_anchor(mol, core_atoms: Set[int], principal_group: Optional[str]) -> Set[int]:
    """The ring atom of the one N-substituted amine that ``name_substituted_polycyclic`` promotes
    to the '-amine' suffix (its second pass,: ``N-methylnaphthalen-2-amine``, not
    ``2-(methylamino)naphthalene``), or an empty set.

    The numbering is chosen before that promotion, and a principal characteristic group takes
    the lowest locant before any prefix does (c)), so the ring atom must be anchored
    as the suffix's. The conditions are those of the promotion: the principal group is an
    amine, no substituent is a suffix, and exactly one substituent starts with a nitrogen
    atom (``amino`` itself is anchored by the caller) and is an amine."""
    if principal_group not in _PAH_AMINE_PRINCIPAL_KEYS:
        return set()
    candidates = []
    for idx in core_atoms:
        for nb in mol.GetAtomWithIdx(idx).GetNeighbors():
            if nb.GetIdx() in core_atoms:
                continue
            sub = _identify_pah_substituent(mol, nb.GetIdx(), core_atoms)
            if not sub:
                continue
            if sub.get('is_suffix'):
                return set()
            atoms = sub.get('atoms') or ()
            if sub['name'] != 'amino' and atoms and mol.GetAtomWithIdx(atoms[0]).GetSymbol() == 'N':
                candidates.append((idx, atoms[0]))
    if len(candidates) != 1:
        return set()
    from .fused_rings import _exocyclic_amine_n_substituents
    detected = _exocyclic_amine_n_substituents(mol, candidates[0][1], core_atoms)
    return {candidates[0][0]} if detected and detected[0] else set()


#: The suffix-type substituents of a polycyclic parent, senior first "Classes", the order
#: of ``_SUFFIX_PRIORITY`` in:func:`name_substituted_polycyclic`, whose first five entries these
#: are): acid, sulfonic acid, amide, nitrile, aldehyde.
_PAH_SUFFIX_KINDS = ('carboxylic acid', 'sulfonic acid', 'sulfinic acid', 'carboxamide', 'sulfonamide', 'carbonitrile',
                     'carbaldehyde')


def _senior_suffix_anchors(suffix_atoms: Set[int], suffix_kinds: Dict[int, Set[str]]) -> Set[int]:
    """The ring atoms of ``suffix_atoms`` that bear the senior suffix kind and so claim the lowest
    locants first.

    Only the principal characteristic group is cited as the suffix; a junior group beside it is a
    prefix ('carbamoyl', 'cyano'), and a prefix takes no part in the choice that (c)
    (the Blue Book, "principal characteristic groups and free valences (suffixes)") makes
    before the prefixes are considered: '3-carbamoylnaphthalene-2-carboxylic acid (PIN)'
    (:32944), not '2-carbamoylnaphthalene-3-carboxylic acid'. ``suffix_kinds`` maps a ring atom to
    the names of its suffix-type substituents; a ring atom anchored for another reason (the
    amine or the hydroxy that is the principal group) is not in it and stays."""
    kinds = {k for ks in suffix_kinds.values() for k in ks}
    if len(kinds) < 2:
        return suffix_atoms

    def rank(kind: str) -> int:
        return _PAH_SUFFIX_KINDS.index(kind) if kind in _PAH_SUFFIX_KINDS else len(_PAH_SUFFIX_KINDS)

    senior = min(kinds, key=rank)
    return {a for a in suffix_atoms if a not in suffix_kinds or senior in suffix_kinds[a]}


def _pah_numbering_anchors(mol, core_atoms: Set[int], principal_group: Optional[str]) -> Tuple[Set[int], Set[int]]:
    """``(attach_atoms, suffix_atoms)`` of a polycyclic parent: the ring atoms that bear a substituent,
    and the subset that claims the lowest locants first. The one reading of both numberings, that of
    the substituent locants (:func:`get_polycyclic_substituents`) and that of the stereodescriptors
    (:func:`name_substituted_polycyclic`)."""
    # Identify the substituent attachment atoms (core atoms bearing a non-core
    # neighbour) so the numbering can be resolved by the automorphism that gives
    # THEM the lowest locants. The subset whose substituent is a
    # principal-characteristic-group suffix (carboxylic acid/aldehyde/amide/
    # nitrile) is tracked separately so it can claim the lowest locant FIRST
    # (c)) — the PCG-anchor.
    _amine_pcg = principal_group in _PAH_AMINE_PRINCIPAL_KEYS
    attach_atoms = set()
    suffix_atoms = set()
    suffix_kinds: Dict[int, Set[str]] = {}
    for idx in core_atoms:
        is_attach = False
        is_pcg = False
        for nb in mol.GetAtomWithIdx(idx).GetNeighbors():
            if nb.GetIdx() in core_atoms:
                continue
            is_attach = True
            sub = _identify_pah_substituent(mol, nb.GetIdx(), core_atoms)
            if sub and sub.get('is_suffix'):
                is_pcg = True
                suffix_kinds.setdefault(idx, set()).add(sub['name'])
            # Fix 2: a bare -NH2 that IS the molecular principal group is the
            # PCG -> its ring carbon takes the lowest locant (c)) even
            # though it is not tagged is_suffix (kept a prefix candidate so the
            # senior-group cases stay byte-identical).
            elif _amine_pcg and sub and sub.get('name') == 'amino':
                is_pcg = True
            #: a ring -OH that IS the molecular principal group (phenol,
            # class 17 -- senior to amine class 19, the Blue Book) is the
            # PCG, so its ring carbon must claim the lowest locant (c),
            # the Blue Book; naphthalene example:3262) BEFORE a junior prefix (amino)
            # is considered. `hydroxy` is not tagged is_suffix here (the `-ol`
            # suffix-word promotion runs later, ~:1266), so anchor it explicitly
            # -- mirrors the Fix 2 amine carve-out. Whole-class: any senior ring
            # `-ol` on a fused polycyclic bearing a junior prefix.
            elif sub and ((sub.get('name') == 'hydroxy' and principal_group in _ALCOHOL_CLASS_KEYS - {'thiol'})
                          or (sub.get('name'), principal_group) == ('sulfanyl', 'thiol')):
                is_pcg = True      # a ring -SH that is the principal group, the same way ('naphthalene-2-thiol')
        if is_attach:
            attach_atoms.add(idx)
        if is_pcg:
            suffix_atoms.add(idx)
    suffix_atoms = _senior_suffix_anchors(suffix_atoms, suffix_kinds)
    suffix_atoms |= _promoted_amine_anchor(mol, core_atoms, principal_group)
    return attach_atoms, suffix_atoms


def get_polycyclic_substituents(mol, pah_name: str,
                                principal_group: Optional[str] = None
                                ) -> Dict[int, List[Dict]]:
    """
    Find substituents attached to a polycyclic aromatic core.

    Args:
        mol: RDKit Mol object
        pah_name: Name of the PAH (e.g., 'naphthalene')
        principal_group: the molecule-level principal group (features.principal_group);
            when it is a primary amine the amine's ring carbon is treated as the
            PCG anchor for lowest-locant numbering (Fix 2).

    Returns:
        Dict mapping IUPAC locant (1-indexed) to list of substituent info dicts.
        Each dict has keys: 'name' (str), 'atoms' (list of atom indices)

    Note:
        Position mapping for naphthalene is based on IUPAC numbering:
        - Atoms are numbered 1-8 around the periphery
        - Fusion carbons (4a, 8a) are not substituent positions
    """
    core_atoms = get_polycyclic_core_atoms(mol, pah_name)
    if core_atoms is None:
        return {}

    pah_data = _pah_entry(pah_name) or {}
    allowed_positions = pah_data.get('substituent_positions', [])

    # Get the SMARTS match for atom ordering
    smarts = pah_data.get('smarts', '')
    pattern = _compiled_smarts(smarts)
    if pattern is None:
        return {}

    matches = mol.GetSubstructMatches(pattern)
    if not matches:
        return {}

    match_atoms = list(matches[0])

    attach_atoms, suffix_atoms = _pah_numbering_anchors(mol, core_atoms, principal_group)

    # Phase E1 / DD4 (H1): use the authoritative stored ``iupac_numbering``
    # with automorphism-minimization (covers naphthalene/anthracene/phenanthrene/
    # pyrene/azulene). The naphthalene-only alpha/beta heuristic
    # (``_map_pah_atoms_to_iupac``) is kept ONLY as the fallback for cataloged
    # PAHs that still lack a populated ``iupac_numbering`` map (fluorene,
    # acenaphthene,...). A regression test asserts the populated PAHs never
    # reach the heuristic.
    atom_to_position = get_polycyclic_iupac_locants(
        mol, pah_name, substituent_atoms=attach_atoms, pcg_atoms=suffix_atoms,
    )
    if atom_to_position is None:
        atom_to_position = _map_pah_atoms_to_iupac(mol, pah_name, match_atoms)

    substituents: Dict[int, List[Dict]] = defaultdict(list)

    for atom_idx in core_atoms:
        atom = mol.GetAtomWithIdx(atom_idx)

        for neighbor in atom.GetNeighbors():
            nbr_idx = neighbor.GetIdx()

            # Skip atoms that are part of the core
            if nbr_idx in core_atoms:
                continue

            # Identify the substituent
            sub_info = _identify_pah_substituent(mol, nbr_idx, core_atoms)
            if sub_info:
                # Get the IUPAC position for this attachment point
                position = atom_to_position.get(atom_idx)

                # Skip fusion carbons (non-integer positions like 4.5, 8.5)
                if position is None or not isinstance(position, int):
                    import logging
                    logger = logging.getLogger(__name__)
                    logger.debug(
                        "PAH substituent at atom %d on %s mapped to position=%s (skipped)",
                        atom_idx, pah_name, position
                    )
                    continue

                # Only include if it's an allowed substituent position
                if position in allowed_positions or not allowed_positions:
                    substituents[position].append(sub_info)

    return dict(substituents)


def _map_pah_atoms_to_iupac(mol, pah_name: str, match_atoms: List[int]) -> Dict[int, int]:
    r"""
    Map PAH atom indices to IUPAC position numbers.

    For naphthalene, IUPAC numbering is:
        8 1
       / \ /
      7 2
      | |
      6 3
       \ / \
        5 4

    Positions 1, 4, 5, 8 are "alpha" (adjacent to fusion carbons 4a/8a).
    Positions 2, 3, 6, 7 are "beta" (NOT adjacent to fusion carbons).

    Key insight: The alpha/beta classification of an atom is a STRUCTURAL
    property that doesn't change with numbering. A methyl at an alpha position
    can only have locants 1, 4, 5, or 8. A methyl at a beta position can
    only have locants 2, 3, 6, or 7.

    The algorithm:
    1. Identify fusion atoms and classify peripheral atoms as alpha/beta
    2. Build the peripheral ring order by traversing
    3. For naphthalene, assign positions 1,2,3,4 to one ring and 5,6,7,8 to other
    4. Apply lowest-locant rule: positions 1,2 should have substituents
       before positions 8,7 (or 4,5 before 3,6)

    Args:
        mol: RDKit Mol object
        pah_name: Name of the PAH
        match_atoms: Atom indices from SMARTS match

    Returns:
        Dict mapping atom index to IUPAC position (int for peripheral atoms)
    """
    from collections import defaultdict

    core_set = set(match_atoms)

    # Get ring info to identify fusion atoms
    ri = mol.GetRingInfo()

    # Find atoms shared by multiple rings (fusion atoms)
    atom_ring_count = defaultdict(int)
    for ring in ri.AtomRings():
        for atom_idx in ring:
            if atom_idx in core_set:
                atom_ring_count[atom_idx] += 1

    fusion_atoms = {idx for idx, count in atom_ring_count.items() if count > 1}
    peripheral_atoms = [idx for idx in match_atoms if idx not in fusion_atoms]

    if not peripheral_atoms:
        return {}

    # Build adjacency for atoms in the PAH core
    adjacency = defaultdict(set)
    for atom_idx in match_atoms:
        atom = mol.GetAtomWithIdx(atom_idx)
        for neighbor in atom.GetNeighbors():
            nbr_idx = neighbor.GetIdx()
            if nbr_idx in core_set:
                adjacency[atom_idx].add(nbr_idx)

    # Classify peripheral atoms as alpha (adjacent to fusion) or beta
    alpha_atoms = set()
    beta_atoms = set()
    for atom_idx in peripheral_atoms:
        if adjacency[atom_idx] & fusion_atoms:
            alpha_atoms.add(atom_idx)
        else:
            beta_atoms.add(atom_idx)

    # Find substituent atoms (atoms with non-core neighbors)
    substituted_atoms = set()
    for atom_idx in peripheral_atoms:
        atom = mol.GetAtomWithIdx(atom_idx)
        for neighbor in atom.GetNeighbors():
            if neighbor.GetIdx() not in core_set:
                substituted_atoms.add(atom_idx)
                break

    # For naphthalene, we need to assign:
    # - Alpha atoms get positions 1, 4, 5, 8 (corners)
    # - Beta atoms get positions 2, 3, 6, 7 (sides)
    # The LOWEST locant for an alpha substituent is 1
    # The LOWEST locant for a beta substituent is 2

    # Build the peripheral ring order
    peripheral_order = _build_peripheral_order(
        peripheral_atoms[0], peripheral_atoms, fusion_atoms, adjacency
    )

    if not peripheral_order or len(peripheral_order) != len(peripheral_atoms):
        # Fallback
        return {atom_idx: i + 1 for i, atom_idx in enumerate(peripheral_atoms)}

    # For naphthalene (8 peripheral atoms), the pattern alternates:
    # Position 1 (alpha) - Position 2 (beta) - Position 3 (beta) - Position 4 (alpha) -
    # Position 5 (alpha) - Position 6 (beta) - Position 7 (beta) - Position 8 (alpha)
    #
    # So in the traversal order, if we start from an alpha atom:
    # alpha - beta - beta - alpha - alpha - beta - beta - alpha
    # 1 2 3 4 5 6 7 8

    # Find the best starting point to minimize locants
    n = len(peripheral_order)
    best_mapping = None
    best_locants = None

    # For naphthalene, valid starting points must be alpha atoms (positions 1, 4, 5, 8)
    # and the traversal direction must give alpha-beta-beta-alpha pattern
    for start_idx in range(n):
        start_atom = peripheral_order[start_idx]
        if start_atom not in alpha_atoms:
            continue  # Position 1 must be alpha

        for direction in [1, -1]:
            # Check if this orientation gives valid alpha/beta pattern
            valid = True
            mapping = {}
            expected_alpha = [0, 3, 4, 7]  # Positions 1,4,5,8 (0-indexed: 0,3,4,7)

            for i in range(n):
                actual_idx = (start_idx + i * direction) % n
                atom_idx = peripheral_order[actual_idx]
                mapping[atom_idx] = i + 1

                # Check alpha/beta consistency
                is_alpha = atom_idx in alpha_atoms
                should_be_alpha = i in expected_alpha
                if is_alpha != should_be_alpha:
                    valid = False
                    break

            if not valid:
                continue

            # Get locants for substituted positions
            locants = sorted([mapping[pos] for pos in substituted_atoms if pos in mapping])

            # Compare with best using first-point-of-difference
            if best_locants is None or _compare_locant_sets(locants, best_locants) < 0:
                best_locants = locants
                best_mapping = mapping

    return best_mapping if best_mapping else {atom_idx: i + 1 for i, atom_idx in enumerate(peripheral_atoms)}


def _engine_canonical_numbering(canonical_mol) -> Dict[int, Any]:
    """Deterministic IUPAC numbering of a bare PAH skeleton via the S1 engine.

    Used by ``get_polycyclic_iupac_locants`` to supply a numbering for cataloged
    PAH entries whose ``iupac_numbering`` was never tabulated (tetracene,
    chrysene, triphenylene, tetraphene,...). Returns the numbering keyed
    by the canonical-mol atom index, in the SAME storage form as the tabulated
    maps (plain ``int`` for peripheral atoms, ``'4a'`` strings for fusion
    carbons) so the existing automorphism-minimization downstream is reused
    unchanged.

    Returns ``{}`` when the fusion-numbering engine declines (peri-fused,
    helicene, non-all-six, or heterocyclic systems) — the caller then falls back
    to its existing path, so this is strictly fail-closed (never a regression).

    Source: IUPAC 2013 / (rules/fusion_numbering.py).
    """
    from .fusion_numbering import compute_fused_numbering

    ring_atoms = {a.GetIdx() for a in canonical_mol.GetAtoms() if a.IsInRing()}
    engine = compute_fused_numbering(canonical_mol, ring_atoms)
    if engine is None:
        return {}
    out: Dict[int, Any] = {}
    for idx, locant in engine.items():
        out[idx] = f"{locant[0]}{locant[1]}" if isinstance(locant, tuple) else locant
    return out


def get_polycyclic_iupac_locants(
    mol,
    pah_name: str,
    substituent_atoms: Optional[Set[int]] = None,
    pcg_atoms: Optional[Set[int]] = None,
) -> Optional[Dict[int, Any]]:
    """a phase: return authoritative IUPAC locants for a cataloged PAH.

    Reads ``POLYCYCLIC_DATA[pah_name]['iupac_numbering']`` (canonical-SMILES
    keyed) and translates canonical-atom indices to mol-atom indices via
    RDKit substructure match. String fusion locants ('4a', '10b',...)
    are converted to ``(int, str)`` tuples at this boundary per a phase
    Decision (compare_locant_sets tuple-aware after Plan 01).

    Returns a dict covering ALL ring atoms of the PAH, mixing plain int
    locants (peripheral) with ``(int, str)`` tuple locants (fusion atoms).
    Suitable for ``ring_info["iupac_locants"]`` in the cascade step 6 gate.

    The 4 populated PAHs in v17 are: naphthalene (10 keys, 2 fusion tuples),
    anthracene (14 keys, 4 fusion tuples), phenanthrene (14 keys, 4 fusion
    tuples), pyrene (16 keys, 6 fusion tuples). Other entries with empty
    ``iupac_numbering`` (fluorene, acenaphthene,...) return None — a phase
    audit candidates.

    Args:
        mol: RDKit Mol object.
        pah_name: Canonical PAH name (key in POLYCYCLIC_DATA).

    Returns:
        ``Dict[int, int | (int, str)]`` when ``pah_name`` is a populated PAH.
        ``None`` when ``pah_name`` is not in POLYCYCLIC_DATA, its
        ``iupac_numbering`` is empty, or the substructure match fails.

    Source: https://iupac.qmul.ac.uk/BlueBook/P2.html (PAH numbering
        is FIXED, not reoriented per substituents — match data directly).
    Source: a phase internal notes (tuple encoding); (function form).
    """
    import re

    entry = _pah_entry(pah_name)
    if entry is None:
        return None

    canonical_smiles = entry.get('canonical_smiles')
    if not canonical_smiles:
        return None
    canonical_mol = Chem.MolFromSmiles(canonical_smiles)
    if canonical_mol is None:
        return None
    # A member of the open series of is matched with its bond orders ignored: a
    # ring system with localized double bonds (octalene) has more than one drawing and one
    # numbering "Localized double bonds", the Blue Book).
    matcher = canonical_mol
    if entry.get('generic_bonds'):
        params = Chem.AdjustQueryParameters.NoAdjustments()
        params.makeBondsGeneric = True
        matcher = Chem.AdjustQueryProperties(canonical_mol, params)

    canonical_numbering = entry.get('iupac_numbering') or {}
    if not canonical_numbering:
        # 13B(a) S1: a real PAH entry whose IUPAC numbering was never
        # tabulated (tetracene, chrysene, triphenylene, tetraphene,
        # picene, pentacene,...). Derive it deterministically from the bare
        # skeleton with the fusion-numbering engine; the SAME automorphism-
        # minimization below then assigns the lowest substituent locants.
        # Fail-closed: the engine returns {} for peri-fused / helicene /
        # non-all-six systems, so we return None and the caller keeps its
        # existing fallback (no regression).
        canonical_numbering = _engine_canonical_numbering(canonical_mol)
        if not canonical_numbering:
            return None

    # Anchored regex: parse 'NN' or 'NNa' / 'NNb' style locants.
    # Two-digit base critical for pyrene's '10b' (must yield (10, 'b'),
    # NOT (1, '0b')).
    locant_re = re.compile(r'^(\d+)([a-z]*)$')

    def _build_map(match) -> Dict[int, Any]:
        result: Dict[int, Any] = {}
        for canonical_idx, locant in canonical_numbering.items():
            if canonical_idx >= len(match):
                continue
            mol_idx = match[canonical_idx]
            if isinstance(locant, int):
                result[mol_idx] = locant
            elif isinstance(locant, str):
                m = locant_re.match(locant)
                if m is None:
                    # Malformed locant — skip defensively (should never fire
                    # for the populated entries).
                    continue
                base = int(m.group(1))
                suffix = m.group(2)
                result[mol_idx] = (base, suffix) if suffix else base
            # Any other type silently skipped (defensive).
        return result

    # Phase E1 / DD4 (H1): when the caller passes the substituent-bearing
    # core atoms, enumerate ALL automorphic substructure matches of the fixed
    # canonical numbering and choose the one giving the substituents the lowest
    # locant set (a) +. This replaces the
    # naphthalene-only alpha/beta heuristic for cataloged PAHs and is what makes
    # 2-methylanthracene / anthracen-2-amine / phenanthren-3-amine come out as
    # the PIN instead of an input-order-dependent first match. When
    # ``substituent_atoms`` is None the first match is used (byte-identical to
    # the pre-E1 unsubstituted/parent-selection path).
    if substituent_atoms:
        from .locants import compare_numbering

        matches = mol.GetSubstructMatches(matcher, uniquify=False)
        sub_set = set(substituent_atoms)
        # (c) (fix): the principal-characteristic-group atoms (the
        # suffix-bearing carbons) get the lowest locant BEFORE detachable prefix
        # substituents — via compare_numbering's 'pcg' tier, ahead of the
        # kind-agnostic substituent set. When pcg_atoms is None/empty the tier is
        # inert and this reduces to the prior substituent-set minimization
        # (byte-identical for prefix-only and single-suffix PAHs).
        pcg_set = set(pcg_atoms or ())
        n_canonical = canonical_mol.GetNumAtoms()
        best_map: Optional[Dict[int, Any]] = None
        best_locs: Optional[List[Any]] = None
        best_pcg: Optional[List[Any]] = None
        prefix_atoms = sub_set - pcg_set
        best_key: Optional[Tuple[Any, ...]] = None     # the tie key of ``best_map``, once asked for
        for match in matches:
            if len(match) != n_canonical:
                continue
            mp = _build_map(match)
            locs = [mp[a] for a in sub_set if a in mp]
            pcg_locs = [mp[a] for a in pcg_set if a in mp]
            if best_map is None:
                best_map, best_locs, best_pcg = mp, locs, pcg_locs
                continue
            order = compare_numbering(
                {'pcg': pcg_locs, 'substituents': locs},
                {'pcg': best_pcg, 'substituents': best_locs})
            if order == 0 and prefix_atoms:
                # the numberings agree on every locant set: (g), then the canonical rank
                if best_key is None:
                    best_key = _prefix_tie_key(mol, best_map, prefix_atoms)
                key = _prefix_tie_key(mol, mp, prefix_atoms)
                order = -1 if key < best_key else (1 if key > best_key else 0)
                if order < 0:
                    best_key = key
            elif order < 0:
                best_key = None
            if order < 0:
                best_map, best_locs, best_pcg = mp, locs, pcg_locs
        return best_map

    match = mol.GetSubstructMatch(matcher)
    if not match or len(match) != canonical_mol.GetNumAtoms():
        return None
    return _build_map(match)


def _locant_order(locant) -> Tuple[int, str]:
    return (locant, '') if isinstance(locant, int) else (locant[0], locant[1])


def _prefix_tie_key(mol, numbering: Dict[int, Any], prefix_atoms: Set[int]) -> Tuple[Any, ...]:
    """The key that settles a tie between two numberings of a ring system that give every
    locant set the same: (g) (the Blue Book) "lowest locants for the substituent
    cited first as a prefix in the name", the prefixes cited by their real names in the
    alphanumerical order of (``locants._alphabetical_tiebreaker``), and then, for two
    numberings that name every prefix alike, the canonical rank of the atoms in locant order,
    so that the choice never depends on the order the atoms were listed in.

    ``prefix_atoms`` are the ring atoms that carry a detachable prefix (a substituent that
    is the suffix is not cited in front of the name)."""
    from .locants import _alphabetical_tiebreaker
    core = set(numbering)
    positions: Dict[int, List[List[int]]] = {}
    for atom in prefix_atoms & core:
        branches = []
        for nbr in mol.GetAtomWithIdx(atom).GetNeighbors():
            if nbr.GetIdx() in core:
                continue
            seen, stack = set(core), [nbr.GetIdx()]
            branch: List[int] = []
            while stack:
                a = stack.pop()
                if a in seen:
                    continue
                seen.add(a)
                branch.append(a)
                stack.extend(x.GetIdx() for x in mol.GetAtomWithIdx(a).GetNeighbors()
                             if x.GetIdx() not in seen)
            branches.append(sorted(branch))
        positions[atom] = branches
    int_numbering = {a: loc for a, loc in numbering.items() if isinstance(loc, int)}
    alpha = _alphabetical_tiebreaker(sorted(core), int_numbering, positions, mol)
    rank = Chem.CanonicalRankAtoms(mol, breakTies=True)
    by_locant = sorted(numbering, key=lambda a: _locant_order(numbering[a]))
    return (alpha, tuple(rank[a] for a in by_locant))


def _build_peripheral_order(
    start: int,
    peripheral_atoms: List[int],
    fusion_atoms: Set[int],
    adjacency: Dict[int, Set[int]]
) -> List[int]:
    """
    Build an ordered list of peripheral atoms by traversing around the ring system.

    For naphthalene, this produces the 8 peripheral atoms in order around the
    outer edge, skipping the fusion atoms.
    """
    peripheral_set = set(peripheral_atoms)
    order = []
    visited = set()
    current = start

    while len(order) < len(peripheral_atoms):
        if current in visited:
            break

        visited.add(current)
        order.append(current)

        # Find next unvisited peripheral neighbor
        found_next = False
        for nbr in adjacency[current]:
            if nbr in peripheral_set and nbr not in visited:
                current = nbr
                found_next = True
                break

        if not found_next:
            # Need to go through a fusion atom
            for nbr in adjacency[current]:
                if nbr in fusion_atoms:
                    for next_nbr in adjacency[nbr]:
                        if next_nbr in peripheral_set and next_nbr not in visited:
                            current = next_nbr
                            found_next = True
                            break
                    if found_next:
                        break

        if not found_next:
            break

    return order


def _identify_pah_substituent(mol, start_idx: int, core_atoms: Set[int]) -> Optional[Dict]:
    """
    Identify a substituent attached to the PAH core.

    Similar to benzene substituent identification but excludes core atoms.

    Args:
        mol: RDKit Mol object
        start_idx: Index of the atom attached to the core
        core_atoms: Set of atom indices forming the PAH core

    Returns:
        Dict with 'name' and 'atoms', or None if unknown
    """
    start_atom = mol.GetAtomWithIdx(start_idx)
    symbol = start_atom.GetSymbol()

    # Halogens - single atom substituents
    halogen_names = {
        'F': 'fluoro',
        'Cl': 'chloro',
        'Br': 'bromo',
        'I': 'iodo',
    }
    if symbol in halogen_names:
        return {
            'name': halogen_names[symbol],
            'atoms': [start_idx]
        }

    # task 9: ring-system substituents (phenyl, pyridin-2-yl,
    # naphthalen-2-yl,...) must NEVER reach the chain identifiers below —
    # the alkyl namer counted an all-C/H RING as a chain (phenyl -> 'hexyl',
    # a DIFFERENT molecule) and silently dropped heteroaryl fragments.
    # Collect the fragment; if it contains ring atoms, delegate to the
    # single ring-substituent chokepoint.
    _visited = {start_idx}
    _queue = deque([start_idx])
    _frag_atoms = []
    while _queue:
        _cur = _queue.popleft()
        _frag_atoms.append(_cur)
        for _nbr in mol.GetAtomWithIdx(_cur).GetNeighbors():
            _ni = _nbr.GetIdx()
            if _ni not in _visited and _ni not in core_atoms:
                _visited.add(_ni)
                _queue.append(_ni)
    if (_n_amide := n_substituted_carboxamide(mol, start_idx, core_atoms, _frag_atoms, several=True)) is not None:
        return _n_amide                     # an N-aryl carboxamide too ('N-phenylnaphthalene-2-carboxamide')
    from .pah_sulfur_groups import pah_sulfur_group     # sulfinic acid, sulfonamide ('N-phenyl...'); their prefixes
    if symbol == 'S' and (_group := pah_sulfur_group(mol, start_idx, core_atoms, _frag_atoms)):
        return _group
    _ring_info = mol.GetRingInfo()
    if any(_ring_info.NumAtomRings(a) > 0 for a in _frag_atoms):
        _frag_set = set(_frag_atoms)
        # A ring straddling the core boundary = incomplete core mapping ->
        # this is a mis-mapped core atom, not a substituent.
        for _r in _ring_info.AtomRings():
            _r_set = set(_r)
            if (_r_set & _frag_set) and (_r_set & core_atoms):
                return None
        from .ring_substituents import name_ring_system_substituent
        _ring_sub_name = name_ring_system_substituent(mol, _frag_atoms, start_idx)
        if _ring_sub_name:
            return {'name': _ring_sub_name, 'atoms': _frag_atoms}
        return None

    # Carbon-based groups (alkyl or functionalized chain)
    if symbol == 'C':
        alkyl = _identify_pah_alkyl_group(mol, start_idx, core_atoms)
        if alkyl:
            return alkyl
        _prefix_only = _identify_pah_prefix_only_chain(mol, start_idx, _frag_atoms)
        if _prefix_only:
            return _prefix_only
        # Try functionalized chain (hydroxymethyl, carboxymethyl, etc.), then the shared prefix ('methoxycarbonyl')
        from .pah_shared_prefix import shared_pah_prefix
        return (_identify_pah_functionalized_chain(mol, start_idx, core_atoms)
                or shared_pah_prefix(mol, start_idx, core_atoms, _frag_atoms))

    # Nitrogen groups
    if symbol == 'N':
        return _identify_pah_nitrogen_group(mol, start_idx, core_atoms)

    # Oxygen groups
    if symbol == 'O':
        return _identify_pah_oxygen_group(mol, start_idx, core_atoms)

    # Sulfur oxoacids attached directly to the ring Type 2 /
    #: -S(=O)(=O)OH -> 'sulfonic acid' suffix (naphthalene-1-sulfonic
    # acid). The S is bonded to the ring carbon + two =O + one -OH; nothing else.
    if symbol == 'S':
        _o_double = 0
        _o_h = 0
        _other = 0
        for nb in start_atom.GetNeighbors():
            if nb.GetIdx() in core_atoms:
                continue
            if nb.GetSymbol() != 'O':
                _other += 1
                continue
            b = mol.GetBondBetweenAtoms(start_idx, nb.GetIdx())
            if b.GetBondTypeAsDouble() == 2.0:
                _o_double += 1
            elif b.GetBondType() == Chem.BondType.SINGLE and nb.GetTotalNumHs() == 1:
                _o_h += 1
            else:
                _other += 1
        # -S(=O)(=O)-OH: exactly two =O + one -OH, no other neighbour.
        if (_o_double == 2 and _o_h == 1 and _other == 0
                and start_atom.GetFormalCharge() == 0):
            _sulfo_atoms = [start_idx] + [
                nb.GetIdx() for nb in start_atom.GetNeighbors()
                if nb.GetIdx() not in core_atoms
            ]
            if _core_has_carboxy(mol, core_atoms):
                # (the Blue Book): a carboxylic acid is senior to a sulfonic acid, which is then the
                # prefix 'sulfo' ('2-sulfonaphthalene-1-carboxylic acid')
                return {'name': 'sulfo', 'atoms': _sulfo_atoms}
            return {'name': 'sulfonic acid', 'atoms': _sulfo_atoms,
                    'is_suffix': True, 'suffix_type': 'sulfonic_acid'}
        if start_atom.GetDegree() == 1 and start_atom.GetTotalNumHs() == 1 and not start_atom.GetFormalCharge():
            return {'name': 'sulfanyl', 'atoms': [start_idx]}   # -SH: the '-thiol' suffix when principal (below)
        # A sulfide / sulfinyl / sulfonyl group is prefix-only ('methylsulfanyl',
        # 'methanesulfonyl'); anything else stays fail-closed.
        return _identify_pah_prefix_only_chain(mol, start_idx, _frag_atoms)

    # P and As groups ('dihydroxyphosphanyl', 'dimethylphosphanyl', 'dihydroxyarsanyl'), as on benzene
    if symbol in ('P', 'As') and start_atom.GetFormalCharge() == 0:
        from .phosphorus import pnictogen_group_prefix
        _pn = pnictogen_group_prefix(mol, list(_frag_atoms), start_idx)
        return {'name': _pn, 'atoms': list(_frag_atoms), 'is_complex': True} if _pn else None

    return None


def _core_has_carboxy(mol, core_atoms) -> bool:
    """A -COOH on a carbon of the ring system."""
    for idx in core_atoms:
        for nb in mol.GetAtomWithIdx(idx).GetNeighbors():
            if nb.GetIdx() in core_atoms or nb.GetSymbol() != 'C':
                continue
            oxygens = [(b.GetBondTypeAsDouble(), o.GetTotalNumHs()) for b in nb.GetBonds()
                       for o in (b.GetOtherAtom(nb),) if o.GetSymbol() == 'O' and o.GetDegree() == 1]
            if sorted(oxygens) == [(1.0, 1), (2.0, 0)] and nb.GetDegree() == 3:
                return True
    return False


def _identify_pah_alkyl_group(mol, start_idx: int, core_atoms: Set[int]) -> Optional[Dict]:
    """
    Identify alkyl substituent on PAH.

    Uses BFS to find all connected carbons and determines name from carbon count.
    """
    # BFS to find all atoms in the substituent
    visited = {start_idx}
    queue = deque([start_idx])
    carbon_count = 0
    all_atoms = []

    while queue:
        current_idx = queue.popleft()
        current_atom = mol.GetAtomWithIdx(current_idx)
        all_atoms.append(current_idx)

        if current_atom.GetSymbol() == 'C':
            carbon_count += 1

        for neighbor in current_atom.GetNeighbors():
            nbr_idx = neighbor.GetIdx()
            if nbr_idx not in visited and nbr_idx not in core_atoms:
                visited.add(nbr_idx)
                queue.append(nbr_idx)

    # Check if this is a pure alkyl (only carbons and hydrogens)
    for idx in all_atoms:
        atom = mol.GetAtomWithIdx(idx)
        if atom.GetSymbol() not in ('C', 'H'):
            # Contains heteroatom - not a simple alkyl
            return None

    # Name it by its STRUCTURE through the shared substituent namer: the
    # substituent's own longest chain through the free valence; 'propan-2-yl',
    # 'butan-2-yl', '2-methylpropyl', 'ethenyl'). The old carbon-count table named
    # every branched or unsaturated group as the unbranched alkyl of the same size
    # ('2-propylnaphthalene' for 2-(propan-2-yl)naphthalene), a different molecule
    # that only the validity gate caught (the PIN tier then abstained).
    if carbon_count == 0:
        return None
    from ..assembly.substituent_naming import name_substituent_fragment
    name = name_substituent_fragment(mol, all_atoms, start_idx, list(core_atoms))
    if not name:
        return None
    return {'name': name, 'atoms': all_atoms}


def _identify_pah_prefix_only_chain(mol, start_idx: int, frag_atoms) -> Optional[Dict]:
    """A chain whose only heteroatoms are ether/sulfide chalcogens, sulfinyl/sulfonyl
    groups between two carbons, and halogens, i.e. groups that are only ever cited as
    prefixes,,: 'methoxy', 'methylsulfanyl', 'methanesulfonyl';
    halogens, named by the shared substituent namer ('2-methoxyethyl'). Such a chain carries no characteristic group that could be
    the principal one, so citing it as a prefix of the ring parent is what the rules
    ask for. Anything else returns None (the caller tries the functional-chain
    identifier)."""
    def _sulfinyl_sulfonyl(at):
        # R-S(=O)-R' / R-S(=O)2-R' between two carbons: 'methanesulfinyl',
        # 'methanesulfonyl', prefix-only classes.
        if at.GetAtomicNum() != 16 or at.GetFormalCharge() != 0:
            return False
        c_single = [b for b in at.GetBonds() if b.GetBondType() == Chem.BondType.SINGLE
                    and b.GetOtherAtom(at).GetAtomicNum() == 6]
        oxo = [b for b in at.GetBonds() if b.GetBondType() == Chem.BondType.DOUBLE
               and b.GetOtherAtom(at).GetAtomicNum() == 8
               and b.GetOtherAtom(at).GetDegree() == 1]
        return len(c_single) == 2 and 1 <= len(oxo) <= 2 \
            and len(c_single) + len(oxo) == at.GetDegree()

    for i in frag_atoms:
        at = mol.GetAtomWithIdx(i)
        z = at.GetAtomicNum()
        if z == 6:
            if any(b.GetBondType() != Chem.BondType.SINGLE
                   and b.GetOtherAtom(at).GetAtomicNum() != 6 for b in at.GetBonds()):
                return None
            continue
        if z in (9, 17, 35, 53):
            continue
        if z in (8, 16) and at.GetTotalNumHs() == 0 and at.GetFormalCharge() == 0 \
                and at.GetDegree() == 2 \
                and all(nb.GetAtomicNum() == 6 for nb in at.GetNeighbors()) \
                and all(b.GetBondType() == Chem.BondType.SINGLE for b in at.GetBonds()):
            continue
        if _sulfinyl_sulfonyl(at):
            continue
        if z == 8 and at.GetDegree() == 1 and _sulfinyl_sulfonyl(at.GetNeighbors()[0]):
            continue
        return None
    from ..assembly.substituent_naming import name_substituent_fragment
    ring_or_core = [a.GetIdx() for a in mol.GetAtoms() if a.GetIdx() not in set(frag_atoms)]
    name = name_substituent_fragment(mol, list(frag_atoms), start_idx, ring_or_core)
    if not name:
        return None
    return {'name': name, 'atoms': list(frag_atoms)}


def _identify_pah_nitrogen_group(mol, n_idx: int, core_atoms: Set[int]) -> Optional[Dict]:
    """Identify nitrogen-based substituent on PAH."""
    n_atom = mol.GetAtomWithIdx(n_idx)

    # Count neighbors (excluding core)
    neighbors = [n for n in n_atom.GetNeighbors() if n.GetIdx() not in core_atoms]

    # Check for nitro group: N with 2 oxygens, positive charge
    if n_atom.GetFormalCharge() == 1:
        o_count = sum(1 for n in neighbors if n.GetSymbol() == 'O')
        if o_count == 2:
            atoms = [n_idx] + [n.GetIdx() for n in neighbors if n.GetSymbol() == 'O']
            return {'name': 'nitro', 'atoms': atoms}

    # Simple amino (-NH2)
    h_count = n_atom.GetTotalNumHs()
    if h_count == 2 and len(neighbors) == 0:
        return {'name': 'amino', 'atoms': [n_idx]}

    # An N-SUBSTITUTED amine is named here in its honest PREFIX form
    # (`methylamino`, `dimethylamino`) -- 's `bis(dimethylamino)` shows the
    # construction. Whether it may instead become the `-amine` SUFFIX depends on
    # the molecule's principal group and on no senior suffix being present, and
    # neither is known here; the collector decides that in a second pass.
    #
    # Deciding it at this point would be unsafe in a specific way: a prefix
    # rewritten to bare `amino` whose promotion then does NOT fire would silently
    # drop the N-substituent and name a DIFFERENT molecule. Naming the prefix
    # honestly is safe either way -- it was previously unnamed, so these
    # molecules abstained outright.
    if h_count <= 1 and neighbors:
        from .fused_rings import _exocyclic_amine_n_substituents
        _detected = _exocyclic_amine_n_substituents(mol, n_idx, core_atoms)
        if _detected:
            from collections import Counter as _Counter

            from ..assembly.naming_utils import (
                enclose_if_compound as _enc,
            )
            from ..assembly.naming_utils import (
                get_multiplier_prefix as _gmp,
            )
            _names, _atoms = _detected
            from ..assembly.naming_utils import multiplied_component as _mc
            _parts = [_mc(_ct, _nm, _enc(_nm))
                      for _nm, _ct in sorted(_Counter(_names).items())]
            return {'name': f"{''.join(_parts)}amino",
                    'atoms': [n_idx] + _atoms}

    # W2F-P6: N-substituted urea substituent on the PAH core.
    # The PROXIMAL N (-NH-) is bonded to the core + a carbonyl C that bears one
    # =O and a second (DISTAL) N: core-NH-C(=O)-NR2 -> '(R-carbamoyl)amino'.
    # Reuse the shared dynamic urea prefix builder; pass the core atoms as the
    # parent hint so proximal/distal detection is robust (the DISTAL-N
    # substituents decorate the carbamoyl acyl). Fail closed (None) on any
    # un-nameable distal substituent -> the group drops and suppresses.
    if h_count >= 1 and len(neighbors) == 1 and neighbors[0].GetSymbol() == 'C':
        _cN = neighbors[0]
        _o_dbl = None
        _distal_n = None
        _extra = 0
        for _nb in _cN.GetNeighbors():
            if _nb.GetIdx() == n_idx:
                continue
            _b = mol.GetBondBetweenAtoms(_cN.GetIdx(), _nb.GetIdx())
            if (_nb.GetSymbol() == 'O'
                    and _b.GetBondTypeAsDouble() == 2.0):
                _o_dbl = _nb.GetIdx()
            elif _nb.GetSymbol() == 'N':
                _distal_n = _nb.GetIdx()
            else:
                _extra += 1
        if _o_dbl is not None and _distal_n is not None and _extra == 0:
            urea_atoms = (n_idx, _cN.GetIdx(), _o_dbl, _distal_n)
            from ..assembly.substituent_prefix_forms import (
                get_substituent_prefix_form,
            )
            _prefix = get_substituent_prefix_form(
                'urea', mol, urea_atoms, list(core_atoms)
            )
            if _prefix:
                # Collect every consumed atom (urea core + distal substituents)
                # so downstream atom-accounting/ sees the full fragment.
                _frag = []
                _seen = {n_idx}
                _stack = [n_idx]
                while _stack:
                    _a = _stack.pop()
                    _frag.append(_a)
                    for _n2 in mol.GetAtomWithIdx(_a).GetNeighbors():
                        if (_n2.GetIdx() not in _seen
                                and _n2.GetIdx() not in core_atoms):
                            _seen.add(_n2.GetIdx())
                            _stack.append(_n2.GetIdx())
                return {'name': _prefix, 'atoms': _frag}

    return None


def _identify_pah_oxygen_group(mol, o_idx: int, core_atoms: Set[int]) -> Optional[Dict]:
    """Identify oxygen-based substituent on PAH.

    Handles:
    - Hydroxy (-OH)
    - Methoxy (-OCH3)
    - Ethoxy (-OCH2CH3) and higher alkoxy
    - Acetyloxy (-OC(=O)CH3) and similar acyloxy groups
    """
    o_atom = mol.GetAtomWithIdx(o_idx)

    # Count neighbors (excluding core)
    neighbors = [n for n in o_atom.GetNeighbors() if n.GetIdx() not in core_atoms]

    # Simple hydroxy (-OH)
    h_count = o_atom.GetTotalNumHs()
    if h_count == 1 and len(neighbors) == 0:
        return {'name': 'hydroxy', 'atoms': [o_idx]}

    # Alkoxy groups (-OR where R is alkyl)
    if h_count == 0 and len(neighbors) == 1 and neighbors[0].GetSymbol() == 'C':
        c_atom = neighbors[0]
        c_idx = c_atom.GetIdx()

        # BFS to find alkyl chain after oxygen
        visited = {c_idx}
        queue = deque([c_idx])
        alkyl_atoms = []
        carbon_count = 0
        is_pure_alkyl = True

        while queue:
            current_idx = queue.popleft()
            current_atom = mol.GetAtomWithIdx(current_idx)
            alkyl_atoms.append(current_idx)

            if current_atom.GetSymbol() == 'C':
                carbon_count += 1
            elif current_atom.GetSymbol() not in ('C', 'H'):
                is_pure_alkyl = False
                break

            for nbr in current_atom.GetNeighbors():
                nbr_idx = nbr.GetIdx()
                if nbr_idx not in visited and nbr_idx not in core_atoms and nbr_idx != o_idx:
                    visited.add(nbr_idx)
                    queue.append(nbr_idx)

        if is_pure_alkyl and carbon_count > 0:
            alkoxy_names = {
                1: 'methoxy',
                2: 'ethoxy',
                3: 'propoxy',
                4: 'butoxy',
                5: 'pentyloxy',
                6: 'hexyloxy',
            }
            alkoxy_name = alkoxy_names.get(carbon_count)
            if alkoxy_name:
                return {'name': alkoxy_name, 'atoms': [o_idx] + alkyl_atoms}

    return None


def _identify_pah_functionalized_chain(
    mol, start_idx: int, core_atoms: Set[int]
) -> Optional[Dict]:
    """
    Identify functionalized chain substituent on PAH.

    Handles carbon chains with terminal functional groups that are not
    simple alkyl groups. Called when _identify_pah_alkyl_group returns None
    due to heteroatom presence.

    Recognizes functional groups that should be expressed as suffixes:
    - -COOH → 'carboxylic acid' (suffix)
    - -CHO → 'carbaldehyde' (suffix)
    - -CONH2 → 'carboxamide' (suffix)
    - -CN → 'carbonitrile' (suffix)
    And prefix-only substituents:
    - -CH2OH → 'hydroxymethyl'
    """
    # BFS to collect chain atoms
    visited = {start_idx}
    queue = deque([start_idx])
    chain_atoms = []
    carbon_count = 0

    while queue:
        idx = queue.popleft()
        chain_atoms.append(idx)
        atom = mol.GetAtomWithIdx(idx)
        if atom.GetSymbol() == 'C':
            carbon_count += 1

        for neighbor in atom.GetNeighbors():
            nbr_idx = neighbor.GetIdx()
            if nbr_idx not in visited and nbr_idx not in core_atoms:
                visited.add(nbr_idx)
                queue.append(nbr_idx)

    if not chain_atoms or carbon_count == 0:
        return None

    chain_set = set(chain_atoms)

    # Check for carboxylic acid (-COOH): C(=O)(OH) where C is start_idx
    acid_pattern = _compiled_smarts('[CX3](=O)[OX2H1]')
    if acid_pattern:
        matches = mol.GetSubstructMatches(acid_pattern)
        for match in matches:
            if match[0] == start_idx:
                return {'name': 'carboxylic acid', 'atoms': chain_atoms,
                        'is_suffix': True, 'suffix_type': 'carboxylic_acid'}

    # Check for aldehyde (-CHO): C(=O)H where C is start_idx
    # CX3H1 because C is bonded to ring, O (double), and H
    ald_pattern = _compiled_smarts('[CX3H1](=O)')
    if ald_pattern:
        matches = mol.GetSubstructMatches(ald_pattern)
        for match in matches:
            if match[0] == start_idx:
                return {'name': 'carbaldehyde', 'atoms': chain_atoms,
                        'is_suffix': True, 'suffix_type': 'aldehyde'}

    # Check for amide (-CONH2): C(=O)(NH2)
    amide_pattern = _compiled_smarts('[CX3](=O)[NX3H2]')
    if amide_pattern:
        matches = mol.GetSubstructMatches(amide_pattern)
        for match in matches:
            if match[0] == start_idx:
                return {'name': 'carboxamide', 'atoms': chain_atoms,
                        'is_suffix': True, 'suffix_type': 'primary_amide'}
    _n_amide = n_substituted_carboxamide(mol, start_idx, core_atoms, chain_atoms, several=True)   # 'N-methyl...'
    if _n_amide is not None:
        return _n_amide

    # Check for nitrile (-C≡N)
    nitrile_pattern = _compiled_smarts('[CX2]#[NX1]')
    if nitrile_pattern:
        matches = mol.GetSubstructMatches(nitrile_pattern)
        for match in matches:
            if match[0] == start_idx:
                return {'name': 'carbonitrile', 'atoms': chain_atoms,
                        'is_suffix': True, 'suffix_type': 'nitrile'}

    # Check for hydroxyl terminus (-CH2OH, -CH2CH2OH) - must NOT have C=O
    # This distinguishes -CH2OH (hydroxymethyl) from -COOH (carboxylic acid)
    carbonyl_on_start = False
    start_atom = mol.GetAtomWithIdx(start_idx)
    for nbr in start_atom.GetNeighbors():
        if nbr.GetSymbol() == 'O' and nbr.GetIdx() not in core_atoms:
            bond = mol.GetBondBetweenAtoms(start_idx, nbr.GetIdx())
            if bond and bond.GetBondTypeAsDouble() == 2.0:
                carbonyl_on_start = True
                break

    if not carbonyl_on_start:
        hydroxyl_pattern = _compiled_smarts('[OX2H1]')
        if hydroxyl_pattern:
            matches = mol.GetSubstructMatches(hydroxyl_pattern)
            for match in matches:
                if match[0] in chain_set:
                    hydroxyl_names = {
                        1: 'hydroxymethyl',
                        2: '2-hydroxyethyl',
                        3: '3-hydroxypropyl',
                    }
                    name = hydroxyl_names.get(carbon_count)
                    if name:
                        return {'name': name, 'atoms': chain_atoms}

    return None


def _ring_hydroxy_outnumbers_branches(mol, substituents, n_ring: int) -> bool:
    """True when the ring carries ``n_ring`` >= 1 -OH and no side branch holds more alcohol -OH groups the most
    principal groups, then a ring before a chain: '4-(hydroxymethyl)phenol', not a methanol parent); a branch
    with a ring that bears an -OH is a ring-against-ring choice this writer does not make (False)."""
    if not n_ring or mol is None or not substituents:
        return False
    for sub_list in substituents.values():
        for sub in sub_list:
            atoms = sub.get('atoms') or ()
            if sub.get('name') == 'hydroxy' or sub.get('is_suffix'):
                continue
            ohs = [i for i in atoms if mol.GetAtomWithIdx(i).GetSymbol() == 'O'
                   and mol.GetAtomWithIdx(i).GetDegree() == 1 and mol.GetAtomWithIdx(i).GetTotalNumHs() == 1]
            if len(ohs) > n_ring or any(nb.IsInRing() for i in ohs for nb in mol.GetAtomWithIdx(i).GetNeighbors()):
                return False
    return True


def _promote_ring_suffix_words(principal_group, prefix_groups, suffix_groups, mol=None, substituents=None) -> bool:
    """A ring -OH, -SH or -NH2 that is the principal group becomes the '-ol', '-thiol' or '-amine' suffix when no senior
    suffix is present, in that order classes 17 and 19, the Blue Book,:18192; the chalcogen analogue after
    -OH): 'naphthalen-1-ol (PIN)' (:26819), 'naphthalene-2-thiol', 'naphthalen-2-amine'. False when a ring hydroxy or
    sulfanyl of the principal class is left a prefix with no suffix (an alcohol principal group this writer does not
    express, '9-hydroxy-9H-fluorene'): the caller declines."""
    ring_ol = principal_group in _PAH_OL_PRINCIPAL_KEYS or (
        principal_group in _ALCOHOL_CLASS_KEYS and principal_group != 'thiol'
        and _ring_hydroxy_outnumbers_branches(mol, substituents, len(prefix_groups.get('hydroxy', ()))))
    for prefix, suffix, principal in (('hydroxy', 'ol', ring_ol),
                                      ('sulfanyl', 'thiol', principal_group == 'thiol'),
                                      ('amino', 'amine', principal_group in _PAH_AMINE_PRINCIPAL_KEYS)):
        if principal and prefix in prefix_groups and not suffix_groups:
            suffix_groups[suffix] = prefix_groups.pop(prefix)
    return suffix_groups or not (principal_group in _ALCOHOL_CLASS_KEYS
                                 and ('hydroxy' in prefix_groups or 'sulfanyl' in prefix_groups))


def name_substituted_polycyclic(
    mol,
    pah_name: str,
    substituents: Dict[int, List[Dict]],
    principal_group: Optional[str] = None,
) -> str:
    """
    Generate IUPAC name for a substituted polycyclic aromatic.

    Args:
        mol: RDKit Mol object
        pah_name: Name of the PAH parent (e.g., 'naphthalene')
        substituents: Dict from get_polycyclic_substituents

    Returns:
        IUPAC name string (e.g., '2-methylnaphthalene')

    IUPAC Rules:
    - Locants are FIXED to IUPAC standard numbering
    - Alphabetize substituent prefixes
    - Use multiplicative prefixes (di-, tri-) for repeated substituents
    - Format: locants-substituent-parent
    - Functional groups as suffixes: parent-locant-suffix (e.g., naphthalene-2-carboxylic acid)
    """
    if not substituents:
        # (the Blue Book-11400): '(14) fluorene (9H-isomer shown; the PIN
        # is 9H-fluorene)'; the indicated hydrogen is part of the bare parent's name
        # too, as in the substituted branches below ('9-methyl-9H-fluorene').
        _ih = POLYCYCLIC_DATA.get(pah_name, {}).get('indicated_h')
        return f"{_ih}-{pah_name}" if _ih else pah_name

    # A ring C=O on the PAH parent (a fluoren-9-one core) reaches this producer
    # only when a senior group holds the suffix (the cyclic-oxo engine names the
    # ketone-principal case). The =O is then an 'oxo' PREFIX on the indicated-
    # hydrogen parent, (the Blue Book) and
    # (:24862): '9-oxo-9H-fluorene-2-carboxylic acid'. The substituent scan
    # below has no oxo entry, so it DROPPED the =O ('9H-fluorene-2-carboxylic
    # acid', a different molecule held back only by): build the oxo
    # prefix name or decline.
    _core_smarts = POLYCYCLIC_DATA.get(pah_name, {}).get('smarts', '')
    _core_pat = _compiled_smarts(_core_smarts) if _core_smarts else None
    _core_hits = mol.GetSubstructMatches(_core_pat) if _core_pat else ()
    if _core_hits:
        from .partial_saturation import _ring_carbonyl_carbons
        if _ring_carbonyl_carbons(mol, set(_core_hits[0])):
            from .fused_rings import _assemble_oxo_prefix_name
            return _assemble_oxo_prefix_name(mol, set(_core_hits[0]))

    # Collect stereodescriptors for chiral substituents on PAH
    from ..perception.stereo import assign_stereochemistry
    from .stereochemistry import collect_stereodescriptors, format_stereodescriptor_string
    assign_stereochemistry(mol)

    # Build atom_to_locant from the PAH numbering (used for stereodescriptor
    # locants). E1/DD4: prefer the authoritative stored numbering with
    # automorphism-min over substituent-bearing atoms (consistent with
    # get_polycyclic_substituents); fall back to the SMARTS + naphthalene
    # heuristic only when the PAH has no populated iupac_numbering.
    pah_data = _pah_entry(pah_name) or {}
    smarts = pah_data.get('smarts', '')
    pattern = _compiled_smarts(smarts) if smarts else None
    atom_to_locant = {}
    if pattern:
        matches = mol.GetSubstructMatches(pattern)
        if matches:
            match_atoms = list(matches[0])
            core_set = set(match_atoms)
            attach_atoms, suffix_atoms = _pah_numbering_anchors(mol, core_set, principal_group)
            atom_to_locant = get_polycyclic_iupac_locants(
                mol, pah_name, substituent_atoms=attach_atoms, pcg_atoms=suffix_atoms)
            if atom_to_locant is None:
                atom_to_locant = _map_pah_atoms_to_iupac(mol, pah_name, match_atoms)

    stereo_descriptors = collect_stereodescriptors(mol, atom_to_locant) if atom_to_locant else []
    stereo_prefix = format_stereodescriptor_string(stereo_descriptors) if stereo_descriptors else ""

    # Separate suffix-type FGs from prefix-type substituents
    suffix_groups: Dict[str, List[int]] = defaultdict(list)  # suffix_name -> [locants]
    prefix_substituent_groups: Dict[str, List[int]] = defaultdict(list)

    amine_n_substituents: List[str] = []   # italic-N prefixes of an N-substituted amine
    _amine_candidates = []                 # (position, prefix_name, nitrogen_idx)
    for position, sub_list in substituents.items():
        for sub_info in sub_list:
            if sub_info.get('is_suffix'):
                suffix_groups[sub_info['name']].append(position)
                amine_n_substituents.extend(sub_info.get('n_substituents') or ())   # an N-substituted carboxamide
            else:
                prefix_substituent_groups[sub_info['name']].append(position)
                _atoms = sub_info.get('atoms') or ()
                if _atoms and sub_info['name'] != 'amino' and \
                        mol.GetAtomWithIdx(_atoms[0]).GetSymbol() == 'N':
                    _amine_candidates.append(
                        (position, sub_info['name'], _atoms[0]))

    #, SECOND PASS: an N-substituted amine cited as a prefix
    # (`anilino`, `methylamino`) becomes the `-amine` SUFFIX with italic-N
    # prefixes -- `N-phenylnaphthalen-1-amine`, not the suffix-less
    # `1-anilinonaphthalene`. `4-methoxy-N-phenylaniline (PIN)` (:21610) is the
    # shape; `anilino` stays a legitimate prefix only where a SENIOR group holds
    # the suffix (:6371's phenol), which is what `not suffix_groups` tests.
    #
    # Deliberately a second pass, not a decision inside `_identify_pah_substituent`:
    # rewriting a prefix to bare `amino` when the promotion then fails to fire
    # would DROP the N-substituent and name a different molecule. Here both
    # preconditions are already known, and every step is reversible-by-omission --
    # if the detector declines, nothing is touched.
    if (principal_group in _PAH_AMINE_PRINCIPAL_KEYS and not suffix_groups
            and len(_amine_candidates) == 1):
        from .fused_rings import _exocyclic_amine_n_substituents
        _pos, _nm, _nidx = _amine_candidates[0]
        _detected = _exocyclic_amine_n_substituents(mol, _nidx, core_set)
        _subs = _detected[0] if _detected else None
        if _subs:
            prefix_substituent_groups[_nm].remove(_pos)
            if not prefix_substituent_groups[_nm]:
                del prefix_substituent_groups[_nm]
            prefix_substituent_groups['amino'].append(_pos)
            amine_n_substituents.extend(_subs)

    # Fix 2 /, mirror of benzene.py C4): when a
    # primary amine IS the molecule-level principal group (no senior suffix, no
    # -OH -> principal_group is an amine key), reclassify it from the 'amino'
    # PREFIX to the '-amine' SUFFIX. Guarded by `not suffix_groups` so any senior
    # suffix keeps the amine as a prefix (aminonaphthalenecarboxylic acid); the
    # authoritative principal_group already encodes "-OH senior to amine", so an
    # amino+ol PAH is not promoted (fails closed to the prior double-prefix).
    # Phase C Task 10 /: the same promotion for the ALCOHOL suffix,
    # which was missing entirely — so a ring hydroxy was demoted to a `hydroxy` prefix
    # and we shipped `9-hydroxyanthracene` for `anthracen-9-ol` and
    # `1,4-dihydroxynaphthalene` for `naphthalene-1,4-diol`.
    #
    # BB authority, verified verbatim under § "Retained names" (`:26762`), whose
    # example block prints the non-preferred trivial name immediately ABOVE the (PIN):
    # `:26817`/`:26819` 1-naphthol / naphthalen-1-ol (PIN)
    # `:26805`/`:26807` hydroquinone / benzene-1,4-diol (PIN)
    # (`:2869`) then requires the locant, hence `naphthalen-1-ol`, and the
    # existing (a) `e`-elision below handles `naphthalene` + vowel-initial `ol`.
    #
    # ★ THIS ALONE DOES NOT FIX THE TWO NAPHTHOLS. Measured with the same validated
    # trace: `Oc1cccc2ccccc12` and `Oc1ccc2ccccc2c1` record ZERO calls into this function
    # — the retained-name table intercepts them upstream — so they also need their
    # `pin: false` deny rows. It DOES fix `anthracen-9-ol` and `naphthalene-1,4-diol`,
    # which do reach here. Conversely the deny rows alone would have emitted
    # `1-hydroxynaphthalene`: one non-PIN swapped for another (session a project rule).
    # Both halves are required; neither is sufficient.
    #
    # Ordered BEFORE the amine promotion on purpose: `-ol` is senior to `-amine`,
    # and the amine promotion is guarded by `not suffix_groups`, so promoting the ol
    # first makes an amino+ol PAH correctly render as `x-aminonaphthalen-y-ol` instead
    # of the previous double-prefix fail-closed.
    if not _promote_ring_suffix_words(principal_group, prefix_substituent_groups, suffix_groups, mol, substituents):
        return None

    # Sort locants within each group
    for name in prefix_substituent_groups:
        prefix_substituent_groups[name].sort()
    for name in suffix_groups:
        suffix_groups[name].sort()

    # ------------------------------------------------------------------ #
    # (the Blue Book) "Omission of locants" -- the fused-PAH PREFIX. #
    # ------------------------------------------------------------------ #
    # chlorocoronene (PIN, the Blue Book): a monosubstituted symmetrical fused
    # carbocycle whose single substituent prefix cites no locant. Same shape
    # as `chloropyrazine`, and the SIBLING of the ring-PREFIX branch in
    # heterocycles.py. `chloronaphthalene` KEEPS its locant -- naphthalene's
    # CH are THREE CanonicalRankAtoms(breakTies=False) orbits; coronene's
    # twelve CH are ONE. The decision is delegated whole to
    # assembly.locant_omission.l3_locant_omitted_for_parent_atoms, which measures
    # those orbits over ALL the fused-ring carbons (the parent hydride). Measured:
    # coronene -> True, 2-chloronaphthalene/1-methylnaphthalene -> False.
    #
    # ⚠ NOT "symmetric PAH => omit". (the Blue Book) is deny-by-default, so
    # every locant that could share the scope is excluded FIRST and anything not
    # positively established retains its locant:
    # * exactly ONE prefix substituent group, ONE numeric locant
    # * no suffix FG (a suffix cites its own locant; the suffix branch above
    # owns that case, and a scope with both is not the single omissible locant)
    # * no promoted N-substituent amine -- its ESSENTIAL italic-N restores all
    # * a pah_name that is not purely alphabetic, or one carrying an indicated
    # hydrogen, already cites a locant (`9H-fluorene`)
    # * no stereodescriptors
    # * the scope's boundary IS the whole molecule being named -- this licence
    # empties the name of ALL locants, so it must not fire inside a fragment
    _l3_omit_prefix_locant = False
    if (not suffix_groups and not amine_n_substituents
            and len(prefix_substituent_groups) == 1
            and pah_name and pah_name.isalpha()
            and not POLYCYCLIC_DATA.get(pah_name, {}).get('indicated_h')
            and not stereo_descriptors):
        _only_name = next(iter(prefix_substituent_groups))
        _only_locants = prefix_substituent_groups[_only_name]
        _parent_atoms = get_polycyclic_core_atoms(mol, pah_name)
        from ..assembly.handlers._handler_shared import (
            locant_scope_is_a_name_component,
        )
        if (len(_only_locants) == 1 and _parent_atoms
                and not locant_scope_is_a_name_component()):
            from ..assembly.locant_omission import (
                l3_locant_omitted_for_parent_atoms,
            )
            _l3_omit_prefix_locant = l3_locant_omitted_for_parent_atoms(
                mol, _parent_atoms,
                prefix_locants=list(_only_locants),
                suffix_locants=[],
                parent_cites_locants=False,
                stereo_text="",
            )

    # (b) (the Blue Book) / (a) (:7104): an N-substituent of
    # the promoted amine that shares its name with a ring prefix is ONE multiplied
    # group with it, locants in the order (:3195, italic N first):
    # '*N*,1,4-triphenyl-1*H*-1,2,4-triazol-4-ium-3-aminide (PIN)' (:42460) --
    # 'N-phenyl-9,9-diphenyl-9H-fluoren-3-amine' is 'N,9,9-triphenyl-9H-fluoren-3-
    # amine'. (The L3 licence above never fires with an N-substituent present.)
    _merged_n_counts = {}
    from ..assembly.composition_primitives import identical_prefixes_grouped
    if (amine_n_substituents and cites_n_prefixes(suffix_groups)
            and identical_prefixes_grouped()):
        from collections import Counter as _MCounter
        for _nm, _ct in _MCounter(amine_n_substituents).items():
            if _nm in prefix_substituent_groups:
                _merged_n_counts[_nm] = _ct
    from ..assembly.composition_primitives import prefix_locant_order_key

    # Build prefix strings, sorted alphabetically by substituent name. Each entry
    # keeps its sort key so the italic-N prefixes below join the SAME series.
    _keyed_prefixes = []
    for name in sorted(prefix_substituent_groups.keys(), key=alpha_sort_key):
        locants = prefix_substituent_groups[name]
        if name in _merged_n_counts:
            locants = sorted(list(locants) + ["N"] * _merged_n_counts[name],
                             key=prefix_locant_order_key)
        count = len(locants)
        prefix_str = format_substituent_prefix(
            name, [] if _l3_omit_prefix_locant else locants, count)
        _keyed_prefixes.append(((alpha_sort_key(name), 1), prefix_str))
    prefixes = [p for _k, p in _keyed_prefixes]

    # The italic-N prefixes of a promoted N-substituted amine. Cited only when
    # the amine actually became the suffix -- `suffix_groups.get('amine')` is the
    # promotion's own record, so an amine left as a prefix by a senior group
    # never reaches here.: the amine nitrogen has no numeric locant, so
    # italic N is correct here (unlike a RING nitrogen, which takes its number).
    if amine_n_substituents and cites_n_prefixes(suffix_groups):
        # Aliased on import: a later function-local `from... import
        # get_multiplier_prefix` in this same function makes the module-level
        # binding a local, so referring to the bare name here raises
        # UnboundLocalError before that import executes.
        from collections import Counter as _Counter

        from ..assembly.naming_utils import (
            _wrap_n_substituent as _wrap_n,
        )
        from ..assembly.naming_utils import (
            get_multiplier_prefix as _gmp,
        )
        _n_parts = []
        for _nm, _ct in sorted(_Counter(amine_n_substituents).items(),
                               key=lambda kv: alpha_sort_key(kv[0])):
            if _nm in _merged_n_counts:
                continue
            from ..assembly.naming_utils import multiplied_component as _mc
            from ..assembly.naming_utils import enclose_if_compound as _enc_n
            _n_parts.append(((alpha_sort_key(_nm), 0),
                             f"{','.join(['N'] * _ct)}-"
                             f"{_mc(_ct, _nm, _wrap_n(_enc_n(_nm)))}"))
        # (the Blue Book, "Simple prefixes... are arranged
        # alphabetically") and (:3477): the italic-N prefixes are cited in
        # the one alphanumerical series with the ring prefixes, not in front of it;
        # for one name the italic N comes first,:3195, "Italic capital
        #... letter locants are lower than... numerals").
        prefixes = [p for _k, p in sorted(_n_parts + _keyed_prefixes,
                                          key=lambda kp: kp[0])]

    prefix_part = _polyamide_prefixes(mol, substituents, atom_to_locant, prefix_substituent_groups,  # 'N2,N6-dimethyl'
                                      bool(stereo_descriptors)) or _join_pah_prefixes(prefixes)

    # Handle suffix-type functional groups
    if suffix_groups:
        # Pick the highest-priority suffix: carboxylic acid > S-oxoacid >
        # amide > nitrile > aldehyde...).
        _SUFFIX_PRIORITY = [
            'carboxylic acid', 'sulfonic acid', 'sulfinic acid', 'carboxamide', 'sulfonamide', 'carbonitrile',
            'carbaldehyde',
            # Phase C Task 10: `-ol` sits between the aldehyde and the amine in the
            # seniority order.
            #
            # ⚠ CORRECTED BY MUTATION TESTING. An earlier version of this comment claimed
            # "its absence from this list is why a ring hydroxy was never expressible as a
            # suffix". That is FALSE: deleting this entry breaks no end-to-end test. What
            # made `-ol` expressible is the hydroxy->ol PROMOTION above; and because that
            # promotion is guarded by `not suffix_groups`, a promoted `ol` is always the
            # ONLY key in `suffix_groups`, so the `next(iter(...))` fallback below selects
            # it whether or not it appears here.
            #
            # The entry is nonetheless KEPT, as a correctness guard for a state that is
            # currently unreachable but one change away: if a hydroxy ever arrives already
            # flagged `is_suffix` (today `get_polycyclic_substituents` returns it with
            # `is_suffix` unset — measured), `suffix_groups` could hold `ol` alongside a
            # senior suffix, and the fallback would then be free to pick `ol` over a
            # carboxylic acid. Ordering is asserted directly by
            # test_retained_name_pin_status.py::TestSuffixPriorityOrder, because no
            # end-to-end test can reach it.
            'ol', 'thiol',
            'amine',  # Fix 2: amine is the lowest suffix; only chosen when
                      # promoted (i.e. no senior suffix present).
        ]
        chosen_suffix = None
        chosen_locants = []
        for suf in _SUFFIX_PRIORITY:
            if suf in suffix_groups:
                chosen_suffix = suf
                chosen_locants = suffix_groups[suf]
                break
        if not chosen_suffix:
            # Fallback: pick first
            chosen_suffix = next(iter(suffix_groups))
            chosen_locants = suffix_groups[chosen_suffix]

        # Build suffix with locant(s)
        count = len(chosen_locants)
        multiplier = get_suffix_multiplier_prefix(count, chosen_suffix) if count > 1 else ""
        locant_str = render_locants(chosen_locants)

        # Assemble: prefix-part + parent-locant-suffix
        # e.g., "naphthalene-2-carboxylic acid", "3-chloronaphthalene-2-carbaldehyde"
        suffix_part = f"-{locant_str}-{_join_multiplied_suffix(multiplier, chosen_suffix)}"   # 'tetrol' (c))

        # Any remaining suffix groups become prefixes (carboxy, formyl, etc.)
        _SUFFIX_TO_PREFIX = {
            'carboxylic acid': 'carboxy',
            'carbaldehyde': 'formyl',
            'carboxamide': 'carbamoyl',
            'carbonitrile': 'cyano',
            'amine': 'amino',  # Fix 2: demote cleanly if a senior suffix coexists
            'ol': 'hydroxy', 'thiol': 'sulfanyl',   # Task 10: demote cleanly if a senior suffix coexists
        }
        for suf_name, suf_locants in suffix_groups.items():
            if suf_name == chosen_suffix:
                continue
            prefix_name = _SUFFIX_TO_PREFIX.get(suf_name, suf_name)
            prefix_str = format_substituent_prefix(prefix_name, sorted(suf_locants), len(suf_locants))
            prefixes.append(prefix_str)
            prefix_part = _join_pah_prefixes(sorted(prefixes, key=lambda s: alpha_sort_key(s.lstrip('0123456789,-'))))

        # (Wave-2 completion): the indicated hydrogen attaches
        # to the parent stem, after any substituent prefixes -- 9H-fluorene-
        # 9-carboxylic acid / 9-methyl-9H-fluorene. The bare-parent early
        # return cites it too ('9H-fluorene').
        _ih = POLYCYCLIC_DATA.get(pah_name, {}).get('indicated_h')
        _stem = f"{_ih}-{pah_name}" if _ih else pah_name
        # (a): elide the parent stem's terminal 'e' before a suffix that
        # begins with a vowel. The suffix as written is '-<locant>-<mult><suffix>',
        # so the decisive letter is the first of (multiplier + chosen_suffix):
        # 'amine' (vowel) -> anthracene -> 'anthracen-2-amine'; 'diamine'/'carboxylic
        # acid'/'carbaldehyde' (consonant) -> keep the 'e' (naphthalene-2,6-diamine,
        # anthracene-2-carboxylic acid). Byte-identical for all pre-Fix-2 suffixes.
        _suffix_head = f"{multiplier}{chosen_suffix}"[:1].lower()
        if _stem.endswith('e') and _suffix_head in 'aeiouy':
            _stem = _stem[:-1]
        # A locant (digit) starting the parent stem must be set off from a
        # letter-ending substituent prefix by a hyphen: '9-methyl-9H-
        # fluorene', '2-methyl-9,10-dihydroanthracene', '1-methyl-12,19:13,18-
        # di(metheno)dinaphtho[...]pentaphene'. _ih stems always start with the
        # indicated-H digit, so this generalizes (and fixes) the prior _ih-only
        # guard for any digit-initial parent name.
        _sep = '-' if (prefix_part and not prefix_part.endswith('-')
                       and _stem[:1].isdigit()) else ''
        name = f"{prefix_part}{_sep}{_stem}{suffix_part}"
        return f"{stereo_prefix}{name}" if stereo_prefix else name

    # Build final name (prefix-only, no suffix FGs)
    _ih = POLYCYCLIC_DATA.get(pah_name, {}).get('indicated_h')
    _stem = f"{_ih}-{pah_name}" if _ih else pah_name
    #: hyphen sets a digit-initial parent stem off from a letter-ending
    # substituent prefix (same rule as the suffix branch above); _ih stems begin
    # with the indicated-H digit so this subsumes the prior _ih-only guard.
    _sep = '-' if (prefix_part and not prefix_part.endswith('-')
                   and _stem[:1].isdigit()) else ''
    name = f"{prefix_part}{_sep}{_stem}"
    return f"{stereo_prefix}{name}" if stereo_prefix else name


def _join_pah_prefixes(prefixes: List[str]) -> str:
    """
    Join PAH substituent prefixes with proper hyphenation.

    Args:
        prefixes: List of formatted prefix strings

    Returns:
        Joined prefix string
    """
    if not prefixes:
        return ""

    if len(prefixes) == 1:
        return prefixes[0]

    from ..assembly.naming_utils import starts_with_locant

    result = prefixes[0]
    for i in range(1, len(prefixes)):
        current = prefixes[i]

        # (a)/(b) (the Blue Book,:6944): a hyphen separates a
        # locant from the preceding prefix, whether that prefix ends in a letter
        # or in an enclosing mark, and whether the locant is a numeral or an
        # italic letter ('...-2-yl)-9-phenyl', '...-1-yl)-N-phenyl').
        if result and current and result[-1] != "-" and (
                starts_with_locant(current)
                or (result[-1].isalpha() and current[0].isdigit())):
            result += "-"

        result += current

    return result


def name_polycyclic(mol) -> Optional[str]:
    """
    Generate IUPAC name for a polycyclic aromatic hydrocarbon.

    Main entry point for PAH naming. Handles:
    1. Fully aromatic PAHs (naphthalene, anthracene, etc.)
    2. Substituted PAHs (2-methylnaphthalene)
    3. Partially saturated PAHs (tetrahydronaphthalene)

    The routing order is:
    1. Check for partially saturated carbocycles (tetrahydronaphthalene, etc.)
    2. Check for fully aromatic PAHs
    3. Return None if not a recognized PAH

    Args:
        mol: RDKit Mol object

    Returns:
        IUPAC name string if PAH identified, None otherwise

    Examples:
        >>> from rdkit import Chem
        >>> mol = Chem.MolFromSmiles('c1ccc2ccccc2c1')
        >>> name_polycyclic(mol)
        'naphthalene'
        >>> mol = Chem.MolFromSmiles('Cc1ccc2ccccc2c1')
        >>> name_polycyclic(mol)
        '2-methylnaphthalene'
        >>> mol = Chem.MolFromSmiles('c1cc2ccc3cccc4ccc(c1)c2c34') # pyrene
        >>> name_polycyclic(mol)
        'pyrene'
        >>> mol = Chem.MolFromSmiles('c1ccc2c(c1)CCCC2') # tetrahydronaphthalene
        >>> name_polycyclic(mol)
        '1,2,3,4-tetrahydronaphthalene'
    """
    # Check for partially saturated carbocycles FIRST
    partial_sat_name = name_partially_saturated_carbocycle(mol)
    if partial_sat_name:
        return partial_sat_name

    # Then check fully aromatic PAHs
    pah_name = identify_polycyclic(mol)
    if not pah_name:
        return None

    substituents = get_polycyclic_substituents(mol, pah_name)
    return name_substituted_polycyclic(mol, pah_name, substituents)


def name_partially_saturated_carbocycle(mol) -> Optional[str]:
    """
    Generate IUPAC name for a partially saturated carbocyclic fused system.

    Thin wrapper over:func:`name_partially_saturated_carbocycle_with_locants`
    that discards the numbering. Prefer the sibling whenever the caller has to
    place its own locants — re-deriving a second numbering for the same name is
    a defect class, not an implementation detail (see that function's
    docstring).

    Handles compounds like tetrahydronaphthalene, dihydroanthracene, etc.
    These are PAH systems with some ring atoms saturated (sp3).

    IUPAC 2013 format: [locants]-[prefix][parent]
    Example: 1,2,3,4-tetrahydronaphthalene

    Args:
        mol: RDKit Mol object

    Returns:
        IUPAC name string if partially saturated carbocycle detected,
        None otherwise.

    Examples:
        >>> mol = Chem.MolFromSmiles('c1ccc2c(c1)CCCC2')
        >>> name_partially_saturated_carbocycle(mol)
        '1,2,3,4-tetrahydronaphthalene'
    """
    result = name_partially_saturated_carbocycle_with_locants(mol)
    return result[0] if result is not None else None


class PartialSatName(NamedTuple):
    """What the partially-saturated fused-carbocycle producer publishes.

    ``name`` alone is not enough to decorate: a consumer that adds substituent
    prefixes needs the numbering the name was spelled from AND the set of atoms
    the name already spells. Withholding either one produced a wrong name --
    the first gave `1-methyl-` for a 2-substituted tetralin, the second gave
    `6-methyl-6-methyl-...`. Both were caught by, i.e. both cost a
    correct name rather than shipping a wrong one.
    """
    name: str
    #: ORIGINAL atom idx -> IUPAC ring locant, incl. ``'4a'``/``'8a'``.
    atom_to_locant: Dict[int, Any]
    #: Off-ring atoms ``name`` already accounts for (aromatic-ring substituent
    #: prefixes it built itself + the exocyclic atoms of its PCG suffix).
    spelled_offring_atoms: Set[int]


def name_partially_saturated_carbocycle_with_locants(
    mol,
) -> Optional[PartialSatName]:
    """The partially-saturated fused-carbocycle name TOGETHER WITH the
    ``atom_to_locant`` map it was spelled from and the off-ring atoms it
    already spells.

    The map is the one:func:`detect_carbocyclic_partial_saturation` chose (ORIGINAL
    atom idx -> IUPAC ring locant, including the lettered fusion locants ``'4a'``
    / ``'8a'``), never a re-derivation. A consumer that has to place its own
    substituent or suffix locants MUST inherit this map: the hydro locants, the
    stereodescriptors, the PCG suffix and any downstream substituent prefix all
    have to agree on one numbering, and two independently-derived numberings for
    one name spell a different molecule. This mirrors the standing contract
    stated verbatim in ``vonbaeyer_universal.RingAnalysis.atom_to_locant`` and
    ``terminal_ring.TerminalRingName.numbering``.

    Args:
        mol: RDKit Mol object

    Returns:
        A:class:`PartialSatName`, or ``None`` when this is not a partially
        saturated fused carbocycle this path can name correctly (fail closed).

    Examples:
        >>> mol = Chem.MolFromSmiles('c1ccc2c(c1)CCCC2')
        >>> name_partially_saturated_carbocycle_with_locants(mol).name
        '1,2,3,4-tetrahydronaphthalene'
    """
    from .partial_saturation import (
        detect_carbocyclic_partial_saturation,
    )

    if mol is None:
        return None

    # Get all ring atoms
    ri = mol.GetRingInfo()
    ring_atoms = set()
    for ring in ri.AtomRings():
        ring_atoms.update(ring)

    if len(ring_atoms) < 9:  # Need at least 9 atoms for fused bicyclic
        return None

    # Detect partial saturation
    sat_info = detect_carbocyclic_partial_saturation(mol, ring_atoms)
    if sat_info is None:
        return None
    # (the Blue Book): a functional suffix represents "the principal characteristic group"; this path writes only the
    # `_PARTIAL_SAT_PCG_SUFFIX` kinds, so with none found it may not cite a senior group as a prefix
    # ('6-(chlorosulfonyl)-1,2,3,4-tetrahydronaphthalene' for 5,6,7,8-tetrahydronaphthalene-2-sulfonyl chloride).
    if not sat_info.get('pcg_kind') and _principal_group_of(mol) is not None:
        return None

    # Atom-conservation veto (R12,: this path names aromatic-ring
    # substituents itself and relies on enrichment for NON-fusion sp3-ring
    # substituents, but NEITHER can place a substituent on a ring-FUSION atom.
    # A fusion atom bearing an off-ring heavy neighbour (e.g. the two 4a,8a-OH of
    # naphthalene-4a,8a-diol, or a 4a-methyl) would therefore be silently dropped,
    # naming a different molecule. Gated, catches it; gate-off (no Java)
    # it would ship the atom-dropped name. Fail closed at the source. (General:
    # any fusion-atom substituent declines, not a diol special-case.)
    ri = mol.GetRingInfo()
    for idx in ring_atoms:
        if ri.NumAtomRings(idx) < 2:
            continue  # not a ring-fusion atom
        for nb in mol.GetAtomWithIdx(idx).GetNeighbors():
            if nb.GetIdx() not in ring_atoms and nb.GetAtomicNum() > 1:
                return None

    # Build the name from -- and return it alongside -- the ONE numbering
    # `detect_carbocyclic_partial_saturation` chose, plus the off-ring atoms the
    # assembler reports having spelled.
    spelled: Set[int] = set()
    name = _assemble_partially_saturated_carbocycle_name(
        mol, sat_info, spelled_out=spelled,
    )
    if not name:
        return None
    return PartialSatName(name, sat_info.get('atom_to_locant') or {}, spelled)


def _principal_group_of(mol) -> Optional[str]:
    """The principal characteristic group of ``mol`` as the polyfunctional producer perceives it, or None."""
    from ..perception.functional_groups import detect_functional_groups
    from .polyfunctional import get_principal_group
    found = get_principal_group(mol, detect_functional_groups(mol))
    return found[0] if isinstance(found, tuple) else found


def _assemble_partially_saturated_carbocycle_name(
    mol,
    saturation_info: Dict[str, Any],
    spelled_out: Optional[Set[int]] = None,
) -> str:
    """
    Assemble IUPAC name for partially saturated carbocyclic system.

    Format: [stereo][locants]-[prefix][parent]
    Example: (1R)-1,2,3,4-tetrahydronaphthalene

    Args:
        mol: RDKit Mol object
        saturation_info: Dict from detect_carbocyclic_partial_saturation
        spelled_out: Optional set, FILLED with every off-ring atom this name
            already accounts for — the aromatic-ring substituent prefixes it
            builds itself plus the exocyclic atoms of the principal-
            characteristic-group suffix. A decorator that enriches this name
            must exclude them; nothing else can know the set, because this
            function is the only thing that decides which substituents it
            spells and which it leaves to the composer.

    Returns:
        Complete IUPAC name
    """
    from ..perception.stereo import assign_stereochemistry
    from .partial_saturation import format_saturation_prefix, get_saturation_locants
    from .stereochemistry import collect_stereodescriptors, format_stereodescriptor_string

    parent_name = saturation_info['parent_name']
    prefix = saturation_info['prefix']
    saturated_indices = saturation_info['saturated_indices']
    atom_to_locant = saturation_info.get('atom_to_locant', {})
    is_perhydro = saturation_info['is_perhydro']

    # Collect stereodescriptors using the ring system's locant mapping (idempotent guard)
    assign_stereochemistry(mol)
    stereo_descriptors = collect_stereodescriptors(mol, atom_to_locant) if atom_to_locant else []
    stereo_prefix = format_stereodescriptor_string(stereo_descriptors) if stereo_descriptors else ""

    # Get locants for saturated positions
    from ..assembly.locant_omission import scope_cites_hydro_locants
    if is_perhydro and not scope_cites_hydro_locants():
        # Fully saturated: cite the COUNT-form prefix with NO per-position hydro
        # locants -> `decahydronaphthalene`. NOT the literal 'perhydro': the
        # string `perhydro` occurs **0 times** in the Blue Book while
        # `decahydronaphthalene` occurs 6, so `perhydronaphthalene` is a
        # general-nomenclature form and must not ship on the PIN path.
        # `ring_substituents.py:1265` already takes exactly this decision for
        # the SUBSTITUENT form (`decahydronaphthalen-2-yl`); this is the same
        # rule applied to the parent. Fail closed on a non-standard count.
        from .partial_saturation import get_saturation_prefix
        formatted_prefix = get_saturation_prefix(
            saturation_info.get('hydrogen_count', len(saturated_indices))
        )
        if not formatted_prefix:
            return None
    else:
        locants = get_saturation_locants(mol, saturated_indices, atom_to_locant)
        if is_perhydro:     # the isotopic scope that cites the hydro locants
            from .partial_saturation import get_saturation_prefix
            prefix = get_saturation_prefix(saturation_info.get('hydrogen_count', len(saturated_indices)))
            if not prefix:
                return None
        formatted_prefix = format_saturation_prefix(prefix, locants)

    # The ring principal-characteristic-group suffix at its lowest locants.
    # (the Blue Book), on the PIN `5,8-dioxo-5,6,7,8-tetrahydro-
    # naphthalene-2-carboxylic acid`: "detachable but nonalphabetized hydro
    # prefixes do not have precedence over the principal characteristic group
    # for low numbering, but has precedence over other detachable prefixes."
    # The numbering primitive already honoured that when it built
    # `atom_to_locant`, so the suffix is spelled straight off THAT map — the
    # kind and the ring atoms are inherited too, never recomputed here.
    #
    # The suffix's exocyclic atoms must be EXCLUDED from the detachable-prefix
    # discovery below (otherwise they are mis-flagged un-nameable prefixes and
    # the whole candidate declines). Scoped to the ring-COOH and
    # ring-OH PCGs + named-carbocycle-table parents; fail closed
    # otherwise.
    from .partial_saturation import (
        _PARTIAL_SAT_PCG_SUFFIX,
        _elide_terminal_e,
        _locant_display,
        _locant_key,
        _partial_sat_pcg_exocyclic_atoms,
    )
    ring_set = set(atom_to_locant)
    pcg_kind = saturation_info.get('pcg_kind')
    pcg_ring_atoms = set(saturation_info.get('pcg_ring_atoms') or ())
    pcg_suffix = ""
    pcg_exclude: Set[int] = set()
    if pcg_kind and pcg_ring_atoms:
        pcg_locants: List[Any] = []
        for rc in sorted(pcg_ring_atoms):
            loc = atom_to_locant.get(rc)
            if loc is None:
                return None
            pcg_locants.append(loc)
        pcg_exclude = _partial_sat_pcg_exocyclic_atoms(
            mol, ring_set, pcg_kind, pcg_ring_atoms
        )
        if not pcg_exclude:
            return None  # suffix atoms not found -> never spell a bare parent
        pcg_locants.sort(key=_locant_key)
        _mult = multiplier_table(4, one='').get(len(pcg_locants))
        if _mult is None:
            return None  # too many suffix groups for this scoped path
        _stem, _elides = _PARTIAL_SAT_PCG_SUFFIX[pcg_kind]
        _loc_str = render_locants(_locant_display(l) for l in pcg_locants)
        pcg_suffix = f"-{_loc_str}-{_join_multiplied_suffix(_mult, _stem)}"
        # (a): elide the parent's terminal 'e' before a vowel-initial
        # suffix. A multiplying prefix ('di', 'tri', 'tetra') is
        # consonant-initial, so it keeps the 'e' -- `naphthalen-2-ol` but
        # `naphthalene-1,3-diol`.
        if _elides and not _mult:
            parent_name = _elide_terminal_e(parent_name)

    #: the detachable substituent prefixes of the whole fused ring
    # system, cited (alphanumerically) BEFORE the nonalphabetised 'hydro'
    # prefix. ALL of them are built here, aromatic ring and saturated ring
    # alike, by ONE formatter: makes multiplicity a property of the
    # substituent NAME, so a methyl on each ring is one group of two
    # (`2,6-dimethyl-`), which two formatters splitting the set by ring can
    # never produce. This also leaves exactly one numbering in play.
    #
    # Fail-closed: if any off-ring substituent cannot be named, decline rather
    # than drop it.
    _sub_spelled: Set[int] = set()
    sub_prefix = _partial_sat_substituent_prefix(
        mol, atom_to_locant, exclude_atoms=pcg_exclude,
        spelled_out=_sub_spelled,
    )
    _remaining = _offring_substituent_atoms(
        mol, atom_to_locant
    ) - pcg_exclude
    if sub_prefix is None and _remaining:
        return None  # ring substituent present but not nameable

    if spelled_out is not None:
        spelled_out |= pcg_exclude
        spelled_out |= _sub_spelled

    # Assemble final name. (L2): the hyphen between the substituent
    # prefixes and the hydro prefix is required only when the hydro prefix leads
    # with a LOCANT (`2,6-dimethyl-1,2,3,4-tetrahydronaphthalene`, cf. the PIN
    # `5,6,7,8-tetrabromo-1,2,3,4-tetrahydronaphthalene`, the Blue Book)
    # and must be absent when it does not (`2,3-dimethyldecahydronaphthalene`).
    # Route it through the shared primitive instead of concatenating, which
    # emitted the spurious `2,3-dimethyl-decahydronaphthalene`.
    from ..assembly.composition_primitives import _join_prefix_to_name
    stem = f"{formatted_prefix}{parent_name}{pcg_suffix}"
    name = _join_prefix_to_name((sub_prefix or '').rstrip('-'), stem)
    if not pcg_suffix and _principal_group_has_suffix_form(mol):
        # Suite fix j6: this scoped path spells only the ring -COOH / -OH
        # suffixes. With another suffix-capable principal characteristic group
        # (amide, nitrile, aldehyde, ketone, amine,...) it cites that group as
        # a prefix ('2-carbamoyl-1,2,3,4-tetrahydronaphthalene', '2-cyano-...')
        # -- valid and round-trip verified, but the PIN cites it as the suffix
        #,; '...-2-carboxamide'). Record it non-PIN: the same
        # name ships below pin_verified (honest demotion, no breadth change).
        from ..metrics.provenance import record_non_pin_fragment
        record_non_pin_fragment(name)
    return f"{stereo_prefix}{name}" if stereo_prefix else name


def _principal_group_has_suffix_form(mol) -> bool:
    """True when the molecule's principal characteristic group has a suffix
    form (``SUFFIX_FORMS``); fails closed (True) when perception fails."""
    try:
        from ..perception.functional_groups import detect_functional_groups
        from .seniority import SUFFIX_FORMS, get_principal_group
        pg, _ = get_principal_group(mol, detect_functional_groups(mol))
    except Exception:
        return True
    return bool(pg) and bool(SUFFIX_FORMS.get(pg))


def _offring_substituent_atoms(
    mol, atom_to_locant: Dict[int, Any], only_atoms: Optional[Set[int]] = None
) -> Set[int]:
    """The off-ring heavy neighbour atoms of ring atoms (restricted to
    ``only_atoms`` when given). Used to detect substituents that WOULD be
    dropped."""
    ring_set = set(atom_to_locant)
    scope = (ring_set & only_atoms) if only_atoms is not None else ring_set
    out: Set[int] = set()
    for idx in scope:
        for n in mol.GetAtomWithIdx(idx).GetNeighbors():
            if n.GetIdx() not in ring_set:
                out.add(n.GetIdx())
    return out


def _nitro_group_atoms(mol, n_idx: int, ring_idx: int) -> Optional[Set[int]]:
    """{N, O, O} when atom ``n_idx`` is an –NO2 group on ring atom ``ring_idx`` (drawn
    charge-separated, N+(=O)O-, or as N(=O)=O), else None.

    Both oxygens are terminal and carry no hydrogen and no radical, so with the net charge
    0 the group is one N=O and one N–O(-) (or two N=O); -N(OH)2 and -N(O*)2, which have
    the same atoms, are not read as nitro. A labelled atom is not read either: 'nitro'
    carries no isotope descriptor. Those groups go on to the fragment namer."""
    n = mol.GetAtomWithIdx(n_idx)
    if (n.GetSymbol() != 'N' or n.GetDegree() != 3 or n.GetTotalNumHs() != 0
            or n.GetNumRadicalElectrons() != 0 or n.GetIsotope() != 0):
        return None
    oxygens = [nb for nb in n.GetNeighbors() if nb.GetIdx() != ring_idx]
    if len(oxygens) != 2 or any(
            o.GetSymbol() != 'O' or o.GetDegree() != 1 or o.GetTotalNumHs() != 0
            or o.GetNumRadicalElectrons() != 0 or o.GetIsotope() != 0
            for o in oxygens):
        return None
    charge = n.GetFormalCharge() + sum(o.GetFormalCharge() for o in oxygens)
    if charge != 0 or n.GetFormalCharge() not in (0, 1):
        return None
    return {n_idx} | {o.GetIdx() for o in oxygens}


def exocyclic_substituent_name(mol, sub_atoms, attach_idx, ring_atoms) -> Optional[str]:
    """The prefix of the substituent that hangs on a ring system by ``attach_idx`` (its atoms
    ``sub_atoms``), or None. A substituted amino group with no ring in it (N-attached, more than one
    heavy neighbour) is spelled by the enumerator's namer: the fragment namer reads such a fragment as
    a carbon chain and writes 'aminomethyl' for 'methylamino' and 'amino-N-methylmethyl' for
    'dimethylamino' amines as prefixes, enclosing: '(dimethylamino)',
    'ethyl(methyl)amino'; the guanidine is 'carbamimidoylamino',, the Blue Book).
    An N-aryl fragment ('4-chloroanilino') keeps the fragment namer, which spells it right (the
    enumerator's best-effort spelling is '[(4-chlorophenyl)amino]'), and so does a nitrogen with a
    heteroatom neighbour: the enumerator reads N(OH)2 as 'nitro' (another molecule)."""
    from ..assembly.substituent_naming import name_substituent_fragment
    atom = mol.GetAtomWithIdx(attach_idx)
    if (atom.GetSymbol() == 'N' and atom.GetDegree() > 1 and not atom.GetFormalCharge()
            and all(n.GetAtomicNum() == 6 for n in atom.GetNeighbors() if n.GetIdx() in sub_atoms)
            and not any(mol.GetAtomWithIdx(a).IsInRing() for a in sub_atoms)):
        from ..assembly.substituent_enumerator import name_substituent
        from ..errors import is_refusal_sentinel
        name = name_substituent(mol, sub_atoms, attach_idx, allow_mancude=False)
        if name and not is_refusal_sentinel(name):
            return name
    got = name_substituent_fragment(mol, sub_atoms, attach_idx, ring_atoms)
    if got is None:
        got = _acyl_prefix_on_ring(mol, sub_atoms, attach_idx, ring_atoms)
    return got


def _acyl_prefix_on_ring(mol, sub_atoms, attach_idx, ring_atoms) -> Optional[str]:
    """The acyl prefix of a substituent -CO-R on a ring atom, named from its acid, when the fragment namer
    gives none (on a ring nitrogen it spells no acyl group whose R holds a ring: 'benzoyl',
    '4-fluorobenzoyl', 'oxolane-2-carbonyl'). CARBONYL GROUPS AS PREFIXES (the Blue Book,:29451):
    "carbonyl groups in position 1 of a side chain, i.e., -CO-R, are described by the appropriate acyl group
    name (see for names of acyl groups)"; ``acyl_prefix_from_branch`` names the acid (OPSIN-verified) and
    converts it ('benzoic acid' -> 'benzoyl'). Returned bare, as the fragment namer returns its names: the
    prefix assembler adds the enclosing marks, and two identical groups then multiply ('di(furan-2-carbonyl)',
    the Blue Book)."""
    atom = mol.GetAtomWithIdx(attach_idx)
    if atom.GetAtomicNum() != 6 or atom.IsInRing():
        return None
    ring = set(ring_atoms)
    parent = [nb.GetIdx() for nb in atom.GetNeighbors() if nb.GetIdx() in ring]
    if len(parent) != 1:
        return None
    from ..assembly.substituent_naming import acyl_prefix_from_branch
    return acyl_prefix_from_branch(mol, attach_idx, parent[0], set(sub_atoms)) or None


#: the one-atom ylidene substituents on a ring atom and their prefixes. "Ketones" (the Blue Book):
#: "The prefix 'oxo'... is used to denote carbonyl groups" when a group of higher seniority takes the suffix
#: ('9,10-dioxo-9,10-dihydroanthracene-2-carboxylic acid (PIN)',:29471); (:29504)
#: 'sulfanylidene' for =S ('3-amino-2-sulfanylidene-1,3-thiazolidin-4-one (PIN)',:26312); ****
#: (:26540) "The prefix 'imino' for =NH is used in presence of characteristic groups having seniority over
#: imines" ('4-iminonaphthalen-1(4H)-one (PIN)',:24870).
_YLIDENE_PREFIX = {"O": "oxo", "S": "sulfanylidene", "N": "imino"}


def ring_ylidene_prefix(mol, atom_idx: int, ring_idx: int) -> Optional[str]:
    """'oxo', 'sulfanylidene' or 'imino' when atom ``atom_idx`` is a bare =O, =S or =NH on
    ring atom ``ring_idx``, else None (a charged, labelled, radical or substituted atom is
    left to the fragment namer)."""
    atom = mol.GetAtomWithIdx(atom_idx)
    prefix = _YLIDENE_PREFIX.get(atom.GetSymbol())
    bond = mol.GetBondBetweenAtoms(atom_idx, ring_idx)
    if (prefix is None or bond is None or bond.GetBondType() != Chem.BondType.DOUBLE
            or atom.GetDegree() != 1 or atom.GetFormalCharge() or atom.GetNumRadicalElectrons()
            or atom.GetIsotope() or atom.GetTotalNumHs() != (1 if prefix == "imino" else 0)):
        return None
    return prefix


#: the bare monovalent groups a ring system that is itself a substituent cites as prefixes: no characteristic
#: group of it is a suffix, the free valence is. "General methodology for naming substituent groups"
#: (the Blue Book); '(2-hydroxyphenyl)', '2-aminocyclohexyl'. (symbol -> (prefix, hydrogens))
_BARE_TERMINAL_PREFIX = {"O": ("hydroxy", 1), "S": ("sulfanyl", 1), "N": ("amino", 2)}


def bare_terminal_prefix(mol, atom_idx: int, ring_idx: int) -> Optional[str]:
    """'hydroxy', 'sulfanyl' or 'amino' when atom ``atom_idx`` is a bare -OH, -SH or -NH2 on ring atom
    ``ring_idx``, else None. The fragment namer withholds these three when the molecule's principal group is of
    their class (its caller would cite the suffix), which a ring that is a substituent never does."""
    atom = mol.GetAtomWithIdx(atom_idx)
    spec = _BARE_TERMINAL_PREFIX.get(atom.GetSymbol())
    bond = mol.GetBondBetweenAtoms(atom_idx, ring_idx)
    if (spec is None or bond is None or bond.GetBondType() != Chem.BondType.SINGLE or atom.GetDegree() != 1
            or atom.GetFormalCharge() or atom.GetNumRadicalElectrons() or atom.GetIsotope()
            or atom.GetTotalNumHs() != spec[1]):
        return None
    return spec[0]


def hydroperoxy_atoms(mol, atom_idx: int, ring_idx: int) -> Optional[Set[int]]:
    """``{atom_idx, other O}`` when atom ``atom_idx`` is the ring-bonded O of a -O-OH group on ring atom ``ring_idx``,
    else None. ## **** Hydroperoxides (the Blue Book): "The prefix 'hydroperoxy' is formed by concatenation to describe the
    group -OOH as a substituent in the presence of a characteristic group having priority for citation as a suffix.
    Method (1) leads to preferred IUPAC names"; the fragment namer's 'dioxidanyl' is no PIN vocabulary. The caller
    asks only where a group senior to the peroxol (class 18, Table 4.1:18189) takes the suffix."""
    atom = mol.GetAtomWithIdx(atom_idx)
    if (atom.GetSymbol() != 'O' or atom.GetDegree() != 2 or atom.GetFormalCharge() or atom.GetIsotope()
            or atom.GetNumRadicalElectrons()):
        return None
    other = [n for n in atom.GetNeighbors() if n.GetIdx() != ring_idx]
    if (len(other) != 1 or other[0].GetSymbol() != 'O' or other[0].GetDegree() != 1 or other[0].GetFormalCharge()
            or other[0].GetIsotope() or other[0].GetTotalNumHs() != 1
            or any(b.GetBondType() != Chem.BondType.SINGLE for b in atom.GetBonds())):
        return None
    return {atom_idx, other[0].GetIdx()}


def _partial_sat_substituent_prefix(
    mol, atom_to_locant: Dict[int, Any],
    exclude_atoms: Optional[Set[int]] = None,
    spelled_out: Optional[Set[int]] = None,
    omit_locants: bool = False,
    ylidene_prefixes: bool = False,
    bare_prefixes: bool = False,
    hydroperoxy_prefixes: bool = False,
) -> Optional[str]:
    """Build the alphanumerically-sorted detachable-substituent prefix string
    (with trailing hyphen) for EVERY substituent on a partially-saturated fused
    carbocycle, or None if there are none / any cannot be named (fail-closed).
     /.

    This used to skip the SATURATED (sp3) ring, leaving those substituents to
    the composer's enrichment pass. That split could not be made correct:
    multiplicity is a property of the substituent NAME, not of which ring atom
    carries it (**** ``:7038`` clause (b) ``:7067`` — "the basic
    numerical prefixes 'di', 'tri', 'tetra', etc. are used to indicate a
    multiplicity of:... simple substituent prefixes"), so a methyl on each ring
    is ONE group of two and must be cited ``2,6-dimethyl-``. Two independent
    prefix formatters, each holding half the set, can only ever concatenate
    (``2-methyl-6-methyl-``). One formatter over the whole ring system is the
    only construction that can obey, and it also removes the second
    numbering that the enrichment hand-off was deriving.

    ``exclude_atoms`` are off-ring atoms already accounted for elsewhere (e.g.
    the exocyclic atoms of a ring principal-characteristic-group suffix) and are
    skipped so they are not mis-named as prefixes.

    ``spelled_out``, when a set is passed, is FILLED with every off-ring atom
    this prefix string spells (whole fragments, not just the attachment
    neighbour), so a downstream decorator can exclude them instead of citing
    them twice. It is an out-parameter rather than a recomputation so there is
    exactly one answer to "what does this name already account for".

    ``omit_locants``: the caller has established that the one locant of the one prefix is
    omitted by (the Blue Book, 'chlorocoronene (PIN)':2947).

    ``ylidene_prefixes``: a bare =O, =S or =NH on a ring atom takes its prefix
    (``ring_ylidene_prefix``); off, the fragment namer is asked and declines such an atom.

    ``bare_prefixes``: the ring system is a substituent (a '-yl' prefix), so a bare -OH, -SH or -NH2 on it is
    the prefix 'hydroxy', 'sulfanyl' or 'amino' (``bare_terminal_prefix``).

    ``hydroperoxy_prefixes``: a group senior to the peroxol takes the suffix, so a -OOH on the ring is the prefix
    'hydroperoxy' (``hydroperoxy_atoms``)."""
    from ..assembly.naming_utils import alpha_sort_key_rs, format_substituent_prefix

    exclude = exclude_atoms or set()
    ring_set = set(atom_to_locant)
    from collections import defaultdict
    grouped: Dict[str, List[Any]] = defaultdict(list)
    spelled: Set[int] = set()
    found_any = False
    for idx in atom_to_locant:
        ring_atom = mol.GetAtomWithIdx(idx)
        for n in ring_atom.GetNeighbors():
            if n.GetIdx() in ring_set or n.GetIdx() in exclude:
                continue
            found_any = True
            # A bare halogen (single-atom substituent) — name_substituent_fragment
            # mis-names it ('hydrobromic acidyl'), so map it directly to its
            # detachable prefix.
            _HALO = {'F': 'fluoro', 'Cl': 'chloro', 'Br': 'bromo', 'I': 'iodo'}
            if n.GetSymbol() in _HALO and n.GetDegree() == 1:
                grouped[_HALO[n.GetSymbol()]].append(atom_to_locant[idx])
                spelled.add(n.GetIdx())
                continue
            # (the Blue Book): "Compounds containing the –NO2 or –NO group
            # are named by means of the prefixes 'nitro' and 'nitroso'". The substituent
            # fragment namer cannot name the charge-separated –N+(=O)O– group.
            _nitro = _nitro_group_atoms(mol, n.GetIdx(), idx)
            if _nitro is not None:
                grouped['nitro'].append(atom_to_locant[idx])
                spelled.update(_nitro)
                continue
            if ylidene_prefixes:
                _ylidene = ring_ylidene_prefix(mol, n.GetIdx(), idx)
                if _ylidene is not None:
                    grouped[_ylidene].append(atom_to_locant[idx])
                    spelled.add(n.GetIdx())
                    continue
            _bare = bare_terminal_prefix(mol, n.GetIdx(), idx) if bare_prefixes else None
            if _bare is not None:
                grouped[_bare].append(atom_to_locant[idx])
                spelled.add(n.GetIdx())
                continue
            _hp = hydroperoxy_atoms(mol, n.GetIdx(), idx) if hydroperoxy_prefixes else None
            if _hp is not None:
                grouped['hydroperoxy'].append(atom_to_locant[idx])
                spelled.update(_hp)
                continue
            sub_atoms: List[int] = []
            seen = set(ring_set) | exclude
            stack = [n.GetIdx()]
            while stack:
                cur = stack.pop()
                if cur in seen:
                    continue
                seen.add(cur)
                sub_atoms.append(cur)
                for nn in mol.GetAtomWithIdx(cur).GetNeighbors():
                    if nn.GetIdx() not in seen:
                        stack.append(nn.GetIdx())
            sub_name = exocyclic_substituent_name(mol, sub_atoms, n.GetIdx(), list(ring_set))
            if not sub_name or ' ' in sub_name:
                return None  # un-nameable substituent -> fail closed
            grouped[sub_name].append(atom_to_locant[idx])
            spelled.update(sub_atoms)
    if not found_any:
        return None
    parts = []
    from .partial_saturation import _locant_key
    # R before S whatever the locants: names that tie in differ only in configuration,
    # the Blue Book;,:45465)
    for name in sorted(grouped.keys(), key=alpha_sort_key_rs):
        # (the Blue Book): a letter locant follows its bare number
        # (4 < 4a < 5), so '4a,5,8a-trimethyl', never '5,4a,8a-'.
        locs = sorted(grouped[name], key=_locant_key)
        parts.append(format_substituent_prefix(name, [] if omit_locants else locs, len(locs)))
    if not parts:
        return None
    from .benzene import _join_benzene_prefixes
    joined = _join_benzene_prefixes(parts)
    if spelled_out is not None:
        spelled_out.update(spelled)
    return joined if joined.endswith('-') else joined + '-'
