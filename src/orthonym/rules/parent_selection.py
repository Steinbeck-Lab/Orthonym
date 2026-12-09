"""
Parent selection logic for ring vs chain compounds (IUPAC).

This module implements the IUPAC 2013 rules for selecting between a ring
and a chain as the parent structure in organic compound naming.

Key rule: "The principal characteristic group cited as suffix
must be attached to the principal chain or ring system."

Key rule: "When the ring and the chain contain the same number
of skeletal atoms in the ring or chain, the ring system is always preferred
as the principal chain."

This means:
- If -COOH is on the chain, chain MUST be parent
- If -COOH is directly on the ring, ring MUST be parent
- For hydrocarbons (no FG), rings have seniority over chains
- When FG count is tied, cascade (chain length > multiple bonds) applied before ring default
- When multiple ring systems exist, the most senior one is the parent
"""

import logging
from dataclasses import dataclass
from typing import List, Optional, Set, Tuple

from rdkit import Chem

from .seniority import PG_ATTACHMENT_INDICES

# task 9: these suffixes decorate a SKELETAL atom of the
# parent — there is no exocyclic-carbon '-one' suffix (unlike the carbo-
# suffixes -carboxylic acid / -carbaldehyde / -carbonitrile, whose carbon
# is exocyclic by design). For these PGs, "on ring" means the suffix atom
# IS a ring atom; the bonded-to-ring relaxation is invalid and mis-parented
# every aryl ketone (O=CCc1cnc[nH]1 named bare 'benzene').
SKELETAL_SUFFIX_PGS = {
    "ketone",
    "thioketone",
    "selenoketone",
    "telluroketone",
    # Wave2 (/): the -ol/-thiol/-selenol/-tellurol/
    # -amine/-imine suffixes likewise decorate a skeletal atom — there is no
    # exocyclic-carbon form (no "-carbinol"). An exocyclic carbon bearing one
    # of these can never be expressed as a ring suffix, so "on ring" is
    # membership-only. Every entry here whose SMARTS leads with the
    # heteroatom REQUIRES a paired PG_ATTACHMENT_INDICES override pointing at
    # the locant-bearing carbon (seniority.py), else genuine ring suffixes
    # (4-methylcyclohexan-1-ol) go false-negative. imine already leads with C.
    "alcohol",
    "primary_alcohol",
    "secondary_alcohol",
    "tertiary_alcohol",
    "thiol",
    "selenol",
    "tellurol",
    "primary_amine",
    "secondary_amine",
    "tertiary_amine",
    "imine",
    # (the Blue Book), Table 6.1: '-SO-thioperoxol' (-S-OH), '-OS-thioperoxol'
    # (-O-SH) and 'dithioperoxol' (-S-SH) are 'peroxol' (-OOH) modified by functional replacement
    # the suffix is the chalcogen group, bonded straight to the skeletal atom, with no
    # exocyclic-carbon form. Their SMARTS lead with that carbon, so no PG_ATTACHMENT_INDICES entry is due.
    # Left out, the CH2 between a ring and the group was no host of the suffix, the ring was the parent and
    # the CH2 was dropped ('cyclopropane-1-SO-thioperoxol' for C1CC1CSO).
    "so_thioperoxol",
    "os_thioperoxol",
    "dithioperoxol",
    "diselenoperoxol",
    "ditelluroperoxol",
    # "Hydroperoxides": the suffix 'peroxol' for -OOH is 'ol' with one more oxygen: it
    # decorates a skeletal atom ('pyrrolidine-1-peroxol (PIN)', '1,2,3,4-tetrahydronaphthalene-1-peroxol
    # (PIN)'), with no exocyclic-carbon form. The SMARTS leads with the hydroxy oxygen, so
    # PG_ATTACHMENT_INDICES (seniority.py) points at the carbon. Left out, the CH2 between a ring and the group
    # was no host of the suffix, the ring was the parent and the CH2 was dropped ('cyclopropane-1-peroxol'
    # for C1CC1COO).
    "hydroperoxide",
}

# / the suffixes of the sulfonic and sulfinic acids and of their amides name the
# chalcogen's group, and the chalcogen is bonded straight to the skeletal carbon ('benzenesulfonic
# acid', 'methanesulfonamide'); there is no exocyclic-carbon form of them. A one-carbon chain whose
# carbon is bonded to the ring and to the sulfur ('phenylmethanesulfonic acid') therefore holds the
# suffix itself; the ring does not.
CHALCOGEN_SUFFIX_PGS = {
    "sulfonic_acid", "sulfinic_acid",
    "primary_sulfonamide", "secondary_sulfonamide", "tertiary_sulfonamide",
    "primary_sulfinamide", "secondary_sulfinamide", "tertiary_sulfinamide",
}

# a phase: the PGs whose characteristic heteroatom can carry MORE THAN ONE
# bearing carbon, and can therefore BRIDGE two parent candidates. These are the
# only subtypes for which the (heteroatom, bearing-C) normalisation in
# seniority._normalize_pcg_match loses information -- it keeps one carbon and
# discards the rest, tie-broken by atom index. Alcohols, primary amines and
# aromatic amines have exactly one bearing carbon, so they are excluded: nothing
# is lost for them and the membership loop already answers them.
BRIDGING_HETEROATOM_PGS = frozenset({
    "secondary_amine",
    "tertiary_amine",
})


def bridging_group_reaches(mol, principal_group, pg_atoms, atoms) -> bool:
    """True when the secondary/tertiary amine ``pg_atoms`` has its nitrogen bonded to a carbon of ``atoms``.

    "SENIORITY ORDER FOR PARENT STRUCTURES" (the Blue Book): "The senior parent structure
    has the maximum number of substituents corresponding to the principal characteristic group
    (suffix)". The amine nitrogen is one group, and it is a suffix of every parent candidate it is
    bonded to: of the chain through each of its carbons and of each ring it is bonded to
    ("Selection of the principal chain or senior ring system in secondary and
    tertiary amines"). The perceived match keeps ONE bearing carbon (``seniority._normalize_pcg_match``:
    the most heavy neighbours, then the lowest index), so a count that reads only that carbon
    gives 0 for a candidate through another carbon of the same nitrogen: 'CN(C)Cc1ccccc1' (the
    benzylic carbon kept; the methyl chain and the ring both read 0, the ring won the tie and the
    amine had no parent) and 'CC(C)(C)Nc1ccccc1' (the tert-butyl carbon kept; the chain read 1 and the
    ring 0, against "the ring is preferred"). The test asks the nitrogen, as
    :func:`is_principal_group_on_ring` always did for rings."""
    if principal_group not in BRIDGING_HETEROATOM_PGS or not pg_atoms:
        return False
    het = mol.GetAtomWithIdx(pg_atoms[0])
    return het.GetSymbol() == 'N' and any(
        nb.GetSymbol() == 'C' and nb.GetIdx() in atoms for nb in het.GetNeighbors())

logger = logging.getLogger(__name__)


def _pg_attachment_atoms(
    fg_name: Optional[str], pg_atoms: Tuple[int, ...]
) -> List[int]:
    """Return molecular atom indices that bear the IUPAC locant for ``fg_name``.

    Most FG SMARTS lead with the locant-bearing atom (e.g. the C of -COOH in
    ``[CX3](=O)[OX2H1]``). For those, this returns ``[pg_atoms[0]]``.

    Some FG SMARTS lead with a flanking atom; ``PG_ATTACHMENT_INDICES``
    overrides the SMARTS atom indices to use. The motivating case is
    ``disulfide`` (SMARTS ``[#6][SX2][SX2][#6]``): atom 0 is a flanking C,
    but IUPAC says the locant set uses the heteroatoms (S, S);
    ``PG_ATTACHMENT_INDICES["disulfide"] = [1, 2]`` restores correct
    behaviour. Downstream comparators take ``min(locants)`` over the
    returned atoms when the FG spans multiple positions.

    Args:
        fg_name: Functional group name from SENIORITY_ORDER. ``None`` is
                 treated as default (back-compat for callers that don't
                 thread the name through).
        pg_atoms: SMARTS-match tuple of molecular atom indices.

    Returns:
        List of molecular atom indices (always non-empty for a valid
        ``pg_atoms``). Order is the SMARTS-index order from the override.

    Source: fix; agent-5-regression-class.md root cause analysis.
    """
    if not pg_atoms:
        return []
    indices = PG_ATTACHMENT_INDICES.get(fg_name) if fg_name else None
    if indices is None:
        return [pg_atoms[0]]
    # Filter out any indices that exceed the SMARTS match length (defensive
    # against malformed SMARTS / future overrides). At minimum return atom 0
    # so the comparator never sees an empty locant set for a present PG.
    out = [pg_atoms[i] for i in indices if i < len(pg_atoms)]
    return out if out else [pg_atoms[0]]


def _build_ring_pos(ring_set: Set[int], ring_info: dict = None) -> dict:
    """Build atom-to-locant map using IUPAC ring numbering.

    Per / / a phase: uses actual IUPAC ring numbering
    when available, instead of sorted atom index positional proxy.

    a phase extension: accepts both int locants and ``(int, str)`` tuple
    locants (for fusion atoms like ``'4a' -> (4, 'a')``). When ANY tuple
    value is present, ALL int values are coerced to ``(n, '')`` tuples
    so the returned dict is homogeneous — this is REQUIRED because a
    caller that takes ``min(ring_pos[a], ring_pos[b])`` raises ``TypeError``
    on mixed int+tuple comparison in Python 3 (RESEARCH Risk 3).

    Priority:
    1. iupac_locants from ring_info (authoritative IUPAC numbering,
       either pure-int or homogeneously-coerced tuple)
    2. Fallback: sorted atom indices mapped to 1-indexed positions
       (correct for carbocyclic rings where any consistent numbering
        produces equivalent comparison results due to ring symmetry,
        preserved for back-compat with pre-147 callers per)

    Args:
        ring_set: Set of atom indices in the ring system
        ring_info: Optional dict with 'iupac_locants' key mapping
                   atom_idx -> locant. Value may be int or ``(int, str)``
                   tuple locant (for fusion atoms). Legacy string locants
                   (e.g. ``'3a'``) are filtered out and trigger sorted
                   fallback if coverage becomes incomplete. May contain
                   atoms outside ring_set; only ring atoms with int-
                   or tuple-typed locants are used.

    Returns:
        Dict mapping atom_idx -> locant. The dict is HOMOGENEOUS: either
        all int values or all ``(int, str)`` tuple values. Partial
        coverage falls through to sorted-int fallback (back-compat).

    Source: https://iupac.qmul.ac.uk/BlueBook/P4.html +
    Source: https://iupac.qmul.ac.uk/BlueBook/P1.html
    Source: a phase internal notes (tuple encoding), (back-compat),
            RESEARCH Risk 3 (min() hazard at site).
    """
    if ring_info and ring_info.get("iupac_locants"):
        iupac = ring_info["iupac_locants"]
        # Only include atoms that are in ring_set; accept int OR tuple
        # locants (a phase). Other types (e.g. legacy strings like '3a')
        # are filtered and may trigger the sorted fallback below.
        ring_pos = {}
        for atom_idx in ring_set:
            if atom_idx in iupac:
                locant = iupac[atom_idx]
                if isinstance(locant, (int, tuple)):
                    ring_pos[atom_idx] = locant
        # Use authoritative locants only when coverage is complete.
        if len(ring_pos) == len(ring_set):
            # a phase: enforce homogeneity invariant. If any tuple
            # locant is present, coerce all int values to (n, '') tuples
            # so downstream min()/sort() operations on ring_pos values
            # never TypeError on mixed int/tuple comparison.
            if any(isinstance(v, tuple) for v in ring_pos.values()):
                ring_pos = {
                    k: (v, '') if isinstance(v, int) else v
                    for k, v in ring_pos.items()
                }
            return ring_pos
        # Partial coverage -> sorted fallback (back-compat with pre-147
        # callers).

    # Fallback: sorted atom indices (correct for carbocyclic rings).
    ring_sorted = sorted(ring_set)
    return {atom_idx: i + 1 for i, atom_idx in enumerate(ring_sorted)}


@dataclass
class ParentSelectionResult:
    """Result of parent structure selection.

    Attributes:
        parent_type: 'ring' or 'chain'
        parent_atoms: Atom indices of the parent structure
        substituent_rings: Rings that become substituents (when chain is parent)
        reasoning: Explanation for debugging
        principal_ring_system: The senior ring system chosen by the single
            authoritative among-rings computation. Populated once by
            namer._classify (a phase chokepoint consolidation); the
            derived ``senior_ring_system`` / ``principal_ring`` feature fields
            are read from this one value. ``None`` until populated (e.g. pure
            acyclic, or before the post-pass runs).
    """
    parent_type: str  # 'ring' or 'chain'
    parent_atoms: List[int]
    substituent_rings: List[Tuple[int, ...]]  # Rings that become substituents
    reasoning: str  # For debugging
    # (a phase): one authoritative principal-ring-system computation.
    principal_ring_system: Optional[Tuple[int, ...]] = None
    # (offer-not-return, a project rule): the SIZE of the ranked
    # parent pool this result was chosen from. 1 for the pre-empt branches and a
    # single-candidate pool; >=2 when several ring/chain candidates competed.
    # Pure metadata — no naming logic reads it — surfaced so the best-effort
    # top-level namer can, ONLY when ``ranked[0]`` abstains, retry the junior
    # pool members (``_forced_parent_rank``) under an RT gate. ``ranked[0]`` and
    # every PIN-nameable molecule are byte-identical; this never reorders.
    parent_pool_size: int = 1


def is_principal_group_on_ring(
    mol,
    ring_atoms: Set[int],
    principal_group_atoms: List[tuple],
    principal_group: Optional[str] = None,
) -> bool:
    """
    Check if the principal functional group is directly attached to the ring.

    For carboxylic acid: the carbonyl carbon must be bonded to a ring atom.
    For alcohol: the carbon bearing -OH must be a ring atom.

    The key distinction is:
    - "on ring" = FG attachment point is bonded to a ring carbon
    - NOT just anywhere connected through chain to ring

    Args:
        mol: RDKit Mol object
        ring_atoms: Set of atom indices in the ring
        principal_group_atoms: List of tuples, each tuple is a SMARTS match
        principal_group: Optional FG name; when provided, attachment lookup
                         honours ``PG_ATTACHMENT_INDICES``.

    Returns:
        True if principal group is directly attached to ring
    """
    if not principal_group_atoms:
        return False

    ring_atoms_set = set(ring_atoms)

    for pg_atoms in principal_group_atoms:
        if not pg_atoms:
            continue

        # per-FG attachment indices instead of literal pg_atoms[0].
        # For most FGs returns [pg_atoms[0]]; for ``disulfide`` returns
        # the two S atoms so a ring-bound S-S is correctly recognised as
        # "on ring" via the heteroatoms, not a flanking carbon.
        for attachment_atom in _pg_attachment_atoms(principal_group, pg_atoms):
            # Self-check: attachment atom itself may be a ring atom
            if attachment_atom in ring_atoms_set:
                return True

            # task 9: skeletal suffixes (-one family) have no exocyclic
            # form — membership above is the ONLY way they can be on-ring.
            if principal_group in SKELETAL_SUFFIX_PGS:
                continue

            # Check if attachment atom is directly bonded to a ring atom
            atom = mol.GetAtomWithIdx(attachment_atom)
            for neighbor in atom.GetNeighbors():
                if neighbor.GetIdx() in ring_atoms_set:
                    return True

    # a phase: a characteristic heteroatom that BRIDGES two parent
    # candidates -- a secondary/tertiary amine N bonded to a carbon of EACH ring
    # -- is attached to BOTH of them, so disqualifies neither and the
    # ring-seniority tiebreak is what decides (namer.py:4321 already says
    # so in prose). The loop above could not see that: the union in
    # get_principal_group normalises every amine match to a ``(N, bearing-C)``
    # 2-tuple (``_normalize_pcg_match``), which KEEPS ONLY ONE of the N's
    # carbons -- picked by heavy-neighbour count, tie-broken by ATOM INDEX. For a
    # bridging N the candidate carbons tie, so the survivor -- and therefore this
    # predicate's answer -- flipped with the input atom order. Measured on
    # Brc1ccccc1Nc1ccccn1: 8 of 12 randomised orderings named it, 4 abstained,
    # because ``pg_on_senior`` went False whenever the surviving carbon sat in
    # the JUNIOR ring and the senior pyridine was then discarded for
    # ``atom_rings[0]``. ``PG_ATTACHMENT_INDICES['secondary_amine'] = [1, 2]``
    # was written for the raw 3-tuple and is dead against the normalised shape.
    #
    # Ask the characteristic heteroatom instead: it is order-independent and it
    # sees EVERY bearing carbon. For this family the heteroatom's heavy
    # neighbours ARE its bearing carbons, so "het is in / bonded to this ring" is
    # exactly "some bearing carbon is in this ring" -- the question --
    # and it can never report a group as on-ring that is not attached to it.
    # Scoped to the two subtypes whose heteroatom can carry more than one carbon;
    # alcohols, primary and aromatic amines have a single bearing carbon, so the
    # loop above already answers them and this block is a no-op there.
    # Both members of BRIDGING_HETEROATOM_PGS are also in SKELETAL_SUFFIX_PGS,
    # where "on ring" is MEMBERSHIP-only: the locant-bearing carbon must BE a
    # ring atom, never merely bonded to one. That semantics is preserved exactly
    # -- the heteroatom's heavy neighbours are its bearing carbons, so the test
    # below is "some bearing carbon of this N IS an atom of this ring", which is
    # the same question the loop above asks, only over ALL the carbons instead of
    # the single one that survived normalisation. The N itself is deliberately
    # NOT accepted by membership: a ring-skeletal nitrogen is a ring heteroatom,
    # not an amine suffix on that ring.
    return any(bridging_group_reaches(mol, principal_group, pg_atoms, ring_atoms_set) for pg_atoms in principal_group_atoms)


def single_carbon_hosts_suffix(mol, principal_group, principal_group_atoms, single, ring_atoms) -> bool:
    """True when the one-carbon chain ``single``, bonded to a ring, still holds the principal group.

    Wave2: the skeletal suffixes (-ol, -amine, -imine, -thiol, ...) decorate the
    chain carbon itself, so a ring-attached CH2 carries them when it IS the attachment atom and
    no attachment atom is a ring atom. The sulfonic/sulfinic acid and amide suffixes (
    ``CHALCOGEN_SUFFIX_PGS``) are held by the chain carbon bonded to the suffix sulfur when
    that sulfur is bonded to no ring atom. ``principal_group_atoms`` are the SMARTS matches.
    """
    ring_atoms = set(ring_atoms)
    attach: Set[int] = set()
    for m in principal_group_atoms or ():
        attach.update(_pg_attachment_atoms(principal_group, m))
    if principal_group in SKELETAL_SUFFIX_PGS:
        return single in attach and not (attach & ring_atoms)
    if principal_group in CHALCOGEN_SUFFIX_PGS:
        for a in attach:
            nbrs = {n.GetIdx() for n in mol.GetAtomWithIdx(a).GetNeighbors()}
            if single in nbrs and a not in ring_atoms and not (nbrs & ring_atoms):
                return True
    return False


def is_principal_group_on_chain(
    mol,
    chain_atoms: List[int],
    principal_group_atoms: List[tuple],
    principal_group: Optional[str] = None,
) -> bool:
    """
    Check if the principal functional group is on the chain.

    For carboxylic acid: the carbonyl carbon must be in chain_atoms.
    For alcohol: the carbon bearing -OH must be in chain_atoms.

    Args:
        mol: RDKit Mol object
        chain_atoms: List of atom indices in the principal chain
        principal_group_atoms: List of tuples, each tuple is a SMARTS match
        principal_group: Optional FG name; when provided, attachment lookup
                         honours ``PG_ATTACHMENT_INDICES``.

    Returns:
        True if principal group is on the chain
    """
    if not principal_group_atoms or not chain_atoms:
        return False

    chain_set = set(chain_atoms)

    for pg_atoms in principal_group_atoms:
        if not pg_atoms:
            continue

        # per-FG attachment indices (see _pg_attachment_atoms docstring).
        for attachment_atom in _pg_attachment_atoms(principal_group, pg_atoms):
            # Check if attachment atom is in the chain
            if attachment_atom in chain_set:
                return True

            # Also check if attachment atom is bonded to chain
            # (for cases where FG is terminal, e.g., -CH2-COOH)
            atom = mol.GetAtomWithIdx(attachment_atom)
            for neighbor in atom.GetNeighbors():
                if neighbor.GetIdx() in chain_set:
                    # The attachment point is bonded to chain
                    return True

    return False


def _count_multiple_bonds(mol, atom_set: Set[int]) -> int:
    """Count double + triple bonds where both atoms are in atom_set.

    Args:
        mol: RDKit Mol object
        atom_set: Set of atom indices to consider

    Returns:
        Number of double or triple bonds within atom_set
    """
    count = 0
    for bond in mol.GetBonds():
        if bond.GetBeginAtomIdx() in atom_set and bond.GetEndAtomIdx() in atom_set:
            bt = bond.GetBondType()
            if bt == Chem.BondType.DOUBLE or bt == Chem.BondType.TRIPLE:
                count += 1
    return count


# ============================================================================
# Composable Comparators (ring vs chain)
# ============================================================================
# Each returns: 1 (chain wins), -1 (ring wins), 0 (tie)


def _count_bridging_heteroatoms(mol, chain: List[int]) -> int:
    """Count bridging heteroatoms (non-C with >=2 chain neighbours) in a
    skeletal chain. task 9: admits chain replacement
    nomenclature ('2,5,8,11-tetraoxadodecane') at >= 4 hetero units — the
    no-PG skeletal-chain candidacy gate."""
    chain_set = set(chain)
    count = 0
    for idx in chain:
        atom = mol.GetAtomWithIdx(idx)
        if atom.GetAtomicNum() == 6:
            continue
        chain_nbrs = sum(
            1 for nbr in atom.GetNeighbors() if nbr.GetIdx() in chain_set
        )
        if chain_nbrs >= 2:
            count += 1
    return count


def _has_bridging_heteroatom(mol, chain: List[int]) -> bool:
    """Check if a skeletal chain contains a genuine bridging heteroatom.

    A bridging heteroatom is a non-carbon atom (N, O, S) that has at least
    2 neighbors within the chain, meaning it connects two carbon segments
    (e.g., C-O-C ether, C-NH-C amine). Terminal heteroatoms from functional
    groups (e.g., C=O carbonyl oxygen) have only 1 chain neighbor and are
    NOT bridging.

    This guard prevents skeletal chains from being preferred just because
    they pick up a terminal functional group atom (a phase lesson).

    Args:
        mol: RDKit Mol object
        chain: Ordered list of atom indices forming the skeletal chain

    Returns:
        True if chain contains at least one bridging heteroatom
    """
    chain_set = set(chain)
    for idx in chain:
        atom = mol.GetAtomWithIdx(idx)
        if atom.GetAtomicNum() == 6:
            continue  # Skip carbons
        chain_nbrs = sum(
            1 for nbr in atom.GetNeighbors() if nbr.GetIdx() in chain_set
        )
        if chain_nbrs >= 2:
            return True
    return False


def select_parent(
    mol,
    ring_systems: List[set],
    principal_chain: List[int],
    principal_group: Optional[str],
    principal_group_atoms: List[tuple],
    ring_info: dict = None,
    _offer_rank: int = 0,
) -> ParentSelectionResult:
    """
    Select parent structure per IUPAC.

    : the staged class-specific cascade (with its fail-open
    default-to-ring) was root-cause-replaced by ONE pooled Blue Book
    comparator over ring+chain candidates -- see
    ``rules/p44_scorer.select_parent_unified`` for the rule cascade
    (PG count -> senior class -> ring>chain
    -> among rings / among chains -> tiebreaks) and
    the preserved pre-empts (single-carbon PCG chain, admission).

    Args:
        mol: RDKit Mol object
        ring_systems: List of sets of atom indices for each ring
        principal_chain: Pre-computed principal chain (from namer.py)
        principal_group: Name of principal functional group (or None)
        principal_group_atoms: List of tuples of atom indices
        ring_info: Optional dict with 'iupac_locants' for IUPAC ring numbering
                   (from fused heterocycle data). Used by locant comparison
                   functions per.

    Returns:
        ParentSelectionResult with decision and metadata
    """
    from .p44_scorer import select_parent_unified
    return select_parent_unified(
        mol, ring_systems, principal_chain, principal_group,
        principal_group_atoms, ring_info, _offer_rank=_offer_rank,
    )


def ring_system_with_most_groups(mol, ring_systems, senior, principal_group_atoms,
                                 principal_group: Optional[str] = None):
    """The ring system that holds more principal characteristic groups than the senior one, when
    exactly one does, else None. ``### SENIORITY ORDER FOR PARENT STRUCTURES`` (the Blue Book),
    : "The senior parent structure has the maximum number of substituents corresponding to
    the principal characteristic group (suffix)" comes before the seniority of rings,. Offered only when
    the senior system bears a group itself: a molecule whose groups all sit on other ring systems is decided
    by the callers that exist for it. '2-(2-hydroxydecahydronaphthalen-1-yl)benzene-1,3-diol': two hydroxy
    groups on the benzene ring, one on the decalin."""
    # the namer hands over the matches of the principal subtype only (the secondary alcohols); the groups of its
    # equal-seniority class (phenols, primary and tertiary alcohols) count as well, and the class union is
    # what ``seniority.get_principal_group`` returns
    from ..perception.functional_groups import detect_functional_groups
    from .seniority import get_principal_group
    pg, atoms = get_principal_group(mol, detect_functional_groups(mol))
    if pg == principal_group and atoms:
        principal_group_atoms = atoms
    held = _count_pg_on_ring(mol, set(senior), principal_group_atoms, principal_group)
    if not held:
        return None
    richer = [rs for rs in ring_systems if not (set(rs) & set(senior))
              and _count_pg_on_ring(mol, set(rs), principal_group_atoms, principal_group) > held]
    if len(richer) != 1:
        return None
    best = _count_pg_on_ring(mol, set(richer[0]), principal_group_atoms, principal_group)
    return richer[0] if all(_count_pg_on_ring(mol, set(rs), principal_group_atoms, principal_group) <= best
                            for rs in ring_systems) else None


def _count_pg_on_ring(
    mol,
    ring_atoms: Set[int],
    principal_group_atoms: List[tuple],
    principal_group: Optional[str] = None,
) -> int:
    """Count how many distinct principal group instances are on the ring.

    : Deduplicates by match tuple to avoid counting the same
    physical FG instance multiple times from overlapping SMARTS matches.

    : Multi-atom PGs (e.g. disulfide) count as ON the ring when ANY
    attachment atom (or its neighbour) is in the ring.
    """
    seen_matches = set()
    count = 0
    for pg_atoms in principal_group_atoms:
        if not pg_atoms:
            continue
        key = tuple(sorted(pg_atoms))
        if key in seen_matches:
            continue
        seen_matches.add(key)
        if bridging_group_reaches(mol, principal_group, pg_atoms, ring_atoms):
            count += 1
            continue
        for attachment in _pg_attachment_atoms(principal_group, pg_atoms):
            # Self-check: attachment atom itself may be a ring atom
            if attachment in ring_atoms:
                count += 1
                break
            # task 9: skeletal suffixes (-one family) count on-ring
            # ONLY by membership — no bonded-to-ring relaxation.
            if principal_group in SKELETAL_SUFFIX_PGS:
                continue
            atom = mol.GetAtomWithIdx(attachment)
            hit = False
            for neighbor in atom.GetNeighbors():
                if neighbor.GetIdx() in ring_atoms:
                    count += 1
                    hit = True
                    break
            if hit:
                break
    return count


def _count_pg_on_chain(
    mol,
    chain_atoms: List[int],
    principal_group_atoms: List[tuple],
    principal_group: Optional[str] = None,
) -> int:
    """Count how many distinct principal group instances are on the chain.

    : Deduplicates by match tuple to avoid counting the same
    physical FG instance multiple times from overlapping SMARTS matches.

    : Multi-atom PGs (e.g. disulfide) count as ON the chain when ANY
    attachment atom (or its neighbour) is in the chain.
    """
    chain_set = set(chain_atoms)
    seen_matches = set()
    count = 0
    for pg_atoms in principal_group_atoms:
        if not pg_atoms:
            continue
        key = tuple(sorted(pg_atoms))
        if key in seen_matches:
            continue
        seen_matches.add(key)
        if bridging_group_reaches(mol, principal_group, pg_atoms, chain_set):
            count += 1
            continue
        for attachment in _pg_attachment_atoms(principal_group, pg_atoms):
            if attachment in chain_set:
                count += 1
                break
            atom = mol.GetAtomWithIdx(attachment)
            hit = False
            for neighbor in atom.GetNeighbors():
                if neighbor.GetIdx() in chain_set:
                    count += 1
                    hit = True
                    break
            if hit:
                break
    return count
