"""-- omission of locants. The ONE place the licences are decided.

Phase C tranche B. Pure module: RDKit mols in, booleans out. No I/O, no naming.

⚠ **DENY BY DEFAULT.** "Citation of locants"
(the Blue Book) is the rule:

    "In preferred IUPAC names, if any locants are essential for defining the structure
     of the parent structure or of a unit of structure as defined by its appropriate
     enclosing marks, then all locants must be cited for the parent structure or that
     structural unit."

then grants narrow *licences*, and its own preamble says
*"for absolute clarity in preferred IUPAC names it is necessary to be prescriptive
about when omission of locants is permissible."* So:

* **never** write a locant-stripping pass -- every omission is a positively-licensed
  structural predicate;
* **fail toward retaining the locant** -- anything this module cannot positively
  establish returns ``False`` (or ``True`` from :func:`scope_forces_locants`, which is
  the same direction);
* a licence is evaluated **per enclosing-mark scope**. One essential locant anywhere in
  a scope restores *every* locant in that scope -- which is why
  ``1-chloro-2-(pentafluoroethyl)benzene`` elides inside the parentheses and keeps
  ``1,2`` outside.

★ **THE SELF-VALIDATING BOUNDARY PAIR** -- the reason these predicates count
HYDROGENS, never positions::

    benzenehexol (PIN) (not benzenehexaol) -> OMITS
    "Inositols, cyclohexane-1,2,3,4,5,6-hexols, are a specific
              group of cyclitols."                                       -> RETAINS

Same six OH, same ring size. A benzene ring carbon has ONE substitutable H, so six OH
*completely* substitutes the ring and fires. A cyclohexane ring carbon
has TWO, so six OH is *partial* substitution and the counter-clause restores
every locant. A predicate that counts positions gets this pair wrong.

The class is **OPEN** (ring size, ring element and substituent identity are all
unbounded), so a finite table of names or spellings would be wrong on its complement by
construction. Structural predicates only.
"""
from __future__ import annotations

import contextlib
import contextvars
import itertools
from typing import Dict, FrozenSet, Iterable, List, Mapping, Optional, Tuple

from rdkit import Chem, rdBase

from ..perception.substructure import same_graph_matches
from ..var_scope import var_scope

__all__ = [
    "CHALCOGENS",
    "substitutable_h_count",
    "substitutable_positions",
    "l5_uniform_complete",
    "l3_one_kind_of_substitutable_h",
    "l4_no_isomer_by_relocation",
    "two_carbon_chain_locants_omitted",
    "l3_monosubstituted_locant_omitted",
    "l3_locant_omitted_for_parent_atoms",
    "l6_all_substitutable_h_share_one_locant",
    "l6_chain_parent_one_substitutable_atom",
    "parent_compound_group_atoms",
    "l6_ring_parent_one_substitutable_atom",
    "mononuclear_parent_locant_required",
    "suffix_nitrogen_hydrogens_are_caps",
    "suffix_nitrogen_gains_hydron",
    "scope_forces_locants",
    "forced_locant_scope",
    "locants_are_forced",
    "forced_locant_reason",
    "isotopic_naming_scope",
    "scope_has_isotopic_modification",
    "scope_cites_stereo_locants",
    "ISOTOPIC_STEREO_LOCANTS",
    "ISOTOPIC_STEREO_HYDRO_LOCANTS",
    "isotope_parent_positional_scope",
    "parent_scope_has_positional_isotope",
    "parent_positional_scope",
    "isotope_labelled_original_scope",
    "isotope_label_on_atoms",
    "isotopic_skeleton_scope",
    "scoped_skeleton_memo",
    "skeleton_label_on_atoms",
    "skeleton_label_maps",
    "systematic_names_for_unnumbered_labels",
    "unnumbered_label_scope_active",
    "label_on_unnumbered_position",
    "isotope_locant_key",
    "isotope_retained_c2_unit_scope",
    "retained_c2_unit_has_isotope_label",
    "uniformly_halogenated_ring",
    "uniformly_substituted_ring",
    "uniform_suffix_ring",
    "SUFFIX_CLASS",
]

#: -- "Except for hydrogen atoms attached to chalcogen atoms, such as in
#: acids, alcohols, ...". Group 16: O, S, Se, Te (Po is not a nomenclature case).
CHALCOGENS = frozenset({"O", "S", "Se", "Te"})


def _is_aldehyde_formyl_carbon(atom) -> bool:
    """:3007 -- "and to the carbon atoms of formyl groups (aldehydes)".

    Deliberately **NARROW** (derivation F1 finding 5 -- the earlier carve-out was too
    broad and swallowed acids/amides, whose C-H is a different case). All four must
    hold: carbon; exactly one H; exactly one double bond to O; and **no** single-bonded
    O/N/S neighbour. The last clause is what keeps formic acid's carbon substitutable.
    """
    if atom.GetSymbol() != "C":
        return False
    if atom.GetTotalNumHs() != 1:
        return False
    n_carbonyl = 0
    for bond in atom.GetBonds():
        other = bond.GetOtherAtom(atom)
        sym = other.GetSymbol()
        if bond.GetBondType() == Chem.BondType.DOUBLE and sym == "O":
            n_carbonyl += 1
        elif bond.GetBondType() == Chem.BondType.SINGLE and sym in ("O", "N", "S"):
            # An acid / ester / amide / thioacid carbon, not a formyl carbon.
            return False
    return n_carbonyl == 1


def _hydron_on(atom) -> int:
    """1 for the nitrogen the caller protonates inside a :func:`suffix_nitrogen_gains_hydron` scope
    (the only acyclic nitrogen of the molecule, see ``rules.charged_router._hydron_scope``), else 0."""
    from .memo import suffix_nitrogen_hydron_var
    return int(bool(suffix_nitrogen_hydron_var.get()) and atom.GetSymbol() == "N" and not atom.IsInRing())


def substitutable_h_count(mol, idx: int) -> int:
    """How many hydrogens on atom ``idx`` are *substitutable* per.

    Zero for a hydrogen on a chalcogen (acid/alcohol/thiol OH, SH, SeH, TeH) and zero
    for the H of an aldehyde formyl carbon; otherwise the atom's total H count.

    Returns ``0`` -- never raises -- for a missing mol or an out-of-range index, so a
    caller that fails to establish the structure gets the deny-by-default answer.
    """
    if mol is None:
        return 0
    try:
        atom = mol.GetAtomWithIdx(int(idx))
    except (OverflowError, RuntimeError, ValueError, TypeError):
        return 0
    n_h = atom.GetTotalNumHs() + _hydron_on(atom)
    if n_h <= 0:
        return 0
    if atom.GetSymbol() in CHALCOGENS:
        return 0
    if _is_aldehyde_formyl_carbon(atom):
        return 0
    return n_h


def substitutable_positions(mol) -> FrozenSet[int]:
    """:3007. Atom indices carrying at least one substitutable hydrogen."""
    if mol is None:
        return frozenset()
    return frozenset(
        a.GetIdx() for a in mol.GetAtoms() if substitutable_h_count(mol, a.GetIdx())
    )


def l5_uniform_complete(
    mol,
    *,
    decoration_of: Optional[Mapping[int, Optional[str]]],
    counts: Optional[Mapping[int, int]] = None,
) -> bool:
    """() plus its counter-clause.

        "All locants are omitted in compounds or substituent groups in which all
         substitutable positions are completely substituted or modified, for example,
         by hydro, in the same way."

        "In case of partial substitution or modification, all numerical prefixes must
         be indicated."

    ``mol`` is the **parent hydride / parent compound**, not the decorated molecule --
    the rule speaks of *its* substitutable positions. ``decoration_of`` maps an atom
    index of that parent to a decoration key (the prefix or suffix morpheme).

    True iff **every** substitutable position of ``mol`` has **all** of its
    substitutable hydrogens decorated, and every decoration is the SAME KIND.

    ``counts`` is an optional per-atom decoration multiplicity, defaulting to 1. It
    exists because ``decoration_of`` maps one key per atom and cannot otherwise express
    a doubly decorated position -- ``heptafluorobutanoic acid`` puts two F
    on each of two CH2 carbons. Omitting it means "one decoration per atom", so a
    position with two substitutable hydrogens is *partial* and the licence is denied:
    that is exactly the ``cyclohexane-1,2,3,4,5,6-hexols`` boundary.

    Decorations at NON-substitutable positions are permitted and still count toward the
    "in the same way" test -- ``decahydronaphthalene`` hydrogenates the two
    bridgeheads, which carry no substitutable H of their own.
    """
    if mol is None or not decoration_of:
        return False
    positions = substitutable_positions(mol)
    if not positions:
        # Nothing to "completely substitute" -- fail toward retaining.
        return False

    # "in the same way": one decoration kind across the whole scope. Checked over ALL
    # entries, including any at non-substitutable positions, because a differing kind
    # anywhere makes the substitution non-uniform.
    kinds = set(decoration_of.values())
    if len(kinds) != 1:
        return False
    only = next(iter(kinds))
    if only is None or not str(only).strip():
        return False

    n_atoms = mol.GetNumAtoms()
    for idx in decoration_of:
        if not isinstance(idx, int) or isinstance(idx, bool):
            return False
        if idx < 0 or idx >= n_atoms:
            return False

    for idx in positions:
        if idx not in decoration_of:
            return False                       # partial ->
        n_dec = 1 if counts is None else counts.get(idx, 1)
        if not isinstance(n_dec, int) or n_dec != substitutable_h_count(mol, idx):
            return False                       # partial AT this position ->
    return True


def _orbits(mol) -> Optional[list]:
    """Canonical-rank orbits, ties NOT broken -- the constitutional equivalence classes.

    Global constraint 5: equivalence is ``CanonicalRankAtoms(breakTies=False)``, never a
    SMARTS-symmetry heuristic.
    """
    try:
        return list(Chem.CanonicalRankAtoms(mol, breakTies=False))
    except Exception:
        return None


def l3_one_kind_of_substitutable_h(mol) -> bool:
    """().

        "The locant is omitted in monosubstituted symmetrical parent hydrides or parent
         compounds where there is only one kind of substitutable hydrogen."

    True iff every substitutable hydrogen of ``mol`` lies in ONE
    ``CanonicalRankAtoms(breakTies=False)`` orbit -- benzene, cyclohexane, urea
    ( ``methylurea``), pyrazine ( ``pyrazinecarboxylic acid``).

    This speaks only about the parent. The caller must separately establish that the
    substitution really is *mono* and that nothing else in the scope forces locants
    (:func:`scope_forces_locants`).
    """
    positions = substitutable_positions(mol)
    if not positions:
        return False
    ranks = _orbits(mol)
    if ranks is None:
        return False
    return len({ranks[i] for i in positions}) == 1


# --------------------------------------------------------------------------------- #
# -- the ISOMER-COUNT licence #
# --------------------------------------------------------------------------------- #
_BOND_ORDER_TO_TYPE = {
    1: Chem.BondType.SINGLE,
    2: Chem.BondType.DOUBLE,
    3: Chem.BondType.TRIPLE,
}

#: Hard ceiling on the placement enumeration. Exceeding it DENIES (fail closed)
#: rather than costing unbounded time; every Blue Book example of this rule has at
#: most 3 candidate positions and at most 2 decorations.
_L4_MAX_ASSIGNMENTS = 4096


def _l4_components(mol, parent_set: FrozenSet[int]
                   ) -> Optional[List[Tuple[int, int, int]]]:
    """The decorations, read STRUCTURALLY off ``mol`` as ``(anchor, position, order)``.

    A "decoration" is one connected component of the atoms OUTSIDE ``parent_set``
    -- which is what makes this predicate cover *"suffixes and/or prefixes"* alike
    without being told which is which: a ``-one`` oxygen and a
    ``methyl`` carbon are both simply atoms outside the parent.

    ``anchor`` is the component atom bonded to the parent, ``position`` the parent
    atom it is bonded to, ``order`` the integer bond order (how many parent
    hydrogens that decoration consumes -- 1 for ``chloro``, 2 for ``ethylidene``,
    3 for ``methylidyne``).

    Returns None -- deny -- unless EVERY component attaches by exactly one bond to
    exactly one parent atom. A component joined twice is a bridge or a fused ring,
    for which "moving it to another position" is not the operation
    describes, and the single-vertex relocation below would not be faithful to it.
    """
    n = mol.GetNumAtoms()
    outside = [i for i in range(n) if i not in parent_set]
    if not outside:
        return None
    outside_set = set(outside)

    # Connected components of the outside atoms.
    unseen = set(outside_set)
    comps: List[Tuple[int, int, int]] = []
    while unseen:
        start = min(unseen)
        stack = [start]
        comp = {start}
        unseen.discard(start)
        while stack:
            cur = stack.pop()
            for nb in mol.GetAtomWithIdx(cur).GetNeighbors():
                j = nb.GetIdx()
                if j in outside_set and j in unseen:
                    unseen.discard(j)
                    comp.add(j)
                    stack.append(j)
        # Exactly one bond from this component into the parent.
        links = []
        for i in sorted(comp):
            for bond in mol.GetAtomWithIdx(i).GetBonds():
                j = bond.GetOtherAtomIdx(i)
                if j in parent_set:
                    order = bond.GetBondTypeAsDouble()
                    if order not in (1.0, 2.0, 3.0):
                        return None          # aromatic/dative -> cannot relocate
                    links.append((i, j, int(order)))
        if len(links) != 1:
            return None
        comps.append(links[0])
    return comps


def _l4_relocated_key(mol, comps, assignment, capacity) -> Optional[str]:
    """Canonical SMILES of ``mol`` with every decoration moved to ``assignment``.

    ★ The relocation is performed on the **REAL molecule**: the attachment bond is
    detached from its current parent atom and re-attached, at the same bond order,
    to the assigned one. Nothing is modelled by a placeholder, so the constitution
    compared is the constitution the rule speaks about, with the decorations' own
    structure, isotopes and charges intact.

    Parent hydrogen counts are frozen explicitly first (``SetNoImplicit``), so the
    surgery cannot silently move a hydrogen and make two genuinely different
    constitutions compare equal.

    Returns None on any failure to build or sanitize -- the caller denies.
    """
    rw = Chem.RWMol(mol)
    used: Dict[int, int] = {}
    for (_anchor, _old, order), new_pos in zip(comps, assignment):
        used[new_pos] = used.get(new_pos, 0) + order
    for pos, cap in capacity.items():
        left = cap - used.get(pos, 0)
        if left < 0:
            return None
        atom = rw.GetAtomWithIdx(pos)
        atom.SetNoImplicit(True)
        atom.SetNumExplicitHs(left)
    for (anchor, old_pos, order), new_pos in zip(comps, assignment):
        if old_pos == new_pos:
            continue
        rw.RemoveBond(old_pos, anchor)
        rw.AddBond(new_pos, anchor, _BOND_ORDER_TO_TYPE[order])
    out = rw.GetMol()
    try:
        Chem.SanitizeMol(out)
        return Chem.MolToSmiles(out)
    except Exception:                          # noqa: BLE001 -- deny-by-default
        return None


def l4_no_isomer_by_relocation(
    mol,
    parent_atoms,
    *,
    prefix_locants,
    suffix_locants,
    stereo_text,
    has_indicated_h,
    has_isotope,
    is_multiplicative: bool = False,
    is_ring_assembly: bool = False,
    has_skeletal_replacement: bool = False,
) -> bool:
    """ -- the ISOMER-COUNT licence.

        "Locants are omitted when no isomer can be generated by moving suffixes
         and/or prefixes (if any) from their position to another or by
         interchanging them between two different positions."

    True => every locant in this scope is omitted.

    ``mol`` is the DECORATED molecule and ``parent_atoms`` the atom indices of the
    parent hydride / parent compound within it; the decorations are then read off
    structurally (:func:`_l4_components`) rather than taken on trust.

    The test is exactly the rule's own two operations, run to exhaustion: place the
    decoration multiset over every position of the parent that bears a hydrogen, in
    every way the positions' hydrogen counts allow, and compare the resulting
    constitutions. One distinct constitution => no isomer can be generated => omit.

    ⚠⚠ **``substitutable_positions()`` IS DELIBERATELY NOT REUSED HERE**, and that
    is the single most important line of this function. That helper implements
    's carve-out (*"Except for hydrogen atoms attached to chalcogen atoms,
    such as in acids, alcohols, and to the carbon atoms of formyl groups"*), which
    is a sentence of and has no counterpart in -- this
    rule counts ISOMERS, and says nothing whatever about which hydrogens are
    "substitutable". Routing through it would make the whole polysulfane family
    deny by construction: trisulfane is ``HS-S-SH``, so EVERY hydrogen it has is on
    a chalcogen, ``substitutable_positions`` is **empty**, and
    ``l3_one_kind_of_substitutable_h`` / :func:`l5_uniform_complete` /
    :func:`l6_all_substitutable_h_share_one_locant` therefore all deny -- yet
    prints ``CH3-S-S-SH methyltrisulfane (PIN)`` under
    *"Compounds with three or more contiguous identical chalcogen atoms are treated
    as parent hydrides in substitutive nomenclature"*. Positions here are those
    bearing a hydrogen in the ORDINARY sense, and the reason no isomer exists for
    methyltrisulfane is a hydrogen COUNT, not a carve-out: the middle sulfur bears
    **zero** hydrogens, so S1/S3 are the only placements and they are one orbit.
    (⚠ And the carve-out must NOT be loosened to make this work: it is
    load-bearing for where propanedioic acid's two acid O-H must not
    count or ``chloropropanedioic acid`` loses its licence.)

    Derived against **every** example printed in the rule's own block, positives
    and negatives, which is what fixes the two design points a simpler reading
    misses:

    ==========================================  ====================================
    ``methyltrisulfane`` S2 has no H => S1/S3 only, one orbit
    ``dimethyltrisulfane`` both placements forced, one result
    ``methyl(phenyl)triselane`` ★ HETEROGENEOUS: interchange gives
                                                the same molecule
    ``not 1-bromo-2-methyldisulfane`` heterogeneous disulfane, likewise
    ``ethylidenehydrazinyl`` ethylidene needs 2 H => only N2 can
                                                host it: ONE placement
    ``oxoethenyl`` same, oxo needs 2 H
    ``chloro(silylidene)hydrazine`` 2+1 > N's 2 H, so no co-location;
                                                the two swaps agree
    ``1-ethylidene-2-propylidene- ★ interchange DOES give an isomer
               disilan-1-yl`` (locants needed)   -- a single-orbit test would have
                                                wrongly omitted here
    ``1-chloro-2-ethylidenedisilane`` ★ the BB's reason is *"moving the
               (locants needed)                  Cl atom to the other Si atom"*, and
                                                Si has 3 H, so CO-LOCATION on one
                                                position is a legal placement and
                                                must be enumerated
    ``2-chloroethen-1-yl`` C1 and C2 both have H and differ
    ==========================================  ====================================

    So single-orbit equivalence is NOT the test on either flank: it is too weak for
    a heterogeneous multiset and too narrow to notice co-location
    .

    ⚠ The four spellings of -- *"As an exception the locant is not omitted
    from propan-2-one, butan-2-one, prop-2-enoic acid and prop-2-ynoic acid although
    unambiguous without a locant"* -- are exceptions to THIS licence (that sentence
    closes the rule's block). They are NOT enumerated here, deliberately: the set
    is demonstrably OPEN -- ``prop-2-enamide (PIN)``,
    ``...prop-2-enenitrile (PIN)`` and ``prop-2-enoyl (preferred
    prefix)`` are all equally unambiguous without a locant and all
    printed with one. (``prop-2-enal``'s locanted spelling appears at
    only inside a ``[not 2-butylprop-2-enal...]`` clause that rejects the name on a
    different ground -- parent selection -- so it evidences the SPELLING, not a PIN
    endorsement; the three above carry the tag themselves.) A four-row table would
    therefore be wrong on its complement by construction. They stay
    correct because nothing routes an unsaturated chain suffix through this licence;
    a caller that ever does must handle the class, not the four names.

    **Deny-by-default**, per this module's docstring. It declines on all THREE of
    the things ``ARCH-a-licence-can-be-evaluated-on-the-wrong-molecule.md`` requires
    of a licence: :func:`locants_are_forced` and
    :func:`scope_has_isotopic_modification` here, and the fragment-boundary
    observation at its call site (kept in ``handlers/_handler_shared.py`` so this
    module stays a pure leaf). It also denies on any defined stereochemistry, since
    relocating a bond cannot be shown to preserve a descriptor.
    """
    # ARCH-a, the two AMBIENT declarations. This licence empties its scope of ALL
    # locants, which is precisely what forbids while an
    # isotopic modification is being spliced in -- and the isotope path names an
    # isotope-STRIPPED skeleton, so no structural test here can see the label.
    if locants_are_forced():
        return False
    if scope_has_isotopic_modification():
        return False

    if mol is None or parent_atoms is None:
        return False
    try:
        parent_set = frozenset(int(i) for i in parent_atoms)
    except (TypeError, ValueError):
        return False
    n_atoms = mol.GetNumAtoms()
    if not parent_set or any(i < 0 or i >= n_atoms for i in parent_set):
        return False

    if scope_forces_locants(
        prefix_locants=prefix_locants,
        suffix_locants=suffix_locants,
        stereo_text=stereo_text,
        has_indicated_h=has_indicated_h,
        has_isotope=has_isotope,
        is_multiplicative=is_multiplicative,
        is_ring_assembly=is_ring_assembly,
        has_skeletal_replacement=has_skeletal_replacement,
    ):
        return False

    # Relocating a bond cannot be shown to preserve a stereodescriptor, so any
    # defined stereochemistry denies rather than being silently rewired.
    for atom in mol.GetAtoms():
        if atom.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED:
            return False
    for bond in mol.GetBonds():
        if bond.GetStereo() != Chem.BondStereo.STEREONONE:
            return False

    comps = _l4_components(mol, parent_set)
    if not comps:
        return False

    # Capacity = the parent HYDRIDE's hydrogen count at each parent atom: what it
    # carries now, plus whatever the decorations sitting on it displaced.
    capacity: Dict[int, int] = {}
    for pos in sorted(parent_set):
        capacity[pos] = mol.GetAtomWithIdx(pos).GetTotalNumHs()
    for (_anchor, old_pos, order) in comps:
        capacity[old_pos] = capacity.get(old_pos, 0) + order

    positions = [p for p in sorted(parent_set) if capacity[p] > 0]
    if not positions:
        return False
    if len(positions) ** len(comps) > _L4_MAX_ASSIGNMENTS:
        return False                           # fail closed rather than run long

    keys = set()
    for assignment in itertools.product(positions, repeat=len(comps)):
        load: Dict[int, int] = {}
        for (_anchor, _old, order), pos in zip(comps, assignment):
            load[pos] = load.get(pos, 0) + order
        if any(load[p] > capacity[p] for p in load):
            continue                           # not a placement at all
        key = _l4_relocated_key(mol, comps, assignment, capacity)
        if key is None:
            return False                       # could not establish -> deny
        keys.add(key)
        if len(keys) > 1:
            return False                       # an isomer exists -> cite
    return len(keys) == 1


def _scope_of_chain(mol, chain):
    """``(copy, chain)``: ``mol`` cut to the connected component that holds ``chain``, every stereo
    mark removed (reads a unit of structure, so a stereocentre or a double bond elsewhere in
    the molecule must not change the spelling of this one). ``None`` when the chain's own bond has
    geometry (its descriptor cites a locant)."""
    chain = [int(i) for i in chain]
    bond = mol.GetBondBetweenAtoms(chain[0], chain[1])
    if bond is None or bond.GetStereo() != Chem.BondStereo.STEREONONE:
        return None
    frag = next((set(f) for f in Chem.GetMolFrags(mol) if chain[0] in f), None)
    if frag is None or chain[1] not in frag:
        return None
    rw = Chem.RWMol(mol)
    for atom in rw.GetAtoms():
        atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    for b in rw.GetBonds():
        b.SetStereo(Chem.BondStereo.STEREONONE)
    removed = sorted((i for i in range(mol.GetNumAtoms()) if i not in frag), reverse=True)
    for i in removed:
        rw.RemoveAtom(i)
    shift = lambda idx: idx - sum(1 for r in removed if r < idx)      # noqa: E731
    return rw.GetMol(), [shift(i) for i in chain]


def two_carbon_chain_locants_omitted(mol, chain) -> bool:
    """() for an acyclic chain of TWO carbon atoms that holds one multiple
    bond, cited with every decoration it carries -- prefixes, and for a substituent group the
    free valence -- and no suffix:

        "Locants are omitted when no isomer can be generated by moving suffixes and/or
         prefixes (if any) from their position to another or by interchanging them between
         two different positions."

    True => every locant of this chain is omitted: ``oxoethenyl (preferred prefix)`` (
    the oxo group can only be on C2), ``chlorodiazenyl (preferred prefix)``,
    ``chloroethynyl``, ``dichloroethyne`` (the two H of ethyne are both replaced), ``hydroxyethyne``.
    False => ``2-chloroethen-1-yl (preferred prefix)``: ``1-chloroethen-1-yl`` is an
    isomer, so cites them.

    The decision is :func:`l4_no_isomer_by_relocation` run on the connected component that holds the
    chain, with the rest of a substituent's molecule as one more decoration at the attachment atom.
    Deny-by-default: anything it cannot establish (a geometry on the chain's own bond, an isotope, a
    ring through the chain, a decoration joined twice) keeps every locant.
    """
    chain = [int(i) for i in chain]
    if len(chain) != 2 or mol is None:
        return False
    atoms = [mol.GetAtomWithIdx(i) for i in chain]
    if any(a.GetAtomicNum() != 6 or a.IsInRing() for a in atoms):
        return False
    bond = mol.GetBondBetweenAtoms(chain[0], chain[1])
    if bond is None or bond.GetBondTypeAsDouble() < 2.0:
        return False
    scope = _scope_of_chain(mol, chain)
    if scope is None:
        return False
    sub, sub_chain = scope
    return bool(l4_no_isomer_by_relocation(
        sub, sub_chain, prefix_locants=[], suffix_locants=[], stereo_text="",
        has_indicated_h=False,
        has_isotope=any(a.GetIsotope() for a in sub.GetAtoms())))


def l6_all_substitutable_h_share_one_locant(
    mol, atom_to_locant: Optional[Mapping[int, object]]
) -> bool:
    """().

        "All locants are omitted for parent compounds when all substitutable hydrogen
         atoms have the same locant."

    Example ``difluoroacetic acid (PIN) (not 2,2-difluoroacetic acid)`` --
    acetic acid's only substitutable hydrogens are the three on C-2, because the acid
    OH is a chalcogen H excluded by.

    Fail-closed: a substitutable atom missing from ``atom_to_locant`` denies, because
    its locant cannot be shown to coincide.
    """
    if mol is None or not atom_to_locant:
        return False
    positions = substitutable_positions(mol)
    if not positions:
        return False
    locants = set()
    for idx in positions:
        if idx not in atom_to_locant:
            return False
        loc = atom_to_locant[idx]
        if loc is None:
            return False
        locants.add(loc)
    return len(locants) == 1


def parent_compound_group_atoms(mol, chain_atoms: Iterable[int], group_atoms: Iterable[int]) -> set:
    """The atoms of a principal group's matches (``group_atoms``) that belong to the parent compound the licence of
    :func:`l6_chain_parent_one_substitutable_atom` reads: a carbon that is neither on the chain nor bonded to it is a
    substituent of the group's nitrogen (the 'N-methyl' of ``[CX3](=O)[NX3]([#6])[#6]``), no atom of the parent
    compound, so it is left out and the nitrogen holds the hydrogen it replaced.

    (the Blue Book) "All locants are omitted for parent compounds when all substitutable hydrogen atoms
    have the same locant" reads the UNSUBSTITUTED parent compound, and 'acetamide' keeps '2-' because its N-H are
    substitutable too ('N-carbamoyl-2-phenylacetamide (PIN)'). Kept among the group atoms, the N-substituent
    carbons of a secondary or tertiary amide made its nitrogen hold no hydrogen, the licence hold for the chain
    carbon alone, and the prefixes lose their locants ('[N-(2,3-dihydroxypropyl)](N-methyl)(phenyl)acetamide' for
    N-(2,3-dihydroxypropyl)-N-methyl-2-phenylacetamide). A group whose atoms are all the group's own (an acid,
    a nitrile, a primary amide) is returned whole."""
    chain = {int(a) for a in chain_atoms}
    keep = set()
    for g in (int(a) for a in group_atoms):
        atom = mol.GetAtomWithIdx(g)
        if (g in chain or atom.GetAtomicNum() != 6
                or any(n.GetIdx() in chain for n in atom.GetNeighbors())):
            keep.add(g)
    return keep


def l6_chain_parent_one_substitutable_atom(
    mol, chain_atoms: Iterable[int], group_atoms: Iterable[int] = (), lone_centre_ok: bool = False
) -> bool:
    """() for an ACYCLIC parent compound named by a producer
    from its chain and the atoms of the characteristic groups its name expresses
    (the acid / acyl halide / thioacid / peroxoic acid group, the anhydride or ester
    oxygen): "All locants are omitted for parent compounds when all substitutable
    hydrogen atoms have the same locant." -- 'cyanoacetyl chloride (PIN)',
    'amino(oxo)ethaneperoxoic acid (PIN)', '*S*-methyl (ethylsulfanyl)
    (sulfanylidene)ethanethioate (PIN)'; 'acetamide' keeps '2-' because its
    N-H are substitutable too ('*N*-carbamoyl-2-phenylacetamide (PIN)').

    The UNSUBSTITUTED parent compound is rebuilt on the graph: an atom of the chain,
    a group atom bonded to the chain, or a non-carbon group atom joined to it through
    the group (the sulfonamide nitrogen), has as many substitutable hydrogens as it
    carries now plus the bonds it has to atoms outside the chain and the groups (its
    substituents); hydrogens on chalcogens and on an aldehyde formyl carbon are not
    substitutable. True only when exactly one atom has any.

    Deny-by-default: False under :func:`locants_are_forced`, in
    an isotopically modified scope, with an isotope or a stereodescriptor on the
    chain, for a ring atom on the chain, or on any error. ``lone_centre_ok``: one R/S
    centre on the one atom that holds the substitutable hydrogens does not block it --
    a stereodescriptor adds no locant (user decision 2026-12-07), so the caller
    cites it bare ('(R)-amino(phenyl)acetyl chloride').
    """
    try:
        if mol is None or locants_are_forced() or scope_has_isotopic_modification():
            return False
        chain = {int(a) for a in chain_atoms}
        groups = {int(a) for a in group_atoms} - chain
        if not chain:
            return False
        known = chain | groups
        shell = set(chain)
        for g in groups:
            if any(n.GetIdx() in chain for n in mol.GetAtomWithIdx(g).GetNeighbors()):
                shell.add(g)
        # A group atom joined to the chain through the group (the nitrogen of
        # '-sulfonamide' on its sulfur) is a position of the parent compound too
        # (user ruling D3, 2026-10-02; see mononuclear_parent_locant_required).
        for g in _group_atoms_reached_from(mol, chain, groups):
            atom = mol.GetAtomWithIdx(g)
            if atom.GetAtomicNum() not in (1, 6) and atom.GetSymbol() not in CHALCOGENS:
                shell.add(g)
        chiral = []
        for a in chain:
            atom = mol.GetAtomWithIdx(a)
            if atom.IsInRing() or atom.GetIsotope():
                return False
            if atom.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED:
                if not lone_centre_ok:
                    return False
                chiral.append(a)
            for b in atom.GetBonds():
                if b.GetStereo() != Chem.BondStereo.STEREONONE:
                    return False
        holders = []
        for a in shell:
            atom = mol.GetAtomWithIdx(a)
            if atom.GetSymbol() in CHALCOGENS:
                continue
            # The formyl exception is for an aldehyde group OF THE PARENT (its =O is
            # one of the group atoms); an oxo substituent on a chain carbon leaves
            # that carbon's hydrogens substitutable ('3-oxopropanoic acid').
            if _is_aldehyde_formyl_carbon(atom) and any(
                    b.GetBondType() == Chem.BondType.DOUBLE
                    and b.GetOtherAtom(atom).GetIdx() in groups
                    for b in atom.GetBonds()):
                continue
            outside = sum(1 for n in atom.GetNeighbors() if n.GetIdx() not in known)
            if atom.GetTotalNumHs() + _hydron_on(atom) + outside > 0:
                holders.append(a)
        return len(holders) == 1 and chiral in ([], holders)
    except Exception:  # noqa: BLE001 -- deny by default
        return False


# A producer that deletes a substituent from the suffix nitrogen and names the rest
# (the oxime 'N-hydroxy' builder names the imine C=NH, then adds 'N-hydroxy') hands
# the namer an N-H that is a cap, not a hydrogen of the compound. It declares the
# caps here -- one entry per capped hydrogen, True when the substituent it stands
# for could sit on the parent carbon without changing the parent (see
# ``_movable_to_parent_carbon``) -- so the licence below reads the compound's
# nitrogen, not the cap.
_SUFFIX_NITROGEN_CAPS: "contextvars.ContextVar[tuple]" = (
    contextvars.ContextVar("orthonym_suffix_nitrogen_caps", default=()))

# the principal groups named with the suffixes 'amine', 'aminium' (reported as an amine) and 'imine'
_AMINE_OR_IMINE_GROUPS = frozenset({"primary_amine", "secondary_amine", "tertiary_amine", "imine"})


def suffix_nitrogen_hydrogens_are_caps(movable=(True,)):
    """Declare that hydrogens of the suffix nitrogen in this naming are caps for
    substituents the caller adds back; ``movable`` holds one flag per cap (see the
    comment above)."""
    return var_scope(_SUFFIX_NITROGEN_CAPS, tuple(bool(m) for m in movable))


@contextlib.contextmanager
def suffix_nitrogen_gains_hydron():
    """Declare that the molecule named in this scope is the neutral amine of a cation the caller
    makes by a hydron on the suffix nitrogen: the licence below reads that nitrogen as holding one
    hydrogen more. (the Blue Book): the hydrogen is a position a group of the carbon
    could move to, so '1-methoxy-N,N-dimethylmethanaminium' cites the locant where the neutral
    'methoxy-N,N-dimethylmethanamine' ('cyano-N,N-dimethylmethanamine N-oxide (PIN)') omits it."""
    from .memo import suffix_nitrogen_hydron_var
    token = suffix_nitrogen_hydron_var.set(True)
    try:
        yield
    finally:
        suffix_nitrogen_hydron_var.reset(token)


def _movable_to_parent_carbon(mol, n_idx: int, sub_idx: int) -> bool:
    """Could the N-substituent rooted at ``sub_idx`` stand on the one-carbon parent
    instead, the parent staying the same? A substituent attached through an acyclic
    carbon would lengthen the chain -- methyl on C1 of methanamine makes ethanamine --
    so it changes the parent and generates no isomer of it: 'cyano-N,N-dimethyl-
    methanamine N-oxide (PIN)' (the Blue Book) cites no C locant. A ring atom or
    a heteroatom can ('N,1-bis(4-chlorophenyl)methanimine (PIN)'). A charged
    atom (an N-oxide oxygen) is not a substituent prefix: False."""
    atom = mol.GetAtomWithIdx(sub_idx)
    if atom.GetFormalCharge() != 0 or atom.GetAtomicNum() == 1:
        return False
    return not (atom.GetAtomicNum() == 6 and not atom.IsInRing())


def _group_atoms_reached_from(mol, start_atoms, groups) -> set:
    """The atoms of the principal group joined to ``start_atoms`` (the parent chain)
    through non-carbon group atoms: the nitrogen of '-sulfonamide' sits on the sulfur,
    not on the carbon, yet it is a position of the parent compound
    ('N-hydroxymethanesulfonamide (PIN)', the Blue Book). The walk never passes
    through a carbon or a ring atom, so the far side of an anhydride or ester oxygen
    and a ring stay out."""
    start = {int(a) for a in start_atoms}
    seen: set = set()
    stack = [nb.GetIdx() for a in start for nb in mol.GetAtomWithIdx(a).GetNeighbors()
             if nb.GetIdx() in groups and nb.GetIdx() not in start]
    while stack:
        idx = stack.pop()
        if idx in seen:
            continue
        atom = mol.GetAtomWithIdx(idx)
        if atom.IsInRing():
            continue
        seen.add(idx)
        if atom.GetAtomicNum() == 6:
            continue
        stack.extend(nb.GetIdx() for nb in atom.GetNeighbors()
                     if nb.GetIdx() in groups and nb.GetIdx() not in start)
    return seen


def mononuclear_parent_locant_required(features) -> bool:
    """True when a substituent on a ONE-ATOM chain parent must cite its locant '1'.

    (the Blue Book) omits the locant '1' "in substituted
    mononuclear parent hydrides" ('chloromethane (PIN)') -- parent hydrides only;
    a parent with a suffix ('methanamine', a functionalized parent hydride,
    ) is decided by: "Locants are omitted when
    no isomer can be generated by moving suffixes and/or prefixes (if any) from
    their position to another or by interchanging them between two different
    positions"; "Locants are required for related compounds
    where additional substitutable positions are available, for example acetamide".
    The positions of the parent compound are the carbon and the suffix nitrogen(s) --
    those on the carbon and those the principal group joins to it, as the nitrogen of
    '-sulfonamide' on its sulfur (user ruling D3, 2026-10-02: '1-chloromethane-
    sulfonamide'; "Method (1) generates preferred IUPAC names"
    , prints '(1) (1-cyclohexylmethanesulfonamido)acetic acid'):

    * a C-prefix could move to a suffix N that holds a hydrogen --
      '1-hydrazinylmethanamine (PIN)';
    * an N-prefix could move to the carbon when the carbon holds a hydrogen and the
      prefix keeps the parent (``_movable_to_parent_carbon``) --
      '(1E)-1-[...]-N-[...]methanimine (PIN)', 'N,1-bis(4-chlorophenyl)-
      methanimine (PIN)';
    * an amine or imine on the carbon always cites it (USER ruling 2026-12-18
      "Numerical locants, including '1' in the case of amines derived from mononuclear
      parent hydrides, are used ..."), also when its nitrogen is fully substituted:
      'N,N-dimethyl-1-phenylmethanamine'; the book examples that omit it ('cyano-N,N-
      dimethylmethanamine N-oxide (PIN)', '(Z)-N-hydroxy(4-chlorophenyl)(phenyl)
      methanimine (PIN)') are overruled.

    Hydrogens on a chalcogen are not substitutable, so 'chloromethanol'
    keeps its omission. Hydrogens are read with their graph neighbours, so an explicit
    [H] that carries a double-bond descriptor counts. Carbon atoms of a group match
    are the substituents' attachment atoms (a ketone match spans both flanking
    carbons), not positions of the parent; ring atoms belong to a ring substituent.
    (The carbon test is defensive and mutation-surviving today: every flanking carbon
    found on a one-carbon parent was a ring atom, which the ring test already skips --
    'cyclohexyl(phenyl)methanone' is the witness for the pair.) Deny-by-default:
    anything not established returns False, which keeps the existing omission."""
    caps = _SUFFIX_NITROGEN_CAPS.get()
    try:
        mol = getattr(features, "mol", None)
        chain = list(getattr(features, "principal_chain", None) or ())
        if mol is None or len(chain) != 1:
            return False
        if (getattr(features, "is_cyclic", False)
                and not getattr(features, "chain_is_parent", False)):
            return False
        parent = int(chain[0])
        groups = set()
        for match in (getattr(features, "principal_group_atoms", None) or ()):
            groups.update(int(i) for i in match)
        groups.discard(parent)
        c_atom = mol.GetAtomWithIdx(parent)
        c_subs = [nb.GetIdx() for nb in c_atom.GetNeighbors()
                  if nb.GetAtomicNum() > 1 and nb.GetIdx() not in groups]
        if not c_subs:
            return False
        c_h = c_atom.GetTotalNumHs(includeNeighbors=True)
        reached = _group_atoms_reached_from(mol, (parent,), groups)
        suffix_ns = []
        for idx in groups:
            atom = mol.GetAtomWithIdx(idx)
            if (atom.GetSymbol() in CHALCOGENS or atom.GetAtomicNum() in (1, 6)
                    or atom.IsInRing()):
                continue
            direct = mol.GetBondBetweenAtoms(parent, idx) is not None
            if not direct and idx not in reached:
                continue
            suffix_ns.append((atom, direct))
        # USER ruling 2026-12-18: an amine or imine on the one-carbon parent always cites the carbon's locant '1',
        # also when its nitrogen is fully substituted. (the Blue Book): "Numerical locants,
        # including '1' in the case of amines derived from mononuclear parent hydrides, are used to denote
        # substitution on atoms of the parent hydride and 'N' locants for substitution on the nitrogen atom";
        # '1,1-dimethyl-N-phenylsilanimine (PIN)'. The examples that omit it are
        # overruled.
        if (getattr(features, "principal_group", None) in _AMINE_OR_IMINE_GROUPS
                and any(direct for _atom, direct in suffix_ns)):
            return True
        for n_atom, direct in suffix_ns:
            n_h = n_atom.GetTotalNumHs(includeNeighbors=True)
            movable = [_movable_to_parent_carbon(mol, n_atom.GetIdx(), nb.GetIdx())
                       for nb in n_atom.GetNeighbors()
                       if nb.GetIdx() != parent and nb.GetAtomicNum() > 1
                       and (direct or nb.GetIdx() not in groups)]
            if caps:
                n_h -= len(caps)
                movable.extend(caps)
            n_h += _hydron_on(n_atom)
            if n_h > 0:
                return True                  # a C-prefix could move to the N
            if c_h > 0 and any(movable):
                return True                  # an N-prefix could move to the C
    except Exception:  # noqa: BLE001 -- deny by default
        return False
    return False


def l6_ring_parent_one_substitutable_atom(mol, ring_atoms: Iterable[int]) -> bool:
    """() for a RING parent hydride named with its substituent
    prefixes only (no suffix): the unsubstituted ring's substitutable hydrogens all sit
    on one ring atom -- 'chlorotrioxetane (PIN) (not 4-chloro-1,2,3-trioxetane)'
    , 'dichlorotrioxetane (PIN)'. A ring atom's substitutable
    hydrogens are its hydrogens plus its bonds to atoms outside the ring; hydrogens on
    chalcogens are not substitutable. Deny-by-default: forced locants, an
    isotopic scope, an isotope or a stereo mark on the ring, a charge, or any error."""
    try:
        if mol is None or locants_are_forced() or scope_has_isotopic_modification():
            return False
        ring = {int(a) for a in ring_atoms}
        if not ring:
            return False
        holders = 0
        for a in ring:
            atom = mol.GetAtomWithIdx(a)
            if (atom.GetIsotope() or atom.GetFormalCharge()
                    or atom.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED):
                return False
            if atom.GetSymbol() in CHALCOGENS:
                continue
            outside = sum(1 for n in atom.GetNeighbors() if n.GetIdx() not in ring)
            if atom.GetTotalNumHs() + outside > 0:
                holders += 1
        return holders == 1
    except Exception:  # noqa: BLE001 -- deny by default
        return False


def _has_letter_locant(locants: Iterable) -> bool:
    """A non-plain-numeric locant (``N``, ``N1``, ``1'``, ``O``) is always essential.

    ``N,N'-dimethylurea`` and ``N-methylthiourea`` keep their italic-``N`` locants,
    and a primed locant belongs to a ring assembly or multiplicative name, both of
    which always cite. (The MONOsubstituted urea ``methylurea`` omits its locant, but
    by the separate composer-level rule that never lets a
    letter locant reach this scope, not by this predicate.)
    """
    for loc in locants:
        if isinstance(loc, bool):
            return True
        if isinstance(loc, int):
            continue
        if loc is None:
            return True
        if not str(loc).strip().isdigit():
            return True
    return False


# --------------------------------------------------------------------------------- #
# as an AMBIENT SCOPE #
# --------------------------------------------------------------------------------- #
# Some essential-locant facts are known only OUTSIDE the naming call that has to honour
# them. The isotope path is the measured case: ``rules/isotopes.py`` strips every label,
# names the isotope-FREE skeleton, then splices the descriptor into the finished string.
# The licences run deep inside that skeleton naming and receive a molecule with
# ``GetIsotope() == 0`` everywhere, so every ``has_isotope`` argument they compute is
# structurally False. Measured with a trace validated on 2 known positives + 1 negative:
# ``scope_forces_locants`` IS reached for a labelled benzene and receives
# ``has_isotope=False``.
#
# So we shipped ``hexamethyl(13C1)benzene`` and ``(2-13C1)cyclohexanol`` against
# *"In preferred IUPAC names, locants are omitted if no
# locants are necessary in unmodified names. However, if isotopic modification requires a
# locant to specify its position, then all locants must be specified and none are
# omitted."* -- whose own example prints the elided form as the rejected one:
# ``(2-13C)ethan-1-ol [not (2-13C)ethanol]``.
#
# Patching each guard cannot work: by the time a licence runs, the isotope is gone. The
# fact has to be carried DOWN from where it is known. A ContextVar is the mechanism --
# it is exactly "this whole naming scope contains an essential locant", which is the
# sentence is made of, and it is async/thread-safe so concurrent naming cannot
# leak state between callers.
#
# ⚠ IT IS DELIBERATELY CONDITIONAL, NOT A BLANKET "isotope => cite". fires
# only when the modification *requires a locant to specify its position*. When every
# candidate position is equivalent, no locant is needed and the parent keeps its licensed
# omission -- prints ``(2H6)benzene (PIN)``, and
# ``(13C1)benzenehexol`` is correct today for exactly that reason (all six ring positions
# are one orbit, so there is only one isotopomer). ``rules/isotopes.py`` therefore enters
# this scope only after its own descriptor enumeration has *established* that a locant is
# required -- i.e. only when the locant-free descriptor failed to round-trip.
_FORCED_LOCANT_REASON: "contextvars.ContextVar[Optional[str]]" = contextvars.ContextVar(
    "orthonym_forced_locant_reason", default=None
)


def forced_locant_scope(reason: str):
    """Declare that this naming scope contains an essential locant.

    Every licence must consult :func:`locants_are_forced` and decline while
    this is active. ``reason`` is free text for debugging (e.g. ``"isotope"``); it is
    never parsed.
    """
    return var_scope(_FORCED_LOCANT_REASON, reason)


def locants_are_forced() -> bool:
    """True when an enclosing :func:`forced_locant_scope` is active.

    A licence that does not consult this will silently elide a locant the Blue Book
    requires, and neither (``namer.py`` states verbatim that it *"ignores
    isotopes"*) nor the gold set can see it.
    """
    return _FORCED_LOCANT_REASON.get() is not None


def forced_locant_reason() -> "Optional[str]":
    """The active reason, or None. Diagnostics only."""
    return _FORCED_LOCANT_REASON.get()


# --------------------------------------------------------------------------------- #
# "THIS NAMING SCOPE IS ISOTOPICALLY MODIFIED" -- weaker than forced_locant_scope     #
# --------------------------------------------------------------------------------- #
# ⚠ MEASURED 2026-07-29 (Phase C Task 5a). ``forced_locant_scope`` above is NOT
# sufficient for every licence, because ``rules/isotopes.py`` enters it *conditionally*
# -- only once ``_enumerate`` has established that the descriptor needs a locant
# (``loc_rank >= 1``). A validated trace at the two live substituent sites recorded, for
# ``FC(F)(F)[13C](F)(F)C1CCCCC1``:
#
#     locants_are_forced() == False   and   every GetIsotope() in the scope == 0
#
# i.e. BOTH signals a licence could consult are negative, yet the finished name really
# does carry ``(13C1)``. Wiring on ``locants_are_forced()`` alone therefore
# turned ``(1,1,2,2,2-pentafluoro(13C1)ethyl)cyclohexane`` into
# ``(pentafluoro(13C1)ethyl)cyclohexane`` -- stripping the only locants left in a scope
# that carries an isotopic modification, which is what
# forbids: *"if isotopic modification requires a locant to specify its position, then
# all locants must be specified and none are omitted."* The ethyl group's two carbons
# are NOT equivalent, so the position does have to be stated, and the Blue Book's own
# locant-free precedent ``(2H6)benzene (PIN)`` is licensed precisely
# because all six positions ARE equivalent.
#
# Nothing could catch this: "ignores isotopes" (``namer.py`` verbatim), the
# name round-trips cleanly through OPSIN either way, and gold exposure for the whole
# class is zero.
#
# So this is a SEPARATE, WEAKER declaration: *"an isotopic descriptor will be spliced
# into this scope"*, made unconditionally by the isotope decorator. A licence consults
# it when it is about to empty a scope of ALL its locants. It is deliberately NOT
# folded into ``forced_locant_scope``, because that would also gag the licences whose
# locant-free form is CORRECT under -- ``(13C1)benzenehexol`` and
# ``(2H6)benzene`` -- which is why ``rules/benzene.py`` still consults only
# ``locants_are_forced()``.
_ISOTOPIC_NAMING_SCOPE: "contextvars.ContextVar[Optional[str]]" = contextvars.ContextVar(
    "orthonym_isotopic_naming_scope", default=None
)


def isotopic_scope_reason() -> Optional[str]:
    """The reason of the open isotopic naming scope, or None outside one (a memo key tag, ``assembly.memo._ck``)."""
    return _ISOTOPIC_NAMING_SCOPE.get()


def isotopic_naming_scope(reason: str = "isotope"):
    """Declare that an isotopic descriptor will be spliced into this naming scope.

    Entered UNCONDITIONALLY by ``rules/isotopes.py`` around its skeleton naming,
    because the labels are stripped before naming and are therefore invisible to
    every structural test further down.
    """
    return var_scope(_ISOTOPIC_NAMING_SCOPE, reason)


#: The reason of the isotopic scope that a decorator re-runs a skeleton under when no descriptor reads back on
#: the skeleton named without it: the stereodescriptor of a lone stereo bond of a chain prefix carries its
#: locant (:func:`scope_cites_stereo_locants`).
ISOTOPIC_STEREO_LOCANTS = "isotope+stereo-locants"


def scope_cites_stereo_locants() -> bool:
    """True inside the isotopic scope the decorator re-runs a skeleton under (``ISOTOPIC_STEREO_LOCANTS``).

    Locants, Omission of locants (see also), (the Blue Book):
    "if isotopic modification requires a locant to specify its position, then all locants must be
    specified and none are omitted". A bare '(E)' of the one stereogenic bond of a chain prefix is read by
    OPSIN onto another double bond of the chain once the labels make that bond stereogenic ('(1,2-2H2)' on
    C1=C2), so the descriptor of such a prefix carries its locant, and only then: the labels are stripped
    before the skeleton is named, so the decorator names the skeleton as the unmodified name has it first and
    re-runs it under this scope when nothing reads back."""
    return _ISOTOPIC_NAMING_SCOPE.get() in (ISOTOPIC_STEREO_LOCANTS, ISOTOPIC_STEREO_HYDRO_LOCANTS)


#: The reason of the isotopic scope the decorator re-runs a skeleton under when no descriptor reads back on a name
#: that cites a fully saturated ring system by the count form of the hydro prefix with no locants
#: (``decahydronaphthalene``): the hydro locants are cited (:func:`scope_cites_hydro_locants`).
ISOTOPIC_HYDRO_LOCANTS = "isotope+hydro-locants"


#: The reason of the stereo retry (``ISOTOPIC_STEREO_LOCANTS``) made inside the hydro-locants try
#: (``ISOTOPIC_HYDRO_LOCANTS``): both declarations hold, so the retry keeps the hydro locants the try cites.
ISOTOPIC_STEREO_HYDRO_LOCANTS = "isotope+stereo-locants+hydro-locants"


def scope_cites_hydro_locants() -> bool:
    """True inside the isotopic scope the decorator re-runs a skeleton under (``ISOTOPIC_HYDRO_LOCANTS``).

    Locants, Omission of locants, (the Blue Book): "if isotopic modification
    requires a locant to specify its position, then all locants must be specified and none are omitted". A label on
    a ring atom that the hydro prefix of a fully saturated ring system saturates needs the locant of that atom, so
    the hydro prefix of the skeleton cites its locants ('1,2,3,4,4a,5,6,7,8,8a-decahydro(5,5-2H2)naphthalene'),
    which OPSIN reads where it refuses a descriptor after the count form ('decahydro(1,1-2H2)naphthalene').
    The labels are stripped before the skeleton is named, so the decorator names the skeleton as the unmodified
    name has it first and re-runs it under this scope when nothing reads back."""
    return _ISOTOPIC_NAMING_SCOPE.get() in (ISOTOPIC_HYDRO_LOCANTS, ISOTOPIC_STEREO_HYDRO_LOCANTS)


def scope_has_isotopic_modification() -> bool:
    """True when an enclosing :func:`isotopic_naming_scope` is active.

    A licence that would leave a scope with ZERO locants must decline on this
    . A licence whose locant-free form stays correct under
    (all candidate positions in one orbit) must NOT -- see the comment
    above for why this is separate from :func:`locants_are_forced`.
    """
    return _ISOTOPIC_NAMING_SCOPE.get() is not None


# --------------------------------------------------------------------------------- #
# "THE PARENT HYDRIDE ITSELF CARRIES A POSITIONAL ISOTOPE" -- stronger than          #
# forced_locant_scope, for the licences that restore a PARENT's OWN omitted locant   #
# --------------------------------------------------------------------------------- #
# ⚠ MEASURED 2026-09-22 (v52 a phase Task 4). :func:`locants_are_forced` above is
# TRUE whenever ANY locant in the whole naming is forced -- including a locant that a
# label buried in a SUBSTITUENT needs (``(1,1,2,2,2-pentafluoro(1-13C)ethyl)benzene``:
# the ¹³C sits on the ethyl's C1, so ``forced_locant_scope`` is entered, yet the
# benzene ring is symmetric and its monosubstituted-prefix locant must stay omitted).
# The licences that only ever restore a SUFFIX/ambient locant already in the parent's
# own scope (L3, L4, ``handlers/_handler_shared.py:440``, ``should_omit_locant_one``
# Rule 3b) may consult the weaker :func:`locants_are_forced`. But a licence that
# restores the PARENT's OWN substituent-position locant -- ``should_omit_locant_one``
# Rule 4 (monosubstituted carbocyclic ring) and the ylidene-hydrazine handler -- must
# fire ONLY when the isomerism is real, i.e. when the PARENT SKELETON ITSELF carries
# the positional label ("Locants are not omitted when there is a
# possibility of isomers"): ``1-(79Br)bromo(2-13C)benzene`` (ring carbon labelled) but
# NOT ``(pentafluoro(1-13C)ethyl)benzene`` (substituent carbon labelled). This flag is
# entered by ``rules/isotopes.py`` alongside ``forced_locant_scope``, but ONLY when a
# labelled atom sits on the parent skeleton (see ``_parent_carries_positional_isotope``).
_ISOTOPE_PARENT_POSITIONAL: "contextvars.ContextVar[Optional[str]]" = (
    contextvars.ContextVar("orthonym_isotope_parent_positional", default=None))


def isotope_parent_positional_scope(reason: str = "isotope"):
    """Declare that the PARENT skeleton being named carries a positional isotope
    label. Entered by ``rules/isotopes.py`` alongside
    :func:`forced_locant_scope`, and only when a labelled atom sits on the parent
    hydride itself, so a licence that restores the parent's OWN
    substituent-position locant can decline without over-citing the cases where the
    label sits in a substituent (see the module comment above)."""
    return var_scope(_ISOTOPE_PARENT_POSITIONAL, reason)


def parent_scope_has_positional_isotope() -> bool:
    """True when an enclosing :func:`isotope_parent_positional_scope` is active."""
    return _ISOTOPE_PARENT_POSITIONAL.get() is not None


@contextlib.contextmanager
def parent_positional_scope(reason: str):
    """Declare that a suffix of the PARENT hydride being named cites a locant (an ionic centre,
    ): every licence of is off, the licences that restore
    the parent's own substituent-position locant included. Without a feature at a cited
    position the parent has one kind of position and omits the
    locant ('methylcyclohexane'); with it ('1-methylcyclohexan-1-ide') the positions differ."""
    with forced_locant_scope(reason), isotope_parent_positional_scope(reason):
        yield


# The labelled molecule itself, declared by ``rules/isotopes.py`` around the same
# forced re-render. ``_parent_carries_positional_isotope`` above is a structural proxy
# (any ring atom or labelled heteroatom counts as "parent"), so a deuterium on a
# substituent ring sets the parent-positional flag too. A producer that knows its
# parent atoms can ask the exact question instead: does a label sit on THESE atoms?
_ISOTOPE_LABELLED_ORIGINAL: "contextvars.ContextVar[Optional[Chem.Mol]]" = (
    contextvars.ContextVar("orthonym_isotope_labelled_original", default=None))


def isotope_labelled_original_scope(original):
    """Declare the labelled molecule whose isotope-stripped skeleton is being named
    (entered by ``rules/isotopes.py`` with :func:`isotope_parent_positional_scope`)."""
    return var_scope(_ISOTOPE_LABELLED_ORIGINAL, original)


def _heavy_with_label_counts(original):
    """``original`` without its hydrogens and isotopes, each heavy atom carrying the number of isotopically
    modified atoms it stands for (itself and its isotopic hydrogens) as the property ``_orthonym_labelled``
    and their nuclides as ``_orthonym_nuclides`` ('6:13;1:2', atomic number and mass number)."""
    tagged = Chem.RWMol(original)
    for atom in tagged.GetAtoms():
        if atom.GetAtomicNum() == 1:
            continue
        nuclides = ([(atom.GetAtomicNum(), atom.GetIsotope())] if atom.GetIsotope() else []) + [
            (1, nb.GetIsotope()) for nb in atom.GetNeighbors() if nb.GetAtomicNum() == 1 and nb.GetIsotope()]
        if nuclides:
            atom.SetIntProp("_orthonym_labelled", len(nuclides))
            atom.SetProp("_orthonym_nuclides", ";".join("%d:%d" % nz for nz in nuclides))
    for atom in tagged.GetAtoms():
        atom.SetIsotope(0)
    params = Chem.RemoveHsParameters()
    params.removeIsotopes = True
    return Chem.RemoveHs(tagged.GetMol(), params)


def _without_bond_orders(mol):
    """``mol`` with every bond single and no atom aromatic: the graph of the compound, whatever the Kekule
    alternation or aromaticity perception of the drawing it came from."""
    plain = Chem.RWMol(mol)
    for bond in plain.GetBonds():
        bond.SetBondType(Chem.BondType.SINGLE)
        bond.SetIsAromatic(False)
    for atom in plain.GetAtoms():
        atom.SetIsAromatic(False)
    return plain.GetMol()


def isotope_label_on_atoms(mol, atoms, original=None, any_drawing: bool = False) -> bool:
    """True when a label of the declared labelled molecule sits on one of ``atoms``
    of ``mol`` (the isotope-stripped molecule being named): a labelled atom, or a
    labelled hydrogen bonded to it. ``mol`` is mapped onto the labelled molecule by
    substructure match (every match, so a symmetric parent is read the same either
    way). False when no labelled molecule is declared or ``mol`` does not map.
    ``original`` is the labelled molecule to read when the caller has it (the
    ambient one is the forced re-render's, :func:`isotope_labelled_original_scope`).
    With ``any_drawing`` a ``mol`` that does not map as drawn (a producer that hands on a Kekule form of an
    aromatic ring) is mapped again on the graphs of both without bond orders."""
    original = original if original is not None else _ISOTOPE_LABELLED_ORIGINAL.get()
    if original is None or mol is None or not atoms:
        return False
    try:
        heavy = _heavy_with_label_counts(original)
        wanted = [int(a) for a in atoms]
        matches = same_graph_matches(heavy, mol)
        if not matches and any_drawing:
            heavy = _without_bond_orders(heavy)
            matches = same_graph_matches(heavy, _without_bond_orders(mol))
        for match in matches:
            if any(heavy.GetAtomWithIdx(match[i]).HasProp("_orthonym_labelled")
                   for i in wanted if i < len(match)):
                return True
    except Exception:  # noqa: BLE001 -- no answer is "not labelled"
        return False
    return False


# --------------------------------------------------------------------------------- #
# "THE RETAINED TWO-CARBON PARENT ITSELF CARRIES AN ISOTOPE LABEL"                    #
# --------------------------------------------------------------------------------- #
# (the Blue Book) omits the substituent locants of the retained two-carbon
# parents ('difluoroacetic acid (PIN) (not 2,2-difluoroacetic acid)'): their one kind of
# substitutable hydrogen is the one of C-2. withdraws every omission once the
# isotopic modification needs a locant -- "all locants must be specified and none are omitted"
# -- and scopes that to "the parent structure or ... a unit of structure as
# defined by its appropriate enclosing marks": the locants of the parent are cited when the label
# sits on the parent ('2-hydroxy(2,2-2H2)acetic acid'), not when it sits in a substituent unit
# that has its own marks ('[3,4-dihydro(7-2H)-2H-1-benzopyran-2-yl]acetic acid'). Like the scope
# above for the parent's own substituent-position locant, this one is entered by
# ``rules/isotopes.py`` alongside ``forced_locant_scope`` and only when the label sits on the
# parent (``rules.isotope_licence.retained_c2_unit_carries_isotope``); the producers of the retained parents read it
# through ``composition_primitives.retained_acetic_from_prefixes``.
_ISOTOPE_RETAINED_C2_LABEL: "contextvars.ContextVar[Optional[str]]" = (
    contextvars.ContextVar("orthonym_isotope_retained_c2_label", default=None))


def isotope_retained_c2_unit_scope(reason: str = "isotope"):
    """Declare that an isotope label sits on a two-carbon unit that a retained parent names
    ('acetic acid', 'acetonitrile', 'acetaldehyde', 'acetate'), so its omitted substituent locants
    are restored. Entered by ``rules/isotopes.py`` with
    :func:`forced_locant_scope`."""
    return var_scope(_ISOTOPE_RETAINED_C2_LABEL, reason)


def retained_c2_unit_has_isotope_label() -> bool:
    """True when an enclosing :func:`isotope_retained_c2_unit_scope` is active."""
    return _ISOTOPE_RETAINED_C2_LABEL.get() is not None


def scope_forces_locants(
    *,
    prefix_locants,
    suffix_locants,
    stereo_text,
    has_indicated_h,
    has_isotope,
    is_multiplicative,
    is_ring_assembly,
    has_skeletal_replacement,
) -> bool:
    """() -- the deny-default itself.

    True => cite EVERY locant in this scope, licence or not.

    Plain numeric locants alone never force: those are exactly what a
    licence is permitted to omit. What forces is anything *essential* in the same
    scope -- a letter or primed locant, a stereodescriptor that needs a locant, or one
    of the hard overrides of derivation Part C (indicated/added hydrogen; isotopic
    labels -- *"if isotopic modification requires a locant to
    specify its position"*; multiplicative names; ring assemblies; skeletal
    replacement --, whose sentence *"Once a structure modified
    by skeletal replacement ('a') prefixes has been named and numbered, it is
    considered to be a new parent hydride. As locants assigned to heteroatoms are
    essential, all locants must be cited as defined in "* is the override;
    the same line *opens* with the unrelated element-seniority order, ``F > Cl > Br >
    ...``, but that is not the clause being cited here).

    **Fail-closed:** any argument that is ``None`` -- i.e. the caller could not
    establish it -- returns True.
    """
    args = (prefix_locants, suffix_locants, stereo_text, has_indicated_h,
            has_isotope, is_multiplicative, is_ring_assembly,
            has_skeletal_replacement)
    if any(a is None for a in args):
        return True

    if (has_indicated_h or has_isotope or is_multiplicative
            or is_ring_assembly or has_skeletal_replacement):
        return True
    if str(stereo_text).strip():
        return True
    return bool(_has_letter_locant(prefix_locants) or _has_letter_locant(suffix_locants))


def l3_monosubstituted_locant_omitted(
    parent,
    *,
    n_substitutions,
    prefix_locants,
    suffix_locants,
    parent_cites_locants,
    stereo_text,
    has_indicated_h,
    has_isotope,
    is_multiplicative: bool = False,
    is_ring_assembly: bool = False,
    has_skeletal_replacement: bool = False,
) -> bool:
    """ -- the WHOLE licence, for ONE substitution.

        "The locant is omitted in monosubstituted symmetrical parent hydrides or
         parent compounds where there is only one kind of substitutable hydrogen."

    True => that single locant is omitted. The orbit test itself is NOT re-derived
    here: it is :func:`l3_one_kind_of_substitutable_h`, the one place the licence
    lives. This function adds the three things the orbit test deliberately leaves to
    its caller (its own docstring says so): that the substitution really is *mono*,
    that nothing else in the scope forces locants, and the two ambient
    scopes.

    ``parent`` is the **parent hydride or parent compound** -- the molecule with the
    ONE substitution REMOVED -- because that is what the rule's own examples measure:

    ==========================  ==================================  =============
    printed PIN                 ``parent``                          orbit test
    ==========================  ==================================  =============
    ``pyrazinecarboxylic acid`` pyrazine (parent **hydride**)       4 CH, 1 orbit
    ``chloropropanedioic acid`` propanedioic acid (parent **cpd**)  C2 only
    ``chlorobutanedioic acid``  butanedioic acid                    C2/C3, 1 orbit
    ``methylurea``              urea                                2 NH2, 1 orbit
    ==========================  ==================================  =============

    ★ **The boundary the whole task turns on**, and it falls out of with no
    special case: propanedioic acid's two acid O-H are on a chalcogen and are NOT
    substitutable, leaving C2 as the only kind, so the licence fires. Propane**diamide**
    has C2 *and* two amide N-H -- neither a chalcogen H nor a formyl H, so they count --
    giving two kinds, so it is denied and ``2-methylpropanediamide`` keeps
    its locant. ``N1,N3-dimethylpropanediamide (PIN)`` proves independently
    that an amide N-H is substitutable. ⚠ Do NOT "fix" the chalcogen exclusion to make
    trisulfane work: it is load-bearing HERE, and ``methyltrisulfane`` is licensed by a
    different sub-rule (unimplemented) -- see
    `internal notes`.

    ⚠ **This licence is orthogonal to (``_ring_suffix_locant_is_trivial``),
    which is restricted to saturated all-carbon monocycles and therefore cannot reach a
    heteroarene. L3 is what licenses ``pyrazinecarboxylic acid`` while
    ``piperidine-1-carbonitrile`` correctly keeps its locant -- piperidine's
    N-H, C2/C6, C3/C5 and C4 are FOUR orbits. Neither rule may be widened into the
    other; the orbit predicate is the only thing separating those two rings.

    Args:
        parent: the parent hydride / parent compound, substitution removed.
        n_substitutions: how many decorations sit on ``parent``. The rule says
            *"monosubstituted"*, so anything but exactly 1 denies. Passed
            separately from the locant lists because a decoration whose locant was
            already elided upstream contributes no locant, and counting locants
            alone would read a disubstituted parent as mono.
        prefix_locants: locants of substituent prefixes in this scope.
        suffix_locants: locants of suffixes in this scope.
        parent_cites_locants: True when the parent name itself already cites a
            locant -- a heteroatom locant set (``1,4-dioxane``), an added/indicated
            hydrogen, or an unsaturation locant. then
            restores every locant in the scope, so the licence declines. Every one of
            the Blue Book's five printed L3 positives has a locant-free parent name
            (pyrazine, urea, disiloxane, coronene, propanedioic acid), so this is the
            deny-by-default side of a boundary the source does not print, and it is
            recorded as such rather than as a verified rule.
    """
    # as an AMBIENT scope -- ``rules/isotopes.py`` names an
    # isotope-STRIPPED skeleton, so every structural isotope test further down reads
    # 0 even for a labelled input and cannot be the guard.
    if locants_are_forced():
        return False
    # ⚠ AND the weaker declaration. Measured 2026-07-29 (Task 5a): the isotope
    # decorator enters ``forced_locant_scope`` only CONDITIONALLY, so
    # ``locants_are_forced()`` alone is False for a labelled molecule whose finished
    # name still carries ``(13C1)``. This licence empties its scope of ALL locants,
    # which is exactly what forbids when an isotopic
    # modification needs a locant, so it must decline on the weaker flag too.
    if scope_has_isotopic_modification():
        return False

    if parent is None:
        return False
    if isinstance(n_substitutions, bool) or not isinstance(n_substitutions, int):
        return False
    if n_substitutions != 1:
        return False

    prefix_locants = list(prefix_locants or [])
    suffix_locants = list(suffix_locants or [])
    # Exactly ONE cited locant in the scope -- the one this licence would omit.
    # Emptying a scope that cites two locants is not what licenses.
    if len(prefix_locants) + len(suffix_locants) != 1:
        return False

    if parent_cites_locants:
        return False

    if scope_forces_locants(
        prefix_locants=prefix_locants,
        suffix_locants=suffix_locants,
        stereo_text=stereo_text,
        has_indicated_h=has_indicated_h,
        has_isotope=has_isotope,
        is_multiplicative=is_multiplicative,
        is_ring_assembly=is_ring_assembly,
        has_skeletal_replacement=has_skeletal_replacement,
    ):
        return False

    if prefix_locants and _is_mancude_heteromonocycle(parent):
        return False

    return l3_one_kind_of_substitutable_h(parent)


def _is_mancude_heteromonocycle(parent) -> bool:
    """True when ``parent`` is exactly one mancude ring holding a heteroatom.

    A PREFIX on such a ring cites its locant even when the ring has one kind of
    substitutable hydrogen: "Method (1), (3), or (5) leads to
    preferred IUPAC names" prints '(1) 2-[(pyridin-3-yl)oxy]pyrazine (PIN)'
    . The licence keeps the rows it prints: a suffix on the same
    ring, 'pyrazinecarboxylic acid (PIN)', and a prefix on a carbocycle,
    'chlorocoronene (PIN)'; a saturated ring is not mancude, 'phenyloxirane
    (PIN)'. User ruling D1 (2026-10-02): the printed PINs are followed.
    Mancude is read as every ring atom aromatic. Any failure answers True, which
    keeps the locant (deny-by-default)."""
    try:
        n = parent.GetNumAtoms()
        rings = parent.GetRingInfo().AtomRings()
        if len(rings) != 1 or len(rings[0]) != n:
            return False
        atoms = list(parent.GetAtoms())
        return (all(a.GetIsAromatic() for a in atoms)
                and any(a.GetAtomicNum() != 6 for a in atoms))
    except Exception:  # noqa: BLE001 -- deny-by-default: keep the locant
        return True


def _one_substituent_removed(mol, parent_atoms: FrozenSet[int]) -> bool:
    """Structural proof of *"monosubstituted"* for.

    True iff the atoms OUTSIDE ``parent_atoms`` form exactly **one** connected
    component joined to the parent by exactly **one** bond -- i.e. the parent bears
    exactly one substituent group.

    This is what makes ``n_substitutions`` a measurement rather than a caller's
    belief. It also rejects the two shapes that would otherwise read as "one":
    several separate decorations (``3,3,3-trifluoro...`` removes THREE fluorines =
    three components) and a group bonded twice (a fused/bridging ring, two
    attachment bonds), neither of which licenses.
    """
    if mol is None:
        return False
    n = mol.GetNumAtoms()
    outside = [i for i in range(n) if i not in parent_atoms]
    if not outside:
        return False                      # nothing substituted -> no locant to omit
    outside_set = set(outside)

    # Exactly one attachment bond between the parent and everything outside it.
    attachments = 0
    for bond in mol.GetBonds():
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if (a in parent_atoms) != (b in parent_atoms):
            attachments += 1
            if attachments > 1:
                return False
    if attachments != 1:
        return False

    # ...and the outside atoms are ONE connected component.
    seen = {outside[0]}
    stack = [outside[0]]
    while stack:
        cur = stack.pop()
        for nb in mol.GetAtomWithIdx(cur).GetNeighbors():
            j = nb.GetIdx()
            if j in outside_set and j not in seen:
                seen.add(j)
                stack.append(j)
    return len(seen) == len(outside_set)


def l3_locant_omitted_for_parent_atoms(
    mol,
    parent_atoms,
    *,
    prefix_locants,
    suffix_locants,
    parent_cites_locants,
    stereo_text,
    is_multiplicative: bool = False,
    is_ring_assembly: bool = False,
    has_skeletal_replacement: bool = False,
) -> bool:
    """ where the parent is given as an ATOM SET.

    The one entry point both live call sites use. It performs the parent surgery --
    delete every atom outside ``parent_atoms``, letting RDKit restore the implicit
    hydrogens that the substituent had displaced -- and derives the two arguments a
    caller must not be trusted with:

    * ``n_substitutions``, proven by :func:`_one_substituent_removed`;
    * ``has_isotope``, read off the real (undeleted) molecule, because the parent
      copy may not carry the label.

    Returns False -- retain the locant -- on any failure to establish the structure,
    including a sanitization failure on the reconstructed parent.

    ⚠ ``parent_atoms`` is the parent **hydride or compound** in the rule's sense: for
    ``pyrazinecarboxylic acid`` it is the six RING atoms only (the ``-carboxylic acid``
    carbon is the substitution), while for ``chloropropanedioic acid`` it is the chain
    **plus** both ``-COOH`` groups (the chloro is the substitution). Getting that
    boundary wrong silently changes which molecule the orbit test measures.
    """
    if mol is None or parent_atoms is None:
        return False
    try:
        parent_set = frozenset(int(i) for i in parent_atoms)
    except (TypeError, ValueError):
        return False
    n_atoms = mol.GetNumAtoms()
    if not parent_set or any(i < 0 or i >= n_atoms for i in parent_set):
        return False

    if not _one_substituent_removed(mol, parent_set):
        return False

    rw = Chem.RWMol(mol)
    # The parent compound is the parent with a hydrogen atom in place of the substitution, and the rule counts
    # kinds of substitutable hydrogen, a property of the constitution: the attachment atom takes its hydrogen back
    # (a bracket atom such as '[C@@H]' keeps a fixed count, which left a radical '[CH]'), and stereo marks are
    # cleared, as a descriptor adds no locant (decision 2026-12-07, the Blue Book).
    for idx in parent_set:
        a = rw.GetAtomWithIdx(idx)
        a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
        if any(nb.GetIdx() not in parent_set for nb in a.GetNeighbors()):
            a.SetNoImplicit(False)
            a.SetNumExplicitHs(0)
    for b in rw.GetBonds():
        b.SetStereo(Chem.BondStereo.STEREONONE)
    for idx in sorted(range(n_atoms), reverse=True):
        if idx not in parent_set:
            rw.RemoveAtom(idx)
    parent = rw.GetMol()
    try:
        Chem.SanitizeMol(parent)
    except Exception:
        return False
    if parent.GetNumAtoms() != len(parent_set):
        return False

    has_isotope = any(a.GetIsotope() for a in mol.GetAtoms())

    return l3_monosubstituted_locant_omitted(
        parent,
        n_substitutions=1,
        prefix_locants=prefix_locants,
        suffix_locants=suffix_locants,
        parent_cites_locants=parent_cites_locants,
        stereo_text=stereo_text,
        has_indicated_h=False,
        has_isotope=has_isotope,
        is_multiplicative=is_multiplicative,
        is_ring_assembly=is_ring_assembly,
        has_skeletal_replacement=has_skeletal_replacement,
    )


# The labelled molecule whose isotope-stripped skeleton is being named, declared by ``rules/isotopes.py``
# around EVERY naming of the skeleton, the first one included (the scope above is the forced re-render's,
# and only when the parent carries the label). A criterion that is decided by where a label sits (the
# criteria of and that come before and after the isotopic ones) asks it here, since the
# labels are stripped before the skeleton is perceived.
_ISOTOPIC_SKELETON_ORIGINAL: "contextvars.ContextVar[Optional[Chem.Mol]]" = (
    contextvars.ContextVar("orthonym_isotopic_skeleton_original", default=None))


@contextlib.contextmanager
def isotopic_skeleton_scope(original):
    """Declare the labelled molecule whose isotope-stripped skeleton is being named
    (entered by ``rules/isotopes.py`` around its skeleton namings)."""
    token = _ISOTOPIC_SKELETON_ORIGINAL.set(original)
    memo_token = _SCOPED_SKELETONS.set({})
    try:
        yield
    finally:
        _SCOPED_SKELETONS.reset(memo_token)
        _ISOTOPIC_SKELETON_ORIGINAL.reset(token)


#: The names of the isotope-stripped skeleton inside the scope of that the decorator pass of the labelled
#: molecule in hand has made, by (kind of namer, SMILES): a pass names it once, wherever it asks (``rules.
#: isotope_unnumbered``). A dict per :func:`isotopic_skeleton_scope`, so a pass with another labelled molecule starts empty.
_SCOPED_SKELETONS: "contextvars.ContextVar[Optional[dict]]" = contextvars.ContextVar(
    "orthonym_scoped_skeletons", default=None)


def scoped_skeleton_memo() -> Optional[dict]:
    """The memo of :data:`_SCOPED_SKELETONS`, None outside :func:`isotopic_skeleton_scope`."""
    return _SCOPED_SKELETONS.get()


def skeleton_label_on_atoms(mol, atoms, any_drawing: bool = False) -> bool:
    """True when a label of the labelled molecule whose skeleton is being named
    (:func:`isotopic_skeleton_scope`) sits on one of ``atoms`` of ``mol``, a labelled
    atom or a labelled hydrogen bonded to it (:func:`isotope_label_on_atoms`). False
    when no labelled molecule is declared."""
    return isotope_label_on_atoms(mol, atoms, _ISOTOPIC_SKELETON_ORIGINAL.get(), any_drawing)


def skeleton_label_maps(mol, use_chirality: bool = False) -> Optional[List[Dict[int, List[Tuple[int, int]]]]]:
    """The isotopic modifications of the labelled molecule whose skeleton is being named
    (:func:`isotopic_skeleton_scope`), read onto the atoms of ``mol``: one map per way ``mol`` fits the
    labelled molecule (a symmetric skeleton fits it more than once), each ``{atom of mol: [(atomic number,
    mass number), ...]}`` with the labelled atom itself and each of its isotopic hydrogens. ``[{}]`` when no
    labelled molecule is declared; None when ``mol`` does not map onto it. With ``use_chirality`` a fit must
    keep the configurations of ``mol``: the label of a skeleton whose two ends differ only in configuration
    (an (R)- and an (S)-butan-2-yl on the two nitrogens of a symmetric diamine) is read at the one end."""
    original = _ISOTOPIC_SKELETON_ORIGINAL.get()
    if original is None:
        return [{}]
    try:
        heavy = _heavy_with_label_counts(original)
        maps = []
        for match in same_graph_matches(heavy, mol, use_chirality=use_chirality):
            here: Dict[int, List[Tuple[int, int]]] = {}
            for i, j in enumerate(match):
                atom = heavy.GetAtomWithIdx(j)
                if atom.HasProp("_orthonym_nuclides"):
                    here[i] = [tuple(int(x) for x in nz.split(":"))
                               for nz in atom.GetProp("_orthonym_nuclides").split(";")]
            maps.append(here)
        return maps or None
    except Exception:  # noqa: BLE001 -- no answer
        return None


# --------------------------------------------------------------------------------- #
# "A RETAINED NAME THAT DOES NOT NUMBER THE POSITION A NUCLIDE SITS ON"                #
# --------------------------------------------------------------------------------- #
# "Location of nuclides on positions not normally denoted by locants" (the Blue Book),
# "When the nuclide is located at a position in a retained name that is not numbered a
# systematic name that identifies separately the relevant atom is used for the IUPAC preferred name."
# ('benzene(13C)carbonitrile (PIN)', 'benzene(13C)carboxylic acid (PIN)'.) The isotope decorator names the
# isotope-stripped molecule first, with the retained names; when no descriptor placement reads back on that
# skeleton it names the molecule again inside this scope (``rules.isotopes.
# _decorate_with_systematic_unnumbered_parents``), and a producer of a retained name that has an unnumbered
# position asks :func:`label_on_unnumbered_position` whether a label sits on it, and spells the systematic
# name then. Entered only after every strategy on the retained spelling has declined, so no name built on
# it changes.
_SYSTEMATIC_FOR_UNNUMBERED: "contextvars.ContextVar[bool]" = (
    contextvars.ContextVar("orthonym_systematic_for_unnumbered", default=False))


def systematic_names_for_unnumbered_labels():
    """Name the isotope-stripped skeleton of the labelled molecule (:func:`isotopic_skeleton_scope`) with the
    systematic spelling wherever a retained name does not number the position of a label."""
    return var_scope(_SYSTEMATIC_FOR_UNNUMBERED, True)


def unnumbered_label_scope_active() -> bool:
    """True inside :func:`systematic_names_for_unnumbered_labels` (the memo keys its caches apart on it)."""
    return _SYSTEMATIC_FOR_UNNUMBERED.get()


def label_on_unnumbered_position(mol, atoms) -> bool:
    """True inside :func:`systematic_names_for_unnumbered_labels` when a label of the labelled molecule being
    named sits on one of ``atoms`` of ``mol``, the atoms of a retained name that its numbering does not
    reach (:func:`skeleton_label_on_atoms`). False outside the scope: the retained name stands."""
    return _SYSTEMATIC_FOR_UNNUMBERED.get() and skeleton_label_on_atoms(mol, atoms, any_drawing=True)


def isotope_locant_key(mol, atom_to_locant) -> tuple:
    """key of ONE numbering of the isotope-stripped skeleton ``mol`` being named
    (:func:`isotopic_skeleton_scope`): "the starting point and the direction of numbering of the analogous
    isotopically substituted compound are chosen so as to give lowest locants to the modified atoms or groups
    considered together as a set in increasing numerical order. If a choice still remains, the lower locant
    is given to the nuclide of higher atomic number. In the case of different nuclides of the same element,
    the lower locant is assigned to the nuclide of higher mass number"
    (``### NUMBERING``, the Blue Book, criterion (i)). It stands before (j):
    "isotopic modifications have seniority for low locants over stereodescriptors described in (j) below"
    , so a numbering a stereodescriptor would choose is not chosen when a label says otherwise.

    ``atom_to_locant`` numbers the parent; a label on an atom of a branch is cited at the parent atom the
    branch hangs on (a modified group is cited with its attachment locant), as the polyamine numbering does
    (``composer._polyamine_label_keys``). The labelled molecule is read with the configurations kept, so a
    label on the (R) side of a skeleton whose two ends differ only in configuration is not read on the (S)
    side; where the skeleton fits more than one way the lowest key of the fits stands. ``()`` when no
    labelled molecule is declared, a skeleton has no label, or the skeleton does not map onto it: such a
    numbering ties on (i). Lower sorts first."""
    maps = skeleton_label_maps(mol, use_chirality=True)
    if not maps or not any(maps):
        return ()
    owner = dict(atom_to_locant)
    frontier = list(atom_to_locant)
    while frontier:
        nxt = []
        for a in frontier:
            for nb in mol.GetAtomWithIdx(a).GetNeighbors():
                b = nb.GetIdx()
                if b not in owner:
                    owner[b] = owner[a]
                    nxt.append(b)
        frontier = nxt
    best = None
    for labels in maps:
        found = sorted((owner[a], -z, -mass) for a, nuclides in labels.items() if a in owner
                       for z, mass in nuclides)
        key = (tuple(f[0] for f in found), tuple(found))
        if best is None or key < best:
            best = key
    return best if best and best[0] else ()


#: the halogen prefixes of a ring parent completely substituted by one halogen
_HALOGEN_PREFIXES = {9: "fluoro", 17: "chloro", 35: "bromo", 53: "iodo"}
#: the groups the parent compound of such a ring may carry as its suffix, one kind only (their hydrogen atoms sit on a
#: chalcogen or a formyl carbon, which does not count as substitutable); an -OH or -SH counts only on a ring
#: carbon, so an oxime ('N-hydroxy...imine') is no suffix group of this class ('ethaneperoxol (PIN)')
_SUFFIX_GROUPS = {kind: Chem.MolFromSmarts(smarts) for kind, smarts in (
    ("ol", "[OX2H1][#6;R;!$([#6]=O)]"), ("thiol", "[SX2H1][#6;R]"), ("peroxol", "[OX2H1][OX2][#6;R]"), ("carboxylic acid", "[CX3](=O)[OX2H1]"),
    ("al", "[CX3H1]=O"), ("nitrile", "[CX2]#N"), ("sulfonic acid", "[SX4](=O)(=O)[OX2H1]"),
    ("one", "[R]=[O;!R]"), ("thione", "[R]=[S;!R]"))}


def _one_ring_system(mol) -> bool:
    ring_atoms = {a.GetIdx() for a in mol.GetAtoms() if a.IsInRing()}
    if not ring_atoms:
        return False
    seen, stack = set(), [min(ring_atoms)]
    while stack:
        i = stack.pop()
        if i in seen:
            continue
        seen.add(i)
        stack.extend(b.GetOtherAtomIdx(i) for b in mol.GetAtomWithIdx(i).GetBonds() if b.IsInRing())
    return seen == ring_atoms


def uniformly_halogenated_ring(mol) -> Optional[Tuple[str, int, bool]]:
    """() for one class of molecule: one neutral ring system whose parent compound (the ring
    with at most one kind of suffix group) has every substitutable hydrogen replaced by one halogen. Returns
    ``(prefix, count, lone_suffix_locant)`` -- the halogen prefix ('fluoro'), the number of halogen atoms, and whether
    the compound has one suffix group on a ring whose substitutable atoms are all alike, so that its one suffix locant
    is essential to nothing ('pentafluorobenzenethiol', as 'cyclohexanethiol (PIN)') --
    or None.

    Measured on the PARENT COMPOUND, as 'heptafluorobutanoic acid (PIN)' is: the suffix group belongs to
    it and its hydrogen atoms are not substitutable ("Except for hydrogen atoms attached to chalcogen atoms, such as in
    acids, alcohols, and to the carbon atoms of formyl groups (aldehydes), all hydrogen atoms are considered
    substitutable"), so 'pentafluorophenol' is the five ring positions of phenol substituted alike. The decision is
    :func:`l5_uniform_complete` on that parent compound. Fails toward retaining: an isotope, a
    stereodescriptor, a charge, a radical, a second ring system or fragment, a halogen off the ring, any other group,
    two kinds of suffix group."""
    if mol is None:
        return None
    halogens = [a for a in mol.GetAtoms() if a.GetAtomicNum() in _HALOGEN_PREFIXES]
    if len(halogens) < 2 or len({a.GetAtomicNum() for a in halogens}) != 1:
        return None
    if len(Chem.GetMolFrags(mol)) != 1 or not _one_ring_system(mol):
        return None
    if any(a.GetFormalCharge() or a.GetIsotope() or a.GetNumRadicalElectrons()
           or a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED for a in mol.GetAtoms()):
        return None
    if any(b.GetStereo() != Chem.BondStereo.STEREONONE for b in mol.GetBonds()):
        return None
    if any(a.GetDegree() != 1 or not a.GetNeighbors()[0].IsInRing() for a in halogens):
        return None
    if any(substitutable_h_count(mol, a.GetIdx()) for a in mol.GetAtoms()):
        return None
    groups = {kind: mol.GetSubstructMatches(patt) for kind, patt in _SUFFIX_GROUPS.items()}
    groups = {kind: hits for kind, hits in groups.items() if hits}
    if len(groups) > 1:
        return None
    covered = {i for hits in groups.values() for hit in hits for i in hit}
    halogen_idx = {a.GetIdx() for a in halogens}
    if any(not a.IsInRing() and a.GetIdx() not in halogen_idx and a.GetIdx() not in covered for a in mol.GetAtoms()):
        return None
    # the parent compound: the halogen atoms taken off, their ring atoms given back the hydrogen atoms
    rw = Chem.RWMol(mol)
    for idx in sorted(halogen_idx, reverse=True):
        rw.RemoveAtom(idx)
    parent = rw.GetMol()
    try:
        Chem.SanitizeMol(parent)
    except Exception:  # noqa: BLE001 - a parent that cannot be read is not licensed
        return None
    new_index = {old: old - sum(1 for h in halogen_idx if h < old) for old in range(mol.GetNumAtoms())
                 if old not in halogen_idx}
    counts: Dict[int, int] = {}
    for a in halogens:
        ring_atom = new_index[a.GetNeighbors()[0].GetIdx()]
        counts[ring_atom] = counts.get(ring_atom, 0) + 1
    prefix = _HALOGEN_PREFIXES[halogens[0].GetAtomicNum()]
    # each halogen replaces a substitutable hydrogen of the parent (an aromatic P or a ring N that RDKit gives back no
    # hydrogen is a lambda-convention or indicated-hydrogen parent whose name keeps a locant)
    if any(substitutable_h_count(parent, i) != n for i, n in counts.items()):
        return None
    if not l5_uniform_complete(parent, decoration_of={i: prefix for i in counts}, counts=counts):
        return None
    return prefix, len(halogens), _lone_suffix_locant(mol, parent, groups, new_index)


def _lone_suffix_locant(mol, parent, groups, new_index) -> bool:
    """One suffix group on a ring whose substitutable atoms form one orbit once the group is gone: its one locant is
    essential to nothing ('pyrazinecarboxylic acid (PIN)')."""
    hits = next(iter(groups.values()), ())
    if len(hits) != 1:
        return False
    group = {new_index[i] for i in hits[0] if not mol.GetAtomWithIdx(i).IsInRing()}
    rw = Chem.RWMol(parent)
    for idx in sorted(group, reverse=True):
        rw.RemoveAtom(idx)
    bare = rw.GetMol()
    try:
        with rdBase.BlockLogs():  # a mancude ring with a ring C=O does not kekulize bare: no licence, no log line
            Chem.SanitizeMol(bare)
    except Exception:  # noqa: BLE001
        return False
    orbits = _orbits(bare)
    positions = substitutable_positions(bare)
    return bool(orbits and positions and len({orbits[i] for i in positions}) == 1)


#: a group that could be cited as a suffix itself ('hydroxymethyl', 'acetyl', 'methylamino', 'cyanomethyl'): the choice
#: of parent is then in question ('1-(triacetylpyrazin-2-yl)ethan-1-one'), not only its locants
_SUFFIX_ABLE = Chem.MolFromSmarts("[$([O,S,Se,Te;X2;H1]),$([#7;!H0]),$([#6]=[O,S,Se,Te,#7]),$([#6]#[#7])]")
#: the atom of a suffix group of :func:`uniform_suffix_ring`: those of ``_SUFFIX_ABLE`` and a sulfonyl or sulfinyl
#: halide (a prefix beside a senior suffix: 'pentakis(chlorosulfonyl)benzoic acid')
_SUFFIX_ATOM = Chem.MolFromSmarts("[$([O,S,Se,Te;X2;H1]),$([#7;!H0]),$([#6]=[O,S,Se,Te,#7]),$([#6]#[#7]),"
                                  "$([SX4](=O)(=O)[F,Cl,Br,I]),$([SX3](=O)[F,Cl,Br,I])]")
#: the largest n the group-count spelling check reads from an elided multiplier ('icosol'): no class above it
_MOST_SUFFIX_GROUPS = 20


def uniformly_substituted_ring(mol) -> Optional[Tuple[None, int, bool]]:
    """The omission of all locants of a completely substituted parent for the class of
    :func:`uniformly_halogenated_ring` with any one kind of acyclic group in place of the halogen atom: the rule names
    no kind of substituent ('tetramethyldiboroxane (PIN)',
    ; 'decahydronaphthalene (PIN)'). One neutral ring system whose parent compound (the ring with
    at most one kind of suffix group on it) has every substitutable hydrogen replaced by n >= 2 identical groups, each
    bonded by one single bond to the ring ('2,3,5,6-tetramethylpyrazine' -> 'tetramethylpyrazine'). Returns
    ``(None, n, lone_suffix_locant)`` -- the prefix is the producer's to spell -- or None. One halogen atom stays with
    :func:`uniformly_halogenated_ring`. Fails toward retaining: an isotope, a stereo element, a charge, a radical, a
    second fragment or ring system (a ring group: the parent choice is another question), a suffix group off the ring,
    a group that could be cited as a suffix (``_SUFFIX_ABLE``), two kinds of suffix group or of group, single and double
    links together. Groups each bonded by one double bond are one kind too ('trimethylidenecyclopropane', lane
    L-QUINOID): each takes two hydrogen atoms of its ring atom."""
    if mol is None or len(Chem.GetMolFrags(mol)) != 1 or not _one_ring_system(mol):
        return None
    if any(a.GetFormalCharge() or a.GetIsotope() or a.GetNumRadicalElectrons()
           or a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED for a in mol.GetAtoms()):
        return None
    if any(b.GetStereo() != Chem.BondStereo.STEREONONE for b in mol.GetBonds()):
        return None
    ring = {a.GetIdx() for a in mol.GetAtoms() if a.IsInRing()}
    if any(substitutable_h_count(mol, i) for i in ring):
        return None
    groups = {kind: mol.GetSubstructMatches(patt) for kind, patt in _SUFFIX_GROUPS.items()}
    groups = {kind: hits for kind, hits in groups.items() if hits}
    if len(groups) > 1:
        return None
    covered = {i for hits in groups.values() for hit in hits for i in hit if i not in ring}
    # a suffix group sits on the ring ('pentamethylbenzoic acid'), never inside a group ('-CH2COOH')
    for hits in groups.values():
        for hit in hits:
            outside = [i for i in hit if i not in ring]
            if outside and not any(mol.GetBondBetweenAtoms(i, r) for i in outside for r in ring):
                return None
    links = [b for b in mol.GetBonds() if (b.GetBeginAtomIdx() in ring) != (b.GetEndAtomIdx() in ring)
             and not ({b.GetBeginAtomIdx(), b.GetEndAtomIdx()} - ring) <= covered]
    if len(links) < 2 or {b.GetBondType() for b in links} not in ({Chem.BondType.SINGLE}, {Chem.BondType.DOUBLE}):
        return None
    frag = Chem.FragmentOnBonds(mol, [b.GetIdx() for b in links], addDummies=True)
    kinds, group_atoms = set(), set()
    for piece in Chem.GetMolFrags(frag):
        real = [i for i in piece if i < mol.GetNumAtoms()]
        if any(i in ring for i in real):
            continue
        if any(i in covered for i in real) or sum(1 for i in piece if i >= mol.GetNumAtoms()) != 1:
            return None
        if any(hit[0] in real for hit in mol.GetSubstructMatches(_SUFFIX_ABLE)):
            return None
        group_atoms.update(real)
        # the group with its attachment point ('*C'); the dummy's isotope (the atom index) is not written
        kinds.add(Chem.MolFragmentToSmiles(frag, atomsToUse=list(piece), isomericSmiles=False))
    if len(kinds) != 1:
        return None
    only = next(iter(kinds))
    if only.replace("*", "") in ("F", "Cl", "Br", "I"):
        return None
    rw = Chem.RWMol(mol)
    try:
        # RDKit reads some saturated rings as aromatic ('pentamethylpentaphospholane': five P lone pairs); the bonds
        # are taken as drawn before the groups come off
        Chem.Kekulize(rw, clearAromaticFlags=True)
        for b in links:
            # a ring atom written in brackets ('[As](C)') takes its hydrogen atoms back by valence too
            r = b.GetBeginAtomIdx() if b.GetBeginAtomIdx() in ring else b.GetEndAtomIdx()
            rw.GetAtomWithIdx(r).SetNoImplicit(False)
        for idx in sorted(group_atoms, reverse=True):
            rw.RemoveAtom(idx)
        parent = rw.GetMol()
        Chem.SanitizeMol(parent)
    except Exception:  # noqa: BLE001 - a parent that cannot be read is not licensed
        return None
    new_index = {old: old - sum(1 for g in group_atoms if g < old) for old in range(mol.GetNumAtoms())
                 if old not in group_atoms}
    counts: Dict[int, int] = {}
    for b in links:
        r = b.GetBeginAtomIdx() if b.GetBeginAtomIdx() in ring else b.GetEndAtomIdx()
        counts[new_index[r]] = counts.get(new_index[r], 0) + (2 if b.GetBondType() == Chem.BondType.DOUBLE else 1)
    if any(substitutable_h_count(parent, i) != n for i, n in counts.items()):
        return None
    if not l5_uniform_complete(parent, decoration_of={i: only for i in counts}, counts=counts):
        return None
    return None, len(links), _lone_suffix_locant(mol, parent, groups, new_index)


#: the class tuple's word for a group cited as the suffix ('benzenehexacarboxylic acid'), in place of a prefix word
SUFFIX_CLASS = "(suffix)"
#: a chalcogen double-bonded to the ring: the group of a ketone or a thioketone ('cyclopropanetrione')
_RING_CHALCOGEN_IDS = {8, 16, 34, 52}


def uniform_suffix_ring(mol) -> Optional[Tuple[str, int, bool]]:
    """The omission of all locants of a completely substituted parent when the one kind of group is the
    suffix group of the parent ('benzenehexol (PIN)'): one neutral ring system whose every substitutable
    hydrogen is replaced or modified by 2 to 20 identical groups, each a '=O'/'=S' or a group that holds a suffix atom
    (``_SUFFIX_ATOM``) ('hexacarboxylic acid',
    'hexacarbonitrile', 'tetracarbaldehyde', 'trione' on ring CH2 carbons, 'octol' on four ring CH2 carbons), so no
    substitutable hydrogen is left anywhere (an acid's, an alcohol's and an aldehyde's formyl hydrogen are not
    substitutable). Returns ``(SUFFIX_CLASS, n, False)`` or None. A group that is no suffix group is
    :func:`uniformly_substituted_ring`'s ('tetramethylpyrazine'); a halogen is :func:`uniformly_halogenated_ring`'s.
    Fails toward retaining: an isotope, a stereo element, a charge, a radical, a second fragment or ring system, a
    substitutable hydrogen (an amide's or an amine's N-H: 'pyrazine-2,3,5,6-tetracarboxamide'), two kinds of group, a
    group bonded to the ring twice. Whether the name may lose its locants (a parent locant, indicated hydrogen, a
    fusion descriptor) is the spelling's to read (``validation.spelling.uniform_halogen_class``)."""
    if mol is None or len(Chem.GetMolFrags(mol)) != 1 or not _one_ring_system(mol):
        return None
    if any(a.GetFormalCharge() or a.GetIsotope() or a.GetNumRadicalElectrons()
           or a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED for a in mol.GetAtoms()):
        return None
    if any(b.GetStereo() != Chem.BondStereo.STEREONONE for b in mol.GetBonds()):
        return None
    if any(substitutable_h_count(mol, a.GetIdx()) for a in mol.GetAtoms()):
        return None
    ring = {a.GetIdx() for a in mol.GetAtoms() if a.IsInRing()}
    links = [b for b in mol.GetBonds() if (b.GetBeginAtomIdx() in ring) != (b.GetEndAtomIdx() in ring)]
    if not 2 <= len(links) <= _MOST_SUFFIX_GROUPS:
        return None
    able = {hit[0] for hit in mol.GetSubstructMatches(_SUFFIX_ATOM)}
    frag = Chem.FragmentOnBonds(mol, [b.GetIdx() for b in links], addDummies=True)
    kinds = set()
    for piece in Chem.GetMolFrags(frag):
        real = [i for i in piece if i < mol.GetNumAtoms()]
        if any(i in ring for i in real):
            continue
        if sum(1 for i in piece if i >= mol.GetNumAtoms()) != 1:
            return None
        lone_chalcogen = len(real) == 1 and mol.GetAtomWithIdx(real[0]).GetAtomicNum() in _RING_CHALCOGEN_IDS \
            and mol.GetAtomWithIdx(real[0]).GetDegree() == 1 and any(
                b.GetBondType() == Chem.BondType.DOUBLE for b in mol.GetAtomWithIdx(real[0]).GetBonds())
        if not (lone_chalcogen or able & set(real)):
            return None
        # a characteristic group holds no carbon past the atom bonded to the ring: an ester's alkyl group ('tetramethyl
        # furan-2,3,4,5-tetracarboxylate') or a chain ('-CH2-COOH') is no suffix group of this ring
        if any(mol.GetAtomWithIdx(i).GetAtomicNum() == 6 and not any(mol.GetBondBetweenAtoms(i, r) for r in ring)
               for i in real):
            return None
        # the group with its bond to the ring ('*=O', '*C(=O)O'); the dummy's isotope (the atom index) is not written
        kinds.add(Chem.MolFragmentToSmiles(frag, atomsToUse=list(piece), isomericSmiles=False))
    if len(kinds) != 1:
        return None
    return SUFFIX_CLASS, len(links), False
