""" Phase B: the TERMINAL FRAGMENT namer -- the complete-by-construction
fallback that stands where a declining producer used to DROP a substituent.

Why this module exists
----------------------
Phase A measured that 132 of the 162 largest-class abstentions (81.5%) are silent
ATOM DROPS, median -8 heavy atoms, and that they are multi-blocked at the code
site: mean 2.69 distinct producer-refusal codes per row, best single-site fix 10/132
(8%). All 17 ``substituent_skip`` sites ``continue`` when a narrow producer
declines a fragment, which removes that fragment's atoms from the name; because
the pool holds one candidate and ``best()`` returns the first one added, each
skip is terminal and then correctly rejects the atom-short name.

So the lever is not a fix list. It is one fallback that always accounts for every
atom -- the generalisation of the doctrine ``rules/terminal_ring.py`` already
states: *a table miss degrades to an UGLIER name instead of a refusal*
(the contributor guide a project rule, clause).

Contract
--------
``terminal_fragment_name`` returns a substituent prefix token accounting for
EVERY atom in ``frag_atoms``, or ``None``. It returns ``None`` -- never a partial
name -- when the fragment is out of the implemented scope, when an element has no
admitted morpheme (Table 1.5 is CLOSED, so fail-closed is the only sound design),
or when the result fails its audit. It never raises: 17 call sites depend on it
degrading rather than crashing.

This is the best-effort tier. The backbone choice is deterministic, NOT the
seniority cascade: a deterministic-and-complete name beats a
PIN-optimal-or-absent one here, and tier labels express preference, never
correctness.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, FrozenSet, List, Optional, Sequence, Set

from rdkit import Chem

from ..assembly.book_prefixes import (
    CHALCOGEN_HEAD,
    HETERO_ROOT_VALENCE,
    MONONUCLEAR_HEAD,
    a_chain_licensed,
    hetero_roots_composable,
    forms_enabled,
)
from ..assembly.naming_utils import alpha_sort_key, enclose_if_compound, get_alkyl_name, multiplied_component
from .ring_replacement import build_replacement_prefix
from .descriptor_locant import bond_descriptor_block, descriptor_block
from ..data.locant_text import render_locants

# Monovalent halogens (F/Cl/Br/I/At) are NEVER skeletal replacement-chain atoms
# (/ skeletal replacement uses only C and the 'a'-elements). A
# halogen is a terminal substituent expressed as a fluoro/chloro/... prefix, so
# the backbone walk must not step onto one -- doing so miscounts the chain length
# and drops halogens (``-O-CH2-CF3`` -> ``3,3-difluoro-1-oxabutan-1-yl``, a
# 4-atom/2-F WRONG constitution for the real 3-atom/3-F chain). Wave F.
_HALOGEN_ATOMIC_NUMS = frozenset({9, 17, 35, 53, 85})

logger = logging.getLogger(__name__)

#: Mirrors ``terminal_ring.MAX_CAGE_ATOMS``'s intent: a bound past which a
#: systematic name is neither useful nor cheap to audit.
MAX_FRAGMENT_ATOMS = 40


@dataclass(frozen=True)
class TerminalFragmentName:
    """One audited terminal fragment name.

    ``name``       the emitted substituent prefix token ('2-oxabutyl').
    ``numbering``  atom idx -> backbone locant, the SAME map the name was
                   spelled from (never re-derived), so a consumer can place
                   further locants consistently.
    ``basis``      which generator produced it: 'chain' (this task), later
                   'ring' or 'composite'.
    ``atoms``      every fragment atom the name accounts for. The completeness
                   invariant is ``atoms == frozenset(frag_atoms)``; it is
                   asserted before returning, because an atom-short name is
                   exactly the defect this module removes.
    """

    name: str
    numbering: Dict[int, int]
    basis: str
    atoms: FrozenSet[int]


def _canonical_ranks(mol) -> Sequence[int]:
    """Spelling-independent atom ordering, for deterministic tie-breaks.

    Atom-index order varies with the SMILES spelling, and ordering by it is how a
    latent tie became a live nondeterminism once before (a phase).
    """
    return list(Chem.CanonicalRankAtoms(mol, breakTies=True))


def _backbone_from(mol, atoms: Set[int], start: int,
                   ranks: Sequence[int], stop_at_ring: bool = False,
                   carbon_only: bool = False) -> List[int]:
    """The deepest simple path from ``start`` inside ``atoms``.

    ``atoms`` is acyclic here, so the induced subgraph rooted at ``start`` is a
    tree and the deepest root-to-leaf path is the backbone. Ties are broken on
    the path's canonical-rank sequence, never on atom index.

    ``stop_at_ring`` (ring-branch lever): when the fragment carries ring
    systems but the attachment is acyclic, the backbone is the ACYCLIC chain and
    each ring system is a decoration. Ring atoms are then not valid backbone
    steps -- the walk stops at the ring boundary and ``_branches_off`` collects
    the whole ring system as one decoration component.
    """
    best_path: List[int] = [start]
    best_key = (1, tuple([ranks[start]]))

    def walk(cur: int, path: List[int], seen: Set[int]) -> None:
        nonlocal best_path, best_key
        children = [nb.GetIdx() for nb in mol.GetAtomWithIdx(cur).GetNeighbors()
                    if nb.GetIdx() in atoms and nb.GetIdx() not in seen
                    # A monovalent halogen is a substituent, never a skeletal
                    # backbone step (Wave F: fixes the trifluoroethoxy
                    # miscount -- see _HALOGEN_ATOMIC_NUMS).
                    and nb.GetAtomicNum() not in _HALOGEN_ATOMIC_NUMS
                    and not (stop_at_ring
                             and mol.GetAtomWithIdx(nb.GetIdx()).IsInRing())
                    # roadmap N5c: a substitutive backbone walks carbon atoms only
                    and not (carbon_only and nb.GetAtomicNum() != 6)]
        if not children:
            key = (len(path), tuple(ranks[i] for i in path))
            if key > best_key:
                best_key, best_path = key, list(path)
            return
        for j in sorted(children, key=lambda k: ranks[k]):
            seen.add(j)
            path.append(j)
            walk(j, path, seen)
            path.pop()
            seen.discard(j)

    walk(start, [start], {start})
    return best_path


def _is_acyclic(mol, atoms: Set[int]) -> bool:
    ri = mol.GetRingInfo()
    return not any(ri.NumAtomRings(a) > 0 for a in atoms)


def _has_defined_atom_stereo(mol, frag: Set[int]) -> bool:
    """True if any atom of ``frag`` carries a DEFINED chiral tag. This module
    emits no R/S descriptor, so such a fragment always refuses (0-wrong)."""
    return any(
        mol.GetAtomWithIdx(idx).GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED
        for idx in frag)


def _has_defined_bond_stereo(mol, frag: Set[int]) -> bool:
    """True if any wholly-internal bond of ``frag`` carries a DEFINED
    configuration (E/Z / cis-trans)."""
    return any(
        bond.GetStereo() != Chem.BondStereo.STEREONONE
        and bond.GetBeginAtomIdx() in frag and bond.GetEndAtomIdx() in frag
        for bond in mol.GetBonds())


def _single_heteroatom_branch_prefix(mol, comp: Set[int]) -> Optional[str]:
    """The standard prefix for a branch that is ONE heteroatom, or None.

    ⚠ Without this, the branch loops below recurse ``_terminal_fragment_name`` on a
    lone ``=O`` and get back a one-atom oxa-replacement chain, ``1-oxamethyl`` --
    which is a **wrong molecule**, not merely an ugly name. Asked what it denotes,
    OPSIN answers:

        (1-oxamethyl)benzene           -> OC1=CC=CC=C1        i.e. PHENOL
        (2-(1-oxamethyl)butyl)benzene  -> OC(CC1=CC=CC=C1)CC  i.e. an ALCOHOL

    So ``1-oxamethyl`` denotes ``-OH``: emitting it for ``=O`` loses the double bond
    *and* the carbon, turning a ketone into an alcohol. Measured, the construction was
    wrong wherever it appeared and right nowhere -- while the same oxygen placed in the
    BACKBONE (``3-oxaprop-2-en-1-yl`` for ``-CH2CHO``) round-trips exactly. Chain
    handling was sound; only branch handling was not.

    The vocabulary is REUSED, not re-tabled: ``_descriptive_fallback`` already maps a
    single heteroatom to its standard prefix and already discriminates ``oxo`` from
    ``hydroxy`` by hydrogen count (``substituent_enumerator.py:2101``), which is exactly
    the distinction needed. Imported lazily because ``substituent_enumerator`` imports
    THIS module, so a module-level import would be a cycle.

    Returns None for anything that is not a single non-carbon atom, so a carbon branch
    (``methyl``, ``ethyl``, a compound branch) still goes through the recursion that
    handles it correctly.
    """
    if len(comp) != 1:
        return None
    idx = next(iter(comp))
    atom = mol.GetAtomWithIdx(idx)
    if atom.GetAtomicNum() == 6:
        return None
    # A charged or isotopically-labelled branch atom is out of the prefix
    # vocabulary's scope; let the recursion refuse it rather than guess.
    if atom.GetFormalCharge() != 0 or atom.GetIsotope():
        return None
    try:
        from ..assembly.substituent_enumerator import _descriptive_fallback
        prefix = _descriptive_fallback(mol, {idx}, idx)
    except Exception:  # pragma: no cover - never break naming for a prefix lookup
        return None
    if not isinstance(prefix, str) or not prefix.strip():
        return None
    # The cascade placeholder is a refusal, not a name (errors.py:223).
    if prefix.strip() == 'substituent':
        return None
    return prefix


def _branches_off(mol, frag: Set[int], skeleton: Sequence[int],
                  locant_of: Dict[int, int]):
    """(locant, branch_attachment_atom, branch_atom_set) per branch.

    A branch is a connected component of ``frag - skeleton`` together with the
    skeleton atom it hangs from. Collected by BFS so a branch of any depth comes
    out whole -- a depth cap here would silently truncate atoms.

    ``locant_of`` is SUPPLIED, never derived from list position. For a chain it is
    position-based; for a ring system it is the ring's own numbering, which skips
    ``4 -> 4a -> 5``, so a position-derived locant would silently disagree with
    the numbering the ring name was actually spelled from -- the same defect class
    as `internal notes`.
    """
    on_backbone = set(skeleton)
    backbone = skeleton
    out = []
    claimed: Set[int] = set()
    for b in backbone:
        for nb in mol.GetAtomWithIdx(b).GetNeighbors():
            j = nb.GetIdx()
            if j in on_backbone or j not in frag or j in claimed:
                continue
            comp, stack = set(), [j]
            while stack:
                cur = stack.pop()
                if cur in comp:
                    continue
                comp.add(cur)
                for nb2 in mol.GetAtomWithIdx(cur).GetNeighbors():
                    k = nb2.GetIdx()
                    if k in frag and k not in on_backbone and k not in comp:
                        stack.append(k)
            claimed |= comp
            out.append((locant_of[b], j, comp))
    return out


def _assemble_prefixes(tokens) -> str:
    """'2-methyl', '2,2-dimethyl', '1-ethyl-2-methyl' from (key, locant, name).

    Identical tokens collapse onto one multiplied prefix with their locants
    ascending; distinct tokens are ordered by the project's key, which
    already strips multiplying prefixes, Greek letters and CIP descriptors.

    Multiplier table selection is /(the Blue Book):
    a compound/complex branch token -- already wrapped in marks by
    the caller (``enclose_if_compound``), so it opens with '(', '[' or '{' --
    is multiplied through the shared primitive
    (``naming_utils.multiplied_component``): ``bis``/``tris`` for a substituted
    prefix, the basic ``di``/``tri`` for a simple one with locants
    ('di(propan-2-yl)').

    NO trailing hyphen. Hyphens separate one prefix from the NEXT prefix, never a
    prefix from the stem it qualifies: the substituent group CC(C)C- is
    ``2-methylpropyl`` (isobutyl), not ``2-methyl-propyl``. Two prefixes still
    read ``1-ethyl-2-methylpropyl`` because the join supplies the internal
    hyphen. An earlier draft appended '-' here and produced the malformed form on
    all four branched cases.
    """
    grouped: Dict[str, List[int]] = {}
    keys: Dict[str, str] = {}
    for key, locant, tok in tokens:
        grouped.setdefault(tok, []).append(locant)
        keys[tok] = key
    parts = []
    from .fused_forms import locant_key
    for tok in sorted(grouped, key=lambda t: keys[t]):
        locs = sorted(grouped[tok], key=locant_key)
        from ..assembly.naming_utils import multiplied_component as _mc
        parts.append(f"{render_locants(locs)}-{_mc(len(locs), tok, tok)}")
    return "-".join(parts)


def _chain_stem_with_unsaturation(n: int, ene: List[int],
                                  yne: List[int]) -> Optional[str]:
    """'butyl' / 'but-3-en-1-yl' / 'penta-1,3-dien-1-yl' / 'hexa-1,3-dien-5-yn-1-yl'.

    'ene' always precedes 'yne', with elision of the final 'e' of
    'ene'. The attachment locant is cited explicitly ('-1-yl') whenever an
    unsaturation locant is present -- OPSIN-verified: '(2-oxabut-3-en-1-yl)benzene'
    parses, and the bare '...enyl' contraction is not used here because the
    explicit form is unambiguous for every chain length.

    Multiplied bonds: when TWO OR MORE double (or triple) bonds share the
    backbone, the suffix takes its own multiplying prefix ('di'/'tri'/...,
    SIMPLE_MULTIPLIERS -- the SAME table ``_assemble_prefixes`` uses, never a
    second copy) immediately before that suffix, and the STEM gains a single
    terminal linking 'a' -- once, regardless of how many of {ene, yne} are
    multiplied: 'penta-1,3-dien-1-yl', 'hexa-1,3-dien-5-yn-1-yl' (the 'dien' is
    multiplied, the 'yn' is not, and 'a' still appears exactly once, at the
    stem). A single bond of a type never gets a multiplier or the 'a':
    'pent-1-en-3-yn-1-yl' is unchanged by this rule (neither suffix is
    multiplied). All required strings OPSIN-verified 2026-08-04 by wrapping in
    a parent, e.g. '(hexa-1,3-dien-5-yn-1-yl)benzene' -> C#CC=CC=Cc1ccccc1.

    Returns ``None`` -- never an unparseable string -- if a bond-type count has
    no entry in the multiplier table (Table unspellable past 'icosa'/20); the
    caller must refuse the whole fragment rather than emit a name denoting
    nothing.
    """
    from ..assembly.naming_utils import SIMPLE_MULTIPLIERS
    from ..data.chain_names import get_chain_prefix  # 'but' for 4

    if not ene and not yne:
        return get_alkyl_name(n)
    stem = get_chain_prefix(n)

    def _suffix_part(locants: List[int], suffix: str) -> Optional[tuple]:
        """(needs_linking_a, '-<locants>-<mult><suffix>') for one bond type.

        ``None`` if a real 2+ multiplicity has no admitted multiplier.
        """
        if not locants:
            return (False, "")
        locs = sorted(locants)
        if len(locs) == 1:
            return (False, f"-{locs[0]}-{suffix}")
        mult = SIMPLE_MULTIPLIERS.get(len(locs))
        if mult is None:
            return None
        return (True, "-" + render_locants(locs) + "-" + mult + suffix)

    ene_part = _suffix_part(ene, "en")
    if ene_part is None:
        return None
    yne_part = _suffix_part(yne, "yn")
    if yne_part is None:
        return None

    needs_a = ene_part[0] or yne_part[0]
    return stem + ("a" if needs_a else "") + ene_part[1] + yne_part[1] + "-1-yl"


def _dinuclear_locants_omitted(mol, backbone, ene, yne, has_replacement: bool, book: bool) -> bool:
    """(the Blue Book) for a two-carbon backbone with its one multiple bond: no
    isomer by moving the decorations, so the group cites no locant (``locant_omission``)."""
    from ..assembly.locant_omission import two_carbon_chain_locants_omitted
    return bool(book and not has_replacement and len(backbone) == 2 and (ene or yne)
                and two_carbon_chain_locants_omitted(mol, backbone))


def _locantless_prefix_block(raw_names) -> str:
    """The prefixes of a group that cites no locant, alphabetised, the second and further kinds
    enclosed: 'oxo', '(trimethylsilyl)', 'chloro(oxo)'."""
    from collections import Counter
    kinds = Counter(raw_names)
    parts = [multiplied_component(kinds[n], n, enclose_if_compound(n))
             for n in sorted(kinds, key=alpha_sort_key)]
    if len(parts) >= 2:
        from ..assembly.composition_primitives import apply_mononuclear_enclosing
        parts = apply_mononuclear_enclosing(parts, is_mononuclear=True)
    return "".join(parts)


def _dinuclear_chain_stem(n: int, ene: List[int], yne: List[int], has_replacement: bool,
                          has_branches: bool, book: bool, omit_locants: bool = False) -> Optional[str]:
    """The free-valence stem of a bare two-carbon chain with its one multiple bond, or ``None``.

    (the Blue Book) with the printed '2-chloroethen-1-yl': the one
    multiple bond of a two-carbon chain takes no locant ('ethen', 'ethyn'); the free-valence
    locant only with a branch prefix, the bare group in the book's spelling ('ethenyl').
    The omission is one decision, made by ``composition_primitives``. A chain with replacement
    ('a') atoms is another parent and is left to the caller. ``omit_locants`` is
    , the decorations cannot be moved to make an isomer: no locant at all, 'ethynyl',
    'oxoethenyl'."""
    from ..assembly.composition_primitives import bond_locant_omitted_on_dinuclear_chain
    from ..data.chain_names import get_chain_prefix
    if has_replacement or not bond_locant_omitted_on_dinuclear_chain(get_chain_prefix(n), ene, yne):
        return None
    root = "ethen" if ene else "ethyn"
    return f"{root}-1-yl" if ((has_branches and not (omit_locants and book)) or not book) else f"{root}yl"


def _book_chain_name(mol, backbone: Sequence[int], replacement_prefix: str,
                     stem: str, raw_names: Sequence[str],
                     unit_cites_locant: bool) -> Optional[str]:
    """The book's spelling of a decorated carbon backbone, or ``None`` to keep the
    locant-for-every-prefix assembly (roadmap N5f).

    * a one-carbon backbone is a methyl group: no locants (
      the Blue Book), the second and further prefixes enclosed (
      ): 'trifluoromethyl', '(cyclopropylamino)methyl';
    * every substitutable position of the backbone carries the same prefix: no
      locants: 'pentafluoroethyl'.

    ``unit_cites_locant`` is the caller's fact that ``stem`` itself cites a locant
    (an ene/yne locant), passed through to :func:`positions_alike_prefix`."""
    from ..assembly.book_prefixes import (
        book_forms_enabled, methyl_group_name, positions_alike_prefix)
    if not book_forms_enabled() or replacement_prefix or not raw_names:
        return None
    if any(mol.GetAtomWithIdx(a).GetAtomicNum() != 6 for a in backbone):
        return None
    if len(backbone) == 1:
        return methyl_group_name(raw_names, 1)
    alike = positions_alike_prefix(mol, backbone, raw_names,
                                   unit_cites_locant=unit_cites_locant)
    if alike is None:
        return None
    return _join_prefix_block(alike, stem)


def _join_prefix_block(block: str, stem: str) -> str:
    """Concatenate a substituent-prefix block onto the stem it qualifies.

    A hyphen goes in IFF the stem begins with a LOCANT, because a locant is
    always separated from preceding alphabetic text:

        '2-methyl'  + 'propyl'      -> '2-methylpropyl'     (isobutyl)
        '3-methyl'  + '2-oxabutyl'  -> '3-methyl-2-oxabutyl'

    Both malformed directions were produced while getting this right: always
    appending a hyphen gave '2-methyl-propyl', and never appending one gave
    '3-methyl2-oxabutyl', which runs a letter straight into a digit.
    """
    if not block:
        return stem
    return f"{block}-{stem}" if stem[:1].isdigit() else f"{block}{stem}"


def terminal_fragment_name(
    mol, frag_atoms, attach_idx: int,
) -> Optional[TerminalFragmentName]:
    """Name ``frag_atoms`` as a substituent prefix attached at ``attach_idx``.

    Returns ``None`` rather than a partial name for anything out of scope. Never
    raises.
    """
    # Breadth Job 1: never a PIN-tier producer (see ``in_pin_promotion``).
    from .pin_vocabulary import in_pin_promotion
    if in_pin_promotion():
        return None
    try:
        # this writer counts the chain from the free valence: at the default tier it declines a free valence inside
        # the principal chain (``assembly.free_valence_chain``), which the functional-chain namer then builds
        from ..assembly.free_valence_chain import pin_tier_inside_chain
        if pin_tier_inside_chain(mol, frag_atoms, attach_idx):
            return None
        return _same_reach_name(mol, frag_atoms, attach_idx)
    except Exception:                                   # noqa: BLE001
        # 17 call sites: degrade, never crash. Logged so a bug is visible in the
        # census instead of looking like an honest decline.
        logger.exception("terminal_fragment: unexpected error; refusing")
        return None


def _chain_runs_from_attachment(mol, frag_atoms, attach_idx: int) -> bool:
    """True when the attachment atom ends the acyclic carbon chain of the fragment: at most one of its neighbours in the
    fragment is an acyclic carbon. The decorated-chain composer counts its chain from the free valence, which is the
    principal chain of "THE PRINCIPAL SUBSTITUENT CHAIN" (b), "the greater number of skeletal atoms, i.e., the
    longest chain" (the Blue Book), only for such an atom: an attachment atom inside the chain ('-CH(CH3)-CH(OH)-')
    makes the composer's chain the shorter one ('1-methylbut-3-yn-1-yl' for the 'pent-4-yn-2-yl' of the book)."""
    atom = mol.GetAtomWithIdx(attach_idx)
    return sum(1 for nb in atom.GetNeighbors()
               if nb.GetIdx() in frag_atoms and nb.GetAtomicNum() == 6 and not nb.IsInRing()) <= 1


def ring_assembly_branch_name(mol, frag_atoms, attach_idx: int) -> Optional[str]:
    """The decorated-chain composer's name of a fragment that holds a ring assembly, when the name cites the assembly,
    else ``None``.

    "Substituent prefixes derived from ring assemblies" (the Blue Book): the prefix of an assembly is
    '[2,2'-bipyridin]-5-yl (preferred prefix)', whose locants "must be cited in preferred IUPAC names"
    . This writer spells the rings one by one ('5-(thiophen-2-yl)thiophen-2-yl'), so a branch that
    holds an assembly is offered to the composer first. A composer name that cites no assembly (the composer's chain
    core runs from the free valence, so it can be the shorter chain) is no gain: the writer's own name stands. So does
    the writer's name where the attachment atom lies inside the chain (:func:`_chain_runs_from_attachment`) and at the
    PIN tier, which keeps its own route. Never raises."""
    from .pin_vocabulary import at_pin_tier
    if at_pin_tier():
        return None
    try:
        from .ring_assemblies import fragment_holds_ring_assembly
        if not (_chain_runs_from_attachment(mol, frag_atoms, attach_idx)
                and fragment_holds_ring_assembly(mol, frag_atoms)):
            return None
        from ..assembly.substituent_enumerator import _recursive_chain_fragment_substituent_name
        from ..validation.spelling.checks_assembly import count_assembly_texts
        name = _recursive_chain_fragment_substituent_name(mol, frag_atoms, attach_idx, allow_mancude=True)
        return name if name is not None and count_assembly_texts(name) else None
    except Exception:                                   # noqa: BLE001
        logger.exception("terminal_fragment: unexpected error in the assembly branch route; refusing")
        return None


def _same_reach_name(mol, frag_atoms, attach_idx: int) -> Optional[TerminalFragmentName]:
    """Roadmap N5, same reach: the book spellings re-spell a fragment this writer names
    with its mechanical spellings; they never make it name a fragment it declines.

    ``name_substituent`` calls this writer after the ring composer and before the chain
    composer (``_recursive_chain_fragment_substituent_name``), which names a decorated
    chain with the recursive prefixes ('propan-2-yl', '1H-1,2,4-triazol-...' numbered by
    ). A ring this writer used to decline in its replacement spelling (an aromatic
    triazole) but now names by its Hantzsch-Widman name would let it take a fragment
    the chain composer names better: measured on 'Cc1nnc(C(C)C)n1C1CC2CCC(C1)N2CC[C@H]
    (NC(=O)C1CCC(F)(F)CC1)c1ccc(O)cc1' at the best-effort tier, '5-methyl-3-(1-methyl
    ethyl)-4H-1,2,4-triazol-4-yl' (the Blue Book, wants methyl at 3)
    in place of the chain composer's '3-methyl-5-(propan-2-yl)-4H-1,2,4-triazol-4-yl'.
    So the fragment is named mechanically first (one more run of this writer, not one
    per level: the nested calls run inside it); when that declines, this writer
    declines as before."""
    from ..assembly.book_prefixes import book_forms_enabled, mechanical_forms
    if not book_forms_enabled():
        return _terminal_fragment_name(mol, frag_atoms, attach_idx)
    with mechanical_forms():
        mech = _terminal_fragment_name(mol, frag_atoms, attach_idx)
    if mech is None:
        return None
    book = _terminal_fragment_name(mol, frag_atoms, attach_idx)
    return book if book is not None else mech


def _ring_system_of(mol, frag: Set[int], seed: int) -> Set[int]:
    """The connected ring SYSTEM containing ``seed``, restricted to ``frag``.

    Union of every SSSR ring sharing an atom with the growing set, so ortho-fused,
    bridged and spiro systems come out as ONE system -- the same grouping
    ``metrics/breadth.ring_systems`` uses. Rings joined only by a bond (biphenyl)
    stay separate, which is correct: they are two systems, and the second is a
    decoration of the first.
    """
    rings = [set(r) & frag for r in mol.GetRingInfo().AtomRings()]
    system = {seed}
    changed = True
    while changed:
        changed = False
        for r in rings:
            if r & system and not r <= system:
                system |= r
                changed = True
    return system


def _composite_fragment_name(
    mol, frag: Set[int], attach_idx: int,
) -> Optional[TerminalFragmentName]:
    """A fragment containing at least one ring system.

    The ring system carrying the attachment is named by
    ``terminal_ring.terminal_ring_name`` -- reused unchanged, so skeletal
    replacement, lambda, ring multiple-bond locants and its own reconstruction
    audit all apply -- and every remaining branch recurses through
    ``_terminal_fragment_name``.

    Refuses whole if the ring refuses or ANY decoration refuses: emitting the ring
    alone would drop the decoration's atoms, which is the defect this module
    exists to remove.

    Scope, stated: when the attachment atom is NOT itself a ring atom (a chain
    leading to a ring), this declines rather than half-naming. Handling it needs a
    chain backbone that terminates in a ring system, which is a separate build.
    """
    from .terminal_ring import terminal_ring_name

    ri = mol.GetRingInfo()
    if ri.NumAtomRings(attach_idx) < 1:
        logger.info("terminal_fragment: attachment is acyclic but the fragment "
                    "carries a ring; out of implemented scope, refuse")
        return None

    core = _ring_system_of(mol, frag, attach_idx)
    tr = terminal_ring_name(mol, sorted(core), attach_idx, substituent_atoms=set(frag))
    if tr is None:
        logger.info("terminal_fragment: terminal_ring declined the %d-atom ring "
                    "system; refuse", len(core))
        return None

    accounted = set(core)
    prefix_tokens: List[tuple] = []
    raw_names: List[str] = []
    branch_comps: List[Set[int]] = []
    # The RING's own numbering is authoritative -- it skips 4 -> 4a -> 5, so a
    # position-derived locant would disagree with the name it was spelled from.
    for locant, battach, comp in _branches_off(mol, frag, sorted(core),
                                               tr.numbering):
        branch_comps.append(set(comp))
        _het = _single_heteroatom_branch_prefix(mol, comp)
        if _het is not None:
            accounted |= set(comp)
            prefix_tokens.append((alpha_sort_key(_het), locant,
                                  enclose_if_compound(_het)))
            raw_names.append(_het)
            continue
        # 0-WRONG guard (mirrors the chain loop): a ring decoration joined by a
        # NON-single bond (exocyclic =CH2 / =C<, an ylidene) recurses to a `-yl`
        # token that asserts a single bond -- wrong constitution. Fail closed.
        # (§A2 follow-on converts this to the {ring}ylidene form; until then, refuse.)
        _cn = next((n.GetIdx() for n in mol.GetAtomWithIdx(battach).GetNeighbors()
                    if n.GetIdx() in core), None)
        if (_cn is not None and mol.GetBondBetweenAtoms(battach, _cn)
                .GetBondType() != Chem.BondType.SINGLE):
            logger.info("terminal_fragment: ring decoration at locant %s is "
                        "joined by a non-single bond (ylidene); refuse", locant)
            return None
        sub = _terminal_fragment_name(mol, comp, battach)
        if sub is None:
            logger.info("terminal_fragment: ring decoration at locant %s "
                        "unnameable; refusing the whole fragment", locant)
            return None
        accounted |= set(sub.atoms)
        token = enclose_if_compound(sub.name)
        prefix_tokens.append((alpha_sort_key(sub.name), locant, token))
        raw_names.append(sub.name)

    # --- ring-system stereo -> one leading (nR,nZ,...) block (§A) ----------
    # Cite the RING SYSTEM's own atom R/S + ring-bond E/Z with the RING numbering
    # (tr.numbering). Branch-internal stereo is ALREADY inside each branch token
    # (its recursion emitted it). A defined centre/geometry that is neither on the
    # ring system nor inside a placed branch cannot be cited here -> refuse
    # (0-wrong: never drop a centre). 's C6 stereo layer verifies the
    # emitted descriptor downstream, so a wrong CIP/locant abstains, never ships.
    descriptor = ""
    if _has_defined_atom_stereo(mol, frag) or _has_defined_bond_stereo(mol, frag):
        from ..perception.stereo import assign_stereochemistry
        assign_stereochemistry(mol)  # populate _CIPCode on atoms AND bonds
        _bits: List[tuple] = []
        for a in frag:
            atom = mol.GetAtomWithIdx(a)
            if not atom.HasProp('_CIPCode'):
                continue
            if a in core:
                cip = atom.GetProp('_CIPCode')
                if cip not in ('R', 'S') or a not in tr.numbering:
                    return None  # r/s/M/P or a ring atom with no locant -> refuse
                _bits.append((tr.numbering[a], cip))
            elif any(a in bc for bc in branch_comps):
                continue  # inside a branch -> its recursion cited it
            else:
                return None  # a centre on neither ring nor branch -> refuse
        for b in mol.GetBonds():
            if b.GetStereo() == Chem.BondStereo.STEREONONE:
                continue
            bi, bj = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            if bi not in frag or bj not in frag:
                continue
            if bi in core and bj in core:
                if (not b.HasProp('_CIPCode') or b.GetProp('_CIPCode') not in ('E', 'Z')
                        or bi not in tr.numbering or bj not in tr.numbering):
                    return None
                _bits.append((min(tr.numbering[bi], tr.numbering[bj]),
                              b.GetProp('_CIPCode')))
            elif any(bi in bc and bj in bc for bc in branch_comps):
                continue  # inside a branch -> its recursion cited it
            else:
                return None  # ring-to-branch / unplaceable geometry -> refuse
        if _bits:
            # a fusion numbering has lettered locants ('4a'): number, then letters
            # (``fused_forms.locant_key``; the same order for plain int locants)
            from .fused_forms import locant_key
            _bits.sort(key=lambda bit: (locant_key(bit[0]), bit[1]))
            descriptor = "(" + ",".join(f"{lc}{c}" for lc, c in _bits) + ")-"

    name = tr.name
    if prefix_tokens:
        # (the Blue Book): every substitutable ring position carries
        # the same prefix -> no locants ('pentafluorophenyl')
        alike = None
        if tr.basis in ('monocycle_book', 'fused_book'):
            from ..assembly.book_prefixes import positions_alike_prefix
            alike = positions_alike_prefix(mol, sorted(core), raw_names,
                                           unit_cites_locant=tr.cites_locant)
        name = _join_prefix_block(
            alike if alike is not None else _assemble_prefixes(prefix_tokens), name)
    if descriptor:
        name = descriptor + name

    if accounted != frag:
        logger.debug("terminal_fragment: composite completeness violated "
                     "(%d of %d); refuse", len(accounted), len(frag))
        return None
    return TerminalFragmentName(
        name=name, numbering=dict(tr.numbering),
        basis="composite" if prefix_tokens else "ring",
        atoms=frozenset(accounted))


def _plain_oh(atom) -> bool:
    """An -OH oxygen: one H, no charge, no isotope, no unpaired electron."""
    return (atom.GetSymbol() == "O" and atom.GetTotalNumHs() == 1 and not atom.GetFormalCharge()
            and not atom.GetIsotope() and not atom.GetNumRadicalElectrons())


def _joins_alternating_chain(mol, root_idx: int, frag) -> bool:
    """True when the root atom of a fragment is bonded, through an O, S, Se or Te atom of the fragment, to another
    atom of its own element in no ring (Si-O-Si, Ge-S-Ge, P-Se-P, B-O-B): an unbranched a(ba)n chain ("an unbranched
    chain of alternating atoms", the Blue Book). A partner in a ring is a ring atom, and its '(ring-yl)oxy' group
    on the silyl root is the prefix ('[(1-methylsilinan-1-yl)oxy]')."""
    root = mol.GetAtomWithIdx(root_idx)
    for bridge in root.GetNeighbors():
        if bridge.GetIdx() in frag and bridge.GetSymbol() in ('O', 'S', 'Se', 'Te') and not bridge.IsInRing():
            if any(n.GetIdx() != root_idx and n.GetIdx() in frag and n.GetSymbol() == root.GetSymbol()
                   and not n.IsInRing() for n in bridge.GetNeighbors()):
                return True
    return False


def _book_hetero_fragment(mol, frag: Set[int], attach_idx: int
                          ) -> Optional[TerminalFragmentName]:
    """A fragment attached through a heteroatom, composed from its parts (roadmap N5c):

    * -O-R 'R-oxy' with the retained contractions (the Blue Book,
      'methoxy', '2-chloroethoxy', 'phenoxy', '(propan-2-yl)oxy');
      -O-CO-R the acyloxy prefix;
    * -S-R '(R)sulfanyl', -Se-R '(R)selanyl', -Te-R '(R)tellanyl';
    * -N< 'amino' with its substituents, the second enclosed (
      'methylamino', 'methyl(phenyl)amino', 'acetylamino').

    The parts are named by this module's own recursion (an acyl part by
    ``book_prefixes.acyl_group_prefix``). ``None`` for any other shape."""
    from rdkit import Chem as _Chem

    from ..assembly.book_prefixes import acyl_group_prefix
    from ..assembly.substituent_enumerator import (
        alkoxy_prefix_from_substituent, cite_organyl_in_composed_prefix)
    root = mol.GetAtomWithIdx(attach_idx)
    sym = root.GetSymbol()
    if (sym not in HETERO_ROOT_VALENCE or root.IsInRing()
            or root.GetFormalCharge() or root.GetIsotope()):
        return None
    if any(b.GetBondType() != _Chem.BondType.SINGLE for b in root.GetBonds()):
        return None
    if root.GetTotalValence() != HETERO_ROOT_VALENCE[sym]:
        return None
    parents = [nb.GetIdx() for nb in root.GetNeighbors() if nb.GetIdx() not in frag]
    if len(parents) != 1:
        return None
    parts = []
    claimed = {attach_idx}
    for nb in root.GetNeighbors():
        j = nb.GetIdx()
        if j not in frag or j in claimed:
            continue
        comp, stack = set(), [j]
        while stack:
            cur = stack.pop()
            if cur in comp or cur == attach_idx:
                continue
            comp.add(cur)
            for nb2 in mol.GetAtomWithIdx(cur).GetNeighbors():
                k = nb2.GetIdx()
                if k in frag and k not in comp and k != attach_idx:
                    stack.append(k)
        claimed |= comp
        parts.append((j, comp))
    if not parts or (sym in CHALCOGEN_HEAD and len(parts) != 1):
        return None
    if claimed != frag:
        return None

    def name_of(p_attach, p_atoms):
        if len(p_atoms) == 1:
            lone = _single_heteroatom_branch_prefix(mol, p_atoms)
            if lone is not None:
                return lone, False
        acyl = acyl_group_prefix(
            mol, p_attach, attach_idx, p_atoms,
            lambda atoms, r: (lambda t: t.name if t is not None else None)(
                _terminal_fragment_name(mol, set(atoms), r)))
        if acyl is not None:
            return acyl, True
        sub = _terminal_fragment_name(mol, set(p_atoms), p_attach)
        return (sub.name, False) if sub is not None else (None, False)

    names = []
    for p_attach, p_atoms in parts:
        nm, is_acyl = name_of(p_attach, p_atoms)
        if not nm:
            return None
        names.append((nm, is_acyl))
    if sym in MONONUCLEAR_HEAD:
        # a mononuclear parent hydride: its prefixes without locants, the second and
        # further enclosed: 'trimethylsilyl',
        # '*tert*-butyldi(methyl)silyl', 'dimethylphosphanyl'
        from ..assembly.composer import _assemble_decorated_amino_prefix
        token = _assemble_decorated_amino_prefix(
            [(n, False) for n, _ in names], enclose=False, head=MONONUCLEAR_HEAD[sym])
        if token and _joins_alternating_chain(mol, attach_idx, frag):
            # the root and another atom of its element joined through O, S, Se or Te are a group of an alternating
            # chain, whose prefix is the chain's own ('disiloxanyl (preselected prefix)', the Blue Book;
            # '1-(silylsulfanyl)disiloxanyl ... [not 1-(silyloxy)disilathianyl]'): the silyl form names the
            # structure and is kept below the PIN
            from ..metrics.provenance import record_uncertified_pin_name
            record_uncertified_pin_name(token)
    elif sym == "N":
        token = None
        if len(names) == 1 and names[0][1] and root.GetTotalNumHs() == 1:
            # -NH-CO-R: the amido prefix, method (1) (the Blue Book
            # "Method (1) generates preferred IUPAC names"), from the verified acid
            from ..assembly.substituent_naming import acyl_amido_prefix_from_branch
            try:
                token = acyl_amido_prefix_from_branch(
                    mol, attach_idx, parts[0][0], frag, verify_acid=True)
            except Exception:  # noqa: BLE001 - a producer that raises is a decline
                token = None
        if not token and not any(acyl for _, acyl in names):
            # C6H5-N<: 'anilino' is the preferred prefix, 'phenylamino' the general one
            # (the Blue Book; 'N-methylanilino')
            from .anilino_nitrogen import anilino_for_branches
            token = anilino_for_branches(
                mol, attach_idx, [(c, n) for (_, c), (n, _) in zip(parts, names)])
        if not token:
            from ..assembly.composer import _assemble_decorated_amino_prefix
            token = _assemble_decorated_amino_prefix(
                [(n, False) for n, _ in names], enclose=False, head="amino")
    else:
        nm, is_acyl = names[0]
        if sym == "O" and not is_acyl:
            token = alkoxy_prefix_from_substituent(nm)
        else:
            cited = cite_organyl_in_composed_prefix(nm)
            token = f"{cited}{CHALCOGEN_HEAD[sym]}" if cited else None
            if token and is_acyl:
                # Lane L2: an acyl-oxy / acyl-sulfanyl prefix is compound (
                # the Blue Book; '2-(acetyloxy)ethane-1-sulfonic acid (PIN)')
                from ..assembly.prefix_derivation import built
                token = built(token, substituted=True, enclosed=True)
    if sym == "B" and len(parts) == 2 and all(len(c) == 1 and _plain_oh(mol.GetAtomWithIdx(j)) for j, c in parts):
        token = "borono"   # -B(OH)2: "The name borono ... is retained and is the preselected name"
    if not token:
        return None
    from ..assembly.book_prefixes import note_book_form
    note_book_form()
    return TerminalFragmentName(name=token, numbering={attach_idx: 1}, basis="hetero",
                                atoms=frozenset(frag))


def _group_part_names(mol, shape):
    """The names of the parts of an N/O group (``assembly.hetero_group_prefixes``), each by
    this module's own recursion; ``None`` when a part is unnameable. A lone heteroatom takes
    its standard prefix ('hydroxy', never the 'a' chain '1-oxamethyl'); a part joined by a
    double bond is a one-carbon ylidene ('diaminomethylidene', ``methyl_group_name``) with
    its geometry cited at the front when defined."""
    names = []
    for part in shape.parts:
        if part.order == 2:
            name = _ylidene_part_name(mol, part)
            if name is None:
                return None
            names.append(name)
            continue
        lone = _single_heteroatom_branch_prefix(mol, set(part.atoms))
        if lone is not None:
            names.append(lone)
            continue
        sub = _terminal_fragment_name(mol, set(part.atoms), part.attach)
        if sub is None:
            return None
        names.append(sub.name)
    return names


def _ylidene_part_name(mol, part) -> Optional[str]:
    """'(E)-phenylmethylidene' for the part of an N=C group: a carbon with single-bonded
    branches (one-carbon parent, the Blue Book)."""
    from ..assembly.book_prefixes import methyl_group_name
    atoms = set(part.atoms)
    c = part.attach
    if mol.GetAtomWithIdx(c).GetSymbol() != "C" or mol.GetAtomWithIdx(c).IsInRing():
        return None
    branch_names = []
    claimed = {c}
    for nb in mol.GetAtomWithIdx(c).GetNeighbors():
        j = nb.GetIdx()
        if j not in atoms or j in claimed:
            continue
        if mol.GetBondBetweenAtoms(c, j).GetBondType() != Chem.BondType.SINGLE:
            return None
        comp, stack = set(), [j]
        while stack:
            cur = stack.pop()
            if cur in comp or cur == c:
                continue
            comp.add(cur)
            for nb2 in mol.GetAtomWithIdx(cur).GetNeighbors():
                k = nb2.GetIdx()
                if k in atoms and k not in comp and k != c:
                    stack.append(k)
        claimed |= comp
        if all(mol.GetAtomWithIdx(a).GetAtomicNum() == 6 for a in comp) and _is_acyclic(mol, comp):
            return None  # an alkylidene ('ethylidene'), not 'methylmethylidene': not built here
        lone = _single_heteroatom_branch_prefix(mol, comp)
        if lone is not None:
            branch_names.append(lone)
            continue
        sub = _terminal_fragment_name(mol, comp, j)
        if sub is None:
            return None
        branch_names.append(sub.name)
    if claimed != atoms:
        return None
    name = methyl_group_name(branch_names, 2) if branch_names else "methylidene"
    if name is None:
        return None
    # bare on the number-free 'methylidene' (the Blue Book, "No locant is required before the
    # stereodescriptor when none is present in a name"; ``rules.descriptor_locant``)
    block = bond_descriptor_block(mol, mol.GetBondBetweenAtoms(part.host, c), name)
    return None if block is None else block + name


def _book_group_fragment(mol, frag: Set[int], attach_idx: int, late: bool = False
                         ) -> Optional[TerminalFragmentName]:
    """A fragment that is a diazenyl, hydrazinyl or peroxy group attached by a single bond
    ('phenyldiazenyl', '2-methylhydrazinyl', '(tert-butyl)peroxy', 'hydroperoxy'),
    composed from its parts (roadmap item 12a; the Blue Book
    ), not spelled as the 'a' chain '2-phenyl-1,2-diazaeth-1-en-1-yl'
    that does not allow. The N=N geometry of a diazenyl group is cited
    at the front, bare, as 'diazenyl' cites no numeric locant ('(E)-phenyldiazenyl';
    "No locant is required before the stereodescriptor when none is present in a name";
    ``rules.descriptor_locant``); ``None`` for any other shape."""
    from ..assembly.hetero_group_prefixes import LATE_KINDS, compose_group, group_shape
    if not forms_enabled("chain"):
        return None
    parents = [nb.GetIdx() for nb in mol.GetAtomWithIdx(attach_idx).GetNeighbors()
               if nb.GetIdx() not in frag and nb.GetAtomicNum() > 1]
    if len(parents) != 1:
        return None
    if mol.GetBondBetweenAtoms(attach_idx, parents[0]).GetBondType() != Chem.BondType.SINGLE:
        return None
    shape = group_shape(mol, attach_idx, frozenset(frag), parents[0], unstereo_iminyl=True)
    if shape is None or shape.kind not in ("diazenyl", "hydrazinyl", "peroxy", "hydroperoxy",
                                           "iminyl", "nitroso", "aminooxy"):
        return None
    if (shape.kind in LATE_KINDS) != late:
        return None
    names = _group_part_names(mol, shape)
    if names is None:
        return None
    token = compose_group(shape, names)
    if not token:
        return None
    if shape.stereo_bond is not None:
        block = bond_descriptor_block(mol, mol.GetBondBetweenAtoms(*shape.stereo_bond), token)
        if block is None:
            return None
        if block:
            from ..assembly.prefix_derivation import carried
            token = carried(block + token, like=token)
    from ..assembly.book_prefixes import note_book_form
    note_book_form("chain")
    return TerminalFragmentName(name=token, numbering={attach_idx: 1}, basis="hetero",
                                atoms=frozenset(frag))


def _book_ylidene_branch(mol, battach: int, comp: Set[int], backbone_atom: int
                         ) -> Optional[str]:
    """The prefix of a branch joined to the backbone by a double bond that is an imino or
    hydrazinylidene group ('hydroxyimino', '(methoxyimino)', 'dimethylhydrazinylidene';
    the Blue Book, Changes from the 1979 edition 7(j)), or
    ``None``. This module has no other -ylidene constructor."""
    from ..assembly.hetero_group_prefixes import compose_group, group_shape
    if not forms_enabled("chain"):
        return None
    shape = group_shape(mol, battach, frozenset(comp), backbone_atom)
    if shape is None or shape.kind not in ("imino", "hydrazinylidene"):
        return None
    names = _group_part_names(mol, shape)
    if names is None:
        return None
    token = compose_group(shape, names)
    if token:
        from ..assembly.book_prefixes import note_book_form
        note_book_form("chain")
    return token


def _ylidene_geometry(mol, bond, numbering, branches) -> bool:
    """True when ``bond`` joins a backbone atom to the root of a branch that is an imino or
    hydrazinylidene group (``_book_ylidene_branch``)."""
    for _loc, battach, comp in branches:
        ends = (bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())
        if battach in ends and (ends[0] in numbering or ends[1] in numbering):
            other = ends[0] if ends[1] == battach else ends[1]
            if other not in numbering:
                return False
            from ..assembly.hetero_group_prefixes import group_shape
            shape = group_shape(mol, battach, frozenset(comp), other)
            return shape is not None and shape.kind in ("imino", "hydrazinylidene")
    return False


def _book_acyl_fragment(mol, frag: Set[int], attach_idx: int
                        ) -> Optional[TerminalFragmentName]:
    """The acyl-group name of a fragment attached through a carbonyl carbon
    (``assembly.book_prefixes.acyl_group_prefix``), its parts named by this module's
    own recursion; ``None`` when the fragment is not such a group."""
    from ..assembly.book_prefixes import acyl_group_prefix, book_forms_enabled
    if not book_forms_enabled():
        return None
    atom = mol.GetAtomWithIdx(attach_idx)
    if atom.GetSymbol() != "C" or atom.IsInRing():
        return None
    parents = [nb.GetIdx() for nb in atom.GetNeighbors() if nb.GetIdx() not in frag]
    if len(parents) != 1:
        return None

    def part(atoms, root):
        # a lone heteroatom takes its standard prefix: '(hydroxy)carbamoyl', never the 'a'
        # chain '(1-oxamethyl)carbamoyl' (``_single_heteroatom_branch_prefix``)
        lone = _single_heteroatom_branch_prefix(mol, set(atoms)) if forms_enabled("chain") else None
        if lone is not None:
            return lone
        sub = _terminal_fragment_name(mol, set(atoms), root)
        return sub.name if sub is not None else None

    token = acyl_group_prefix(mol, attach_idx, parents[0], frag, part)
    if token is None:
        return None
    return TerminalFragmentName(name=token, numbering={attach_idx: 1}, basis="acyl",
                                atoms=frozenset(frag))


def _ps_in(mol, path) -> bool:
    """True when the wider tiers spell the P and S groups as prefixes and ``path`` runs through
    the centre of such a group or the O or NH that links one. The centre is never a skeletal
    atom of a chain: (the Blue Book) allows an 'a' chain "when none of the
    heteroatoms constitute all or part of the principal characteristic group", and a sulfonamide
    or phosphonate group is a characteristic group with a prefix of its own (
    ``rules.oxoacid_group_prefix``), so the chain is not one the book allows."""
    if not _ps_on():
        return False
    from .oxoacid_group_prefix import is_oxoacid_centre, is_oxoacid_linker
    return any(is_oxoacid_centre(mol, a) or is_oxoacid_linker(mol, a) for a in path)


def _ps_on() -> bool:
    """True at the wider tiers with the book spellings of the P and S groups on (the PIN-path
    callers of this writer keep the 'a' chain; see ``_book_oxoacid_fragment``)."""
    from ..assembly.book_prefixes import forms_enabled
    from .oxoacid_group_prefix import ps_tier_ctx
    return bool(ps_tier_ctx.get()) and forms_enabled("ps")


def _book_oxoacid_fragment(mol, frag: Set[int], attach_idx: int
                           ) -> Optional[TerminalFragmentName]:
    """A P or S oxoacid group (sulfo, phosphono, '[ethoxy(hydroxy)phosphoryl]oxy', ...) is one
    prefix read from the structure (the Blue Book),
    never an 'a' chain that threads its central atom; the kind 'ps'."""
    from ..assembly.book_prefixes import forms_enabled
    from .oxoacid_group_prefix import (
        is_oxoacid_centre, is_oxoacid_linker, note_ps_form, oxoacid_group_prefix_ex,
        ps_tier_ctx)
    if not (ps_tier_ctx.get() and forms_enabled("ps")):
        return None     # wider tiers only: PIN-path callers reach this writer too
    if not (is_oxoacid_centre(mol, attach_idx) or is_oxoacid_linker(mol, attach_idx)):
        return None
    token, preferred = oxoacid_group_prefix_ex(mol, frag, attach_idx)
    if token is None:
        return None
    note_ps_form(token, preferred)
    return TerminalFragmentName(name=token, numbering={attach_idx: 1}, basis="chain",
                                atoms=frozenset(frag))


def _book_retained_fragment(mol, frag: Set[int], attach_idx: int
                            ) -> Optional[TerminalFragmentName]:
    """ 'benzyl' or 'tert-butyl' for an unsubstituted group on a single bond (
    the Blue Book), decided from the atoms by
    ``book_prefixes.retained_group_prefix``; ``None`` for any other fragment. This writer
    spells single-bond prefixes only."""
    from ..assembly.book_prefixes import note_book_form, retained_group_prefix
    parents = [nb.GetIdx() for nb in mol.GetAtomWithIdx(attach_idx).GetNeighbors()
               if nb.GetIdx() not in frag and nb.GetAtomicNum() > 1]
    if len(parents) != 1:
        return None
    if mol.GetBondBetweenAtoms(attach_idx, parents[0]).GetBondType() != Chem.BondType.SINGLE:
        return None
    token = retained_group_prefix(mol, frag, attach_idx, 1)
    if token is None:
        return None
    note_book_form()
    return TerminalFragmentName(name=token, numbering={attach_idx: 1}, basis="chain",
                                atoms=frozenset(frag))


#: the elements of a group the principal-chain deriver is trusted with (the others reach the
#: backbone walk below, as before)
_CHAIN_ELEMENTS = frozenset({"C", "N", "O", "F", "Cl", "Br", "I"})


def _trusted_chain_link(atom) -> bool:
    """True for a chain-linking oxygen of an ether or an ester (both neighbours carbon) and for a chain-linking
    nitrogen of an amide (carbon neighbours, one of them a carbonyl carbon): the groups the principal-chain deriver
    names whole ('1-methoxypropan-2-yl', '1-{acetyl[2-(acetyloxy)ethyl]amino}propan-2-yl'). An amine nitrogen with a
    plain alkyl group is not one of them ('1-(aminomethyl)propan-2-yl' for '-CH2-NH-CH3')."""
    nbs = list(atom.GetNeighbors())
    if any(nb.GetSymbol() != "C" for nb in nbs):
        return False
    if atom.GetSymbol() == "O":
        return True
    return any(b.GetBondTypeAsDouble() == 2.0 and b.GetOtherAtom(nb).GetSymbol() == "O"
               for nb in nbs for b in nb.GetBonds())


def _plain_chain_group(mol, frag: Set[int], trusted_links: bool = False) -> bool:
    """True when ``frag`` holds only C, N, O and halogen atoms, has no bond outside a ring but a
    single bond, the double bond of an oxo group (a terminal =O) or a multiple bond between two
    acyclic carbon atoms (the unsaturation of a chain), and links no two atoms by a
    nitrogen or oxygen of its own unless one of them is a ring atom (or, with ``trusted_links``, the
    link is one of ``_trusted_chain_link``). The deriver cites a double
    bond it does not read ('=N-OH' as 'hydroxyamino', '=S' as 'sulfanyl') in the single-bond
    spelling of the branch, and names a chain-linking '-NH-CH3' branch '(aminomethyl)': another
    molecule. The groups it is trusted with carry their heteroatoms as oxo, hydroxy, amino and
    halogen prefixes, or join a ring ('anilino', 'phenoxy')."""
    if any(mol.GetAtomWithIdx(a).GetSymbol() not in _CHAIN_ELEMENTS for a in frag):
        return False
    for a in frag:
        atom = mol.GetAtomWithIdx(a)
        inside = [n for n in atom.GetNeighbors() if n.GetIdx() in frag]
        if (atom.GetSymbol() in ("N", "O") and not atom.IsInRing() and len(inside) >= 2
                and not any(n.IsInRing() for n in inside)
                and not (trusted_links and _trusted_chain_link(atom))):
            return False
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if i not in frag or j not in frag or b.IsInRing():
            continue
        if b.GetBondType() == Chem.BondType.SINGLE:
            continue
        ends = (mol.GetAtomWithIdx(i), mol.GetAtomWithIdx(j))
        if all(e.GetSymbol() == "C" and not e.IsInRing() for e in ends):
            continue    # the unsaturation of the chain; the deriver declines one its chain leaves out
        if not (b.GetBondType() == Chem.BondType.DOUBLE and any(
                e.GetSymbol() == "O" and e.GetDegree() == 1 for e in ends)):
            return False
    return True


def _branch_name(mol, atoms, root: int) -> Optional[str]:
    """The name this writer gives the group ``atoms`` attached at ``root``, or None; a group
    rooted at N or O that it cannot spell (a pyridyl ring it has no name for) goes to the
    deriver of hetero-rooted groups, which names the ring by the ring producers."""
    named = _terminal_fragment_name(mol, set(atoms), root)
    if named is not None:
        return named.name
    if mol.GetAtomWithIdx(root).GetSymbol() not in ("N", "O"):
        return None
    from ..assembly.substituent_naming import _located_fg_hetero_root
    return _located_fg_hetero_root(mol, sorted(atoms), root)


def _book_principal_chain_fragment(mol, frag: Set[int], attach_idx: int
                                   ) -> Optional[TerminalFragmentName]:
    """An acyclic carbon group named by its PRINCIPAL CHAIN, not by the chain that starts at
    the free valence: 'butan-2-yl', '1-oxopropan-2-yl', '1-(4-hydroxyphenyl)-5-methyl-3-
    oxohexan-2-yl' where the backbone walk below writes '1-methylpropyl', '1-methyl-2-oxo
    ethyl', '1-[(4-hydroxyphenyl)methyl]-4-methyl-2-oxopentyl'.

    "THE PRINCIPAL SUBSTITUENT CHAIN" (the Blue Book), (b): "the greater number of
    skeletal atoms, i.e., the longest chain";: "This criterion is applicable
    to both methods (1) and (2) of "; "Method (1) generates preferred
    IUPAC names": 'propan-2-yl (PIN) 1-methylethyl'; "Retained prefixes no longer
    recommended as approved prefixes": 'butan-2-yl (preferred prefix) 1-methylpropyl'.
    The chain, its numbering and the citation of its prefixes are the shared deriver's
    (``substituent_naming._located_acyclic_alkyl_name``, -(m)); this writer only
    takes its name for a single-bond group whose attachment is an acyclic carbon. The groups
    that link their chain by an ether or ester oxygen or an amide nitrogen are its own too
    (``_trusted_chain_link``): the alcohol group of a polyester is '1-{butanoyl[2-(butanoyloxy)
    ethyl]amino}-3-butoxypropan-2-yl' (the Blue Book, the alcoholic
    component by "seniority of rings, ring systems, and chains"), not the two carbons of
    '2-{...amino}-1-(butoxymethyl)ethyl'. ``None`` where the deriver declines (a chain that
    starts at the free valence and is unsaturated, a branch it cannot name): the backbone walk then names the group as before."""
    from ..assembly.book_prefixes import note_book_form
    from ..assembly.substituent_naming import (
        BRANCH_FALLBACK, _add_substituent_stereo, _located_acyclic_alkyl_name)
    from ..errors import is_failure_name
    from .pin_vocabulary import non_pin_vocabulary
    root = mol.GetAtomWithIdx(attach_idx)
    parents = [nb.GetIdx() for nb in root.GetNeighbors()
               if nb.GetIdx() not in frag and nb.GetAtomicNum() > 1]
    if (root.GetSymbol() != "C" or root.IsInRing() or len(parents) != 1 or mol.GetBondBetweenAtoms(
            attach_idx, parents[0]).GetBondType() != Chem.BondType.SINGLE
            or not _plain_chain_group(mol, frag, trusted_links=True)):
        return None
    atoms = sorted(frag)
    # a branch the strict namer declines ('N(CH3)C6H5', 'NH-pyridin-2-yl') is named by this
    # writer, so the chain is the deriver's and the branches are the ones the walk below writes
    token = BRANCH_FALLBACK.set(_branch_name)
    try:
        located = _located_acyclic_alkyl_name(
            mol, atoms, attach_idx, with_pos=True, allow_functional=True)
        if located is None:
            return None
        name = _add_substituent_stereo(
            mol, atoms, located[0], attach_idx=attach_idx, located=located)
    finally:
        BRANCH_FALLBACK.reset(token)
    if not name or is_failure_name(name) or " " in name or non_pin_vocabulary(name) is not None:
        return None     # a branch the deriver spells in the general form: the walk below names it
    note_book_form()
    return TerminalFragmentName(name=name, numbering=dict(located[2]), basis="chain",
                                atoms=frozenset(frag))


def _terminal_fragment_name(
    mol, frag_atoms, attach_idx: int,
) -> Optional[TerminalFragmentName]:
    """The book's spelling first (roadmap N5c: a carbon backbone, heteroatom-rooted
    branches composed as 'R-oxy', '(R)sulfanyl', '(R)amino'), then -- when that
    declines, e.g. on an imine C=N the carbon walk cannot place -- the earlier
    replacement-chain spelling."""
    from ..assembly.book_prefixes import book_forms_enabled
    if book_forms_enabled():
        res = _terminal_fragment_name_impl(mol, frag_atoms, attach_idx, book=True)
        if res is not None:
            return res
    return _terminal_fragment_name_impl(mol, frag_atoms, attach_idx, book=False)


def _terminal_fragment_name_impl(
    mol, frag_atoms, attach_idx: int, book: bool,
) -> Optional[TerminalFragmentName]:
    if mol is None or not frag_atoms:
        return None
    frag = set(frag_atoms)
    if attach_idx not in frag:
        return None
    if len(frag) > MAX_FRAGMENT_ATOMS:
        logger.info("terminal_fragment: %d atoms > MAX_FRAGMENT_ATOMS; refuse",
                    len(frag))
        return None
    if any(a >= mol.GetNumAtoms() for a in frag):
        return None
    if book:
        oxoacid = _book_oxoacid_fragment(mol, frag, attach_idx)
        if oxoacid is not None:
            return oxoacid
    # SCOPE, mirroring terminal_ring.py:582: a charged skeletal atom is
    # not replacement nomenclature, and naming it neutral denotes a different
    # species.
    if any(mol.GetAtomWithIdx(a).GetFormalCharge() != 0 for a in frag):
        return None
    # Stereochemistry. The COMPOSITE path (ring parent, below) emits NO
    # stereodescriptor, so it still refuses any defined stereo -- dropping a
    # centre/geometry there names a different molecule cannot catch. The
    # ACYCLIC path below now emits BOTH backbone C=C geometry (nE/nZ
    # internal-C=C) AND backbone R/S centres (B3), so a defined atom
    # stereocentre no longer forces a blanket refusal there -- it is cited in the
    # leading (...) block, and any centre it cannot place (off-backbone) still
    # refuses. Every emitted descriptor is RT-verified by downstream.
    if mol.GetRingInfo().NumAtomRings(attach_idx) > 0:
        # Attachment is ON a ring system -> the ring is the parent (composite
        # path). §A: that path now cites the ring system's own R/S + E/Z in a
        # leading (...) block from the ring numbering, and refuses INTERNALLY any
        # centre it cannot place -- so the former blanket stereo refusal is gone.
        # 's C6 RegistrationHash stereo layer verifies every emitted
        # descriptor downstream, so a wrong CIP/locant abstains, never ships.
        return _composite_fragment_name(mol, frag, attach_idx)

    # Attachment is ACYCLIC -> the chain path names it. ring-branch lever:
    # when the fragment ALSO carries ring system(s) -- a chain leading to a ring,
    # the case _composite_fragment_name explicitly declines ("attachment is
    # acyclic but the fragment carries a ring; out of implemented scope") -- the
    # backbone STOPS at the ring boundary and each ring system falls out as a
    # decoration recursed through _composite_fragment_name. The ring is spelled
    # by terminal_ring (REPLACEMENT nomenclature), so -C(=O)-Ph emits the
    # ugly-but-RT-correct `1-(cyclohexa-1,3,5-trien-1-yl)-2-oxaeth-1-en-1-yl`
    # and -CH2CH2-cyclohexyl emits `2-(cyclohexan-1-yl)ethyl` (a project rule's T4
    # clause; retained ring names are a follow-on). The pure-acyclic case (no
    # ring) is stop_at_ring=False -> byte-identical.
    # Roadmap N5e: an acyl group attached through its carbonyl carbon takes its acyl
    # name ('carbamoyl', '(R)carbamoyl', 'azetidine-1-carbonyl', 'methoxycarbonyl',
    # 'benzoyl'; the Blue Book), never an 'a' chain that writes the
    # carbonyl oxygen as a chain end ('2-oxaeth-1-en-1-yl', '1-oxo-2-azaethyl').
    acyl = _book_acyl_fragment(mol, frag, attach_idx)
    if acyl is not None:
        return acyl
    # a chain the book allows as an 'a' chain (the Blue Book) stays one
    licensed_a = False
    if book and any(mol.GetAtomWithIdx(a).GetAtomicNum() != 6 for a in frag):
        _bb = _backbone_from(mol, frag, attach_idx, _canonical_ranks(mol),
                             stop_at_ring=not _is_acyclic(mol, frag))
        _het = [a for a in _bb if mol.GetAtomWithIdx(a).GetAtomicNum() != 6]
        # ends and four or more hetero atoms, at least one C
        licensed_a = bool(_het) and not _ps_in(mol, _bb) and (a_chain_licensed(mol, _bb) or (
            len(_het) >= 4 and len(_het) < len(_bb)
            and all(mol.GetAtomWithIdx(e).GetSymbol() in ("C", "P", "As", "Sb", "Bi", "Si", "Ge",
                                                          "Sn", "Pb", "B", "Al", "Ga", "In", "Tl")
                    for e in (_bb[0], _bb[-1]))))
    _licensed_backbone = licensed_a
    if book:
        group = None if licensed_a else _book_group_fragment(mol, frag, attach_idx)
        if group is not None:
            return group
        hetero = _book_hetero_fragment(mol, frag, attach_idx)
        if hetero is not None:
            return hetero
        late_group = (None if licensed_a
                      else _book_group_fragment(mol, frag, attach_idx, late=True))
        if late_group is not None:
            return late_group
        retained = (_book_retained_fragment(mol, frag, attach_idx) or (
            None if licensed_a else _book_principal_chain_fragment(mol, frag, attach_idx)))
        if retained is not None:
            return retained

    _frag_has_ring = not _is_acyclic(mol, frag)
    ranks = _canonical_ranks(mol)
    backbone = _backbone_from(mol, frag, attach_idx, ranks, stop_at_ring=_frag_has_ring)
    if (book and mol.GetAtomWithIdx(attach_idx).GetAtomicNum() == 6
            and (not a_chain_licensed(mol, backbone) or _ps_in(mol, backbone))
            and hetero_roots_composable(mol, backbone, forms_enabled('chain'), _ps_on())):
        # Roadmap N5c: (the Blue Book) and allow an
        # 'a' chain only with C (or P, As, Sb, Bi, Si, Ge, Sn, Pb, B, Al, Ga, In, Tl)
        # ends, at least one carbon atom and four or more heterounits; otherwise the
        # backbone is the carbon chain and every heteroatom roots a substituent prefix.
        backbone = _backbone_from(mol, frag, attach_idx, ranks,
                                  stop_at_ring=_frag_has_ring, carbon_only=True)
        from ..assembly.book_prefixes import note_book_form
        note_book_form()
    numbering_for_branches = {a: i + 1 for i, a in enumerate(backbone)}
    branches = _branches_off(mol, frag, backbone, numbering_for_branches)

    # Backbone unsaturation: every bond order must have an admitted morpheme,
    # or the fragment refuses -- spelling an unrepresentable bond as single
    # would denote a DIFFERENT molecule, the exact defect this module exists
    # to remove.
    ene, yne = [], []
    for i in range(len(backbone) - 1):
        b = mol.GetBondBetweenAtoms(backbone[i], backbone[i + 1])
        if b is None:
            return None
        bt = b.GetBondType()
        if bt == Chem.BondType.SINGLE:
            continue
        if bt == Chem.BondType.DOUBLE:
            ene.append(i + 1)            # cite the LOWER locant
        elif bt == Chem.BondType.TRIPLE:
            yne.append(i + 1)
        else:
            # AROMATIC or DATIVE on an acyclic backbone: no morpheme, and
            # spelling it single would denote a different molecule.
            return None

    numbering = {a: i + 1 for i, a in enumerate(backbone)}

    # --- backbone stereo -> one leading (nR,nZ,...) block ------------------
    # BOTH atom R/S centres (B3) and backbone C=C geometry (internal-C=C)
    # are cited, merged and locant-ordered. Locant = the atom's backbone locant
    # (for a C=C, the lower endpoint). A centre/geometry on the
    # backbone is cited here; one wholly inside a branch is cited by that
    # branch's own recursion (which routes back through this function); anything
    # that can be placed on NEITHER fails closed. 's isomeric round-trip
    # verifies the emitted descriptor, so a wrong CIP/locant abstains, never ships.
    descriptor = []  # (locant, letter) pairs; the block is written in front of the complete name below
    _stereo_bonds = [
        b for b in mol.GetBonds()
        if b.GetStereo() != Chem.BondStereo.STEREONONE
        and b.GetBeginAtomIdx() in frag and b.GetEndAtomIdx() in frag]
    if _has_defined_atom_stereo(mol, frag) or _stereo_bonds:
        _bb_bond_ids = set()
        for i in range(len(backbone) - 1):
            _bb = mol.GetBondBetweenAtoms(backbone[i], backbone[i + 1])
            if _bb is not None:
                _bb_bond_ids.add(_bb.GetIdx())
        _branch_sets = [set(comp) for _, _, comp in branches]
        from ..perception.stereo import assign_stereochemistry
        assign_stereochemistry(mol)  # populate _CIPCode on atoms AND bonds
        _bits = []  # (locant, letter) for atom R/S and bond E/Z together
        # atom R/S centres
        for a in frag:
            atom = mol.GetAtomWithIdx(a)
            if not atom.HasProp('_CIPCode'):
                continue
            cip = atom.GetProp('_CIPCode')
            if a in numbering:
                if cip not in ('R', 'S'):
                    return None  # r/s/M/P etc. not placeable on this path
                _bits.append((numbering[a], cip))
            elif any(a in s for s in _branch_sets):
                continue  # inside a branch -> its recursion cites it
            else:
                return None  # off-backbone centre we cannot place -> refuse
        # backbone C=C geometry
        for b in _stereo_bonds:
            if b.GetIdx() in _bb_bond_ids:
                if not b.HasProp('_CIPCode'):
                    return None
                _ez = b.GetProp('_CIPCode')
                if _ez not in ('E', 'Z'):
                    return None
                _bits.append((min(numbering[b.GetBeginAtomIdx()],
                                  numbering[b.GetEndAtomIdx()]), _ez))
            elif any(b.GetBeginAtomIdx() in s and b.GetEndAtomIdx() in s
                     for s in _branch_sets):
                continue  # inside a branch -> its own recursion emits the E/Z
            elif book and not _licensed_backbone and forms_enabled('chain') and _ylidene_geometry(mol, b, numbering, branches):
                # roadmap item 12a: the =N- group's bond to the backbone is cited with the
                # backbone atom's locant, method (a) (the Blue Book)
                if not b.HasProp('_CIPCode') or b.GetProp('_CIPCode') not in ('E', 'Z'):
                    return None
                _bb_end = b.GetBeginAtomIdx() if b.GetBeginAtomIdx() in numbering \
                    else b.GetEndAtomIdx()
                _bits.append((numbering[_bb_end], b.GetProp('_CIPCode')))
            else:
                return None  # off-backbone geometry we cannot place -> refuse
        # one descriptor on a unit without numeric locants goes bare (the Blue Book, "No locant is required
        # before the stereodescriptor when none is present in a name"): '[(E)-(...hydrazinylidene)methyl]'
        descriptor = sorted(_bits)

    rp = build_replacement_prefix(mol, numbering, set(backbone))
    if rp.unexpressed or rp.preselected_only:
        logger.info(
            "terminal_fragment: %d backbone atom(s) have no admitted morpheme; "
            "refuse (Table 1.5 is closed)", len(rp.unexpressed))
        return None

    # The stem counts EVERY skeletal atom, carbon and heteroatom alike -- that is
    # what makes replacement nomenclature complete (2-oxabutyl has 4 skeletal
    # atoms: C-O-C-C). Verified against OPSIN.
    stem = _chain_stem_with_unsaturation(len(backbone), ene, yne)
    if stem is None:
        logger.info(
            "terminal_fragment: %d ene / %d yne locants have no admitted "
            "multiplier; refuse rather than emit an unparseable name",
            len(ene), len(yne))
        return None
    _omit = _dinuclear_locants_omitted(mol, backbone, ene, yne, bool(rp.prefix), book)
    stem = _dinuclear_chain_stem(len(backbone), ene, yne, bool(rp.prefix), bool(branches), book, _omit) or stem
    name = f"{rp.prefix}{stem}" if rp.prefix else stem
    if rp.prefix and not a_chain_licensed(mol, backbone):
        # (the Blue Book),: an 'a' chain the book does
        # not allow is valid but never part of a PIN; the block and the stem root are in
        # every name built on this chain
        from ..data.chain_names import get_chain_prefix
        from ..metrics.provenance import record_non_pin_fragment
        record_non_pin_fragment(f"{rp.prefix}{get_chain_prefix(len(backbone))}")

    accounted = set(backbone)
    _backbone_set = set(backbone)
    prefix_tokens: List[tuple] = []          # (alpha_key, locant, token)
    raw_names: List[str] = []                # the bare prefix name of each branch
    for locant, battach, comp in branches:
        # A lone heteroatom branch takes its STANDARD prefix. Recursing on it
        # yields `1-oxamethyl` for `=O`, which OPSIN reads as `-OH` -- a wrong
        # molecule. See _single_heteroatom_branch_prefix. (`=O` is spelled `oxo`
        # here, which correctly encodes the double bond, so the ylidene guard
        # below must not see it -- hence it runs only for the recursed branches.)
        _het = _single_heteroatom_branch_prefix(mol, comp)
        if _het is not None:
            accounted |= set(comp)
            prefix_tokens.append((alpha_sort_key(_het), locant,
                                  enclose_if_compound(_het)))
            raw_names.append(_het)
            continue
        # 0-WRONG guard: a branch joined to the backbone by a NON-single bond is a
        # =/# -attached substituent (methylidene, cyclohexylidene, ...). Recursing
        # it yields a `-yl` (single free valence) token that ASSERTS a single bond
        # -- a wrong CONSTITUTION (`-CH=C<ring` named `...(cyclohexan-1-yl)...`).
        # This module has no -ylidene/-ylidyne constructor, so fail closed. Fixes
        # the ring-ylidene class this lever newly reaches AND the pre-existing
        # acyclic methylidene one (a review ring-review R1).
        _bbn = next((n.GetIdx() for n in mol.GetAtomWithIdx(battach).GetNeighbors()
                     if n.GetIdx() in _backbone_set), None)
        if (book and not _licensed_backbone and _bbn is not None
                and mol.GetBondBetweenAtoms(battach, _bbn).GetBondType() == Chem.BondType.DOUBLE):
            _yl = _book_ylidene_branch(mol, battach, comp, _bbn)
            if _yl is not None:
                accounted |= set(comp)
                prefix_tokens.append((alpha_sort_key(_yl), locant, enclose_if_compound(_yl)))
                raw_names.append(_yl)
                continue
        if (_bbn is not None and mol.GetBondBetweenAtoms(battach, _bbn)
                .GetBondType() != Chem.BondType.SINGLE):
            logger.info("terminal_fragment: branch at locant %s is joined by a "
                        "non-single bond (ylidene); no -ylidene constructor, "
                        "refuse", locant)
            return None
        sub = _terminal_fragment_name(mol, comp, battach)
        if sub is None:
            # Refuse the WHOLE fragment. Emitting the backbone alone would drop
            # this branch's atoms -- the exact defect this module removes.
            logger.info("terminal_fragment: branch at locant %d unnameable; "
                        "refusing the whole fragment", locant)
            return None
        accounted |= set(sub.atoms)
        # (the Blue Book): "Parentheses (round brackets) ...
        # are used around compound and complex prefixes"
        # -- a recursively-named branch must be enclosed BEFORE it is spliced
        # in as a token, or the assembled name reads as an unparseable run-on
        # (e.g. '5-1-methylethylnonyl' instead of '5-(1-methylethyl)nonyl').
        # The sort key is computed on the pre-enclosure name; alpha_sort_key
        # strips enclosing marks itself, so this is not an approximation.
        token = enclose_if_compound(sub.name)
        prefix_tokens.append((alpha_sort_key(sub.name), locant, token))
        raw_names.append(sub.name)

    if prefix_tokens and _omit:
        name = _locantless_prefix_block(raw_names) + name
    elif prefix_tokens:
        book = _book_chain_name(mol, backbone, rp.prefix, name, raw_names,
                                unit_cites_locant=bool(ene or yne))
        name = book if book is not None else _join_prefix_block(
            _assemble_prefixes(prefix_tokens), name)

    result = TerminalFragmentName(name=descriptor_block(descriptor, name) + name, numbering=numbering,
                                  basis="chain", atoms=frozenset(accounted))
    if result.atoms != frozenset(frag):
        logger.debug("terminal_fragment: completeness invariant violated "
                     "(%d named of %d); refuse",
                     len(result.atoms), len(frag))
        return None
    return _with_method_two_label(mol, frag, attach_idx, result, _licensed_backbone)


def _with_method_two_label(mol, frag: Set[int], attach_idx: int, result, licensed: bool):
    """``result``, with its name recorded as a non-PIN part when the walk wrote a method (2) name
    (:func:`_method_two_only`) on a backbone no book step licensed."""
    if not licensed and _method_two_only(mol, frag, attach_idx):
        from ..metrics.provenance import record_non_pin_fragment
        record_non_pin_fragment(result.name)
    return result


def _method_two_only(mol, frag: Set[int], attach_idx: int) -> bool:
    """True when the walk's carbon chain, which starts at the attachment (method (2) of), is not the principal
    chain of method (1), the method that generates preferred names (the Blue Book, 'propan-2-yl (PIN)
    1-methylethyl'): the attachment is a carbon outside every ring that holds two or more acyclic carbon
    branches the chain can take, so the longest chain through it ("applicable to
    both methods") holds it inside, not at C-1 ('butan-2-yl (preferred prefix) 1-methylpropyl'). A carboxy or
    cyano carbon is cited as a prefix, never as a chain atom ('(1S)-1-carboxyethyl' in a PIN)."""
    head = mol.GetAtomWithIdx(attach_idx)
    if head.GetSymbol() != "C" or head.IsInRing():
        return False
    takes = [nb for nb in head.GetNeighbors() if nb.GetIdx() in frag and nb.GetSymbol() == "C"
             and not nb.IsInRing() and not _prefix_only_carbon(nb)]
    return len(takes) >= 2


def _prefix_only_carbon(atom) -> bool:
    """A cyano carbon, or a carboxy carbon (C(=O)OH, its anion, or the peroxy acid C(=O)OOH)."""
    bonds = list(atom.GetBonds())
    if any(b.GetBondType() == Chem.BondType.TRIPLE and b.GetOtherAtom(atom).GetSymbol() == "N" for b in bonds):
        return True
    if not any(b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtom(atom).GetSymbol() == "O" for b in bonds):
        return False
    for b in bonds:
        o = b.GetOtherAtom(atom)
        if b.GetBondType() != Chem.BondType.SINGLE or o.GetSymbol() != "O":
            continue
        if o.GetTotalNumHs() or o.GetFormalCharge() < 0:
            return True
        if any(n.GetIdx() != atom.GetIdx() and n.GetSymbol() == "O" and n.GetTotalNumHs() for n in o.GetNeighbors()):
            return True
    return False
