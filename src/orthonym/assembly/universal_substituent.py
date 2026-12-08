"""Phase B.2 -- the unconditional recursive substitutive namer core.

``name_universal_substitutive(mol)`` is a NEW, self-contained T4/best-effort
producer: it NEVER declines a hard branch.  Where the existing recursive
substituent namer (``assembly/substituent_enumerator.py``) hits an unnameable
fragment and does ``return None`` / emits the ``'substituent'`` sentinel --
which fails the WHOLE enclosing candidate closed -- this module re-enters
ITSELF on the branch subgraph and always bottoms out at a valid (possibly
ugly, non-PIN) systematic token: a simple leaf prefix, a von-Baeyer/'a'-
replacement skeleton, or a deeper recursive call.  There is no depth cap.

Architecture (independent implementation, no depth cap --
a bounded recursive substituent namer):

    name(component) = parent(spine) + Sum(name(branch_i) rendered as -yl)

Termination (the shrinking-atom-set argument, verbatim from that research):
every recursive call is handed a component that is a PROPER SUBSET of its
caller's component -- the caller's spine is non-empty (>=1 atom) and is
removed before any branch is computed, and branch components are pairwise
disjoint (each BFS is bounded by a monotonically GROWING exclude set built
from already-claimed atoms).  So along any recursion path the component size
strictly decreases every call; recursion cannot be infinite.  Neither
recursion here could otherwise cost unbounded WORK on a pathological input (a
depth>=1 local decline is not enough on its own, exactly
the failure mode this module must NOT reproduce), so this module adds an
explicit in-algorithm atom/node WORK BUDGET (``_Budget``, charged by
component size at every call) that fails CLOSED -- returns ``None`` -- when
exceeded.  This is a counter, not a signal/timeout: it can never hang.

Coverage-by-construction (the 0-wrong carry): every ``_ComponentResult``
carries ``covers`` -- the exact set of heavy-atom indices it accounts for --
and the top-level entry point asserts the union of the flat binding list
equals the FULL heavy-atom set of the input before returning anything.  Any
gap voids the candidate (``None``), never a partial name.

Scope of THIS module (be honest about what is built vs. deferred, per the
task brief): parent selection covers acyclic chains (own longest-path/tree
walk), single rings (own minimal cyclo-'a'-replacement numbering) and
polycyclic ring systems (reusing ``rules.vonbaeyer_universal.
analyze_cage_universal`` + ``rules.polycyclic._build_parent_with_unsaturation``
for the parent TEXT only -- NOT ``general_engine``'s substituent-recursion
tail, which is exactly the declining machinery this module replaces).
Isotopes, wildcard atoms and multi-fragment inputs are OUT OF SCOPE and void
the whole call (``None``).  Radicals are OUT OF SCOPE for MORE than one
free-valence centre that the lambda convention does not describe and that no one
parent carries (radical ions); a SINGLE monovalent/divalent/trivalent centre is IN SCOPE
for ``_build_ctx`` (A2, C2) so ``name_universal_substituent_prefix`` can cite it as a
``-yl``/``-ylidene``/``-ylidyne`` substituent prefix -- see that function's
docstring and its callers (``rules.group_prefixes``, ``rules.hetero_group_anions``,
``rules.iminide_one_carbon``, ``rules.charged_router``).
``name_universal_substitutive`` (the whole-molecule entry
point) has NO suffix logic for a free valence and will name the
constitution as if it were fully saturated -- harmless (the caller's OPSIN
``-r`` gate rejects the mismatch) but never a rescue on its own. In the radical offer
(``assembly/radical_offer.py``, the last resort of the best-effort tier,
``read_back_policy.radical_last_resort``) and nowhere else every other
radical centre of such a molecule is cited inside the name: a divalent or trivalent one by
the lambda convention (the Blue Book``_Ctx.lambda_atoms``), the monovalent
ones of a molecule that has several as the free valences of the one parent that carries them
(the Blue Book``name_universal_polyradical``). Indicated
hydrogen is also OUT OF SCOPE for this task (deferred -- no witness in the
B2b brief requires it) and voids nothing on its own: this module simply does
not special-case it, which is a pre-existing gap (unrelated to charge), not
something this task introduces or worsens.

Task B2b (this round) LIFTS the blanket per-atom-charge void and replaces it
with real charge PERCEPTION, reusing ``assembly.general_engine``'s existing
charge-suffix primitives (``_charge_suffix_text`` / ``_zwitterion_suffix_plan``
/ ``_elide_before_ionic_suffix``) so charge is spelled the SAME way as the
rest of the codebase, never reinvented. This is backstopped by a general
RAW-formal-charge void guard (fix a performance pass below) so that a charge the reused
primitives cannot spell always VOIDS the whole call rather than being spelled
wrong. Scope, precisely (fail-closed on everything else -- an unspellable
charge VOIDS the whole call, never mis-names):

* A GENUINE ionic centre (``perception.ions.get_ion_sites``, which already
  excludes INTERNAL charges -- nitro, N-oxide, azide, diazo -- these are
  not "ionic centers" needing a suffix) is only ever resolved when it sits on
  the SPINE atoms of *some* level of the recursion (top-level parent or a
  substituent branch's own local parent) -- never as a bare prefix. Every
  leaf-shortcut (``_leaf_shortcut``) BAILS on any component containing a
  genuinely-charged atom (other than the dedicated nitro shape below), so a
  charged atom always falls through to the generic spine machinery, which
  forces it onto SOME level's spine (the branch-discovery/forced-root
  argument: a component shrinks every recursive call, and a size-1 component
  always makes its own sole atom the spine).
* Net-charged, single-sign species (a plain cation or anion, e.g. a
  quaternary ammonium or a skeletal carbanion): ``general_engine.
  _charge_suffix_text`` on whichever spine holds the site(s) -- SAME scope as
  general_engine's own P5 layer, so e.g. an FG anion (carboxylate, alkoxide,
  phenolate, sulfonate, ...) or an FG cation (diazonium, acylium) is OUT OF
  SCOPE and VOIDS (general_engine's own charged-species PIN path owns those,
  not this general/best-effort producer).
* Net-0 zwitterions with BOTH ionic centres SKELETAL to the SAME spine
  (``general_engine._zwitterion_suffix_plan(..., allow_fg_anion=
  False)``): resolved the same way. The FG-anchored "-olate" branch
  (an anion hanging off a characteristic group not itself on the
  spine) is explicitly DISABLED (``allow_fg_anion=False``) -- this producer
  has no functional-group-suffix layer to hold an atom out of substituent
  discovery for it, so it is deferred, not built. A carboxylate-anchored
  zwitterion (amino-acid style, e.g. glycine) therefore VOIDS -- carboxylate
  is out of scope for BOTH the skeletal and the -olate branch of the reused
  primitive (it is owned by the charged-lever's dedicated ester-anion-word
  mechanism, a different, specialized producer this module does not invoke).
* Nitro (``C-N(+)(=O)[O-]``, internal charge) is spelled directly as a
  dedicated, charge-and-bond-order-VALIDATED leaf shortcut (``_nitro_shortcut``)
  exactly like ``carboxy``/``cyano`` -- never via the genuine-ion machinery
  above. Its nitrogen is also excluded from ordinary chain-spine CONTINUATION
  (``_is_nitro_root`` in ``_tree_neighbors``) so it can never be mis-threaded
  into a replacement-nomenclature chain as if it were an ordinary
  (uncharged, standard-valence) heteroatom -- that would silently drop the
  charge information a plain "aza" locant carries no trace of.
* Any OTHER shape a genuine ionic centre can take (multiply-charged, mixed
  cation+anion under a nonzero net charge, more than one cation/anion pair,
  an ionic centre split across two different spine levels, ...) is out of
  scope for the reused primitives and VOIDS the whole call -- a final
  top-level assertion (mirroring the atom-coverage assertion) checks that
  EVERY genuine ionic-centre atom index was actually resolved by some level's
  suffix, not merely trusted to be, before returning a name.

Fix a performance pass (task-review + a review adversarial, both on `` -- see
`internal notes
task-B2b-fixround1-findings.md``): the four bullets above governed only the
GENUINE ionic centres ``get_ion_sites`` reports. But ``get_ion_sites``
STRIPS INTERNAL and semipolar charges (N-oxide, azide, diazo,
nitrone, nitrile oxide, nitronate, aci-nitro, nitrate ester, thionitro, and
the charge-drawn S/P-oxides), so those charged atoms were invisible to BOTH
``_resolve_spine_charge`` and the charge-coverage assertion -- while the
spine builders thread atoms by ELEMENT SYMBOL ONLY, with no formal-charge
check, and happily absorbed such an atom into the skeleton AS IF NEUTRAL,
yielding a coverage-complete name of a DIFFERENT molecule (all measured
mis-naming on ``; nitro was the sole exception, kept out of the
chain via ``_is_nitro_root``, but its O atoms could still be shredded as a
BFS seed / branch root, so polynitro mis-named too). The fix is ONE general
RAW-formal-charge void guard at the top-level entry point: VOID the whole
result whenever any atom carries a nonzero raw formal charge that was NOT
consumed by (a) the genuine-ion suffix machinery
(``cation_sites | anion_sites``, asserted resolved) or (b) a /
internal centre actually rendered by a dedicated internal-charge leaf
(nitro/azido/diazo/..., tracked as
``_ComponentResult.internal_atoms``). ``get_ion_sites`` lists every
nonzero-charge atom then removes the internal set, so
``cation_sites | anion_sites`` is EXACTLY the non-internal raw-charged atoms
-- the guard therefore fires precisely on the internal charges, closing the
whole class (N-oxide/azide/diazo/nitrone/... and polynitro shredding) in one
set-membership check WITHOUT building any of their nomenclature (they
correctly VOID = abstain; the floor degrades, never mis-names).

Gating: the constitution producers here are pure, but ``_resolve_floor_stereo``
(the stereo floor) DOES gate its own stereo candidates through
``validation.reconstruct.verify_or_none`` (full-InChIKey round-trip, fail-closed)
and returns the stereo-blind ``plain`` name when none round-trips — so a wrong or
unparseable stereo descriptor (incl. the offered relative ``cis``/``trans``)
degrades to abstain, never ships. (M2: was previously worded "PURE PRODUCER,
never calls verify_or_none" — that was true before the stereo floor gained rungs
1/1b/1c.)
"""
from __future__ import annotations

import contextvars
import itertools
from dataclasses import dataclass, field
from typing import Dict, FrozenSet, Iterator, List, Optional, Tuple

from rdkit import Chem
from rdkit.Chem import inchi

from ..data.chain_names import get_alkyl_name, get_chain_name, multiplying_prefix
from ..data.locant_text import render_locants
from ..perception.ions import get_ion_sites
from ..perception.rings import get_ring_systems
from ..perception.stereo import assign_stereochemistry
from ..rules.polycyclic import _build_parent_with_unsaturation
from ..rules.skeletal_replacement import _A_CITATION_ORDER, REPLACEMENT_TERMS
from ..rules.stereochemistry import _ring_cistrans_is_complete, _rings_jointly_complete
from ..rules.vonbaeyer_universal import (
    analyze_cage_universal,
    analyze_spiro_universal,
)

# Task B2b: reuse general_engine's own charge-suffix primitives so this
# module spells charge the SAME way as the rest of the codebase (never
# reinvented) -- see the module docstring's charge-scope paragraph.
from .book_prefixes import (
    A_CHAIN_ENDS,
    CHALCOGEN_HEAD,
    HETERO_ROOT_VALENCE,
    MONONUCLEAR_HEAD,
    a_chain_licensed,
    hetero_roots_composable,
)
from .general_engine import (
    _MULT_SIMPLE,
    _charge_suffix_text,
    _cumulative_charge_suffix_text,
    _elide_before_ionic_suffix,
    _stereo_prefix,
    _zwitterion_suffix_plan,
)
from .naming_utils import (
    alpha_sort_key,
    format_substituent_prefix,
)
from .ring_ylidene_stereo import RingYlidene
from .universal_halane import name_halane_component

# ---------------------------------------------------------------------------
# Work budget -- mandatory in-algorithm backstop (NOT a signal/timeout).
# ---------------------------------------------------------------------------

#: Generous for any real organic molecule (a dev split's largest is well under a
#: few hundred heavy atoms with modest branch nesting); a pathological giant
#: with deep alternating branch nesting re-charges the same atoms once per
#: ancestor call, so this trips in bounded, FAST (no I/O, no subprocess)
#: Python work long before it would hang. This is the CALLER-TUNABLE
#: cumulative recursive-work budget -- it is NOT, by itself, a safety
#: ceiling on raw atom count; see ``_MAX_ATOMS_FOR_PERCEPTION`` below.
DEFAULT_ATOM_WORK_BUDGET = 20_000

#: Fix a performance pass (found while VERIFYING finding 2's fix -- the broad
#: except alone was not enough): a raw linear chain segfaults inside
#: ``assign_stereochemistry`` (CIP; the vendored ``centres`` bridge, gated
#: by ``ORTHONYM_USE_CENTRES_CIP``, default on) somewhere between 18,000 and
#: 19,999 heavy atoms on a SINGLE call. A process crash is NOT a Python
#: exception -- it cannot be caught by ANY try/except, including the broad
#: one this fix round added. Worse, measured: this is NOT purely a function
#: of single-call size -- calling this module TWICE in one process on
#: moderately large chains (3,000, then another 3,000; separately, 2,500
#: then another 2,500) segfaults on the SECOND call even though the FIRST
#: succeeds cleanly, consistent with state accumulating in the CIP bridge
#: across calls (a realistic deployment shape: one process names many
#: molecules in a batch/eval loop). Stress-tested instead of merely spot-
#: checked: 40 repeated calls at 2,000 atoms each all survived; repeated
#: calls at 2,500 crashed on the second. A caller may legitimately want a
#: large ``atom_work_budget`` (for generous cumulative RECURSIVE-work
#: allowance across many small branches -- entirely orthogonal to raw input
#: size), so this ceiling is a SEPARATE, non-overridable hard cap on the raw
#: heavy-atom count this module will even attempt to run RDKit perception
#: (kekulize/CIP/ring-systems/canonical-ranking) on, enforced regardless of
#: whatever ``atom_work_budget`` value is passed in. Deliberately
#: conservative, not tuned to the exact boundary, which is expected to
#: depend on process memory/stack state and so should not be treated as a
#: fixed constant.
_MAX_ATOMS_FOR_PERCEPTION = 2_000

#: Metal-set elements that the organometallic guard in ``_build_ctx`` leaves in
#: scope: covalent skeletal atoms spelled by the (Table 1.5) prefixes
#: 'bora', 'sila', 'germa' (TRIAGE g6 C24). Sn/Pb stay out (OPSIN mis-valences
#: their replacement names).
_COVALENT_SKELETAL_METALLOIDS = frozenset({"B", "Si", "Ge"})


class _BudgetExceeded(Exception):
    """Raised internally when the work budget is exhausted; converted to a
    clean ``None`` at the top-level entry point. Never escapes this module."""


@dataclass
class _Budget:
    remaining: int

    def charge(self, n: int) -> None:
        self.remaining -= n
        if self.remaining < 0:
            raise _BudgetExceeded()


@dataclass
class _Ctx:
    mol: "Chem.Mol"
    ring_systems: List[FrozenSet[int]]
    ring_system_of: Dict[int, int]
    budget: _Budget
    canon_rank: Tuple[int, ...]  # atom idx -> canonical rank (numbering-invariant)
    # Task B2b: GENUINE ionic centres only (get_ion_sites already excludes
    # internal charges -- nitro, N-oxide, azide, diazo). Computed ONCE
    # per top-level call and consulted by every recursive ``_name_component``
    # call to decide whether ITS OWN spine needs a charge suffix.
    cation_sites: List[Dict[str, object]]
    anion_sites: List[Dict[str, object]]
    # Task C: when True the spiro ring-leaf FORCES the von-Baeyer form of a fused
    # spiro component (skipping the systematic fusion namer), so the floor can
    # RETRY a molecule whose systematic fused-spiro name failed the offer RT gate
    # (a wrong/unparseable fusion descriptor) with the always-faithful kekulized
    # von-Baeyer polyene instead. Default off; set only on the retry path.
    force_vonbaeyer_spiro: bool = False
    # The '<acyl>oxy' leaf (``_acyloxy_leaf``, TRIAGE g8 C4) names an ester branch
    # through the shared acid engine. When False the branch takes the generic
    # spine path it had before that leaf existed; ``t4_coverage`` sets it False
    # only to RETRY a leaf-bearing floor name that failed the full-InChIKey
    # round trip, so the leaf can never cost a name the floor built without it.
    acyloxy_leaf: bool = True
    # Set True the first time the leaf names a branch in this call.
    acyloxy_leaf_fired: bool = False
    # (the Blue Book): the divalent and trivalent radical centres of the molecule that the
    # lambda convention describes, ``{atom index: bonding number}`` (``_radical_lambda_atoms``). The
    # producers of one-atom roots and of skeletal heteroatoms cite the symbol of an atom listed here; empty
    # for every molecule without such a centre, so no other name changes.
    lambda_atoms: Dict[int, int] = field(default_factory=dict)
    # (the Blue Book) "CHOICE OF PARENT RADICAL" /: the monovalent radical
    # centres that the parent of the name carries as its free valences, 'cyclopentane-1,2,3-triyl'. Set
    # only by ``name_universal_polyradical`` (the parent then holds every one of them, or the call voids);
    # empty for every other call, so no other name changes.
    poly_radical_atoms: FrozenSet[int] = frozenset()
    # Roadmap N5: spell each spine and branch in the book's form (``book_prefixes``,
    # ``rules.monocycle_forms``) instead of the mechanical one. ``t4_coverage`` sets
    # it False only to RETRY a floor name that failed the full-InChIKey round trip,
    # so a book spelling can never cost a name the floor built without it.
    book_forms: bool = True
    # Set True the first time a book spelling replaces a mechanical one in this call.
    book_forms_fired: bool = False
    # The book's names of single rings (``_book_ring_spine``) alone: True whenever
    # ``book_forms`` is, and for the retry rung that keeps the ring names while every other
    # book spelling is off, so a chain or acyl spelling that fails the round trip does not
    # take the ring names of the molecule with it. (``keep_forms`` of the entry point:
    # the kinds of book spelling a retry rung keeps; 'ring' is the one built so far.)
    ring_forms: bool = True
    # Roadmap item 12a: the N/O group prefixes and the 'cyano' branch (``hetero_group_prefixes``),
    # the kind 'chain'. True whenever ``book_forms`` is and for the retry rung that keeps them
    # while the other spellings are off (``keep_forms={'chain'}``); False in the private retry
    # of ``name_universal_substitutive`` that returns the spelling before the item.
    chain_forms: bool = True
    # P and S oxoacid groups (``rules.oxoacid_group_prefix``), the kind 'ps': True whenever
    # ``book_forms`` is, and for the retry rung that keeps them; False in the rung that drops them.
    ps_forms: bool = True
    # The kinds of book spelling given in this call ('ring', 'other'); see ``fire``.
    forms_fired: set = field(default_factory=set)
    # An aromaticity-perceived view of ``mol`` (same atom indices) for the ring
    # names of ``rules.monocycle_forms``; built on first use, False if unbuildable.
    aromatic_mol: object = None
    # ``_tree_neighbors`` answers, keyed by the atom, the component and the flags it reads (the
    # chain walks ask the same atom of the same component hundreds of thousands of times in a large
    # molecule); each with whether it fired the 'chain' spelling, which a hit fires again
    tree_neighbor_memo: Dict = field(default_factory=dict)
    # ``_spine_step`` answers, keyed by the atom, the neighbour and the flags it reads
    spine_step_memo: Dict = field(default_factory=dict)
    # Roadmap N5c: while True, a chain spine walks carbon atoms only
    # (``_tree_neighbors``); set by ``_name_chain_spine`` for one spine choice.
    carbon_walk: bool = False
    # UN S1a: which scope cites the E/Z of which ring=ring double bonds (``ring_ylidene_stereo``);
    # set only by ``_ring_ylidene_candidates`` for its rebuilds.
    ring_ylidene: Optional["RingYlidene"] = None
    # UN lane H: a hypervalent Cl/Br/I atom is named as a one-atom parent or substituent root
    # (``universal_halane``). Off in every spelling the floor gave before; ``name_universal_substitutive``
    # turns it on only after all of them have declined, so no earlier floor name changes (the fallbacks
    # that follow the floor can be preceded by it, ``_halane_rung``).
    halane_forms: bool = False
    # (the Blue Book): an anionic nitrogen is a prefix, 'azanidyl' ('-NH-'), '<R>azanidyl' ('-N(-)-R')
    # or 'azanidylidene' ('=N-'), never a chain atom. Off in every spelling the floor gave before;
    # ``name_universal_substitutive`` turns it on only after all of them have declined (``_azanidyl_rung``), and
    # ``name_universal_substituent_prefix`` never does, so no other name changes.
    azanidyl_forms: bool = False

    def fire(self, kind: str) -> None:
        """A book spelling of ``kind`` ('ring': a single ring's name, 'other': every other
        one) replaced a mechanical spelling in this call."""
        self.book_forms_fired = True
        self.forms_fired.add(kind)


@dataclass(frozen=True)
class UniversalResult:
    """Public result: a name string + the atom->token coverage binding."""

    name: str
    bindings: Tuple[Tuple[str, FrozenSet[int]], ...]
    covers: FrozenSet[int]
    # True when an '<acyl>oxy' leaf named a branch of this name (see
    # ``_Ctx.acyloxy_leaf``): the caller then knows a leaf-free retry exists.
    acyloxy_leaf_fired: bool = False
    # True when ``name`` cites the parent's prefixes out of the order
    # (``_prefix_order_fallback``): never a PIN, only asked for by
    # ``t4_coverage.name_prefix_order_fallback``.
    prefix_order_fallback: bool = False
    # True when a book spelling (``_Ctx.book_forms``) is part of ``name``: the
    # caller then knows a mechanical-spelling retry exists.
    book_forms_fired: bool = False
    # the kinds of book spelling in ``name`` ('ring', 'other'); ``book_forms_fired`` is
    # their union as a bool
    book_forms_kinds: frozenset = frozenset()


@dataclass
class _ComponentResult:
    """Internal: one recursively-named component (parent OR substituent)."""

    name: str                                    # assembled name, NOT yet -yl
    bindings: List[Tuple[str, FrozenSet[int]]]    # flat, covers `covers`
    covers: FrozenSet[int]
    attach_locant: Optional[int]                  # this component's own spine
    #                                              locant of its attach atom,
    #                                              or None if not applicable
    #                                              (top-level call).
    is_prefix_ready: bool = False                 # True for a leaf shortcut
    #                                              (e.g. "carboxy", "oxo"):
    #                                              already a complete
    #                                              substituent prefix --
    #                                              _render_as_substituent
    #                                              must NOT mechanically
    #                                              append -yl/-ylidene to it.
    charged: FrozenSet[int] = frozenset()         # Task B2b: genuine
    #                                              ionic-centre atom indices
    #                                              (see _Ctx.cation_sites /
    #                                              .anion_sites) that were
    #                                              successfully expressed by
    #                                              a charge suffix SOMEWHERE
    #                                              within this component
    #                                              (this level's own spine,
    #                                              unioned with every child
    #                                              branch's own `charged`).
    #                                              The top-level entry point
    #                                              asserts this equals the
    #                                              FULL genuine-ion-site set
    #                                              before shipping a name --
    #                                              symmetric to the atom-
    #                                              coverage assertion, but
    #                                              for CHARGE correctness.
    internal_atoms: FrozenSet[int] = frozenset()  # Task B2b fix a performance pass +
    # M2: atom indices whose
    # INTERNAL / semipolar
    #                                              formal charge was RENDERED by
    #                                              a dedicated internal-charge
    #                                              leaf (``_nitro_shortcut`` ->
    #                                              nitro; M2 ``_azide_shortcut``
    #                                              -> azido; ``_diazo_shortcut``
    #                                              -> diazo; the ``oxido``/-ium
    #                                              N-/P-/S-oxide pair) SOMEWHERE
    #                                              within this component (this
    #                                              level's own leaf, unioned with
    #                                              every child branch's own
    #                                              `internal_atoms`). Threaded --
    #                                              not re-derived by string-
    #                                              matching a token at the top
    #                                              level -- because such a centre
    #                                              nested inside a rendered
    #                                              ``-yl`` substituent is folded
    #                                              into that substituent's token
    #                                              and would be invisible to such
    #                                              a scan. Consumed by the
    #                                              top-level RAW-formal-charge
    # void guard: these /
    #                                              internal charges are the
    #                                              internal-charge shapes this
    #                                              module can actually spell,
    #                                              so they are exception (b) to
    #                                              that guard (get_ion_sites
    #                                              STRIPS them, so they never
    #                                              appear in ``all_charge_ids``).
    spine_atom_to_locant: Optional[Dict[int, int]] = None  # STEREO: the
    #                                              atom->locant map of THIS
    #                                              level's OWN spine (chain,
    #                                              monocycle or polycycle),
    #                                              exactly the shape
    #                                              ``general_engine._stereo_prefix``
    #                                              consumes -- ``None`` for a
    #                                              leaf-shortcut result (no
    #                                              spine of its own). Only the
    #                                              TOP-level caller reads this
    #                                              (mirroring general_engine's
    #                                              own four call sites, which
    #                                              are each a single PARENT-
    #                                              scope stereo block, never a
    #                                              merge across independently-
    #                                              numbered branch spines).
    yl_names: Optional[Dict[int, str]] = None     # roadmap N5: the book's
    #                                              substituent spelling of this
    #                                              component by attachment bond
    #                                              order ('trifluoromethyl',
    #                                              '2-chloroethyl', 'phenyl'),
    #                                              used by
    #                                              ``_render_as_substituent`` in
    #                                              place of the mechanical
    #                                              ``-{locant}-yl`` rewrite.
    top_prefix_atoms: Optional[Tuple[Tuple[int, ...], ...]] = None  # the
    #                                              parent's prefix list as the
    #                                              name cites it: for each
    #                                              prefix, the spine atoms it is
    #                                              attached at (top level only,
    #                                              None below it). Read by
    #                                              ``_prefix_order_fallback``.


# ===========================================================================
# Public entry point
# ===========================================================================

def name_universal_substitutive(
    mol, atom_work_budget: int = DEFAULT_ATOM_WORK_BUDGET,
    force_vonbaeyer_spiro: bool = False,
    acyloxy_leaf: bool = True,
    prefix_order_fallback: bool = False,
    book_forms: bool = True,
    keep_forms: frozenset = frozenset(),
) -> Optional[UniversalResult]:
    """Name *mol* unconditionally, or return ``None`` (void -- never partial).

    ``book_forms`` (default True) spells spines and branches in the Blue Book's form
    (``_Ctx.book_forms``); False gives the mechanical spelling, the retry
    ``t4_coverage`` runs when a book-form name fails the round trip.

    ``prefix_order_fallback`` (default False: byte-identical behaviour) arms the
    last stereo rung ``_prefix_order_fallback`` (see there); only
    ``t4_coverage.name_prefix_order_fallback`` sets it.

    ``None`` happens for exactly six reasons, all fail-closed:
      1. a scope guard (isotopes / radicals / wildcard atoms / multi-fragment
         input) -- explicitly out of scope for this task, never silently
         mis-named;
      2. the work budget trips on a pathological input;
      3. the atom-coverage assertion finds a gap (should not happen given
         the construction, but is asserted rather than trusted);
      4. a genuine ionic centre (see module docstring's charge-scope
         paragraph, Task B2b) that cannot be faithfully expressed by the
         reused ``general_engine`` charge-suffix primitives on any level's
         spine -- an FG anion/cation, a mixed-sign net-charged species, a
         multiply-charged centre, or an ionic centre split across two
         different spine levels are all out of scope and void rather than
         ship a name that omits the charge (the top-level charge-coverage
         assertion, symmetric to the atom-coverage one, catches this even if
         a lower-level construction bug would otherwise have missed it);
      5. a INTERNAL / semipolar charge (N-oxide, azide, diazo,
         nitrone, nitrile oxide, nitronate, aci-nitro, nitrate ester,
         thionitro, charge-drawn S/P-oxide, or a shredded polynitro) --
         ``get_ion_sites`` strips these, so they never reach reason 4's
         machinery; the top-level RAW-formal-charge void guard (fix a performance pass;
         see module docstring's fix-a performance pass paragraph) voids any atom whose
         nonzero raw formal charge was NOT consumed by the genuine-ion suffix
         machinery or a rendered ``_nitro_shortcut``, so an internal charge
         this module cannot spell VOIDS rather than being absorbed into the
         skeleton as if neutral (a coverage-complete name of a DIFFERENT
         molecule -- the whole defect this fix round closes);
      6. ANY other unexpected exception (fix a performance pass, finding 2). This is a
         pure ``Optional``-contracted producer: it must never raise. Measured
         holes this closes: a spine longer than 9,999 atoms reaches
         ``data/chain_names.py``'s "chain length outside supported range
         (1-9999)" ``ValueError`` via ``_build_parent_with_unsaturation``
         (now moot in practice below ``_MAX_ATOMS_FOR_PERCEPTION``, but kept
         as defense in depth rather than relying on that cap alone), and a
         caller who passes a huge ``atom_work_budget`` re-enables an
         unbounded Python call-stack depth (``RecursionError``) that the
         normal (default-budget) recursion depth (~200, arithmetically safe
         against Python's ~1000 default limit) would never reach. Caught
         here rather than narrowly patched at each raise site, because a
         pure producer's contract is "never raise", not "never raise for the
         causes I've already found". NOTE: this broad catch cannot help
         against a process-level crash (segfault) -- see
         ``_MAX_ATOMS_FOR_PERCEPTION`` for that measured, separate hole.
    """
    if mol is None:
        return None
    try:
        try:
            res = _name_universal_substitutive_unsafe(
                mol, atom_work_budget, force_vonbaeyer_spiro=force_vonbaeyer_spiro,
                acyloxy_leaf=acyloxy_leaf, prefix_order_fallback=prefix_order_fallback,
                book_forms=book_forms, keep_forms=keep_forms)
        except Exception:
            if not book_forms:
                raise
            res = None  # a book spelling that raises is a decline
        if res is None and book_forms:
            # roadmap item 12a: a book spelling must never void a molecule an earlier spelling
            # names (a prefix a leaf takes out of the chain can strand an atom, a stereo layer
            # can fail on a leaf): first without the N/O group prefixes, the spelling before
            # the item, then the mechanical one
            res = _name_universal_substitutive_unsafe(
                mol, atom_work_budget, force_vonbaeyer_spiro=force_vonbaeyer_spiro,
                acyloxy_leaf=acyloxy_leaf, prefix_order_fallback=prefix_order_fallback,
                book_forms=book_forms, keep_forms=keep_forms, no_chain=True)
            if res is None:
                # item 12b: then every book spelling except the P/S group prefixes
                # (``book_forms_minus``), so a P/S leaf that voids the floor costs only itself
                from .book_prefixes import book_forms_minus
                with book_forms_minus({"ps"}):
                    res = _name_universal_substitutive_unsafe(
                        mol, atom_work_budget, force_vonbaeyer_spiro=force_vonbaeyer_spiro,
                        acyloxy_leaf=acyloxy_leaf, prefix_order_fallback=prefix_order_fallback,
                        book_forms=book_forms, keep_forms=keep_forms)
            if res is None:
                res = _name_universal_substitutive_unsafe(
                    mol, atom_work_budget, force_vonbaeyer_spiro=force_vonbaeyer_spiro,
                    acyloxy_leaf=acyloxy_leaf, prefix_order_fallback=prefix_order_fallback,
                    book_forms=False, keep_forms=keep_forms)
        if res is None:
            res = _halane_rung(
                mol, atom_work_budget, force_vonbaeyer_spiro=force_vonbaeyer_spiro,
                acyloxy_leaf=acyloxy_leaf, prefix_order_fallback=prefix_order_fallback,
                book_forms=book_forms, keep_forms=keep_forms)
        if res is None:
            res = _azanidyl_rung(
                mol, atom_work_budget, force_vonbaeyer_spiro=force_vonbaeyer_spiro,
                acyloxy_leaf=acyloxy_leaf, prefix_order_fallback=prefix_order_fallback,
                book_forms=book_forms, keep_forms=keep_forms)
        if res is not None:
            return res
        # M2 inc5: a charge-separated STANDARD-VALENCE chalcogenide the primary
        # path could not spell -- a sulfonyl/sulfone/phosphoryl drawn
        # ``X(+)(=O)[O-]`` (the ``=O`` on the cation makes the ``oxido``/``-ium``
        # leaf decline, and the raw-charge guard then voids). Such a
        # semipolar chalcogenide has a valid UNCHARGED depiction with the SAME
        # InChIKey; name THAT neutral form. This is NOT an N-oxide (a second-row
        # cation has no uncharged depiction -- ``N=O`` is pentavalent), which the
        # ions semipolar detector already excludes by rejecting any InChIKey-
        # different rewrite, so this fallback never disturbs the ``oxido``/``-ium``
        # path. 0-wrong: the caller full-InChIKey RT-verifies the name against the
        # original CHARGED input, and neutral==charged there by construction.
        # Guard with the SAME size cap the primary path uses: an oversized input
        # voids on SIZE (never on charge separation), so skip the fallback's
        # bond-scan / re-name entirely rather than pay it twice on a giant.
        if mol.GetNumHeavyAtoms() <= min(atom_work_budget, _MAX_ATOMS_FOR_PERCEPTION):
            neutral = _neutralize_semipolar_chalcogenides(mol)
            if neutral is not None:
                return _name_universal_substitutive_unsafe(
                    neutral, atom_work_budget,
                    force_vonbaeyer_spiro=force_vonbaeyer_spiro,
                    acyloxy_leaf=acyloxy_leaf,
                    prefix_order_fallback=prefix_order_fallback,
                    book_forms=book_forms, keep_forms=keep_forms)
        return None
    except Exception:
        return None


def name_universal_polyradical(
    mol, atom_work_budget: int = DEFAULT_ATOM_WORK_BUDGET, book_forms: bool = True, acyloxy_leaf: bool = True,
) -> Optional[UniversalResult]:
    """Name a molecule with two or more monovalent radical centres as the radical of one parent that
    carries every one of them, or return ``None`` (void -- never partial).

    "CHOICE OF PARENT RADICAL" (the Blue Book) puts the radical centres on the parent that
    holds the most of them, and "Multiple radical centers (polyradicals)" cites them
    "by adding to the name of the parent hydride combinations of the suffix 'yl' for a monovalent radical
    center ... together with the appropriate numerical prefixes": 'ethane-1,2-diyl', 'propane-1,2,3-triyl',
    '1-phenyldodecane-1,12-diyl'. The parent here is the one ring system, or the one acyclic chain between
    the two outermost centres, that holds every monovalent centre of the molecule (``_poly_radical_host``);
    every other atom is a substituent of it. The divalent and trivalent centres of the molecule are cited by
    the lambda convention inside the name (``_radical_lambda_atoms``). Inside the radical offer only
    (``read_back_policy.radical_last_resort``): ``None`` anywhere else. The name keeps the mechanical spelling
    of the parent, and the locants of the free valences are those of the parent's own numbering: a name
    that reads back to the molecule is the bar (a name of the general nomenclature, never a preferred name),
    and the caller's read-back, which sees the radical graph, decides it. ``book_forms`` is the spelling of
    the substituents, as for ``name_universal_substitutive``; the parent keeps its mechanical spelling."""
    if mol is None:
        return None
    try:
        return _name_universal_substitutive_unsafe(
            mol, atom_work_budget, acyloxy_leaf=acyloxy_leaf, book_forms=book_forms, poly_radical=True)
    except Exception:
        return None


def _halane_rung(mol, atom_work_budget: int, **spelling) -> Optional[UniversalResult]:
    """UN lane H, the last rung of the spelling ladder of ``name_universal_substitutive``: the
    floor with a hypervalent Cl/Br/I atom named as a one-atom parent or substituent root
    (``universal_halane``, ``_Ctx.halane_forms``), in the book's spelling and, when that declines,
    the mechanical one. It runs only for a molecule that has such an atom and that no earlier rung
    named, so a name the floor gave before is not changed; every shape it does not name still voids
    at the spine allow-list guard of ``_chain_spine_from_path``. It comes before what follows the floor
    (the neutral-form naming of a charge-separated chalcogenide below, and the producers the namer tries
    when the floor gives nothing, ``outer:anion_small``), so a molecule one of those named can now get
    the halane name instead (two ``[I-]`` rows of a 363-row set; both names read back).

    Only for the molecule the caller asked about (``universal_halane.names_the_input``), not for a
    structure a nested ``name()`` derives from it (the charged router's re-entry on the neutral
    skeleton of a cation, an acyloxy or glycoside cap). The outer frame builds its own name from that
    one and its tier label reads what the name was built from: with the rung on for them, the
    best-effort row of '[2-(4-methylphenyl)ethynyl](phenyl)iodanium' went from pin_verified (the
    PIN-only pass, reached because the nested floor declined) to systematic_verified (a floor name of
    the neutral iodane). A direct caller (no ``name()`` frame) and the clean fall-through of the
    outermost frame, which names the same molecule again, get the rung."""
    from .universal_halane import has_halane_candidate, names_the_input
    if not has_halane_candidate(mol) or not names_the_input(mol):
        return None
    try:
        res = _name_universal_substitutive_unsafe(mol, atom_work_budget, halane=True, **spelling)
        if res is None and spelling["book_forms"]:
            res = _name_universal_substitutive_unsafe(
                mol, atom_work_budget, halane=True, **{**spelling, "book_forms": False})
        return res
    except Exception:  # a rung that raises is a decline of this rung, not of the later fallbacks
        return None


def _azanidyl_rung(mol, atom_work_budget: int, **spelling) -> Optional[UniversalResult]:
    """The rung of the spelling ladder of ``name_universal_substitutive`` after the halane one: the floor with each
    anionic nitrogen named as an 'azanidyl' prefix (``_Ctx.azanidyl_forms``), in the book's spelling and, when that
    declines, the mechanical one. It runs only while the best-effort flag is set (the best-effort tier, and the
    best-effort rescues a valid or complete naming runs inside), for the molecule the caller asked about, a
    polyanion with an anionic nitrogen that no earlier rung named.

    "Anionic centers in both parent compounds and substituent groups" (the Blue Book): "one anion must be
    chosen as the parent anion and the other expressed as anionic substituent group(s)"; forms them
    with 'yl'/'ylidene' on the parent anion ('azanidyl', 'azanidylidene'). The floor's name is below the PIN (
    chooses the parent of a PIN). A standard InChIKey does not see which nitrogen of an amide, urea or guanidine
    carries the charge, so the name ships only when OPSIN reads it back to the drawn constitution with the charges
    on the drawn atoms (canonical SMILES without stereo; the caller's full-key check covers the stereo)."""
    # (no decline inside a metal rewrite: a metal drawn bonded to the nitrogen keeps the name of its drawing through
    # ``rules.ylidene_azanide`` ('diisothiocyanatozinc'), and the free amide anions of an ionic drawing ('[N-]', '[NH-]'
    # beside 'Cl[Ru+3]') are named here, as at top level)
    if not any(a.GetSymbol() == "N" and a.GetFormalCharge() == -1 for a in mol.GetAtoms()):
        return None
    # the best-effort tier only, and a polyanion only: an anion of one centre is the anion producers', which the
    # namer can try after the floor ('cyanoazanide', the azanide of a ring cation)
    from ..metrics.provenance import best_effort_ctx
    from ..perception.ions import get_ion_sites
    if not best_effort_ctx.get() or len(get_ion_sites(mol).get('anions') or []) < 2:
        return None
    # the molecule the caller asked about or one of its own fragments (a component of a mixture), not a structure a
    # nested ``name()`` derives from it (a capped fragment, the alcohol of an ester), whose read-back here would be
    # against the derived structure
    if not _the_input_or_one_of_its_fragments(mol):
        return None
    try:
        res = _name_universal_substitutive_unsafe(mol, atom_work_budget, azanidyl=True, **spelling)
        if res is None and spelling["book_forms"]:
            res = _name_universal_substitutive_unsafe(
                mol, atom_work_budget, azanidyl=True, **{**spelling, "book_forms": False})
    except Exception:  # a rung that raises is a decline of this rung
        return None
    return res if res is not None and _reads_back_with_drawn_charges(res.name, mol) else None


def _the_input_or_one_of_its_fragments(mol) -> bool:
    """True unless a ``name()`` call is running and *mol*'s molecular formula (atoms, hydrogens, charge) is neither
    the formula of its input nor of one fragment of it (``universal_halane.names_the_input`` for a whole input)."""
    from rdkit.Chem import rdMolDescriptors
    from .fragment_naming import outermost_name_input
    outer = outermost_name_input()
    if outer is None:
        return True
    try:
        given = Chem.MolFromSmiles(outer)
        if given is None:
            return True
        formula = rdMolDescriptors.CalcMolFormula(mol)
        return formula == rdMolDescriptors.CalcMolFormula(given) or any(
            rdMolDescriptors.CalcMolFormula(f) == formula for f in Chem.GetMolFrags(given, asMols=True))
    except Exception:  # noqa: BLE001 - an unreadable input is no reason to hold the rung back
        return True


def _reads_back_with_drawn_charges(name: str, mol) -> bool:
    """True iff OPSIN reads ``name`` to ``mol``'s constitution with every charge on its drawn atom."""
    try:
        from ..namer import _validity_gate_name_to_smiles
        parsed = _validity_gate_name_to_smiles(name)
        read = Chem.MolFromSmiles(parsed) if parsed else None
        return read is not None and (Chem.MolToSmiles(read, isomericSmiles=False)
                                     == Chem.MolToSmiles(Chem.RemoveHs(mol), isomericSmiles=False))
    except Exception:
        return False


def _name_universal_substitutive_unsafe(
    mol, atom_work_budget: int, force_vonbaeyer_spiro: bool = False,
    acyloxy_leaf: bool = True, prefix_order_fallback: bool = False,
    book_forms: bool = True, keep_forms: frozenset = frozenset(), no_chain: bool = False,
    halane: bool = False, poly_radical: bool = False, azanidyl: bool = False,
) -> Optional[UniversalResult]:
    """The real body -- may raise; ``name_universal_substitutive`` and ``name_universal_polyradical`` are the
    only callers and convert every exception to ``None``."""
    # Cheap size guard BEFORE any perception work. This is not redundant with
    # the per-call recursive charging below: kekulization, CIP assignment and
    # ring-system perception all run UNCONDITIONALLY on the whole molecule,
    # before the first recursive call/charge ever happens, and are NOT
    # guaranteed safe at arbitrary size -- measured: a 25,000-atom linear
    # chain segfaults inside that pipeline, and (fix a performance pass) so
    # does a ~20,000-atom one, specifically inside CIP assignment. A process
    # crash is NOT a Python exception, so no try/except (including the broad
    # one added this round) can catch it -- the cap below is therefore
    # ``min(atom_work_budget, _MAX_ATOMS_FOR_PERCEPTION)``, never just
    # ``atom_work_budget`` alone, so a caller cannot re-enable the crash by
    # passing a larger budget (that budget still legitimately raises the
    # RECURSIVE-work ceiling; it cannot raise the raw-size safety ceiling).
    built = _build_ctx(mol, atom_work_budget,
                       force_vonbaeyer_spiro=force_vonbaeyer_spiro,
                       acyloxy_leaf=acyloxy_leaf, book_forms=book_forms,
                       keep_forms=keep_forms, no_chain=no_chain, halane=halane,
                       poly_radical=poly_radical, azanidyl=azanidyl)
    if built is None:
        return None
    ctx, heavy = built

    comp = _name_component(ctx, heavy, attach_hint=None, is_top=True)
    if comp is None:
        return None

    # Charge-coverage assertion (Task B2b), symmetric to the atom-coverage
    # one below: every GENUINE ionic-centre atom must have been resolved by
    # a charge suffix SOMEWHERE in the recursion. By construction this
    # always holds (every genuine ion atom ends up on some level's own
    # spine -- see the module docstring's inductive argument -- and that
    # level's own resolution either succeeds or voids the whole call
    # already), but it is ASSERTED rather than trusted, exactly like the
    # atom-coverage check a few lines down.
    all_charge_ids = frozenset(s['atom_idx'] for s in ctx.cation_sites) | \
        frozenset(s['atom_idx'] for s in ctx.anion_sites)
    if comp.charged != all_charge_ids:
        return None  # void: a genuine ionic centre was not expressed

    # Task B2b fix a performance pass: the RAW-formal-charge void guard -- the one
    # general check that closes the whole internal-charge mis-naming class.
    # ``get_ion_sites`` (which ``cation_sites``/``anion_sites`` derive from)
    # STRIPS INTERNAL charges (N-oxide, azide, diazo, nitrone, nitrile
    # oxide, nitronate, aci-nitro, nitrate ester, thionitro, and the
    # semipolar / charge-drawn S/P-oxides), so those charged atoms are
    # invisible to BOTH ``_resolve_spine_charge`` AND the charge-coverage
    # assertion just above -- while the spine builders thread atoms by ELEMENT
    # SYMBOL ONLY, with no formal-charge check, and would happily absorb such
    # an atom into the skeleton AS IF NEUTRAL, yielding a coverage-complete
    # name of a DIFFERENT molecule. ``all_charge_ids`` is EXACTLY the set of
    # raw-charged atoms that are NOT internal (get_ion_sites lists every
    # nonzero-charge atom, then removes the internal set), so the internal
    # atoms are precisely ``{raw-charged} - all_charge_ids``. VOID whenever
    # any atom carries a nonzero raw formal charge that was NOT consumed by
    # (a) the genuine-ion suffix machinery (``all_charge_ids``, asserted
    # resolved above) or (b) a internal / semipolar centre
    # actually rendered by a dedicated internal-charge leaf (nitro / azido /
    # diazo / the ``oxido``+``-ium`` N-/P-/S-oxide pair -- ``comp.internal_atoms``,
    # the internal-charge shapes this module can spell). This also closes
    # polynitro shredding: a torn-apart nitro is never rendered as a nitro leaf,
    # so its O(-) raw charge is unconsumed and trips the guard, voiding the whole
    # molecule (correct -- degrade to abstain, never mis-name).
    charge_ok = all_charge_ids | comp.internal_atoms
    for a in ctx.mol.GetAtoms():
        if a.GetFormalCharge() != 0 and a.GetIdx() not in charge_ok:
            return None  # unspellable internal charge -> void, never mis-name

    # Phase E: certify the atom->token partition through the SAME shared E1
    # core that certifies coverage elsewhere (a project rule: extend, don't
    # duplicate), REPLACING the hand-rolled two-sided ``covers != heavy or
    # total_bound != len(heavy)`` self-check that lived here. That self-check
    # re-derived E1's P1 atom-partition -- GAP via ``covers != heavy``,
    # DOUBLE-COUNT via ``total_bound`` (fix a performance pass, finding 5) -- but LACKED
    # E1's token-in-name and element_soundness chemistry-soundness checks, which this now
    # gains for free. ``UniversalResult.bindings`` is already E1's
    # ``(token, atom_ids)`` pairs shape, so no adapter is needed.
    # ``allow_charged=True`` because this producer owns the charge axis by a
    # STRONGER, earlier guard: the per-atom raw-formal-charge void guard above
    # (task B2b) already voided any charge it could not spell -- E1's G1 is a
    # blanket net==0 check that would over-void a validly-spelled cation/anion
    # this producer legitimately emits (function-level import: keep the module
    # graph acyclic, mirroring how t4_coverage/substituent_enumerator import
    # this module).
    from ..validation.e1_certificate import _verify_partition
    verdict = _verify_partition(ctx.mol, comp.name, comp.bindings,
                                allow_charged=True)
    if not verdict.ok:
        return None  # void: E1 rejected the partition (gap / double-count /
        #              phantom / token-not-in-name / all-carbon-token-on-hetero)
        #              -- never ship an atom-incomplete or mis-tokenised name

    covers = frozenset(a for _tok, ids in comp.bindings for a in ids)

    # Track A -- STEREO: ``comp`` above is constitution-complete but its
    # ``name`` is stereo-blind (it was built with ``emit_branch_stereo`` off so
    # the E1/charge partition asserts run on the canonical constitution, never
    # a stereo-decorated token). ``_resolve_floor_stereo`` now runs the
    # cascade full -> top-only -> plain, shipping the first candidate that
    # FULL-InChIKey verifies. ``comp.bindings``/``covers`` are the plain
    # partition regardless of which name wins (stereo is a pure name-string
    # decoration, so the atom->token partition is identical).
    name, reordered = _resolve_floor_stereo(
        ctx, mol, heavy, comp, atom_work_budget,
        prefix_order_fallback=prefix_order_fallback)
    if ctx.book_forms_fired:
        from .book_prefixes import note_book_form
        for _kind in sorted(ctx.forms_fired):
            note_book_form(_kind)
    return UniversalResult(name=name, bindings=tuple(comp.bindings), covers=covers,
                           acyloxy_leaf_fired=ctx.acyloxy_leaf_fired,
                           prefix_order_fallback=reordered,
                           book_forms_fired=ctx.book_forms_fired,
                           book_forms_kinds=frozenset(ctx.forms_fired))


def _resolve_floor_stereo(ctx: "_Ctx", mol, heavy: FrozenSet[int],
                          comp: "_ComponentResult", atom_work_budget: int,
                          prefix_order_fallback: bool = False) -> Tuple[str, bool]:
    """ Track A: pick the most stereo-complete floor name that FULL-InChIKey
    verifies, degrading gracefully. Returns the name string to ship.

    Cascade (STEREO extended from top-spine-only to branch-recursive):

    1. **full** -- rebuild the component tree with ``emit_branch_stereo=True``
       so every recursion level writes its own branch's stereodescriptors
       (``(2R)-``/``(1E)-``) with that branch's OWN local locants, then prepend the top spine's own stereo
       block. Captures a stereocentre no matter how deep in a branch it sits.
    2. **top-only** -- prepend just the top spine's stereo block to the plain
       ``comp.name`` (the previous STEREO behaviour): recovers the parent
       stereo when a branch centre is CIP-ambiguous and voids the full
       candidate.
    3. **plain** -- ``comp.name`` unchanged (today's block-1 fallback).

    0-WRONG-SAFE by construction: a candidate ships ONLY if it round-trips to
    the ORIGINAL input's FULL InChIKey (constitution AND stereo AND charge) via
    ``validation.reconstruct.verify_or_none``. A wrong/uncertain descriptor
    fails that gate and the cascade falls through -- it can only ever IMPROVE a
    name (block-1 -> full), never make one wrong. Up to ELEVEN OPSIN verifies
    (full; rung-1b top-ring cis-/trans-; rung-1c substituent-ring cis/trans, the
    sense cartesian product of <=2 relative rings, so <=4; top-only; rung 1d, a
    key-visible ring=ring double bond cited by its host or its branch: 1 for
    ``plain`` + <=2), returning on the FIRST match; ``plain`` ships unverified.

    Returns ``(name, reordered)``: ``reordered`` is True only when the name came
    from the last rung, ``_prefix_order_fallback`` (armed by
    ``prefix_order_fallback``, best-effort last resort only): the parent's prefixes
    cited out of the order because the ordered spelling's round trip fails
    at the stereo layer only.
    """
    from ..validation.reconstruct import verify_or_none

    plain = comp.name
    # Achiral fast path: no defined stereocentre or stereo bond means every
    # cascade rung would equal ``plain``, so skip the second tree build AND the
    # OPSIN verifies entirely -- keeping the achiral cost identical to pre-
    # (``assign_stereochemistry`` already ran in ``_build_ctx``, so the tags are
    # set). This is the common case and must not pay the branch-stereo cost.
    m = ctx.mol
    has_stereo = any(
        a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED for a in m.GetAtoms()
    ) or any(
        b.GetStereo() != Chem.BondStereo.STEREONONE for b in m.GetBonds()
    )
    if not has_stereo:
        return plain, False

    top_block = ""
    if comp.spine_atom_to_locant:
        top_block = _stereo_prefix(ctx.mol, comp.spine_atom_to_locant)

    # rung 1: full branch-recursive stereo (rebuild the tree, stereo on).
    # The plain build above already DEPLETED ``ctx.budget``; give the rebuild a
    # FRESH budget of the SAME allowance so a large-but-nameable molecule still
    # gets its stereo captured, and GUARD the whole build so a genuinely
    # budget-exhausting giant (``_BudgetExceeded``) -- or any other rebuild
    # failure -- falls through to rung2/plain instead of escaping to the
    # top-level ``except: return None`` and abstaining the molecule outright.
    # A stereo rebuild must never turn a valid plain name into silence (the
    # module's never-abstain, always-degrade contract).
    candidates: List[str] = []
    saved_budget = ctx.budget
    try:
        ctx.budget = _Budget(atom_work_budget)
        comp_full = _name_component(ctx, heavy, attach_hint=None, is_top=True,
                                   emit_branch_stereo=True)
    except Exception:
        comp_full = None
    finally:
        ctx.budget = saved_budget
    if comp_full is not None:
        full_name = (top_block + comp_full.name) if top_block else comp_full.name
        if full_name != plain:
            candidates.append(full_name)
    # rung 1b: RING relative-stereo of the top spine (cis-/trans-); see
    # ``_top_ring_cistrans_names``
    if comp_full is not None:
        candidates += [n for n in _top_ring_cistrans_names(ctx, comp, comp_full)
                       if n not in candidates]
    # rung 1c (M2.3): RING relative-stereo for a ring the spine carries as a
    # SUBSTITUENT (not the top spine, which rung 1b owns). The floor renders a
    # ring substituent's stereo through ``_stereo_prefix`` (line ~1081), which
    # emits the ring's ABSOLUTE pseudoasymmetric block (``(1s,3R)-``) INSIDE the
    # substituent bracket -- OPSIN cannot parse that on a saturated ring, so the
    # whole ``comp_full`` candidate fails RT and the molecule abstains even though
    # its stereo IS expressible as the relative ``cis``/``trans``.
    #
    # Mirror rung 1b's mechanism, one level down: for each qualifying substituent
    # ring (saturated 3-6-ring, EXACTLY 2 same-ring stereocentres for which
    # cis/trans is COMPLETE -- _ring_cistrans_is_complete: flip both centres ->
    # same molecule; a true chiral pair keeps its absolute block on the ``full``
    # candidate above, verified first), re-render the whole
    # component with that ring's descriptor OVERRIDDEN to ``cis-``/``trans-`` and
    # offer BOTH senses. The full-InChIKey gate below keeps whichever round-trips,
    # so offering both is 0-wrong by construction (a wrong sense fails the gate).
    # The override is scoped per-ring (a dict keyed by the ring's atom set), so an
    # independent absolute centre elsewhere in the name is untouched. Capped at 2
    # relative rings to bound the sense cartesian product (k=1 -> 2 candidates,
    # k=2 -> 4); 3+ ring stereocentres in one ring -> r/c/t, skipped by
    # the exactly-2 requirement.
    if comp_full is not None:
        top_spine_atoms = frozenset(comp.spine_atom_to_locant or ())
        relative_rings = _detect_relative_substituent_rings(ctx.mol, top_spine_atoms)
        # k=2 joint-completeness (0-wrong ABSOLUTE): a name carrying TWO relative
        # ring descriptors is complete only if flipping ALL centres of BOTH rings
        # also returns the same molecule. Per-ring completeness (each ring passed
        # ``_ring_cistrans_is_complete``) does not formally imply this when a
        # symmetry couples the two rings, and the RT gate cannot backstop a
        # relative descriptor. If the pair is not jointly complete, offer no 2-ring
        # relative candidate (the molecule keeps its absolute/plain name).
        if len(relative_rings) == 2 and not _rings_jointly_complete(
                ctx.mol, relative_rings):
            relative_rings = []
        if 1 <= len(relative_rings) <= 2:
            for senses in itertools.product(("cis", "trans"),
                                            repeat=len(relative_rings)):
                override = dict(zip(relative_rings, senses))
                saved_budget_rel = ctx.budget
                try:
                    ctx.budget = _Budget(atom_work_budget)
                    comp_rel = _name_component(
                        ctx, heavy, attach_hint=None, is_top=True,
                        emit_branch_stereo=True, relative_ring_override=override)
                except Exception:
                    comp_rel = None
                finally:
                    ctx.budget = saved_budget_rel
                if comp_rel is not None:
                    rel_full = ((top_block + comp_rel.name) if top_block
                                else comp_rel.name)
                    if rel_full != plain and rel_full not in candidates:
                        candidates.append(rel_full)
    # rung 2: top-spine-only stereo (the previous STEREO candidate)
    if top_block:
        top_name = top_block + plain
        if top_name != plain and top_name not in candidates:
            candidates.append(top_name)
    can = Chem.MolToSmiles(mol)
    # rung 1d (UN S1a): a key-visible ring=ring exocyclic double bond cited by its host or its
    # branch; the generator builds its names only after every candidate above has failed its
    # round trip and only when ``plain`` fails it too
    for candidate in itertools.chain(
            candidates,
            _ring_ylidene_candidates(ctx, heavy, atom_work_budget, plain, can, candidates)):
        try:
            verified = verify_or_none(candidate, can)
        except Exception:
            verified = None  # fail-closed: never ship an unverified guess
        if verified is not None:
            return verified, False
    # rung 3 (last resort, armed only by ``t4_coverage.name_prefix_order_fallback``):
    # the -ordered full candidate failed its round trip at the stereo layer
    # only -- see ``_prefix_order_fallback``.
    if (prefix_order_fallback and comp_full is not None and candidates
            and candidates[0] == full_name):
        try:
            reordered = _prefix_order_fallback(
                ctx, mol, heavy, comp_full, top_block, full_name, can,
                atom_work_budget)
        except Exception:
            reordered = None  # fail-closed: keep the stereo-free floor name
        if reordered is not None:
            return reordered, True
    return plain, False


def _top_ring_cistrans_names(ctx: "_Ctx", comp: "_ComponentResult",
                             comp_full: "_ComponentResult") -> List[str]:
    """Rung 1b of ``_resolve_floor_stereo``: the ``cis-``/``trans-`` candidates of the top
    spine, or ``[]``.

    RING relative-stereo (cis/trans). ``_stereo_prefix``
    emits an ABSOLUTE R/S block for the top-spine ring (``(1r,3R)-``), which
    OPSIN CANNOT parse for a saturated ring -- so rung 1's ``top_block``
    candidate is unparseable and the whole stereo layer is dropped, abstaining
    a molecule whose stereo IS expressible as the relative ``cis``/``trans``
    prefix. When the top spine is a ring bearing EXACTLY TWO stereocentres,
    offer ``cis-``/``trans-`` composed with the branch-recursive stereo
    (``comp_full.name`` already carries every branch's own descriptors); the
    full-InChIKey gate below keeps whichever round-trips, so offering BOTH is
    0-wrong by construction (a wrong relative sense simply fails the gate).
    Bounded to 2 ring stereocentres because cis/trans is defined for a pair;
    3+ ring centres need the r/c/t reference system (not attempted here).
    """
    if not comp.spine_atom_to_locant:
        return []
    ring_stereo_centres = [
        a for a in comp.spine_atom_to_locant
        if ctx.mol.GetAtomWithIdx(a).IsInRing()
        and ctx.mol.GetAtomWithIdx(a).HasProp("_CIPCode")
    ]
    # cis/trans is the relation of two substituents on ONE ring.
    # When the two stereocentres sit in DIFFERENT rings of a fused/spiro spine,
    # a leading cis-/trans- denotes ring-FUSION stereo, not the substituent
    # relation, so it must not be offered there -- guard on same-ring
    # membership (a review review #6). The offer full-InChIKey gate would still
    # veto a wrong sense, but a coincidental match could ship an ill-defined
    # name; this keeps the descriptor semantically correct by construction.
    same_ring = (len(ring_stereo_centres) == 2
                 and ctx.mol.GetRingInfo().AreAtomsInSameRing(
                     ring_stereo_centres[0], ring_stereo_centres[1]))
    # v47: only offer cis/trans where it is COMPLETE. rung 1b was previously
    # unguarded (protected only by full-first ordering); a true-pair top ring
    # whose absolute `full` spelling fails RT would otherwise ship an
    # under-specified relative name -- the same latent hole rung 1c had.
    if same_ring and _ring_cistrans_is_complete(
            ctx.mol, ring_stereo_centres[0], ring_stereo_centres[1]):
        return [rel + comp_full.name for rel in ("cis-", "trans-")]
    return []


def _ring_ylidene_candidates(ctx: "_Ctx", heavy: FrozenSet[int], atom_work_budget: int,
                             plain: str, can: str, tried: List[str]) -> Iterator[str]:
    """Rung 1d of ``_resolve_floor_stereo`` (UN S1a): the full branch-recursive stereo name with
    the E/Z of the ring=ring double bonds added, once as the host's descriptor (
    (1)(a), the Blue Book, the PIN method) and once as the branch's ((b)).

    Yields nothing while the rung is suspended (``ring_ylidene_stereo.ring_ylidene_suspended``),
    when no ring=ring bond has a stereo layer in the input's InChIKey (a bond the key cannot
    check is left uncited, as before), when ``plain`` already round-trips to the full
    key (the key then needs no descriptor), and no name in ``tried``. Only the key-visible bonds
    are cited, so every descriptor this rung writes is checked by the caller's gate; see
    ``ring_ylidene_stereo`` for the rule."""
    from ..validation.reconstruct import verify_or_none
    from .ring_ylidene_stereo import (
        BRANCH, HOST, RingYlidene, is_suspended, key_visible_ring_ylidene_bonds, scope_block)
    if is_suspended():
        return
    seen_bonds = frozenset(b.GetIdx() for b in key_visible_ring_ylidene_bonds(ctx.mol))
    if not seen_bonds:
        return
    try:
        if verify_or_none(plain, can) is not None:
            return
    except Exception:  # an unverifiable plain name does not block the offer
        pass
    seen = set(tried)
    for mode in (HOST, BRANCH):
        spec = RingYlidene(mode, seen_bonds)
        saved = (ctx.budget, ctx.ring_ylidene)
        try:
            ctx.budget = _Budget(atom_work_budget)
            ctx.ring_ylidene = spec
            comp_m = _name_component(ctx, heavy, attach_hint=None, is_top=True,
                                     emit_branch_stereo=True)
        except Exception:  # a stereo rebuild never turns a valid plain name into silence
            comp_m = None
        finally:
            ctx.budget, ctx.ring_ylidene = saved
        if comp_m is None:
            continue
        top = (scope_block(ctx.mol, comp_m.spine_atom_to_locant, spec)
               if comp_m.spine_atom_to_locant else "")
        name = top + comp_m.name
        if name != plain and name not in seen:
            seen.add(name)
            yield name


#: How many prefix orders ``_prefix_order_fallback`` tries after the one
#: (each costs one rebuild of the name and one OPSIN read-back).
_MAX_PREFIX_ORDERS = 3


def _stereo_free_key(m) -> str:
    """The full standard InChIKey of ``m`` with every stereo unit removed."""
    m2 = Chem.Mol(m)
    Chem.RemoveStereochemistry(m2)
    return inchi.MolToInchiKey(m2) or ""


def _fails_at_stereo_layer_only(mol, name: str) -> bool:
    """True iff OPSIN parses ``name`` to a molecule whose full InChIKey differs
    from ``mol``'s while the two agree once every stereo unit is removed from both
    (constitution, charge, protonation and isotopes all equal): the name fails its
    round trip at the stereo layer and nowhere else. Uses the memoised parse the
    round trip already made. False when OPSIN is unavailable or cannot parse the
    name (fail-closed)."""
    from ..validation.atom_coverage import _parse_name_with_opsin, find_opsin_jar
    jar = find_opsin_jar()
    if not jar:
        return False
    parsed = _parse_name_with_opsin(name, jar)
    pmol = Chem.MolFromSmiles(parsed) if parsed else None
    if pmol is None:
        return False
    full_in, full_out = inchi.MolToInchiKey(mol), inchi.MolToInchiKey(pmol)
    if not full_in or not full_out or full_in == full_out:
        return False
    free_in, free_out = _stereo_free_key(mol), _stereo_free_key(pmol)
    return bool(free_in) and free_in == free_out


def _prefix_order_fallback(ctx: "_Ctx", mol, heavy: FrozenSet[int],
                           comp_full: "_ComponentResult", top_block: str,
                           full_name: str, can: str,
                           atom_work_budget: int) -> Optional[str]:
    """Last stereo rung: the parent's prefixes cited in another order.

    The round trip (OPSIN's SMILES of the name, read by RDKit, full InChIKey) can
    depend on which substituent prefix is cited first although the name's meaning
    does not (the Blue Book: "Alphanumerical order is used to
    establish the order of citation of detachable substituent prefixes";
    it does not involve stereochemical descriptors). Measured (D3, TRIAGE 'Breadth
    -- PubChem losses' class D) on the P(III) stereocentre of
    ``Cc1cn([C@H]2CC(O[P@]3O[C@](C)[C@@H]4CCCN43)[C@@H](CO)O2)c(=O)[nH]c1=O``:
    OPSIN's own StdInChIKey is an InChIKey for both orders of the
    same '(2S,4R,5S)-' name, but its SMILES carries a ring-closure digit on the
    three-coordinate P only when the P-substituent '2-{...}' is cited first, and
    RDKit reads a lone-pair stereocentre that carries a ring-closure digit with the
    opposite configuration from the OpenSMILES reading (CDK, OPSIN) -- as it reads
    the input, which carries one too. So only the P-first spelling reproduces the
    input's (RDKit) key -STPZVPHQSA-N; the spelling, the correct PIN order,
    never does, and the molecule had no name at all. Whether a reordered name is
    the input's is decided by the caller's checks
    (``namer._cip_labels_match_input_as_written``: the descriptors are those of
    the input string as written).

    Reached only when every candidate above failed its round trip AND the
    -ordered full candidate ``full_name`` fails at the stereo layer only
    (``_fails_at_stereo_layer_only``: its stereo-stripped parse is the input's
    constitution, charge and isotopes) AND cites every stereo unit of the input
    (``general_engine_stereo_complete``: a misreading, not an omission, which no
    citation order can repair). Then each prefix of the parent's list is
    moved in turn to the front of the list (the others keep their order),
    the prefixes attached at a stereogenic parent atom first, at most
    ``_MAX_PREFIX_ORDERS`` orders; the first spelling OPSIN reads back to the
    input's FULL InChIKey (``verify_or_none``) is returned. The descriptors are
    the candidate's, unchanged. Such a name deliberately breaks so
    it is never a PIN: the caller labels it best_effort. Returns ``None`` when the
    condition does not hold or no order reads back."""
    from ..validation.reconstruct import verify_or_none

    from ..rules.stereochemistry import general_engine_stereo_complete

    groups = comp_full.top_prefix_atoms or ()
    if len(groups) < 2 or not _fails_at_stereo_layer_only(mol, full_name):
        return None
    # A misreading, not an omission: the spelling cites every stereo unit
    # of the input (an omitted descriptor is not restored by any citation order).
    if not general_engine_stereo_complete(Chem.Mol(mol), full_name):
        return None
    m = ctx.mol
    stereo_atoms = {a.GetIdx() for a in m.GetAtoms()
                    if a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED}
    for b in m.GetBonds():
        if b.GetStereo() != Chem.BondStereo.STEREONONE:
            stereo_atoms.update((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))
    on_stereo = [i for i in range(1, len(groups))
                 if any(a in stereo_atoms for a in groups[i])]
    order = on_stereo + [i for i in range(1, len(groups)) if i not in on_stereo]
    for front in order[:_MAX_PREFIX_ORDERS]:
        saved_budget = ctx.budget
        try:
            ctx.budget = _Budget(atom_work_budget)
            alt = _name_component(ctx, heavy, attach_hint=None, is_top=True,
                                  emit_branch_stereo=True, top_prefix_front=front)
        except Exception:
            alt = None
        finally:
            ctx.budget = saved_budget
        if alt is None or alt.top_prefix_atoms != (
                (groups[front],) + groups[:front] + groups[front + 1:]):
            continue  # not the same prefix list (fail-closed)
        candidate = (top_block + alt.name) if top_block else alt.name
        if candidate == full_name:
            continue
        try:
            if verify_or_none(candidate, can) is not None:
                return candidate
        except Exception:
            continue
    return None


def _detect_relative_substituent_rings(
    mol, top_spine_atoms: FrozenSet[int],
) -> List[FrozenSet[int]]:
    """Rings the spine carries as a SUBSTITUENT that bear a relative (
    cis/trans) 2-centre stereo relation the floor cannot spell absolutely.

    A qualifying ring (see rung 1c in ``_resolve_floor_stereo``) is:
      * NOT part of the top spine (which rung 1b owns) -- disjoint from
        ``top_spine_atoms``;
      * saturated (no aromatic atom, every ring bond single) and of size 3-6
        (the small-ring cis/trans domain);
      * carrying EXACTLY 2 ring stereocentres (``_CIPCode`` set), and those two
        in the SAME ring (``AreAtomsInSameRing``) -- cis/trans is the relation of
        a PAIR; 3+ needs the r/c/t reference system, out of scope;
      * COMPLETE for cis/trans (``_ring_cistrans_is_complete``): flipping BOTH ring
        centres yields the SAME molecule, so cis/trans loses no absolute info.
        (v47: the old gate used a lowercase ``_CIPCode`` as the proxy for this --
        SOUND but INCOMPLETE: a chiral ring substituent labels a COMPLETE symmetric
        ring's centres UPPERCASE, stranding 674/697 ZINC-head rows. A stereo-blind
        arc-symmetry test was also tried and is UNSOUND -- it admits a ring with
        opposite-sense pendant stereo on mirror arc atoms. The flip-both InChIKey
        test is stereo-aware and exact.) A true chiral pair (flip-both gives a
        DISTINCT molecule) keeps its absolute block via rung 1's ``full`` candidate
        (verified FIRST). See a trace-cistrans-substituent-ring-drop-site.md.

    Returns the qualifying rings as ``frozenset(atom_ids)``, deterministically
    ordered. ``mol`` must already carry ``_CIPCode`` (set in ``_build_ctx`` via
    ``assign_stereochemistry``). Order only sequences the sense enumeration; the
    round-trip gate selects the shipped name, never this order.
    """
    ri = mol.GetRingInfo()
    out: List[FrozenSet[int]] = []
    for ring in ri.AtomRings():
        n = len(ring)
        if not (3 <= n <= 6):
            continue
        ring_set = frozenset(ring)
        if ring_set & top_spine_atoms:
            continue  # top spine (or fused to it): rung 1b's scope, not this
        if any(mol.GetAtomWithIdx(a).GetIsAromatic() for a in ring):
            continue
        if not all(
            mol.GetBondBetweenAtoms(ring[i], ring[(i + 1) % n]).GetBondTypeAsDouble()
            == 1.0
            for i in range(n)
        ):
            continue  # not saturated: cis/trans on a ring double bond is E/Z
        centres = [a for a in ring if mol.GetAtomWithIdx(a).HasProp("_CIPCode")]
        if len(centres) != 2:
            continue
        if not ri.AreAtomsInSameRing(centres[0], centres[1]):
            continue
        if not _ring_cistrans_is_complete(mol, centres[0], centres[1]):
            continue  # true chiral pair: cis/trans is UNDER-SPECIFIED, keep the
                      # absolute descriptor (rung 1's full candidate, verified first)
        out.append(ring_set)
    out.sort(key=lambda s: sorted(s))
    return out


def _neutralize_semipolar_chalcogenides(mol):
    """Return a copy of *mol* with every PROVEN semipolar chalcogenide
    ``X(+)-[A-]`` pair (A in O/S/Se/Te) rewritten to its uncharged depiction
    ``X=A`` -- or ``None`` if the molecule has no such pair or the rewrite fails.

    Atom indices are preserved (only bond orders / formal charges / pinned H
    change), so the resulting name's atom bindings still map to the input's atoms
    and the caller's full-InChIKey RT verification against the ORIGINAL charged
    input holds by construction. The pair set comes from
    ``ions._semipolar_chalcogenide_atoms``, which has ALREADY confirmed the
    uncharged form is the SAME species (identical InChIKey) and, being a
    third/fourth-row-cation test, EXCLUDES an N-oxide (whose ``N=O`` depiction is
    pentavalent and fails that check) -- so this only ever fires for a sulfonyl/
    sulfoxide/sulfone/phosphoryl drawn charge-separated, never for the N-oxide the
    ``oxido``/``-ium`` path owns."""
    from ..perception.ions import (
        _BOND_ORDER_UP,
        _neutralize_pinning_hydrogens,
        _semipolar_chalcogenide_atoms,
    )
    atoms = _semipolar_chalcogenide_atoms(mol)
    if not atoms:
        return None
    rw = Chem.RWMol(mol)
    cations: set = set()
    for bond in list(rw.GetBonds()):
        a, b = bond.GetBeginAtom(), bond.GetEndAtom()
        for cation, anion in ((a, b), (b, a)):
            if (cation.GetIdx() in atoms and anion.GetIdx() in atoms
                    and cation.GetFormalCharge() >= 1
                    and anion.GetFormalCharge() == -1
                    and anion.GetDegree() == 1 and anion.GetTotalNumHs() == 0):
                raised = _BOND_ORDER_UP.get(bond.GetBondType())
                if raised is None:
                    return None
                bond.SetBondType(raised)
                _neutralize_pinning_hydrogens(anion)
                cations.add(cation.GetIdx())
    if not cations:
        return None
    for c in cations:
        _neutralize_pinning_hydrogens(rw.GetAtomWithIdx(c))
    m2 = rw.GetMol()
    try:
        Chem.SanitizeMol(m2)
    except Exception:
        return None
    return m2


def _radical_lambda_atoms(mol, attach_idx: Optional[int] = None) -> Dict[int, int]:
    """``{atom index: bonding number}`` of the divalent and trivalent radical centres of ``mol`` that the
    lambda convention describes (``rules.lambda_convention.radical_lambda_bonding_number``),
    the attachment atom ``attach_idx`` of a prefix excepted: its free valence is cited by the suffix. Empty
    outside the radical offer (``read_back_policy.radical_last_resort``): no other producer cites a radical centre
    this way."""
    from ..validation.read_back_policy import radical_last_resort_active
    if not radical_last_resort_active():
        return {}
    from ..rules.lambda_convention import radical_lambda_bonding_number
    found = {}
    for atom in mol.GetAtoms():
        if atom.GetNumRadicalElectrons() and atom.GetIdx() != attach_idx:
            bonding_number = radical_lambda_bonding_number(mol, atom.GetIdx())
            if bonding_number is not None:
                found[atom.GetIdx()] = bonding_number
    return found


def _close_ring_free_valences(work, poly_radical_atoms: FrozenSet[int], attach_idx: Optional[int]) -> None:
    """In the radical offer, the free valence of a ring atom that the name cites as '-yl' (a monovalent centre of a
    polyradical parent, the attachment atom of a prefix) is closed by hydrogens in the working copy of the molecule,
    ``work``, while the ring is named. The ring names of the floor (von Baeyer, spiro, replacement) cite a bonding number
    for an atom that holds fewer bonds than its standard valence, which would cite the free valence a second time:
    licenses a lambda for a divalent or trivalent centre only, and a monovalent one is the group of
    (the Blue Book). A no-op outside the offer, and for an atom that is not in a ring system of two rings or
    more: the name of a single ring cites no bonding number by valence."""
    from ..validation.read_back_policy import radical_last_resort_active
    if not radical_last_resort_active():
        return
    ring_atoms = work.GetRingInfo().AtomRings()
    polycyclic = set()
    for system in get_ring_systems(work, include_spiro=True):
        if sum(1 for ring in ring_atoms if set(ring) <= set(system)) >= 2:
            polycyclic |= set(system)
    for idx in set(poly_radical_atoms) | ({attach_idx} if attach_idx is not None else set()):
        atom = work.GetAtomWithIdx(idx)
        electrons = atom.GetNumRadicalElectrons()
        if electrons and idx in polycyclic and not atom.GetFormalCharge():
            atom.SetNumRadicalElectrons(0)
            atom.SetNumExplicitHs(atom.GetNumExplicitHs() + electrons)
            atom.SetNoImplicit(True)
    work.UpdatePropertyCache(strict=False)


def radical_lambda_site_ids(mol) -> FrozenSet[int]:
    """The atoms of ``mol`` whose divalent or trivalent radical centre the lambda convention describes
    (``_radical_lambda_atoms``): the radical centres of a molecule that need no attachment atom."""
    return frozenset(_radical_lambda_atoms(mol))


def _build_ctx(
    mol, atom_work_budget: int, force_vonbaeyer_spiro: bool = False,
    acyloxy_leaf: bool = True, book_forms: bool = True, keep_forms: frozenset = frozenset(),
    no_chain: bool = False, halane: bool = False, attach_idx: Optional[int] = None,
    poly_radical: bool = False, azanidyl: bool = False,
) -> Optional[Tuple["_Ctx", FrozenSet[int]]]:
    """Shared whole-molecule perception + ``_Ctx`` setup for BOTH public
    entry points (``name_universal_substitutive`` on the whole graph and
    ``name_universal_substituent_prefix`` on a rooted branch subgraph).

    Returns ``(ctx, heavy)`` or ``None`` -- the SAME fail-closed scope guards
    the whole-molecule entry point has always applied (size ceiling,
    multi-fragment, isotope/radical/wildcard, kekulize) run here unchanged, so
    the branch entry point inherits them identically. Extracted verbatim from
    ``_name_universal_substitutive_unsafe`` (behaviour-preserving refactor);
    the top-level charge/atom-coverage ASSERTIONS stay in that function because
    they are meaningful only for a whole-molecule call (they assert over the
    FULL heavy set / FULL ion-site set), while the branch entry point applies
    the branch-restricted analogues itself.
    """
    size_cap = min(atom_work_budget, _MAX_ATOMS_FOR_PERCEPTION)
    if mol.GetNumHeavyAtoms() > size_cap:
        return None
    work = Chem.Mol(mol)
    try:
        Chem.SanitizeMol(work)
    except Exception:
        return None

    if len(Chem.GetMolFrags(work)) != 1:
        return None  # multi-fragment: out of scope for this producer
    # OUT-OF-SCOPE ORGANOMETALLIC: abstain on a genuine metal/organometal
    # complex, exactly as the PIN/default path does ("<metal> compound (not
    # supported)"). Sn/Pb are in REPLACEMENT_TERMS (`stanna`/`plumba`), so without
    # this guard the best-effort core would build a replacement name whose OPSIN
    # re-perception mis-valences the metal and never full-round-trips -- a
    # precision leak that ships an unverifiable name. ``detect_metal_complex``
    # flags the out-of-scope complexes (organotin/ferrocene). It ALSO flags an
    # acyclic covalent B/Si/Ge hydride derivative (its Tier-3 sigma-bonded
    # main-group branch: 'CCB(CC)CC', 'C[Si](C)(C)C', 'C[Ge](C)(C)C'), while it
    # returns None for the same elements in a ring (silacyclohexane, borinane).
    # Those three elements are IN scope as skeletal atoms either way: 'bora',
    # 'sila' and 'germa' are (Table 1.5) replacement prefixes whose OPSIN parse
    # keeps the drawn valence (triethylborane / tetramethylsilane are PINs of
    # the same molecules), and the caller's full-InChIKey round trip still
    # verifies every name. So the guard abstains only when some metal-set atom
    # is NOT one of them (Sn, Pb, a Groups 1-12 metal, ...) -- TRIAGE g6 C24.
    try:
        from ..perception.metals import detect_metal_complex, is_metal_element
        if detect_metal_complex(work) is not None and any(
                is_metal_element(a.GetSymbol())
                and a.GetSymbol() not in _COVALENT_SKELETAL_METALLOIDS
                for a in work.GetAtoms()):
            return None
    except Exception:
        pass  # detector must never break naming; fall through
    # Task B2b: the blanket "ANY nonzero per-atom formal charge -> void"
    # guard that used to live here is GONE -- charge is now perceived and
    # spelled properly (see the module docstring's charge-scope paragraph
    # and ``_resolve_spine_charge`` below), reusing ``general_engine``'s own
    # charge-suffix primitives so a genuine ionic centre gets a real
    # ``-ium``/``-ylium``/``-ide``/``-uide`` suffix (or the
    # cumulative zwitterion form) instead of being refused outright. What
    # remains refused is exactly what falls outside that reused primitive's
    # OWN scope (FG anions/cations, mixed-sign net charge, ...) -- see reason
    # 4 in this function's docstring -- never a silent, charge-blind name.
    if any(a.GetIsotope() for a in work.GetAtoms()):
        return None
    # A2 (C2): the blanket "ANY radical electron -> void" guard used to
    # live here unconditionally, so a radical the dedicated
    # radicals.py/route_charged path DECLINES (e.g. it names a chain-hydride
    # -yl/-ylidene/-ylidyne primitive that itself falls through to a broken
    # textual fallback -- measured: '[CH2]CO' -> the unparseable 'ethanolyl')
    # never even got a chance at this floor. This ctx is now buildable for a
    # SINGLE monovalent/divalent/trivalent free-valence centre -- the
    # one shape ``name_universal_substituent_prefix``'s ``bond_order``
    # parameter (below) knows how to cite as a ``-yl``/``-ylidene``/
    # ``-ylidyne`` suffix at its own attachment locant. A SECOND centre that
    # is not one the lambda convention describes stays out of scope of that
    # entry point -- this floor's ``_render_as_substituent`` only ever cites
    # ONE attachment/bond-order pair, so a second centre would need a
    # citation this primitive cannot express; fail closed rather than
    # silently drop it (``name_universal_polyradical`` carries several). (``name_universal_substitutive``, the WHOLE-molecule entry point,
    # has NO such suffix logic at all and would name the radical as if it
    # were the fully saturated neutral species -- measured: '1-oxapropane'
    # for '[CH2]CO', which the caller's own OPSIN -r gate then rejects, so
    # letting THAT entry point build a ctx here costs nothing: it can only
    # ever fail the downstream verify, never ship wrong. The actual rescue is
    # wired at the caller, ``t4_coverage._best_effort_candidate``, which
    # routes a single free-valence centre through the substituent-prefix
    # entry point instead.)
    # Radical centres that are not the attachment atom of a prefix (``attach_idx``) are each cited by the
    # lambda convention, which licenses for a divalent or trivalent centre only
    # (``_radical_lambda_atoms``); a monovalent one has no citation here, and so does a second attachment
    # atom, and the call voids. The one centre that no lambda describes is the attachment atom of the
    # prefix entry point, or, for the whole-molecule entry point, a single centre (which that entry
    # point names as if saturated, and the caller's read-back then rejects).
    # Only the radical offer (``read_back_policy.radical_last_resort``) cites the other centres: every other call
    # keeps the one-centre scope this entry point always had.
    radical_atoms = [a for a in work.GetAtoms() if a.GetNumRadicalElectrons()]
    if any(a.GetNumRadicalElectrons() not in (1, 2, 3) for a in radical_atoms):
        return None
    lambda_atoms = _radical_lambda_atoms(work, attach_idx)
    free_valences = [a for a in radical_atoms if a.GetIdx() not in lambda_atoms]
    poly_radical_atoms: FrozenSet[int] = frozenset()
    if poly_radical:
        # the monovalent centres the lambda convention does not describe are all carried by the parent
        from ..validation.read_back_policy import radical_last_resort_active
        if (not radical_last_resort_active() or len(free_valences) < 2 or attach_idx is not None
                or any(a.GetNumRadicalElectrons() != 1 for a in free_valences)):
            return None
        poly_radical_atoms = frozenset(a.GetIdx() for a in free_valences)
    elif len(free_valences) > 1:
        return None
    if any(a.GetAtomicNum() == 0 for a in work.GetAtoms()):
        return None  # wildcard atom: unverifiable, never claim to name it

    try:
        Chem.Kekulize(work, clearAromaticFlags=True)
    except Exception:
        return None  # fail closed rather than guess a bond order

    _close_ring_free_valences(work, poly_radical_atoms, attach_idx)

    assign_stereochemistry(work)  # canonical CIP path (never raw rdCIPLabeler)

    heavy = frozenset(a.GetIdx() for a in work.GetAtoms() if a.GetAtomicNum() > 1)
    if not heavy:
        return None

    ring_systems = [frozenset(s) for s in get_ring_systems(work, include_spiro=True)]
    ring_system_of: Dict[int, int] = {}
    for i, atoms in enumerate(ring_systems):
        for a in atoms:
            ring_system_of[a] = i

    # Fix a performance pass, finding 4: EVERY tie-break in this module keys on
    # ``canon_rank`` (``Chem.CanonicalRankAtoms``, invariant to input atom
    # numbering), never a raw RDKit atom index -- a raw-index tie-break made
    # the SAME molecule from differently-numbered SMILES emit DIFFERENT (both
    # individually RT-valid) names, e.g. chlorocyclohexane as
    # ``5-chlorocyclohexane`` from one input numbering and
    # ``1-chlorocyclohexane`` from another. Computed ONCE per top-level call.
    canon_rank = tuple(Chem.CanonicalRankAtoms(work, breakTies=True))

    # Task B2b: GENUINE ionic centres only -- ``get_ion_sites`` already
    # excludes INTERNAL charges (nitro, N-oxide, azide, diazo), which
    # are spelled directly via ``_nitro_shortcut`` instead (see module
    # docstring). Computed ONCE here; every recursive ``_name_component``
    # call consults it to decide whether ITS OWN spine needs a suffix.
    ion_sites = get_ion_sites(work)
    cation_sites = list(ion_sites.get('cations') or [])
    anion_sites = list(ion_sites.get('anions') or [])

    from .book_prefixes import book_forms_enabled, forms_enabled, ring_forms_enabled
    ctx = _Ctx(mol=work, ring_systems=ring_systems, ring_system_of=ring_system_of,
               budget=_Budget(atom_work_budget), canon_rank=canon_rank,
               cation_sites=cation_sites, anion_sites=anion_sites, lambda_atoms=lambda_atoms,
               poly_radical_atoms=poly_radical_atoms, force_vonbaeyer_spiro=force_vonbaeyer_spiro,
               acyloxy_leaf=acyloxy_leaf, halane_forms=halane, azanidyl_forms=azanidyl,
               book_forms=book_forms and book_forms_enabled(),
               ring_forms=(book_forms or "ring" in keep_forms) and ring_forms_enabled(),
               chain_forms=(not no_chain and (book_forms or "chain" in keep_forms)
                            and forms_enabled("chain")),
               # a molecule without carbon (SO2FCl, a sulfate anion) is the group: no parent is
               # left once it is kept off the spine, so the 'a' chain stays
               ps_forms=((book_forms or "ps" in keep_forms) and forms_enabled("ps")
                         and any(a.GetAtomicNum() == 6 for a in work.GetAtoms())
                         and _oxoacid_groups_all_nameable(work)))
    return ctx, heavy


def name_universal_substituent_prefix(
    mol, frag_atoms, attach_idx: int, bond_order: int = 1,
    atom_work_budget: int = DEFAULT_ATOM_WORK_BUDGET,
    cap_attachment: bool = False, acyloxy_leaf: bool = True,
) -> Optional[str]:
    """Name a BRANCH subgraph as a ``-yl``/``-ylidene``/``-ylidyne`` substituent
    prefix over the WHOLE-molecule perception context, or ``None`` (void).

    Task B3 (the branch-fallback wiring): where the existing recursive
    substituent namer (``substituent_enumerator.name_substituent``) declines a
    hard branch, this re-enters the SAME unconditional recursive machinery on
    just that branch and renders a covering ``-yl`` prefix, cited at the
    branch's own attachment locant. ``attach_idx`` is the atom WITHIN
    ``frag_atoms`` that bonds to the parent; ``bond_order`` is that attachment
    bond's order (1/2/3 -> yl/ylidene/ylidyne).

    Fail-closed, exactly like ``name_universal_substitutive``: returns ``None``
    (never a partial or a mis-cover) whenever the whole-molecule scope guards
    trip, the branch is not a subset of the heavy-atom set, the attach atom is
    not in the branch, the recursive namer voids, or the branch-restricted
    coverage / charge assertions (the analogues of the whole-molecule ones,
    scoped to ``frag_atoms``) fail. The caller gates the returned string
    through the existing E1 + round-trip net (0-wrong preserved); this
    is a PURE producer and never ships.

    ``cap_attachment`` (roadmap item 12a; default False, byte-identical; also off in the
    mechanical-spelling retry, ``book_prefixes.mechanical_forms``): the branch is a
    DETACHED fragment whose attachment atom carries its free valence as a radical
    electron (``substituent_enumerator.name_substituent`` and the radical rung of
    ``t4_coverage`` hand it over so). The leaf
    layer of ``_name_component`` reads the attachment atom's one outside neighbour and
    the bond to it (``_nitro_shortcut``, ``_hetero_root_leaf``, ``_acyl_leaf``,
    ``_hetero_group_leaf``, ...), and a detached fragment has none, so every leaf stayed
    silent and a nitro group came back as '1-oxido-2-oxa-1-azaeth-1-en-1-ium-1-yl'.
    With the flag, the free valence is closed by a one-atom cap of that bond order
    (``_cap_attachment``), which puts the fragment in the state it has inside the whole
    molecule.
    """
    if mol is None:
        return None
    from .book_prefixes import book_forms_enabled
    try:
        if cap_attachment and book_forms_enabled():
            try:
                capped = _cap_attachment(mol, frag_atoms, attach_idx, bond_order)
                named = (_name_universal_substituent_prefix_unsafe(
                    capped, frag_atoms, attach_idx, bond_order, atom_work_budget,
                    capped=True, acyloxy_leaf=acyloxy_leaf) if capped is not mol else None)
            except Exception:
                named = None
            if named is not None:
                return named
            # the capped fragment voids or raises: the detached fragment, as before
        return _name_universal_substituent_prefix_unsafe(
            mol, frag_atoms, attach_idx, bond_order, atom_work_budget, acyloxy_leaf=acyloxy_leaf)
    except Exception:
        return None


def _cap_attachment(mol, frag_atoms, attach_idx: int, bond_order: int):
    """``mol`` with the free valence of the detached fragment ``frag_atoms`` closed by a
    carbon atom bonded to ``attach_idx`` by ``bond_order`` (1 or 2), or ``mol`` itself when
    the fragment is not of that shape: the attachment atom must be a non-ring atom carrying
    exactly ``bond_order`` radical electrons, no other atom a radical but the centres the lambda
    convention cites (``_radical_lambda_atoms``), and the attachment atom have no neighbour outside
    the fragment. The cap is not part of the fragment, so no name covers it."""
    from ..rules.uide_lambda import ATTACHMENT_CAP_PROP
    if bond_order not in (1, 2):
        return mol
    frag = {int(a) for a in frag_atoms}
    atom = mol.GetAtomWithIdx(attach_idx)
    others = _radical_lambda_atoms(mol, attach_idx)    # the centres the lambda convention cites stay in the fragment
    # a ring atom is capped only in the radical offer: its ring names cite a bonding number for an atom that holds
    # fewer bonds than its standard valence, which would cite the free valence a second time (licenses a
    # lambda for a divalent or trivalent centre only), and the cap gives the atom the valence it has in the molecule
    from ..validation.read_back_policy import radical_last_resort_active
    if (atom.GetIsAromatic() or (atom.IsInRing() and not radical_last_resort_active())
            or atom.GetNumRadicalElectrons() != bond_order
            or any(a.GetNumRadicalElectrons() for a in mol.GetAtoms()
                   if a.GetIdx() != attach_idx and a.GetIdx() not in others)
            or any(nb.GetIdx() not in frag for nb in atom.GetNeighbors())
            or any(a.GetIdx() not in frag for a in mol.GetAtoms() if a.GetAtomicNum() > 1)):
        return mol
    rw = Chem.RWMol(mol)
    cap = rw.AddAtom(Chem.Atom(6))
    # tagged: a -uide centre does not count its bond to the cap as a ligand (rules.uide_lambda.uide_bonding_number)
    rw.GetAtomWithIdx(cap).SetBoolProp(ATTACHMENT_CAP_PROP, True)
    rw.AddBond(attach_idx, cap, Chem.BondType.DOUBLE if bond_order == 2 else Chem.BondType.SINGLE)
    rw.GetAtomWithIdx(attach_idx).SetNumRadicalElectrons(0)
    capped = rw.GetMol()
    try:
        Chem.SanitizeMol(capped)
    except Exception:
        return mol
    return capped


def _name_universal_substituent_prefix_unsafe(
    mol, frag_atoms, attach_idx: int, bond_order: int, atom_work_budget: int,
    capped: bool = False, acyloxy_leaf: bool = True,
) -> Optional[str]:
    built = _build_ctx(mol, atom_work_budget, acyloxy_leaf=acyloxy_leaf, attach_idx=attach_idx)
    if built is None:
        return None
    ctx, heavy = built
    if capped:
        ctx.fire('other')  # a leaf of the capped fragment is a book spelling

    frag = frozenset(int(a) for a in frag_atoms)
    if not frag or not frag.issubset(heavy):
        return None  # a branch atom is a hydrogen / out of range -> void
    if attach_idx not in frag:
        return None  # contract: attach_idx is the branch-side attachment atom

    comp = _name_component(ctx, frag, attach_hint=attach_idx, is_top=False)
    if comp is None:
        return None

    # Phase E: certify the branch's atom->token partition through the SAME
    # shared E1 core (a project rule), scoped to ``frag`` (the branch's own
    # heavy-atom set) via ``atoms=frag`` -- the analogue of the whole-molecule
    # certification in ``_name_universal_substitutive_unsafe``, REPLACING the
    # hand-rolled two-sided ``covers != frag or total_bound != len(frag)``
    # self-check. Checked against ``comp.name`` (the branch's assembled name
    # BEFORE the ``-yl`` rewrite ``_render_as_substituent`` applies below),
    # which is exactly what the branch's internal tokens compose. Gains
    # token-in-name + element_soundness over the old union/count self-check.
    # ``allow_charged=True`` for the same reason as the whole-molecule call --
    # the branch-restricted raw-charge guard just below owns the charge axis.
    from ..validation.e1_certificate import _verify_partition
    branch_verdict = _verify_partition(ctx.mol, comp.name, comp.bindings,
                                       allow_charged=True, atoms=frag)
    if not branch_verdict.ok:
        return None  # void: never a partial / re-fragmenting / mis-tokenised branch

    # Branch-restricted charge assertions (the analogues of the two whole-
    # molecule ones): every GENUINE ionic centre inside the branch must have
    # been expressed by a suffix, and no raw internal charge inside the branch
    # may be left unspelled (absorbed into the skeleton as if neutral).
    frag_charge_ids = frozenset(
        s['atom_idx'] for s in (ctx.cation_sites + ctx.anion_sites)
        if s['atom_idx'] in frag)
    if comp.charged != frag_charge_ids:
        return None
    charge_ok = comp.charged | comp.internal_atoms
    for idx in frag:
        if ctx.mol.GetAtomWithIdx(idx).GetFormalCharge() != 0 and idx not in charge_ok:
            return None

    if ctx.book_forms_fired:
        from .book_prefixes import note_book_form
        for _kind in sorted(ctx.forms_fired):
            note_book_form(_kind)
    return _render_as_substituent(comp, bond_order)


# ===========================================================================
# The recursive core
# ===========================================================================

def _prefix_ready(token: str, covers: FrozenSet[int], charged: FrozenSet[int] = frozenset(),
                  internal: FrozenSet[int] = frozenset()) -> "_ComponentResult":
    """The result of a leaf that is already a complete substituent prefix: *token* spells all of
    *covers* (``_ComponentResult.is_prefix_ready``), with the charges it consumed."""
    return _ComponentResult(
        name=token, bindings=[(token, covers)], covers=covers, attach_locant=None,
        is_prefix_ready=True, charged=charged, internal_atoms=internal)


def _name_component(
    ctx: _Ctx, component: FrozenSet[int], attach_hint: Optional[int], is_top: bool,
    emit_branch_stereo: bool = False,
    relative_ring_override: Optional[Dict[FrozenSet[int], str]] = None,
    top_prefix_front: Optional[int] = None,
) -> Optional[_ComponentResult]:
    """Name one component -- the whole molecule (``is_top``) or one branch.

    Termination: ``component`` shrinks strictly on every recursive call (see
    module docstring); the work budget is charged here, once per call, by
    component size, and fails closed on exhaustion.

    Track A -- ``emit_branch_stereo``: when True, EVERY recursion level
    prepends its OWN spine's stereodescriptor block (``(2R)-``/``(1E)-`` ...)
    to each branch it renders as a substituent, so a stereocentre buried in a
    branch is expressed with the branch's own internal locants (the SAME
    numbering ``_render_as_substituent`` cites). Default False preserves the
    stereo-blind constitution name used for the E1/charge partition
    assertions; the caller rebuilds with True only to form a with-stereo
    candidate that is then FULL-InChIKey verified (see
    ``_resolve_floor_stereo``). The flag is threaded unchanged into the
    recursive call so it reaches every depth.

    M2.3 -- ``relative_ring_override``: an optional ``{frozenset(ring_atoms)
    -> 'cis'|'trans'}`` map (only meaningful with ``emit_branch_stereo=True``).
    When a branch rendered as a substituent IS one of those rings (its spine's
    atom set equals a key), its branch-stereo prefix is the relative
    ``cis-``/``trans-`` word instead of ``_stereo_prefix``'s absolute
    pseudoasymmetric block -- expressing the relation OPSIN can parse.
    Scoped per-ring, so an independent absolute centre elsewhere is unaffected.
    Threaded unchanged into the recursion so it reaches a ring at any depth.
    ``None`` (the default) -> byte-identical prior behaviour.

    ``top_prefix_front`` (top level only, NOT threaded into the recursion): the
    index, in the -sorted prefix list of the parent, of the prefix to cite
    first; the others keep their order. Used only by ``_prefix_order_fallback``;
    ``None`` (the default) -> the order, byte-identical.
    """
    ctx.budget.charge(len(component))
    if not component:
        return None

    mol = ctx.mol

    # UN lane H: a hypervalent Cl/Br/I atom is the parent of the molecule (class 39) or the root of
    # a branch, named on its own hydride with the lambda convention (``universal_halane``)
    halane = ctx.halane_forms and name_halane_component(
        ctx, component, attach_hint, is_top, emit_branch_stereo, relative_ring_override)
    if halane:
        return halane

    # ---- direct functional-group / leaf shortcuts (branches only) --------
    # Mirrors the reference architecture's "heteroatom-start shortcut" +
    # "direct-functional-group shortcut": a handful of common small groups
    # get their standard prefix directly rather than an ugly generic
    # skeletal-replacement rendering of a 1-3 atom "chain".
    if not is_top and attach_hint is not None:
        shortcut = _leaf_shortcut(mol, component, attach_hint, ctx.lambda_atoms)
        if shortcut is not None:
            token, atoms = shortcut
            # Task B2b fix a performance pass + M2: record an internal-charge leaf's atoms
            # so the top-level raw-charge guard knows their /internal
            # charges ARE accounted for (exception (b)). Each internal-charge leaf
            # token (nitro / azido / diazo) is produced by exactly one shortcut
            # and covers exactly the internal-charged atoms of that group, so this
            # token-set membership check is exact -- no OTHER leaf carries a
            # formal charge (the neutral leaves bail on any charged atom, and the
            # charged-terminal leaf uses its own ``charged`` field).
            internal_atoms = atoms if token in _INTERNAL_CHARGE_LEAF_TOKENS else frozenset()
            return _prefix_ready(token, atoms, internal=internal_atoms)

        # (composed-charge): a lone charged TERMINAL atom -- the bare
        # ``[O-]``/``[S-]`` an FG anion (carboxylate/sulfonate/phosphonate/
        # alkoxide/thiolate) decomposes to once its ``=O`` is threaded into the
        # skeleton, or a terminal ``-NH3(+)`` -- is rendered with its CHARGED
        # substituent prefix (``oxido``/``sulfido``/``azaniumyl``) and its atom
        # recorded in ``charged`` so the top-level charge-coverage assertion
        # sees it accounted for (symmetric to the ``internal_atoms`` thread above).
        # This is the coverage-floor's own FG-anion/terminal-cation handler; a
        # SKELETAL (non-terminal) charge is still resolved by
        # ``_resolve_spine_charge`` below.
        charged_leaf = _charged_leaf_shortcut(mol, component, attach_hint, ctx.azanidyl_forms)
        if charged_leaf is not None:
            token, atoms, charged_atoms = charged_leaf
            return _prefix_ready(token, atoms, charged=charged_atoms)

        # NOABSTAIN class 3: a phosphinate P(=O)([O-])(H) unit (P-V, one
        # explicit P-H) -- see ``_phosphinate_oxide_leaf_shortcut``'s
        # docstring for why this MUST be a dedicated leaf rather than the
        # generic chain/hetero-prefix machinery: OPSIN does not validate the
        # equivalent raw replacement-chain spelling even with a correct
        # lambda-convention citation.
        phosphinate_leaf = _phosphinate_oxide_leaf_shortcut(mol, component, attach_hint)
        if phosphinate_leaf is not None:
            token, atoms, charged_atoms = phosphinate_leaf
            return _prefix_ready(token, atoms, charged=charged_atoms)

        # / / a P or S oxoacid group (or its O/NH
        # linker) is one substituent prefix read from the structure.
        oxo_leaf = (_oxoacid_group_leaf(ctx, component, attach_hint, emit_branch_stereo,
                                        relative_ring_override)
                    if ctx.ps_forms else None)
        if oxo_leaf is not None:
            token, o_charged, o_internal = oxo_leaf
            ctx.fire('ps')
            return _prefix_ready(token, component, charged=o_charged, internal=o_internal)

        # j7 (TRIAGE g8 C4): an acyloxy branch -O-C(=O)-R attached through its
        # ester O is the detachable prefix '<acyl>oxy' named by the
        # shared acid engine ('acetyloxy', '(3-hydroxy-3-methylbutanoyl)oxy'),
        # not the replacement chain '2-oxo-1-oxapropan-1-yl' (a chain ending on O,
        # the Blue Book). Fail closed (None) off the plain
        # acyloxy shape; the floor's whole name is still full-InChIKey verified.
        # Off on the leaf-free retry (``_Ctx.acyloxy_leaf``).
        acyloxy = (_acyloxy_leaf(mol, component, attach_hint)
                   if ctx.acyloxy_leaf else None)
        if acyloxy is not None:
            ctx.acyloxy_leaf_fired = True
            return _prefix_ready(acyloxy, component)

        # Roadmap item 12a: a branch that is an imino, hydrazinylidene, diazenyl,
        # hydrazinyl, peroxy or azaniumylidene group takes its book prefix
        # (``hetero_group_prefixes``), not the 'a' chain '2-oxa-1-azaethan-1-ylidene'
        # (the Blue Book).
        group = (_hetero_group_leaf(ctx, component, attach_hint, emit_branch_stereo,
                                    relative_ring_override)
                 if ctx.chain_forms else None)
        if group is not None:
            token, g_charged, g_internal = group
            ctx.fire('chain')
            return _prefix_ready(token, component, charged=g_charged, internal=g_internal)

        # Roadmap N5c: a branch attached through O, S, Se, Te or N is 'R-oxy' /
        # 'methoxy', '(R)sulfanyl', '(R)amino' (the Blue Book,
        #), not an 'a' chain ending on that heteroatom.
        hetero = (_hetero_root_leaf(ctx, component, attach_hint, emit_branch_stereo,
                                    relative_ring_override)
                  if ctx.book_forms else None)
        if hetero is not None:
            token, h_charged, h_internal = hetero
            ctx.fire("other")
            return _prefix_ready(token, component, charged=h_charged, internal=h_internal)
        group = (_hetero_group_leaf(ctx, component, attach_hint, emit_branch_stereo,
                                    relative_ring_override, late=True)
                 if ctx.chain_forms else None)
        if group is not None:
            token, g_charged, g_internal = group
            ctx.fire('chain')
            return _prefix_ready(token, component, charged=g_charged, internal=g_internal)

        # Roadmap N5e: a branch attached through a carbonyl carbon is an acyl group
        # ('carbamoyl', '(R)carbamoyl', 'azetidine-1-carbonyl', 'methoxycarbonyl',
        # 'benzoyl'; the Blue Book), not the replacement chain
        # '1-oxo-2-azaethyl' / '2-oxaeth-1-en-1-yl'.
        acyl = _acyl_leaf(ctx, component, attach_hint) if ctx.book_forms else None
        if acyl is not None:
            ctx.fire("other")
            return _prefix_ready(acyl, component)

        retained = (_retained_group_leaf(ctx, component, attach_hint)
                    if ctx.book_forms else None)
        if retained is not None:
            ctx.fire("other")
            return _prefix_ready(retained, component)

    # ---- parent (spine) selection -----------------------------------------
    poly = ctx.poly_radical_atoms if is_top else frozenset()
    ring_form = None
    spine_result = _select_spine(ctx, component, attach_hint, is_top, poly)
    if spine_result is None:
        return None
    if len(spine_result) == 5:
        # roadmap N5d: a single ring spelled by its book name (``_book_ring_spine``)
        spine_atoms, spine_core, spine_atom_to_locant, attach_locant, ring_form = spine_result
    else:
        spine_atoms, spine_core, spine_atom_to_locant, attach_locant = spine_result

    # ---- charge (Task B2b): does THIS level's own spine carry a genuine
    # ionic centre? Checked BEFORE branch discovery so an unresolvable
    # charge voids immediately without wasted recursive work -- see the
    # module docstring's charge-scope paragraph and ``_resolve_spine_charge``.
    needs_charge, charge_suffix_text, charge_ids = _resolve_spine_charge(
        ctx, spine_atom_to_locant)
    if needs_charge and charge_suffix_text is None:
        return None  # genuine ionic centre on this spine, not expressible

    # ---- M2 inc4: internal semipolar-oxide cation(s) on THIS spine (N-oxide /
    # phosphine oxide / sulfoxide) get a paired ``-ium`` suffix; their ``[O-]``
    # renders as an ``oxido`` branch leaf. These are /INTERNAL
    # charges get_ion_sites strips, so they are disjoint from the genuine-ion
    # charge above -- a spine that carries BOTH a genuine skeletal charge and an
    # internal oxide is a compound zwitterion out of this floor's scope (void).
    oxide_suffix_text, oxide_ids = _resolve_internal_oxide_suffix(
        ctx, spine_atom_to_locant)
    if oxide_suffix_text is not None and needs_charge:
        return None  # genuine charge + internal oxide on one spine: out of scope

    # ---- branches: every off-spine atom, named by RE-ENTERING this SAME
    # function on its own (strictly smaller) subgraph. NO depth cap. -------
    # Phase E (fix a performance pass): store the FULL, unstemmed ``spine_core`` token
    # (``hexane``/``cyclohexane``/``2-azapropane``...). E1's element_soundness
    # all-carbon classifier and P1 partition both need the true token --
    # element_soundness's grammar only recognises the FULL suffix form
    # (``hexane``->all-carbon, ``hexan``->unclassified), so a pre-stemmed
    # token would silently disable element_soundness for exactly the
    # alkane/cycloalkane class it exists to guard. The
    # parent core's trailing 'e' IS legitimately elided when a charge/ionic
    # suffix is appended below (``_elide_before_ionic_suffix``;
    # /), so ``2-azapropane`` is not a literal substring of
    # ``...2-azapropan-2-ium`` -- but that elision is tolerated on the
    # TOKEN-IN-NAME axis ALONE, inside ``_verify_partition`` (accepts the stem
    # ``token[:-1]``), NOT by pre-stemming the stored token here.
    # A spine of exactly one plain (non-isotope) carbon atom has, at the bond-order-0
    # level, exactly one possible parent-hydride name -- 'methane' (no unsaturation is
    # possible on a single atom, no replacement element is present) -- a fact of the
    # atom itself, not of whatever the general chain builder computed for it.
    _lone_methane = (
        len(spine_atoms) == 1
        and ctx.mol.GetAtomWithIdx(next(iter(spine_atoms))).GetAtomicNum() == 6
        and not ctx.mol.GetAtomWithIdx(next(iter(spine_atoms))).GetIsotope())
    bindings: List[Tuple[str, FrozenSet[int]]] = [
        ("methane" if _lone_methane else spine_core, frozenset(spine_atoms)),
    ]
    charged_accum: set = set(charge_ids)
    internal_accum: set = set(oxide_ids)  # Task B2b fix a performance pass + M2: rendered
    #                              internal-charge atoms (nitro/azido/diazo/...)
    #                              plus M2 inc4 semipolar-oxide cations whose
    #                              ``-ium`` this spine appends (their ``[O-]``
    #                              adds itself as an ``oxido`` leaf below).
    prefix_entries: Dict[str, List[int]] = {}
    prefix_entry_atoms: Dict[str, List[int]] = {}
    for s_atom, root, order, branch_atoms in _discover_branches(
        mol, spine_atoms, component,
    ):
        sub = _name_component(ctx, branch_atoms, attach_hint=root, is_top=False,
                              emit_branch_stereo=emit_branch_stereo,
                              relative_ring_override=relative_ring_override)
        if sub is None:
            return None  # never ship a partial name: whole call voids
        rendered = _render_as_substituent(sub, order)
        # Track A: prepend THIS branch's own spine stereo. ``sub.spine_
        # atom_to_locant`` numbers the branch's own atoms (None for a leaf
        # shortcut -> no block); deeper sub-branch stereo is already baked into
        # ``sub.name`` by the recursion above. ``alpha_sort_key`` strips the
        # descriptor (resolved noise-strip), so ordering is unaffected,
        # and ``format_substituent_prefix`` supplies the enclosing marks the
        # now-complex prefix needs (``4-[(3R)-3-hydroxy...yl]``).
        if emit_branch_stereo and sub.spine_atom_to_locant:
            # M2.3: if THIS branch is an override ring (its spine's atom set
            # is a key), spell the relative ``cis-``/``trans-`` word in place of
            # the absolute pseudoasymmetric block ``_stereo_prefix`` would emit.
            rel = None
            if relative_ring_override:
                rel = relative_ring_override.get(frozenset(sub.spine_atom_to_locant))
            if rel is not None:
                branch_stereo = f"{rel}-"
            else:
                branch_stereo = _branch_stereo_block(
                    ctx.mol, sub.spine_atom_to_locant, s_atom, root, ctx.ring_ylidene)
            if branch_stereo:
                # Lane L2 (R2): the descriptor block keeps the writer's record
                from .prefix_derivation import carried
                rendered = carried(branch_stereo + rendered, like=rendered)
        loc = spine_atom_to_locant[s_atom]
        prefix_entries.setdefault(rendered, []).append(loc)
        prefix_entry_atoms.setdefault(rendered, []).append(s_atom)
        bindings.append((rendered, sub.covers))
        charged_accum |= sub.charged
        internal_accum |= sub.internal_atoms

    renumbered = (None if ring_form is None or needs_charge or oxide_suffix_text is not None
                  else _renumber_ring_by_cited_first(ctx, component, spine_atoms, attach_hint, ring_form,
                                                     prefix_entry_atoms))
    if renumbered is not None:
        ring_form = renumbered
        spine_atom_to_locant = dict(renumbered.numbering)
        attach_locant = spine_atom_to_locant.get(attach_hint) if attach_hint is not None else None
        prefix_entries = {name: [spine_atom_to_locant[a] for a in atoms]
                          for name, atoms in prefix_entry_atoms.items()}
    prefix_parts, joined = _cite_prefixes(prefix_entries, prefix_entry_atoms,
                                          top_prefix_front if is_top else None)

    ionic_suffix = charge_suffix_text if needs_charge else oxide_suffix_text
    # Roadmap N5: the book's spelling of this level -- a one-carbon spine as a methyl
    # group, locants dropped where no isomer needs them, the alkyl and ring prefixes
    # of /. ``None`` keeps the mechanical spelling below.
    book = None
    if ((ctx.book_forms or ctx.chain_forms or (ctx.ring_forms and ring_form is not None))
            and ionic_suffix is None and top_prefix_front is None and not poly
            and spine_core is not None):
        book = _book_spelling(ctx, spine_atoms, spine_core, attach_locant,
                              prefix_entries, joined, ring_form,
                              spine_atom_to_locant=spine_atom_to_locant)

    if book is not None:
        full_name, yl_names = book
        ctx.fire("ring" if ring_form is not None else "other")
    elif joined:
        # hyphen glue: a joining '-' is needed only before a
        # locant-initial core (mirrors general_engine._emit_ring_from_analysis).
        glue = "-" if spine_core[:1].isdigit() else ""
        full_name = joined + glue + spine_core
        yl_names = None
    else:
        full_name = spine_core
        yl_names = None

    # A genuine skeletal charge and an internal semipolar-oxide ``-ium`` are
    # mutually exclusive on one spine (the compound case voided above), so at most
    # one suffix applies. Appended to the FULLY assembled name (prefixes + parent
    # core), not just ``spine_core`` -- mirrors general_engine's own ordering
    # (``_append_charge_suffix`` is called on the substituent-decorated name), so
    # /elision targets the parent hydride's own trailing 'e',
    # never truncates a substituent prefix.
    if ionic_suffix is not None:
        full_name = _elide_before_ionic_suffix(full_name, ionic_suffix)

    if poly:
        if ionic_suffix is not None:
            return None  # a cumulative ionic suffix beside the free valences is not built
        full_name = _polyradical_name(full_name, poly, spine_atom_to_locant)

    covers = frozenset(a for _t, ids in bindings for a in ids)
    return _ComponentResult(
        name=full_name, bindings=bindings, covers=covers,
        attach_locant=attach_locant, charged=frozenset(charged_accum),
        internal_atoms=frozenset(internal_accum),
        spine_atom_to_locant=dict(spine_atom_to_locant),
        top_prefix_atoms=(tuple(a for _k, _p, a in prefix_parts)
                          if is_top else None),
        yl_names=yl_names,
    )


def _book_spelling(ctx: _Ctx, spine_atoms, spine_core: str, attach_locant,
                   prefix_entries: Dict[str, List[int]], joined: str, ring_form=None,
                   spine_atom_to_locant: Optional[Dict[int, int]] = None):
    """``(parent name, {bond order: substituent name})`` in the book's form, or
    ``None`` when the mechanical spelling is already the book's.

    * one carbon spine: a methyl group, its prefixes without locants and the second
      and further enclosed (the Blue Book):
      'trifluoromethyl', '(4-chlorophenyl)methyl', 'chlorodi(fluoro)methane';
    * every substitutable position carrying the same prefix: no locants
      : 'pentafluoroethyl';
    * an unbranched saturated carbon chain with the free valence at its end: the
      alkyl prefix of, '2-chloroethyl', not '2-chloroethan-1-yl';
    * a ring spine spelled by ``rules.monocycle_forms`` (``ring_form``): 'phenyl',
      'cyclopropyl', 'pyridin-2-yl' (and (2)).

    ``spine_atom_to_locant`` is the chain spine's own locant order (``atom -> 1-indexed
    position along the chain``), for the bond-adjacency facts below; ``spine_atoms`` alone
    is a ``frozenset`` and carries no order.

    properfix a performance pass (review finding I4): the (the Blue Book) and
    locant-omission legs below used to skip a charged component,
    citing as the reason a charge's locant "must" stay -- (
    anionic-centre prefix FORMATION, read in full) states no locant rule, and
    itself is unconditional: its own worked example is 'hydrazinyl
    (preselected prefix) (not hydrazin-1-yl)' (an UNCHARGED branch) -- there is
    no carve-out in the rule's text for a charged one either. OPSIN reads the
    locant-free forms correctly ('CC[Se-]' -> 'selenidoethane', 'CC[PH](=O)[O-]' ->
    '[oxido(oxo)phosphanyl]ethane'); the three `test_v34_composed_charge.py` literals
    that kept the locant were stale (BUILD-MODE artifacts in this round's fix report).
    Properfix a performance pass (review-2 M10): the guard this removed tested a
    ``has_charged_atom`` flag the caller computed from ``_name_component``'s
    ``charged_accum``; now that the branches below are unconditional, that flag is
    never read here, so the parameter (and the caller's ``bool(charged_accum)``) are
    gone rather than kept dead.
    """
    from ..rules.fused_forms import locant_key
    from .book_prefixes import METHYL_HEADS, methyl_group_name, positions_alike_prefix

    mol = ctx.mol
    flat = [name for name, locs in prefix_entries.items() for _ in locs]
    # A fused-ring spine's locants mix plain ints with lettered fusion locants ('7a'),
    # which plain ``<`` cannot compare; ``locant_key`` is the one total order over both
    # already used to sort locants elsewhere in this package.
    spine = (sorted(spine_atoms, key=lambda a: locant_key(spine_atom_to_locant[a]))
             if spine_atom_to_locant is not None else list(spine_atoms))
    carbon_spine = all(mol.GetAtomWithIdx(a).GetAtomicNum() == 6 for a in spine)
    plain = lambda a: not mol.GetAtomWithIdx(a).GetIsotope()
    if len(spine) == 1 and carbon_spine and plain(spine[0]):
        if not flat:
            # 'methylidene', 'methylidyne', never 'methan-1-ylidene'
            return "methane", {b: METHYL_HEADS[b] for b in (1, 2, 3)}
        parent = methyl_group_name(flat, 0)
        yl = {b: methyl_group_name(flat, b) for b in (1, 2, 3)}
        if parent is None or any(v is None for v in yl.values()):
            return None
        spine_atom = mol.GetAtomWithIdx(spine[0])
        heavy = [nb for nb in spine_atom.GetNeighbors() if nb.GetAtomicNum() > 1]
        if len(heavy) >= 3 and any(
                nb.GetAtomicNum() == 8 and nb.GetDegree() == 1
                and mol.GetBondBetweenAtoms(spine[0], nb.GetIdx()).GetBondType()
                == Chem.BondType.DOUBLE for nb in heavy):
            # (the Blue Book) /: an acyl group
            # spelled 'R(oxo)methyl' is a general name, never part of a PIN
            from ..metrics.provenance import record_non_pin_fragment
            record_non_pin_fragment(yl[1])
        return parent, yl

    applied = False
    block = joined
    unit_cites_locant = (ring_form.cites_locant(attach_locant) if ring_form is not None
                        else _chain_cites_locant(mol, spine))
    alike = positions_alike_prefix(
        mol, spine, flat, unit_cites_locant=unit_cites_locant) if (
        flat and (carbon_spine or ring_form is not None)) else None
    if alike is not None:
        block = alike
        applied = True
    elif (ring_form is not None and attach_locant is None and len(flat) == 1
            and ring_form.kind in ("benzene", "cycloalkane")):
        # (the Blue Book): the locant '1' is omitted in a
        # monosubstituted homogeneous monocycle ('bromobenzene (PIN)')
        from .naming_utils import enclose_if_compound
        block = enclose_if_compound(flat[0])
        applied = True
    elif (ring_form is None and carbon_spine and len(spine) == 2 and len(flat) == 1
            and attach_locant is None
            and mol.GetBondBetweenAtoms(spine[0], spine[1]).GetBondType()
            == Chem.BondType.SINGLE):
        # (the Blue Book): "The locant '1' is omitted: ... in
        # monosubstituted homogeneous chains consisting of only two identical
        # atoms" ('methoxyethane (PIN)'). Unconditional (review I4):
        # 's own 'hydrazinyl (not hydrazin-1-yl)' omits the
        # locant with a charge-bearing branch too; a charged component is not an
        # exception this licence carves out (has no locant rule at all).
        from .naming_utils import enclose_if_compound
        block = enclose_if_compound(flat[0])
        applied = True
    glue = "-" if block and spine_core[:1].isdigit() else ""
    parent = block + glue + spine_core
    yl: Dict[int, str] = {}
    if ring_form is not None:
        for order in (1, 2):
            core_yl = ring_form.prefix_at_locant(attach_locant, order)
            if core_yl is not None:
                yl[order] = block + ("-" if block and core_yl[:1].isdigit() else "") + core_yl
        applied = applied or bool(yl)
        if ring_form.kind != "heteromonocycle":
            return parent, (yl or None)
    elif (ring_form is None and carbon_spine and attach_locant == 1 and len(spine) == 2
            and mol.GetBondBetweenAtoms(spine[0], spine[1]).GetBondType()
            in (Chem.BondType.DOUBLE, Chem.BondType.TRIPLE)):
        # (the Blue Book) with: one place for the
        # multiple bond, so no ene/yne locant; the free-valence locant only with a prefix
        # ('ethenyl', '2-chloroethen-1-yl', '2-bromoethen-1-ylidene').
        # Unconditional (review I4): no charge exception, same as the (b) leg above. The
        # omission is the shared primitive's decision; a triple bond has no -ylidene.
        _double = (mol.GetBondBetweenAtoms(spine[0], spine[1]).GetBondType()
                   == Chem.BondType.DOUBLE)
        from .composition_primitives import bond_locant_omitted_on_dinuclear_chain
        if bond_locant_omitted_on_dinuclear_chain(
                "eth", [1] if _double else [], [] if _double else [1]):
            _root = "ethen" if _double else "ethyn"
            yl[1] = block + (f"{_root}-1-yl" if block else f"{_root}yl")
            if _double:
                yl[2] = block + ("ethen-1-ylidene" if block else "ethenylidene")
            applied = True
            from .locant_omission import two_carbon_chain_locants_omitted
            if flat and two_carbon_chain_locants_omitted(mol, spine):
                # the decorations cannot be moved to make an isomer, so the
                # group cites no locant -- 'oxoethenyl (preferred prefix)', 'chloroethynyl'.
                # The -yl only: the printed '2-bromoethen-1-ylidene' keeps its locants.
                from collections import Counter
                from .naming_utils import alpha_sort_key, enclose_if_compound, multiplied_component
                kinds = Counter(flat)
                parts = [multiplied_component(kinds[n], n, enclose_if_compound(n))
                         for n in sorted(kinds, key=alpha_sort_key)]
                if len(parts) >= 2:
                    from .composition_primitives import apply_mononuclear_enclosing
                    parts = apply_mononuclear_enclosing(parts, is_mononuclear=True)
                yl[1] = "".join(parts) + f"{_root}yl"
    elif (carbon_spine and attach_locant == 1 and len(spine) > 1
            and all(plain(a) for a in spine)
            and not any(mol.GetAtomWithIdx(a).IsInRing() for a in spine)
            and all(mol.GetBondBetweenAtoms(spine[i], spine[i + 1]).GetBondType()
                    == Chem.BondType.SINGLE for i in range(len(spine) - 1))):
        yl[1] = block + get_alkyl_name(len(spine))
        yl[2] = block + get_alkyl_name(len(spine)) + "idene"
        applied = True
    if not applied:
        return None
    return parent, (yl or None)


def _chain_cites_locant(mol, spine) -> bool:
    """The chain parent cites a locant: a skeletal heteroatom ('2-oxapropane') or a
    multiple bond ('prop-1-ene') (the Blue Book).

    A spine atom already in a ring means this is a ring spine without a
    ``MonocycleForm``/``FusedForm`` override (one of those declined, or the ring is
    polycyclic): such a parent is spelled by 'a' replacement or a von Baeyer / spiro
    bracket descriptor, which always cites a locant, and its spine
    is not in general a bonded path (a bridgehead skips the ``spine[i]``-``spine[i+1]``
    adjacency this function otherwise assumes for an acyclic chain)."""
    if any(mol.GetAtomWithIdx(a).IsInRing() for a in spine):
        return True
    return (any(mol.GetAtomWithIdx(a).GetAtomicNum() != 6 for a in spine)
            or any(mol.GetBondBetweenAtoms(spine[i], spine[i + 1]).GetBondType()
                   != Chem.BondType.SINGLE for i in range(len(spine) - 1)))


def _branch_stereo_block(mol, branch_atom_to_locant: Dict[int, int], host_atom: int, root: int,
                         ring_ylidene: Optional["RingYlidene"] = None) -> str:
    """The stereodescriptor block of one branch, cited at the front of its prefix
    (the Blue Book: "When they relate to substituent groups, they are
    cited at the front of the corresponding prefix").

    A branch attached to its host by a double bond is a '-ylidene' prefix, and that
    double bond is ONE stereogenic unit with one end in each scope. The host's own
    block already cites it with the host's locant whenever the ylidene end is
    acyclic (``collect_stereodescriptors``'s exocyclic / '-ylidene' licence, the
    same ``_is_true_exocyclic`` test), which is method (a) of
    (the Blue Book, "the double bond is considered as an integral part of the
    parent structure; the stereodescriptor is placed at the front of the
    substitutive name, preceded by the locant indicating its point of attachment to
    the parent structure"; "Method (a) generates preferred IUPAC names").
    Method (b) cites it on the ylidene prefix instead. The two methods are
    alternatives: citing the unit in both scopes gives one bond two descriptors,
    e.g. '3-{(1Z)-1-[(1Z)-2-azaethan-1-ylidene]-...-3-azaprop-2-en-1-yl}', which
    the round trip cannot read. So the branch leaves that bond to its host; when both
    ends are ring atoms the host does not cite it and the branch keeps it (method (b),
    as before).

    ``ring_ylidene`` (``ring_ylidene_stereo.RingYlidene``): also cite the ring=ring double bonds
    of this scope that it names, which neither scope cites otherwise (UN S1a)."""
    from ..rules.stereochemistry import (
        _is_true_exocyclic,
        collect_stereodescriptors,
        format_stereodescriptor_string,
    )
    skip = ()
    bond = mol.GetBondBetweenAtoms(host_atom, root)
    if (bond is not None and bond.GetBondType() == Chem.BondType.DOUBLE
            and _is_true_exocyclic(mol, host_atom, root)):
        skip = (bond.GetIdx(),)
    if ring_ylidene is not None:
        from .ring_ylidene_stereo import scope_block
        return scope_block(mol, branch_atom_to_locant, ring_ylidene, skip, bond)
    if not skip:
        return _stereo_prefix(mol, branch_atom_to_locant)
    return format_stereodescriptor_string(
        collect_stereodescriptors(mol, branch_atom_to_locant, skip_bonds=skip))


def _resolve_spine_charge(
    ctx: _Ctx, spine_atom_to_locant: Dict[int, int],
) -> Tuple[bool, Optional[str], FrozenSet[int]]:
    """Does THIS level's own spine carry a genuine ionic centre, and if so,
    what suffix text expresses it (reusing ``general_engine``'s primitives)?

    Returns ``(needs_charge, suffix_text, charged_atom_ids)``:
      * ``(False, None, frozenset())`` -- no genuine ionic centre touches
        this spine; nothing to do (the overwhelmingly common, uncharged case).
      * ``(True, None, frozenset())`` -- a genuine ionic centre touches this
        spine but is NOT expressible by the reused primitives (an FG anion
        like carboxylate/alkoxide, an FG cation like diazonium/acylium, a
        mixed-sign net-charged species, ...) -- the caller MUST void.
      * ``(True, "<suffix>", ids)`` -- resolved; the caller appends
        ``<suffix>`` (via ``_elide_before_ionic_suffix``) and records ``ids``
        as consumed (the top-level charge-coverage assertion).

    Two mutually-exclusive reused shapes, tried in turn (a molecule can only
    ever match ONE, since they gate on opposite global site shapes):
      * ``general_engine._charge_suffix_text`` -- a net-charged, SINGLE-SIGN
        species (a plain cation or anion; internally ``bool(anions) ==
        bool(cations)`` must be False, i.e. exactly one sign present at all,
        globally). Scope is general_engine's OWN P5 scope -- 'ylium'/
        'aminium'/'onium'/'quaternary' cations, 'carbanion'/
        'heteroatom_hydride_anion'/'uide_anion' anions; anything else (FG
        anions/cations) returns None from that function, which this treats
        as "not expressible", never as "no charge here".
      * ``general_engine._zwitterion_suffix_plan(..., allow_fg_anion=False)``
        -- a net-0 zwitterion with BOTH ionic centres skeletal to THIS SAME
        spine. ``allow_fg_anion=False`` disables the
        "-olate" FG-anchored branch: this producer has no functional-group-
        suffix layer to hold an atom out of substituent discovery for it, so
        that branch is deferred, not built (a carboxylate-anchored
        zwitterion, e.g. an amino acid, is therefore NOT expressible here and
        voids -- see module docstring).
    """
    spine_atoms = set(spine_atom_to_locant)
    touches = (
        any(s['atom_idx'] in spine_atoms for s in ctx.cation_sites)
        or any(s['atom_idx'] in spine_atoms for s in ctx.anion_sites)
    )
    if not touches:
        return False, None, frozenset()

    # ``parent_only=True`` -- this producer resolves charge PER SPINE
    # and expresses off-spine charges of the OTHER sign elsewhere (a terminal
    # ``[O-]``/``[NH3+]`` via ``_charged_leaf_shortcut``), so a SKELETAL cation
    # (or anion) on this spine gets its ``-ium``/``-ide`` suffix even in a
    # zwitterion whose opposite centre is a leaf on another branch. The top-level
    # charge-coverage assertion still proves every genuine ion atom was expressed
    # somewhere, so no charge is dropped.
    single_sign = _charge_suffix_text(ctx.mol, spine_atom_to_locant,
                                      parent_only=True)
    if single_sign is not None:
        text, charged_atom_ids = single_sign
        return True, text, frozenset(charged_atom_ids)

    zwit = _zwitterion_suffix_plan(ctx.mol, spine_atom_to_locant, allow_fg_anion=False)
    if zwit is not None:
        held, text = zwit
        if not held:  # allow_fg_anion=False -> always empty when it succeeds
            resolved = frozenset(
                s['atom_idx'] for s in (ctx.cation_sites + ctx.anion_sites)
                if s['atom_idx'] in spine_atoms
            )
            return True, text, resolved

    # a spine with several ionic centres of one or both signs beside the one cation and one anion of the plan above:
    # the cumulative suffixes of (the Blue Book), the centres off the spine are expressed by their own
    # levels (the charge-coverage assertion proves every one is)
    cumulative = _cumulative_charge_suffix_text(ctx.mol, spine_atom_to_locant)
    if cumulative is not None:
        return True, cumulative[0], frozenset(cumulative[1])

    return True, None, frozenset()  # touches, but not expressible -> void


def _acyloxy_leaf(mol, component: FrozenSet[int], attach_hint: int) -> Optional[str]:
    """'<acyl>oxy' for a plain acyloxy branch attached through its ester O, or
    None. Reuses composer._acyloxy_prefix_for_frag (the ' spiro-VB
    supplier: carbamate / carbonate / thiono shapes excluded, the whole branch
    minus the ester O must be the acyl side). A charged or stereo-bearing branch
    is left to the generic path so the floor's stereo layer stays in charge of
    every descriptor it emits."""
    try:
        if any(mol.GetAtomWithIdx(a).GetFormalCharge() for a in component):
            return None
        from .composer import _acyloxy_prefix_for_frag
        # An acyl side with its own free -COOH is '(3-carboxypropanoyl)oxy' or
        # None, never the divalent polyacid acyl 'butanedioyloxy'.
        tok = _acyloxy_prefix_for_frag(mol, set(component), attach_hint,
                                       carboxy_prefixed_polyacid=True)
    except Exception:  # noqa: BLE001 - a leaf shortcut must never break the floor
        return None
    if not tok:
        return None
    # a descriptor block inside the token means the acyl carried stereo, which
    # the floor would otherwise cite itself: keep the generic path for those.
    import re as _re
    if _re.search(r"\((?:\d+)?[RSEZ](?:,|\))", tok):
        return None
    from .naming_utils import enclose_if_compound
    return tok if tok.startswith(("(", "[", "{")) else enclose_if_compound(tok)


def _hetero_root_leaf(ctx: _Ctx, component: FrozenSet[int], attach_hint: int,
                      emit_branch_stereo: bool = False, relative_ring_override=None):
    """``(token, charged, internal)`` for a branch attached through a heteroatom, composed
    from its parts, or ``None``:

    * -O-R 'R-oxy' with the retained contractions (the Blue Book,
      'methoxy', '2-chloroethoxy', 'phenoxy', '(propan-2-yl)oxy');
      -O-CO-R the acyloxy prefix;
    * -S-R '(R)sulfanyl', -Se-R '(R)selanyl', -Te-R '(R)tellanyl';
    * -N< 'amino' with its substituents, the second enclosed.

    The parts are named by this floor's own recursion (their stereo blocks and charges
    carried as in the branch loop of ``_name_component``); an acyl part by
    ``book_prefixes.acyl_group_prefix``. A lone heteroatom is the leaf shortcuts'."""
    mol = ctx.mol
    root = mol.GetAtomWithIdx(attach_hint)
    sym = root.GetSymbol()
    if (sym not in HETERO_ROOT_VALENCE or root.IsInRing() or root.GetIsotope()
            or ctx.ring_system_of.get(attach_hint) is not None):
        return None
    # an ammonium nitrogen (four single bonds, +1): 'azaniumyl' with its prefixes
    # every other root is neutral at its standard bonding number
    ammonium = (sym == "N" and root.GetFormalCharge() == 1
                and root.GetTotalValence() == 4
                and any(s["atom_idx"] == attach_hint for s in ctx.cation_sites))
    # an anionic nitrogen with two single bonds: 'azanidyl' with its prefix``_Ctx.azanidyl_forms`` only
    azanide = ctx.azanidyl_forms and _is_azanide_root(ctx, attach_hint)
    if root.GetFormalCharge() and not (ammonium or azanide):
        return None
    # a divalent or trivalent radical centre of a mononuclear hydride roots the prefix with its bonding
    # number cited by the lambda convention, 'methyl-λ2-silyl' (the Blue Book)
    lam = ctx.lambda_atoms.get(attach_hint)
    if lam is not None and sym not in MONONUCLEAR_HEAD:
        return None
    if not (ammonium or azanide) and lam is None and root.GetTotalValence() != HETERO_ROOT_VALENCE[sym]:
        return None
    # an imine nitrogen joined to its one part by a double bond: '(R-ylidene)amino'
    double = [b for b in root.GetBonds() if b.GetBondType() != Chem.BondType.SINGLE]
    ylidene_part = None
    if double:
        if (sym != "N" or ammonium or len(double) != 1
                or double[0].GetBondType() != Chem.BondType.DOUBLE
                or double[0].GetStereo() != Chem.BondStereo.STEREONONE):
            return None
        ylidene_part = double[0].GetOtherAtomIdx(attach_hint)
        if ylidene_part not in component or mol.GetAtomWithIdx(ylidene_part).GetSymbol() != "C":
            return None
    if len([nb for nb in root.GetNeighbors() if nb.GetIdx() not in component]) != 1:
        return None
    parts = []
    claimed = {attach_hint}
    for nb in root.GetNeighbors():
        j = nb.GetIdx()
        if j not in component or j in claimed:
            continue
        comp, stack = set(), [j]
        while stack:
            cur = stack.pop()
            if cur in comp or cur == attach_hint:
                continue
            comp.add(cur)
            for nb2 in mol.GetAtomWithIdx(cur).GetNeighbors():
                k = nb2.GetIdx()
                if k in component and k not in comp and k != attach_hint:
                    stack.append(k)
        claimed |= comp
        parts.append((j, frozenset(comp)))
    if not parts or (sym in CHALCOGEN_HEAD and len(parts) != 1) \
            or claimed != set(component):
        return None
    if ylidene_part is not None and len(parts) != 1:
        return None

    from .book_prefixes import acyl_group_prefix
    from .substituent_enumerator import (
        alkoxy_prefix_from_substituent, cite_organyl_in_composed_prefix)
    names, charged, internal = [], set(), set()
    for p_attach, p_atoms in parts:
        plain = (not any(mol.GetAtomWithIdx(a).GetFormalCharge() for a in p_atoms)
                 and not any(mol.GetAtomWithIdx(a).GetChiralTag()
                             != Chem.ChiralType.CHI_UNSPECIFIED for a in p_atoms))
        acyl = None
        if plain and ylidene_part is None:
            acyl = acyl_group_prefix(
                mol, p_attach, attach_hint, p_atoms,
                lambda atoms, r: (lambda sub: _render_as_substituent(sub, 1)
                                  if sub is not None else None)(
                    _name_component(ctx, frozenset(atoms), attach_hint=r, is_top=False)))
        if acyl:
            names.append((acyl, True))
            continue
        sub = _name_component(ctx, p_atoms, attach_hint=p_attach, is_top=False,
                              emit_branch_stereo=emit_branch_stereo,
                              relative_ring_override=relative_ring_override)
        if sub is None:
            return None
        rendered = _render_as_substituent(sub, 2 if p_attach == ylidene_part else 1)
        if emit_branch_stereo and sub.spine_atom_to_locant:
            rel = (relative_ring_override.get(frozenset(sub.spine_atom_to_locant))
                   if relative_ring_override else None)
            block = (f"{rel}-" if rel is not None else
                     _branch_stereo_block(mol, sub.spine_atom_to_locant, attach_hint,
                                          p_attach, ctx.ring_ylidene))
            if block:
                rendered = block + rendered
        names.append((rendered, False))
        charged |= sub.charged
        internal |= sub.internal_atoms
    if ammonium or azanide:
        from .composer import _assemble_decorated_amino_prefix
        token = _assemble_decorated_amino_prefix(
            [(n, False) for n, _ in names], enclose=False, head="azaniumyl" if ammonium else "azanidyl")
        charged = charged | {attach_hint}
    elif ylidene_part is not None:
        cited = cite_organyl_in_composed_prefix(names[0][0])
        token = f"{cited}amino" if cited else None
    elif sym in MONONUCLEAR_HEAD:
        # a mononuclear parent hydride: its prefixes without locants, the second and
        # further enclosed: 'trimethylsilyl', 'dimethylphosphanyl'
        from .composer import _assemble_decorated_amino_prefix
        from ..rules.lambda_convention import LAMBDA
        token = _assemble_decorated_amino_prefix(
            [(n, False) for n, _ in names], enclose=False,
            head=(f"-{LAMBDA}{lam}-" if lam is not None else "") + MONONUCLEAR_HEAD[sym])
    elif sym == "N":
        token = None
        if len(names) == 1 and names[0][1] and root.GetTotalNumHs() == 1:
            # -NH-CO-R: the amido prefix, method (1) (the Blue Book
            # "Method (1) generates preferred IUPAC names"), from the verified acid
            from .substituent_naming import acyl_amido_prefix_from_branch
            try:
                token = acyl_amido_prefix_from_branch(
                    mol, attach_hint, parts[0][0], set(component), verify_acid=True)
            except Exception:  # noqa: BLE001 - a producer that raises is a decline
                token = None
        if not token:
            from .composer import _assemble_decorated_amino_prefix
            token = _assemble_decorated_amino_prefix(
                [(n, False) for n, _ in names], enclose=False, head="amino")
    else:
        nm, is_acyl = names[0]
        if sym == "O" and not is_acyl:
            token = alkoxy_prefix_from_substituent(nm)
        else:
            cited = cite_organyl_in_composed_prefix(nm)
            token = f"{cited}{CHALCOGEN_HEAD[sym]}" if cited else None
    if not token:
        return None
    return token, frozenset(charged), frozenset(internal)


def _hetero_group_leaf(ctx: _Ctx, component: FrozenSet[int], attach_hint: int,
                       emit_branch_stereo: bool = False, relative_ring_override=None,
                       late: bool = False):
    """``(token, charged, internal)`` for a branch that is an imino, hydrazinylidene,
    diazenyl, hydrazinyl, peroxy or azaniumylidene group, composed from its parts, or
    ``None`` (roadmap item 12a; ``hetero_group_prefixes`` holds the rules and their
    Blue Book citations). The parts are named by this floor's own recursion, their stereo
    blocks and charges carried as in ``_hetero_root_leaf``; the one internal double bond
    of a diazenyl group (N=N) is cited at the front of its prefix (
    the Blue Book). Declines when the attachment bond is a stereo double bond the
    host does not cite (a ring atom bearing the =N- group)."""
    from .hetero_group_prefixes import LATE_KINDS, compose_group, group_shape
    mol = ctx.mol
    outside = [nb.GetIdx() for nb in mol.GetAtomWithIdx(attach_hint).GetNeighbors()
               if nb.GetIdx() not in component and nb.GetAtomicNum() > 1]
    if len(outside) != 1:
        return None
    parent = outside[0]
    # a chain the book allows as an 'a' chain (four or more heterounits, C ends
    # the Blue Book) stays one: the group prefixes are for the chains it does not allow
    if len(component) > 3 and any(mol.GetAtomWithIdx(a).GetAtomicNum() != 6 for a in component):
        path = _pick_chain_path(ctx, component, attach_hint)
        if (path and any(mol.GetAtomWithIdx(a).GetAtomicNum() != 6 for a in path)
                and a_chain_licensed(mol, path)):
            return None
    try:
        shape = group_shape(mol, attach_hint, component, parent)
    except Exception:  # noqa: BLE001 - a leaf that raises is a decline
        return None
    if shape is None or (shape.kind in LATE_KINDS) != late:
        return None
    bond = mol.GetBondBetweenAtoms(attach_hint, parent)
    if bond.GetBondType() == Chem.BondType.DOUBLE and bond.GetStereo() != Chem.BondStereo.STEREONONE:
        from ..rules.stereochemistry import _is_true_exocyclic
        if not _is_true_exocyclic(mol, parent, attach_hint):
            return None
    if shape.charged and not all(
            any(s["atom_idx"] == a for s in ctx.cation_sites) for a in shape.charged):
        return None
    names, charged, internal = [], set(shape.charged), set(shape.internal)
    for part in shape.parts:
        sub = _name_component(ctx, part.atoms, attach_hint=part.attach, is_top=False,
                              emit_branch_stereo=emit_branch_stereo,
                              relative_ring_override=relative_ring_override)
        if sub is None:
            return None
        rendered = _render_as_substituent(sub, part.order)
        if emit_branch_stereo and sub.spine_atom_to_locant:
            rel = (relative_ring_override.get(frozenset(sub.spine_atom_to_locant))
                   if relative_ring_override else None)
            block = (f"{rel}-" if rel is not None else
                     _branch_stereo_block(mol, sub.spine_atom_to_locant, part.host,
                                          part.attach, ctx.ring_ylidene))
            if block:
                rendered = block + rendered
        if part.order == 2 and emit_branch_stereo:
            # the N=C bond of '[(1E)-R-ylidene]amino' or '2-[(1E)-R-ylidene]hydrazinyl' belongs
            # to neither spine. A ring atom as the ylidene end is cited by the part's own block
            # (``_branch_stereo_block``, method (b)); an acyclic one is left to its host, a leaf
            # here, so it is cited at the front of the ylidene prefix (
            # the Blue Book)
            b = mol.GetBondBetweenAtoms(part.host, part.attach)
            if b.GetStereo() != Chem.BondStereo.STEREONONE:
                from ..rules.stereochemistry import _is_true_exocyclic
                if _is_true_exocyclic(mol, part.host, part.attach):
                    ez = b.GetProp('_CIPCode') if b.HasProp('_CIPCode') else None
                    if ez not in ('E', 'Z'):
                        return None
                    loc = sub.attach_locant if sub.attach_locant is not None else 1
                    rendered = f"({loc}{ez})-" + rendered
        names.append(rendered)
        charged |= sub.charged
        internal |= sub.internal_atoms
    try:
        token = compose_group(shape, names)
    except Exception:  # noqa: BLE001 - a leaf that raises is a decline
        return None
    if not token:
        return None
    if shape.stereo_bond is not None and shape.kind == "diazenyl":
        n1, n2 = shape.stereo_bond
        b = mol.GetBondBetweenAtoms(n1, n2)
        if b.GetStereo() != Chem.BondStereo.STEREONONE:
            if not emit_branch_stereo:
                pass  # the constitution-only build; the stereo rebuild cites the block
            else:
                block = _stereo_prefix(mol, {n1: 1, n2: 2})
                if not block:
                    return None  # a geometry this prefix cannot cite: keep the 'a' chain
                from .prefix_derivation import carried
                token = carried(block + token, like=token)
    if shape.kind in ("azaniumylidene", "oxidaniumylidene", "oxidoazaniumyl",
                      "oxidoazaniumylidene"):
        from ..metrics.provenance import record_non_pin_fragment
        # (the Blue Book): the preferred prefix of =N(CH3)2(+) is 'N-methylmethan-
        # aminiumylidene'; the composed '(R2)azaniumylidene' and the oxide prefixes
        # ('dimethyl(oxido)azaniumyl', not marked PIN) are valid, never part of a PIN
        record_non_pin_fragment(token)
    return token, frozenset(charged), frozenset(internal)


def _retained_group_leaf(ctx: _Ctx, component: FrozenSet[int], attach_hint: int
                         ) -> Optional[str]:
    """Lane L2 (R1): 'benzyl' / 'benzylidene' / 'benzylidyne' / 'tert-butyl' for an
    unsubstituted group, with the bond order of its attachment (
    the Blue Book``book_prefixes.retained_group_prefix``)."""
    from .book_prefixes import retained_group_prefix
    mol = ctx.mol
    parents = [nb.GetIdx() for nb in mol.GetAtomWithIdx(attach_hint).GetNeighbors()
               if nb.GetIdx() not in component and nb.GetAtomicNum() > 1]
    if len(parents) != 1:
        return None
    order = {Chem.BondType.SINGLE: 1, Chem.BondType.DOUBLE: 2, Chem.BondType.TRIPLE: 3}.get(
        mol.GetBondBetweenAtoms(attach_hint, parents[0]).GetBondType())
    return retained_group_prefix(mol, component, attach_hint, order) if order else None


def _acyl_leaf(ctx: _Ctx, component: FrozenSet[int], attach_hint: int) -> Optional[str]:
    """The acyl-group prefix of a branch attached through its carbonyl carbon
    (``book_prefixes.acyl_group_prefix``), its parts named by this floor's own
    recursion, or ``None``. A charged or stereo-bearing branch is left to the generic
    path, so the floor's charge and stereo layers stay in charge of those."""
    mol = ctx.mol
    atom = mol.GetAtomWithIdx(attach_hint)
    if atom.GetSymbol() != "C" or atom.IsInRing():
        return None
    if any(mol.GetAtomWithIdx(a).GetFormalCharge() for a in component):
        return None
    if any(mol.GetAtomWithIdx(a).GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED
           for a in component) or any(
            b.GetStereo() != Chem.BondStereo.STEREONONE
            and b.GetBeginAtomIdx() in component and b.GetEndAtomIdx() in component
            for b in mol.GetBonds()):
        return None
    parents = [nb.GetIdx() for nb in atom.GetNeighbors() if nb.GetIdx() not in component]
    if len(parents) != 1:
        return None

    def part(atoms, root):
        sub = _name_component(ctx, frozenset(atoms), attach_hint=root, is_top=False)
        return _render_as_substituent(sub, 1) if sub is not None else None

    from .book_prefixes import acyl_group_prefix
    try:
        return acyl_group_prefix(mol, attach_hint, parents[0], component, part)
    except _BudgetExceeded:
        raise
    except Exception:  # noqa: BLE001 - a leaf shortcut must never break the floor
        return None


def _render_as_substituent(sub: _ComponentResult, bond_order: int) -> str:
    """Rewrite a component's parent name as a ``-yl``/``-ylidene``/``-ylidyne``
    substituent prefix, cited at ITS OWN attachment locant.

    Mechanical rule (uniform for chain, ring and polycyclic spines alike --
    always VALID, not always the shortest/PIN-preferred spelling): drop the
    trailing parent-hydride ``e`` and append ``-{locant}-yl`` (or
    ``-ylidene``/``-ylidyne`` for a double/triple exocyclic attachment).

    A ``_leaf_shortcut`` result (``is_prefix_ready``, e.g. ``carboxy``,
    ``hydroxy``, ``oxo``) is ALREADY a complete substituent prefix -- its
    bond order to the parent is already baked into which token was chosen
    (``hydroxy`` for a single-bonded leaf O, ``oxo`` for a double-bonded
    one) -- so it is returned unchanged rather than mechanically suffixed.
    """
    if sub.is_prefix_ready:
        return sub.name
    if sub.yl_names and bond_order in sub.yl_names:
        return sub.yl_names[bond_order]
    name = sub.name
    # "Retained substituent prefix names" / an UNBRANCHED
    # saturated all-carbon chain whose free valence is at position 1 and which
    # attaches by a single bond takes the retained short prefix (``methyl``,
    # ``ethyl``, ``propyl``, ``butyl``) or its systematically-elided extension
    # (``pentyl``, ``hexyl``, ...), with NO locant -- a ``-yl`` free valence at
    # C1 of an unbranched chain is unambiguous. The mechanical ``-{loc}-yl``
    # rewrite below is always VALID but over-spells these as ``methan-1-yl`` /
    # ``propan-1-yl``, which is not the PIN. Detected structurally: the parent
    # name IS the plain alkane of the covered carbon count (any branch,
    # heteroatom or unsaturation changes the name and is left to the mechanical
    # form), and the attachment is at spine locant 1.
    if bond_order == 1 and (sub.attach_locant is None or sub.attach_locant == 1):
        n = len(sub.covers)
        if n >= 1 and name == get_chain_name(n):
            return get_alkyl_name(n)
    stem = name[:-1] if name.endswith("e") else name
    if name.endswith("e]") and "-spirobi[" in name:
        stem = name[:-2] + "]"      # the final 'e' of the component is elided before a suffix
    suffix = {1: "yl", 2: "ylidene", 3: "ylidyne"}.get(bond_order, "yl")
    loc = sub.attach_locant if sub.attach_locant is not None else 1
    return f"{stem}-{loc}-{suffix}"


# ===========================================================================
# Branch discovery (the termination primitive)
# ===========================================================================

def _discover_branches(
    mol, spine_atoms: FrozenSet[int], component: FrozenSet[int],
) -> List[Tuple[int, int, int, FrozenSet[int]]]:
    """Every off-spine branch of *spine_atoms* within *component*.

    Returns ``(spine_atom, branch_root, bond_order, branch_component)``
    tuples. ``branch_component`` is computed by BFS bounded by a
    monotonically GROWING exclude set (starts at ``spine_atoms``, gains each
    branch as it is claimed) -- the shrinking-atom-set termination argument.
    """
    growing_exclude = set(spine_atoms)
    roots: List[Tuple[int, int, int]] = []
    seen_roots = set()
    for s in sorted(spine_atoms):
        for nb in mol.GetAtomWithIdx(s).GetNeighbors():
            j = nb.GetIdx()
            if nb.GetAtomicNum() <= 1:
                continue
            if j in growing_exclude or j not in component or j in seen_roots:
                continue
            seen_roots.add(j)
            bond = mol.GetBondBetweenAtoms(s, j)
            order = round(bond.GetBondTypeAsDouble())
            roots.append((s, j, order))

    out: List[Tuple[int, int, int, FrozenSet[int]]] = []
    for s, j, order in roots:
        if j in growing_exclude:
            continue  # claimed by an earlier branch's BFS already
        branch_component = _bfs_component(mol, j, frozenset(growing_exclude))
        growing_exclude |= branch_component
        out.append((s, j, order, branch_component))
    return out


def _bfs_component(mol, start: int, exclude: FrozenSet[int]) -> FrozenSet[int]:
    """Heavy-atom BFS from *start*, never crossing *exclude*."""
    seen = {start}
    stack = [start]
    while stack:
        cur = stack.pop()
        for nb in mol.GetAtomWithIdx(cur).GetNeighbors():
            j = nb.GetIdx()
            if nb.GetAtomicNum() <= 1 or j in exclude or j in seen:
                continue
            seen.add(j)
            stack.append(j)
    return frozenset(seen)


def _tree_neighbors(ctx: _Ctx, atom: int, component: FrozenSet[int]) -> List[int]:
    """:func:`_tree_neighbors_of`, memoized on ``ctx`` (``_Ctx.tree_neighbor_memo``)."""
    key = (atom, component, ctx.carbon_walk, ctx.chain_forms, ctx.ps_forms)
    hit = ctx.tree_neighbor_memo.get(key)
    if hit is None:
        hit = ctx.tree_neighbor_memo[key] = _tree_neighbors_of(ctx, atom, component)
    out, fired = hit
    if fired:
        ctx.fire('chain')
    return list(out)


def _tree_neighbors_of(ctx: _Ctx, atom: int, component: FrozenSet[int]) -> Tuple[Tuple[int, ...], bool]:
    """Neighbors of *atom* usable for CHAIN-spine walking: heavy, in
    *component*, NOT a ring atom (rings are branch ports, not chain
    continuations -- see module docstring on chain/ring composition), an
    element ON the skeletal ALLOW-LIST (M1: ``_is_skeletal_spine_element`` --
    carbon or a ``REPLACEMENT_TERMS``-spellable heteroatom; the primary gate,
    generalizing the terminal-halogen exclusion), and
    NOT the nitrogen of a nitro group (Task B2b, ``_is_nitro_root``): nitro
    is always resolved as a branch via the dedicated ``_nitro_shortcut``
    leaf, never mechanically threaded into a replacement-nomenclature chain
    as if its nitrogen were an ordinary standard-valence heteroatom -- doing
    so would silently drop the +1/-1 charge information a plain locanted
    "aza" carries no trace of (see module docstring's charge-scope
    paragraph).

    (composed-charge): likewise NOT a singly-charged TERMINAL atom (a
    degree-1 ``[O-]``/``[S-]``/``[NH3+]`` etc.). Such an atom is always resolved
    as a branch via ``_charged_leaf_shortcut`` (``oxido``/``sulfido``/
    ``azaniumyl``), which carries its charge -- threading it into the chain
    skeleton as a plain ``oxa``/``aza`` atom would silently drop that charge,
    exactly like the nitro case. A degree-1 atom is always a chain ENDPOINT, so
    excluding it only shortens the spine by that terminus; it never severs the
    backbone (an internal, non-terminal charge stays threadable and is handled
    by ``_resolve_spine_charge``).

    NOABSTAIN class 3: likewise NOT a phosphinate P (``-PH(=O)[O-]``,
    ``_is_phosphinate_oxide_root``) -- see ``_phosphinate_oxide_leaf_shortcut``
    for why this group must be resolved as a branch (the ``phosphanyl``
    substituent form) rather than woven into the replacement-nomenclature
    chain as a skeletal ``phospha`` atom (measured: even WITH the correct
    lambda citation, OPSIN does not validate that shape)."""
    out = []
    fired = False           # the 'chain' spelling fired (a nitrile carbon left to the 'cyano' branch)
    for nb in ctx.mol.GetAtomWithIdx(atom).GetNeighbors():
        j = nb.GetIdx()
        if j not in component:
            continue
        key = (atom, j, ctx.carbon_walk, ctx.chain_forms, ctx.ps_forms, ctx.azanidyl_forms, j in ctx.lambda_atoms)
        step = ctx.spine_step_memo.get(key)
        if step is None:
            step = ctx.spine_step_memo[key] = _spine_step(ctx, atom, nb)
        if step[0]:
            out.append(j)
        fired = fired or step[1]
    return tuple(out), fired


def _spine_step(ctx: _Ctx, atom: int, nb) -> Tuple[bool, bool]:
    """Whether the chain spine may step from *atom* to its neighbour *nb* (see :func:`_tree_neighbors_of`), and
    whether the 'chain' spelling fired. Reads only the two atoms and the flags in the caller's key, not the component,
    so one answer serves every component (speed audit 2026-11-24, lever K4)."""
    j = nb.GetIdx()
    if nb.GetAtomicNum() <= 1:
        return False, False
    if ctx.ring_system_of.get(j) is not None:
        return False, False
    if ctx.carbon_walk and nb.GetAtomicNum() != 6:
        return False, False  # roadmap N5c: a substitutive spine is a carbon chain
    if nb.GetAtomicNum() == 6 and nb.GetDegree() == 1 and j in ctx.lambda_atoms:
        return False, False  # a carbon end that is a radical centre is the branch 'λ2-methyl', not a chain atom:
        #            the chain spine cites no lambda on a carbon atom
    if not _is_skeletal_spine_element(ctx.mol, j):
        return False, False  # ALLOW-LIST (M1): only carbon + a REPLACEMENT_TERMS-
        #            spellable heteroatom MAY thread the chain spine. Every
        #            other element (halogen, metal, noble gas, Al/Ga/In/Tl,
        #            an exotic-valence centre, ...) is COUNTED in the chain
        #            length but SILENTLY SKIPPED by _build_hetero_prefix
        #            (phantom carbon + dropped atom -> wrong constitution:
        #            CHF2 -> "1-fluoroethan-1-yl", commit d3590326 for the
        #            halogen instance). Sent instead to _discover_branches ->
        #            _leaf_shortcut (a monovalent halogen renders fluoro/
        #            chloro/bromo/iodo; an unspellable element fails closed).
        #            Generalizes the terminal-halogen exclusion to the whole
        #            non-skeletal class -- see _SKELETAL_SPINE_ELEMENTS.
    if _is_nitro_root(ctx.mol, j):
        return False, False
    if _is_azide_root(ctx.mol, j):
        return False, False  # M2: azide N_alpha is always the ``azido`` branch leaf,
        #            never threaded into the chain (its +1/-1 internal
        #            charge carries no trace as a plain ``aza`` -- nitro
        #            case, generalised). Ring path already branches it.
    if _is_diazo_root(ctx.mol, j):
        return False, False  # M2: diazo N_beta likewise -- always the ``diazo`` leaf.
    if _is_diazonium_root(ctx.mol, j):
        return False, False  # the diazonium N is always the ``diazonio`` leaf (its charge is genuine)
    if _is_isocyano_root(ctx.mol, j):
        return False, False  # M2 inc3: the isocyanide N (R-[N+]#[C-]) is always the
        #            ``isocyano`` branch leaf, never threaded into the chain
        #            (its N+ would drop the internal charge as a plain aza).
    if _is_nitrooxy_root(ctx.mol, j):
        return False, False  # M2 inc2: the ester O of a nitrate ester -O-NO2 is always
        #            the anchor of the ``nitrooxy`` branch leaf (which carries
        #            the whole -O-N(+)(=O)[O-] group + its internal charges),
        #            never threaded into the chain as a plain skeletal ``oxa``
        #            (which would strand the nitro N+/O- as an unconsumed
        #            internal charge -> void -- the nitro case, generalised).
    if _is_phosphinate_oxide_root(ctx.mol, j):
        return False, False
    if ctx.azanidyl_forms and _is_azanide_root(ctx, j):
        return False, False  # an anionic nitrogen roots an 'azanidyl' prefix, never a chain atom
    if ctx.chain_forms and _is_cyano_root(ctx.mol, j):
        return False, True  # roadmap item 12a: a nitrile carbon is the anchor of the 'cyano'
        # prefix (the Blue Book), never a chain member
        #            with its nitrogen threaded as '1-azamethan-1-ylidyne'
    if ctx.ps_forms and _is_oxoacid_group_root(ctx.mol, j):
        return False, False  # a P/S oxoacid group (and its O/NH linker) is always
        #            a branch prefix (phosphono, sulfooxy, ...), never skeletal 'a' atoms
    if _charged_leaf_shortcut(ctx.mol, frozenset({j}), atom, ctx.azanidyl_forms) is not None:
        return False, False  # terminal charged atom a charged-leaf owns -> branch, not
        #            spine (a carbanion / heteroatom-hydride anion this leaf
        #            does NOT own stays threadable -> skeletal -ide/-uide)
    return True, False


# ===========================================================================
# Ring-system selection
# ===========================================================================

def _select_spine(ctx: _Ctx, component: FrozenSet[int], attach_hint: Optional[int], is_top: bool,
                  poly: FrozenSet[int]):
    """The spine of ``component`` as ``_name_ring_spine`` / ``_chain_spine_from_path`` return it, or ``None``.
    A call with ``poly`` (the monovalent radical centres of ``ctx.poly_radical_atoms``, top level only) takes
    as its parent the one that holds them all (``_poly_radical_host``), and voids when the spine does not."""
    if not poly:
        ring_here = _ring_system_for_component(ctx, component, attach_hint, is_top)
        if ring_here is not None:
            return _name_ring_spine(ctx, component, ring_here, attach_hint)
        return _name_chain_spine(ctx, component, attach_hint)
    host = _poly_radical_host(ctx, component)
    if host is None:
        return None
    if host[0] == "ring":
        spine = _name_ring_spine(ctx, component, host[1], None)
    else:
        spine = _chain_spine_from_path(ctx, component, None, host[1])
    return spine if spine is not None and poly <= frozenset(spine[0]) else None


#: the atom whose free valence a polyradical name cites first, set by the unit of an assembly of parent radicals
#: (``assembly/radical_assembly.py``): in a multiplicative name the first locant of a divalent group is the one
#: bonded to the group cited before it ('piperidine-4,1-diyl')
_FIRST_VALENCE: contextvars.ContextVar = contextvars.ContextVar("orthonym_polyradical_first_valence", default=None)


#: set by the assembly of parent radicals (``assembly/radical_assembly.py``) while it names a group with free valences:
#: a single ring that carries them is spelled by its book name ('benzene-1,2-diyl', 'piperidine-4,1-diyl'), numbered
#: with the free valences as a set, where every other call keeps the mechanical spelling of the ring
_BOOK_RING_FREE_VALENCES: contextvars.ContextVar = contextvars.ContextVar(
    "orthonym_book_ring_free_valences", default=False)


def _ring_free_valences(ctx: "_Ctx", ring_atoms) -> Tuple[int, ...]:
    """The atoms of ``ring_atoms`` that hold a free valence of the polyradical parent, when the book spelling of a ring
    with free valences is asked for (``_BOOK_RING_FREE_VALENCES``); else ()."""
    if not _BOOK_RING_FREE_VALENCES.get():
        return ()
    return tuple(sorted(a for a in ring_atoms if a in ctx.poly_radical_atoms))


def _polyradical_name(parent_name: str, centres: FrozenSet[int], atom_to_locant: Dict[int, object]) -> str:
    """``parent_name`` with the free valences of ``centres`` cited as "Multiple radical centers
    (polyradicals)" (the Blue Book) cites them: the multiplied suffix 'yl' after the parent hydride
    name with locants ('ethane-1,2-diyl'); the final 'e' stays before the consonant of the multiplier."""
    locants = sorted((atom_to_locant[a] for a in centres), key=_locant_sort_key)
    first = _FIRST_VALENCE.get()
    if first in centres and atom_to_locant[first] in locants:   # the valence of ``first`` is cited first
        locants.remove(atom_to_locant[first])
        locants.insert(0, atom_to_locant[first])
    return f"{parent_name}-{render_locants(_locant_display(loc) for loc in locants)}-{multiplying_prefix(len(locants))}yl"


def _poly_radical_host(ctx: _Ctx, component: FrozenSet[int]):
    """The parent that carries every monovalent radical centre of ``ctx.poly_radical_atoms`` (
    the Blue Book): ``("ring", ring system atoms)`` when one ring system holds them all,
    ``("chain", path)`` when none is in a ring and they lie on one acyclic path, whose ends are the two
    outermost centres and whose atoms are all skeletal; ``None`` otherwise (a centre in a ring and one
    outside it, centres in two ring systems, centres on no one path)."""
    mol = ctx.mol
    centres = ctx.poly_radical_atoms
    holders = [atoms for atoms in ctx.ring_systems if centres <= atoms and atoms <= component]
    if holders:
        return "ring", min(holders, key=lambda atoms: min(ctx.canon_rank[a] for a in atoms))
    if any(ctx.ring_system_of.get(a) is not None for a in centres):
        return None
    ordered = sorted(centres, key=lambda a: ctx.canon_rank[a])
    ends = max(((len(Chem.GetShortestPath(mol, a, b)), a, b) for a in ordered for b in ordered if a != b))
    path = list(Chem.GetShortestPath(mol, ends[1], ends[2]))
    if (not centres <= set(path) or not set(path) <= component
            or any(mol.GetAtomWithIdx(a).IsInRing() or not _is_skeletal_spine_element(mol, a) for a in path)):
        return None
    rev = list(reversed(path))
    if _chain_score(ctx, rev, component) < _chain_score(ctx, path, component):
        path = rev
    return "chain", path


def _ring_system_for_component(
    ctx: _Ctx, component: FrozenSet[int], attach_hint: Optional[int], is_top: bool,
) -> Optional[FrozenSet[int]]:
    """Which (if any) ring system in *component* is this call's parent spine.

    Top level: ring beats chain whenever ANY ring atoms are present
    (conventional seniority simplification) -- the LARGEST ring system in
    the component, ties broken by lowest minimum atom index.
    Branch: a ring is the spine ONLY when the branch's own attachment atom
    IS a ring atom (substituent numbering starts at the free
    valence) -- otherwise the branch is a chain and any ring further inside
    is itself a deeper branch, discovered recursively.
    """
    candidates = []
    if is_top:
        seen = set()
        for a in component:
            idx = ctx.ring_system_of.get(a)
            if idx is not None and idx not in seen:
                seen.add(idx)
                sys_atoms = ctx.ring_systems[idx]
                if sys_atoms <= component:
                    candidates.append(sys_atoms)
        if not candidates:
            return None
        candidates.sort(key=lambda s: (-len(s), min(ctx.canon_rank[a] for a in s)))
        return candidates[0]
    else:
        if attach_hint is None:
            return None
        idx = ctx.ring_system_of.get(attach_hint)
        if idx is None:
            return None
        sys_atoms = ctx.ring_systems[idx]
        if not (sys_atoms <= component):
            return None
        return sys_atoms


# ===========================================================================
# Ring spine construction (monocyclic own-built + polycyclic reuse)
# ===========================================================================

def _locant_sort_key(loc) -> Tuple[int, int, str]:
    """Total order over a locant that may be a plain int, a display string
    (``"5'"``, ``"4a"``, ``"8a'"``), or a ``rules.spiro._Locant`` tuple
    ``(5, "'")`` / ``(``"8a"``, "'")``.

    Sort is ``(prime_rank, number, letter)``: all unprimed locants precede all
    single-primed, which precede double-primed; within a prime rank by number;
    and within a number a bare position precedes its lettered ring-FUSION
    positions (``4 < 4a < 5``). This is the ordering / OPSIN
    expect for a spiro locant set, and it lets the SAME ``sorted(...)`` in
    ``_name_component`` handle both the ordinary int-locant spines and the
    mixed-spiro-fused string-locant leaf.

    ⚠ M4-L2 admits a fused component's LETTERED fusion locants (``4a``/``8a``)
    into the combined map, so the key MUST be letter-aware: the old
    ``(prime_rank, number)`` form collided ``8a`` with ``8'`` (both rank 1) and
    raised ``ValueError`` on ``("8a", "'")`` (``int("8a")``) -- a wrong
    substituent citation order the full-InChIKey offer gate cannot see, plus a
    crash that fell through to abstain (a review review #17).
    """
    def _split(base: str) -> Tuple[int, str]:
        # split a bare position string ("8" / "8a" / "12b") into (number, letter)
        i = 0
        while i < len(base) and base[i].isdigit():
            i += 1
        num = int(base[:i]) if i else 0
        return num, base[i:]
    if isinstance(loc, tuple):
        base, prime = loc[0], loc[1]
        num, letter = _split(str(base))
        return (len(prime), num, letter)
    if isinstance(loc, str):
        stripped = loc.rstrip("'")
        nprime = len(loc) - len(stripped)     # trailing primes = the suffix length
        num, letter = _split(stripped)
        return (nprime, num, letter)
    return (0, int(loc), "")


def _locant_display(loc) -> str:
    """Render a locant (int / primed string / ``_Locant`` tuple) as the token
    that goes into the name: ``5`` -> ``"5"``, ``(5, "'")`` -> ``"5'"``,
    ``"5'"`` -> ``"5'"``."""
    if isinstance(loc, tuple):
        from ..rules.spiro import _prime_token
        return _prime_token(loc[0], loc[1])
    return str(loc)


def _mixed_spiro_fused_leaf(
    ctx: _Ctx, ring_atoms: FrozenSet[int], attach_hint: Optional[int],
) -> Optional[Tuple[FrozenSet[int], str, Dict[int, object], Optional[int]]]:
    """Best-effort FLOOR wiring of ``rules.spiro.name_mixed_spiro_fused`` as a
    ring-leaf parent (Task C, the reverted-L2 fall-through, re-anchored).

    A spiro atom that joins a FUSED ring component (indane / chromene /
    indoline / cyclopenta[b]pyridine ...) to a second ring is a
    ``mixed-spiro-fused`` system: it is neither a von-Baeyer cage
    (``analyze_cage_universal`` voids) nor a plain von-Baeyer spiro
    (``analyze_spiro_universal`` would kekulise the aromatic component into a
    polyene that OPSIN reads as a different constitution).
    ``name_mixed_spiro_fused`` builds the separable name
    (``spiro[<fused-comp>-x,y'-<comp2>]``) and returns a combined
    atom->locant map whose SECOND-cited component carries primed locants as a
    ``_Locant`` tuple ``(n, "'")``.

    We render each such tuple to its display string (``"5'"``) HERE, via
    ``_prime_token`` -- the L2 defect was leaking the raw ``(1, "'")`` tuple
    into ``format_substituent_prefix``. Downstream sorting is prime-aware
    (``_locant_sort_key``).

    Fail-closed: returns None (fall through to the von-Baeyer spiro floor)
    unless the named spiro CORE is exactly this component's ring system, so a
    molecule with a second, unrelated ring system is never mis-attributed.
    Every emission is still offer-RT-gated by the caller (0-wrong).
    """
    from ..rules.spiro import (
        _name_general_monospiro_fused,
        _name_linear_polyspiro_fused,
        _name_masked_spiro,
        name_mixed_spiro_fused,
    )
    fvb = ctx.force_vonbaeyer_spiro
    # ``restrict_atoms`` = THIS ring system: a molecule can hold several DISJOINT
    # spiro cores (two chain-bridged spiro-hydantoins, a spiro core plus a
    # spiro-substituent), and each ring system is named independently by the
    # per-ring-system recursion. Without this the namers saw the WHOLE molecule's
    # spiro atoms (>1) and voided every disjoint core as "multi-spiro".
    restrict = set(ring_atoms)
    try:
        # allow_vonbaeyer_component: the FLOOR additionally degrades a
        # spiro-of-bicyclic (the (c)-aliphatic bucket) to the separable
        # ``spiro[bicyclo[...]-x,y'-<comp2>]`` covering name. PIN path is
        # untouched (name_mixed_spiro_fused default keeps the flag off).
        # ``force_vonbaeyer`` (retry path): name a fused spiro component as its
        # faithful von-Baeyer polyene instead of the systematic fusion name, so
        # a molecule whose systematic name failed the offer RT gate (wrong /
        # unparseable fusion descriptor) still ships a 0-wrong covering name.
        res = name_mixed_spiro_fused(
            ctx.mol, allow_vonbaeyer_component=True,
            force_vonbaeyer_component=fvb, restrict_atoms=restrict)
        if res is None:
            # both-sides-fused fallback: a monospiro whose BOTH sides are
            # fused/bridged systems (name_mixed_spiro_fused requires one side to
            # be a single ring). Names each side independently and joins the
            # separable form. Floor-only; offer-RT-gated.
            res = _name_general_monospiro_fused(
                ctx.mol, allow_vonbaeyer=True, force_vonbaeyer=fvb,
                restrict_atoms=restrict)
        if res is None:
            # linear polyspiro fallback: dispiro/trispiro chain of fused/ring
            # components (the polyspiro (c)-bucket). Floor-only; offer-RT-gated.
            res = _name_linear_polyspiro_fused(
                ctx.mol, allow_vonbaeyer=True, force_vonbaeyer=fvb,
                restrict_atoms=restrict)
        if res is None:
            # M4 L1a: MASKED-SPIRO fallback -- a monospiro whose spiro atom is
            # ALSO a von-Baeyer bridgehead, so it sits in >=3 SSSR rings and
            # ``get_spiro_atoms`` (exactly-2 membership) misses it: every namer
            # above declines and ``analyze_cage_universal`` builds a whole-system
            # cage descriptor that the von-Baeyer audit correctly REJECTS (it is
            # spiro, not a cage). ``_name_masked_spiro`` detects the true spiro
            # cut-vertex, splits at it and assembles the separable
            # ``spiro[<sideA>-x,y'-<sideB>]`` covering name. Floor-only;
            # offer-RT-gated (a wrong descriptor voids -> abstain, 0-wrong).
            res = _name_masked_spiro(
                ctx.mol, allow_vonbaeyer=True, force_vonbaeyer=fvb,
                restrict_atoms=restrict)
    except Exception:
        return None
    return _spiro_leaf_result(res, ring_atoms, attach_hint)


def _spiro_leaf_result(res, ring_atoms: FrozenSet[int], attach_hint: Optional[int]):
    """The ring-leaf tuple of a component-name spiro result ``res`` of ``rules.spiro`` (``(name,
    core_ring_atoms, combined_locants, _)``), or None unless it names exactly ``ring_atoms``."""
    if res is None:
        return None
    name, core_ring_atoms, combined_locants, _subs = res
    # The spiro CORE named must be exactly the ring system we were asked to
    # spine (spiro-grouped ring system == fused component + side ring). If the
    # molecule carries another spiro/fused system, decline and let the caller's
    # von-Baeyer floor (or a deeper branch) handle this one.
    if set(core_ring_atoms) != set(ring_atoms):
        return None
    # Render the combined map to display-string locants (primes resolved).
    atom_to_locant: Dict[int, object] = {
        a: _locant_display(loc) for a, loc in combined_locants.items()
    }
    attach_locant = (
        atom_to_locant.get(attach_hint) if attach_hint is not None else None
    )
    return frozenset(core_ring_atoms), name, atom_to_locant, attach_locant


def _polyspiro_component_leaf(ctx: _Ctx, ring_atoms: FrozenSet[int], attach_hint: Optional[int]):
    """(the Blue Book) component-name POLYspiro as the LAST ring-leaf offer of the
    floor: an unbranched polyspiro chain with a polycyclic component, substituted
    (``spiro_polyspiro``: the bare chain and its numbering). Asked only when no other
    producer names the ring system, so a name another producer builds is never replaced (UN lane C)."""
    from ..rules.spiro import name_unbranched_polyspiro_different
    try:
        res = name_unbranched_polyspiro_different(
            ctx.mol, allow_substituents=True, restrict_atoms=set(ring_atoms))
    except Exception:
        return None
    return _spiro_leaf_result(res, ring_atoms, attach_hint)


def _ring_spine_hetero_prefix(mol, ring_order, atom_to_locant, ring_atoms, ring_halogens,
                              lambda_atoms: Optional[Dict[int, int]] = None) -> Optional[str]:
    """The 'a' prefix of a monocyclic ring spine under ``atom_to_locant``, or ``None`` when an atom has no morpheme.
    A ring with a halogen goes through the one total builder of the von Baeyer and spiro names, the ring halogen
    and every other heteroatom, whose ``unexpressed`` is the refusal of a skeletal atom no morpheme spells (and of
    a halogen ion that is not the simple iodonium or iodanuide centre)."""
    if not ring_halogens:
        return _build_hetero_prefix(mol, ring_order, atom_to_locant, lambda_atoms)
    from ..rules.ring_replacement import build_replacement_prefix
    repl = build_replacement_prefix(mol, atom_to_locant, set(ring_atoms))
    return None if repl.unexpressed or repl.preselected_only else repl.prefix


def _name_ring_spine(
    ctx: _Ctx, component: FrozenSet[int], ring_atoms: FrozenSet[int],
    attach_hint: Optional[int],
) -> Optional[Tuple[FrozenSet[int], str, Dict[int, int], Optional[int]]]:
    mol = ctx.mol
    ri = mol.GetRingInfo()
    sssr_here = [set(r) for r in ri.AtomRings() if set(r) <= ring_atoms]
    if len(sssr_here) >= 2:
        # NOABSTAIN: this module is the unconditional best-effort FLOOR
        # (reachable only on the `general_fallback` path -- t4_coverage.py's
        # comment at its call site: "PIN is untouched"), so a fused/mancude
        # aromatic ring system (a charged flavonoid/isoflavone phenolate, a
        # protonated purine, or any plain aromatic bicycle no other producer
        # hosted) must degrade to the kekulized von-Baeyer polyene form
        # (`allow_mancude=True`, the SAME opt-in `_universal_cage_substituent_
        # name` already uses in `ring_substituents.py`) rather than refuse --
        # refusing here means the whole enclosing candidate silently abstains
        # instead of shipping an uglier, non-PIN, but round-trip-verified
        # name. Never reached at PIN tier, so PIN's own (correct) refusal for
        # a mancude cage is untouched.
        #
        # Task C: a spiro atom joining a FUSED ring component to a second ring
        # (indane / chromene / indoline / cyclopenta[b]pyridine spiro-...) is a
        # mixed-spiro-fused system that neither ``analyze_cage_universal`` nor
        # ``analyze_spiro_universal`` names correctly -- the former voids, the
        # latter kekulises the aromatic component into a polyene of a DIFFERENT
        # constitution. Offer the separable name FIRST; it is
        # offer-RT-gated by the caller, so a wrong-constitution fusion name is
        # voided rather than shipped. Only when it declines do we fall through
        # to the von-Baeyer spiro floor below (the (c)-bucket covering name).
        mixed = _mixed_spiro_fused_leaf(ctx, ring_atoms, attach_hint)
        if mixed is not None:
            return mixed
        # Roadmap N5b: a fusable system by its fusion name before the von Baeyer
        # polyene (the Blue Book).
        fused = _book_fused_spine(ctx, component, ring_atoms, attach_hint)
        if fused is not None:
            return fused
        # ``component`` is the group being named: the cage's neighbour outside it is the parent
        # its free valence is bonded to, not a prefix to rank at (f) and (g).
        cage = analyze_cage_universal(mol, cage_atoms=set(ring_atoms),
                                      allow_mancude=True, substituent_atoms=set(component))
        if cage is None:
            # Spiro ring systems are not von-Baeyer cages, so
            # ``analyze_cage_universal`` voids on them -- yet a spiro ring is a
            # perfectly nameable branch parent (``analyze_spiro_universal``
            # already produces its descriptor, hetero prefix and numbering for
            # ~74% of the spiro abstention residual). Without this fall-through
            # the unconditional core VOIDED on every spiro-ring branch (measured
            # 2026-08-30: spiro[2.3]hexane -> None), silently abstaining the
            # whole enclosing best-effort candidate. ``analyze_spiro_universal``
            # returns the SAME field shape as the cage (descriptor / total_atoms
            # / unsaturation / hetero_prefix / cage_atoms / atom_to_locant), so
            # the shared emission tail below is unchanged. ``free_valence_atoms``
            # biases the spiro numbering to give the attachment the lowest
            # locant (substituent use). best-effort FLOOR only (never
            # reached at PIN tier), so PIN's own spiro producers are untouched.
            fv = [attach_hint] if attach_hint is not None else None
            cage = analyze_spiro_universal(
                mol, cage_atoms=set(ring_atoms), allow_mancude=True,
                free_valence_atoms=fv)
        if cage is None:
            return _polyspiro_component_leaf(ctx, ring_atoms, attach_hint)
        parent_block = _build_parent_with_unsaturation(
            cage.total_atoms, cage.unsaturation, fg_suffix=None)
        core = cage.hetero_prefix + cage.descriptor + parent_block
        atom_to_locant = dict(cage.atom_to_locant)
        spine = frozenset(cage.cage_atoms)
        attach_locant = atom_to_locant.get(attach_hint) if attach_hint is not None else None
        return spine, core, atom_to_locant, attach_locant

    # Monocyclic: build our own minimal cyclo/'a'-replacement name.
    if len(sssr_here) != 1:
        return None  # defensive: a ring system with 0 SSSR rings inside it
    book = _book_ring_spine(ctx, component, ring_atoms, attach_hint)
    if book is not None:
        return book
    ring_tuple = next((r for r in ri.AtomRings() if set(r) == ring_atoms), None)
    if ring_tuple is None:
        return None
    # ALLOW-LIST (M1), ring-builder side: this monocyclic namer spells its ring
    # heteroatoms through the SAME ``_build_hetero_prefix`` the chain spine uses,
    # which SILENTLY SKIPS any element not in REPLACEMENT_TERMS -> a non-skeletal
    # ring atom (a halogen ring / λ-halane such as iodinane ``I1CCCCC1``, a
    # metallacycle, ...) would be rendered as a phantom CARBOcycle, a wrong
    # constitution. Fail CLOSED (void -> abstain) instead, symmetric to the
    # chain walker/builder guards -- such a ring is unnameable by this floor
    # anyway (no 'ioda'/metal morpheme), so voiding only converts a
    # phantom-carbon name into a clean abstention, never loses a correct name.
    # An admitted ring halogen (iodine, ``lambda_convention.FUSED_RING_LAMBDA_HALOGENS``) is spelled
    # by ``ring_replacement.build_replacement_prefix`` below -- its 'ioda' morpheme, its lambda and
    # its charge-free ring name are that module's, ``REPLACEMENT_TERMS`` has none -- so it is no
    # phantom carbon. A halogen the table does not admit still voids here.
    from ..rules.lambda_convention import FUSED_RING_LAMBDA_HALOGENS
    ring_halogens = any(mol.GetAtomWithIdx(a).GetSymbol() in FUSED_RING_LAMBDA_HALOGENS
                        for a in ring_tuple)
    if any(not _is_skeletal_spine_element(mol, a)
           and mol.GetAtomWithIdx(a).GetSymbol() not in FUSED_RING_LAMBDA_HALOGENS
           for a in ring_tuple):
        return None
    n = len(ring_tuple)
    base = list(ring_tuple)

    def candidates_for(start_first: Optional[int]):
        cands = []
        starts = range(n) if start_first is None else [
            i for i in range(n) if base[i] == start_first
        ]
        for start in starts:
            rotated = base[start:] + base[:start]
            cands.append(rotated)
            cands.append([rotated[0]] + list(reversed(rotated[1:])))
        return cands

    # (the Blue Book): "In rings modified by skeletal replacement ('a') nomenclature, low
    # locants are assigned first to heteroatoms and then to unsaturated sites"; the free valence of a
    # substituent group comes after the heteroatoms ((d)). A ring with a ring halogen is numbered
    # so; the other rings keep the numbering from the attachment atom (the spelling of the mechanical forms the
    # paper pins``test_prefix_order_fallback``), the same departure from open for them.
    if attach_hint is not None and not ring_halogens:
        cands = candidates_for(attach_hint)
    else:
        cands = candidates_for(None)
    if not cands:
        return None

    # Fix a performance pass, finding 3: scoring every candidate is O(len(cands) * n) --
    # for the free-numbering (``attach_hint is None``) case ``len(cands) ==
    # 2n``, so this is O(n^2) work that happened AFTER the one up-front
    # ``ctx.budget.charge(len(component))`` at call entry, i.e. budget-blind.
    # Measured: 1.4s @ n=501 -> 87.5s @ n=4001 (clean quadratic), ~550s
    # projected at n=9999 -- a LEGAL input that would otherwise return a name
    # but stall for minutes first. Charge the actual O(len(cands)*n) work
    # before doing it, so a large monocycle trips the SAME budget a large
    # chain or a deep branch structure would, instead of being exempt from it.
    ctx.budget.charge(len(cands) * n)

    def score(order):
        hetero = sorted(i + 1 for i, a in enumerate(order)
                        if mol.GetAtomWithIdx(a).GetAtomicNum() != 6)
        unsat = []
        for i in range(n):
            a, b = order[i], order[(i + 1) % n]
            bond = mol.GetBondBetweenAtoms(a, b)
            if bond is None:
                continue
            bt = round(bond.GetBondTypeAsDouble())
            if bt >= 2:
                unsat.append(i + 1)
        # Fix a performance pass, finding 4: a substituent-locant tier (mirroring
        # ``_chain_score``) -- without it, a plain (or symmetrically
        # decorated) carbocycle ties on (hetero, unsat) for EVERY rotation,
        # and ``min()`` silently falls back to iteration order, which tracks
        # the RDKit ring-tuple order, which tracks INPUT ATOM NUMBERING (e.g.
        # chlorocyclohexane emitted "5-chlorocyclohexane" from one input
        # numbering and "1-chlorocyclohexane" from another -- both RT-valid,
        # neither deterministic, and not even lowest-locant).
        branch_locants = []
        for i, a in enumerate(order):
            for nb in mol.GetAtomWithIdx(a).GetNeighbors():
                j = nb.GetIdx()
                if (nb.GetAtomicNum() > 1 and j in component
                        and j not in ring_atoms):
                    branch_locants.append(i + 1)
        branch_locants.sort()
        # Final tie-break: canonical rank of the candidate's OWN atom
        # sequence, invariant to input atom numbering -- resolves any
        # remaining tie (a genuinely symmetric ring) the SAME way regardless
        # of how the input SMILES happened to number its atoms.
        canon_tie = tuple(ctx.canon_rank[a] for a in order)
        attach_locant_key = order.index(attach_hint) + 1 if attach_hint is not None else 0
        # NUMBERING (the Blue Book) (c): the free valences of a polyradical parent come before
        # unsaturation
        valences = sorted(i + 1 for i, a in enumerate(order) if a in ctx.poly_radical_atoms)
        return (hetero, attach_locant_key, valences, unsat, branch_locants, canon_tie)

    best = min(cands, key=score)
    atom_to_locant = {a: i + 1 for i, a in enumerate(best)}

    double_bonds, triple_bonds = [], []
    for i in range(n):
        a, b = best[i], best[(i + 1) % n]
        bond = mol.GetBondBetweenAtoms(a, b)
        if bond is None:
            continue
        bt = round(bond.GetBondTypeAsDouble())
        if bt == 2:
            double_bonds.append(i + 1)
        elif bt == 3:
            triple_bonds.append(i + 1)
    unsaturation = {"double_bonds": double_bonds, "triple_bonds": triple_bonds}

    hetero_prefix = _ring_spine_hetero_prefix(mol, best, atom_to_locant, ring_atoms, ring_halogens, ctx.lambda_atoms)
    if hetero_prefix is None:
        return None
    parent_block = _build_parent_with_unsaturation(n, unsaturation, fg_suffix=None)
    core = hetero_prefix + "cyclo" + parent_block

    attach_locant = atom_to_locant.get(attach_hint) if attach_hint is not None else None
    return frozenset(ring_atoms), core, atom_to_locant, attach_locant


# ===========================================================================
# Chain spine construction (acyclic; own tree-diameter / rooted walk)
# ===========================================================================

def _cite_prefixes(prefix_entries, prefix_entry_atoms, front):
    """``(parts, joined)``: the prefixes of one level in order, as ``(alphanumerical key, text,
    atoms)`` and as the joined text. ``front`` (``_prefix_order_fallback`` only, top level): the index
    of the prefix to cite first, the others keeping their order."""
    prefix_parts = []
    for name, locs in prefix_entries.items():
        # Prime-aware sort: a mixed-spiro-fused leaf hands us display-string
        # locants (``"5'"``) whose natural order is (prime_rank, number), not
        # lexicographic; ordinary int locants sort identically under this key.
        locs = sorted(locs, key=_locant_sort_key)
        prefix_parts.append((alpha_sort_key(name),
                              format_substituent_prefix(name, locs, len(locs)),
                              tuple(sorted(prefix_entry_atoms[name]))))
    prefix_parts.sort(key=lambda t: t[0])
    if front is not None and 0 < front < len(prefix_parts):
        prefix_parts.insert(0, prefix_parts.pop(front))
    return prefix_parts, "-".join(p for _k, p, _a in prefix_parts)


def _renumber_ring_by_cited_first(ctx: _Ctx, component: FrozenSet[int], ring_atoms,
                                  attach_hint: Optional[int], form, prefix_entry_atoms):
    """The monocycle form of the ring numbered again with its prefixes named:
    (the Blue Book, section "NUMBERING") "lowest locants for the substituent
    cited first as a prefix in the name" decides between numberings that every earlier criterion
    leaves equal ('3,4-dimethyl-5-(propan-2-yl)-4H-1,2,4-triazole', not '4,5-dimethyl-3-(propan-2-yl)').
    The names exist only after the branches are named, so the ring is asked again with them. None
    when the ring is not a single-ring form, or the numbering does not change."""
    from ..rules.monocycle_forms import MonocycleForm, branch_carriers, monocycle_form
    if (not isinstance(form, MonocycleForm) or ctx.aromatic_mol in (None, False)
            or len(prefix_entry_atoms) < 2):
        return None
    view = ctx.aromatic_mol
    ring = sorted(ring_atoms)
    carriers = branch_carriers(view, ring, attach_hint, within=component)
    carried = sorted(a for atoms in prefix_entry_atoms.values() for a in atoms)
    if carried != sorted(carriers):
        return None            # a prefix the carriers do not count the same way: keep the numbering
    atoms, names = [], []
    for name, entry_atoms in prefix_entry_atoms.items():
        for a in entry_atoms:
            atoms.append(a)
            names.append(name)
    again = monocycle_form(view, ring, attach_hint, atoms, allow_cation=True, branch_names=names,
                           free_valences=_ring_free_valences(ctx, ring))
    if again is None or again.numbering == form.numbering or again.parent != form.parent:
        return None
    return again


def _book_fused_spine(ctx: _Ctx, component: FrozenSet[int], ring_atoms: FrozenSet[int],
                      attach_hint: Optional[int]):
    """Roadmap N5b: a fusable ring system of the floor spelled by its fusion name
    (``rules.fused_forms.fused_system_form``: '1,2,3,4-tetrahydronaphthalene',
    '1H-indole', '4H-1-benzopyran' with an 'oxo' prefix; the Blue Book,
    ), numbered for this component's branches. Returns the spine
    5-tuple ``(atoms, parent, atom->locant, attach locant, form)`` -- the shape of
    ``_book_ring_spine``, so ``_book_spelling`` renders the prefix -- or ``None``
    (the von Baeyer spelling below stays the floor's answer). The fusion atoms keep
    their lettered locants, which ``_locant_sort_key`` orders."""
    if not ctx.book_forms:
        return None
    from ..rules.fused_forms import fused_system_form
    from ..rules.monocycle_forms import aromatic_view, branch_carriers
    if ctx.aromatic_mol is None:
        ctx.aromatic_mol = aromatic_view(ctx.mol) or False
    view = ctx.aromatic_mol
    if view is False:
        return None
    ring = sorted(ring_atoms)
    try:
        form = fused_system_form(view, ring, attach_hint,
                                 branch_carriers(view, ring, attach_hint, within=component),
                                 printed_parents=True)
    except Exception:  # noqa: BLE001 - a producer that raises is a decline
        return None
    if form is None:
        return None
    attach_locant = form.numbering.get(attach_hint) if attach_hint is not None else None
    ctx.fire("other")
    return frozenset(ring_atoms), form.parent, dict(form.numbering), attach_locant, form


def _book_ring_spine(ctx: _Ctx, component: FrozenSet[int], ring_atoms: FrozenSet[int],
                     attach_hint: Optional[int]):
    """Roadmap N5d: a single ring of the floor spelled by its book name -- 'benzene' /
    'phenyl' (the Blue Book), a cycloalkane, or a
    retained / Hantzsch-Widman heteromonocycle --
    numbered by ``rules.monocycle_forms`` for this component's branches. Returns the
    spine 5-tuple ``(atoms, parent, atom->locant, attach locant, form)`` or ``None``
    (the 'a'-replacement spelling below stays the floor's answer)."""
    if not ctx.ring_forms:
        return None
    from ..rules.monocycle_forms import aromatic_view, branch_carriers, monocycle_form
    if ctx.aromatic_mol is None:
        ctx.aromatic_mol = aromatic_view(ctx.mol) or False
    view = ctx.aromatic_mol
    if view is False:
        return None
    ring = sorted(ring_atoms)
    form = monocycle_form(view, ring, attach_hint,
                          branch_carriers(view, ring, attach_hint, within=component),
                          allow_cation=True, free_valences=_ring_free_valences(ctx, ring))
    if form is None:
        return None
    if any(view.GetAtomWithIdx(a).GetFormalCharge() for a in ring):
        # the form spells the neutral parent; the 'ium' suffix and the 'oxido' prefix of
        # a charged ring are added by ``_name_component`` from these two resolvers, so
        # the form stands only when one of them expresses every charge of the ring
        # ('pyridin-1-ium'; 'oxido' on the nitrogen)
        needs, text, _ids = _resolve_spine_charge(ctx, dict(form.numbering))
        oxide, _oids = _resolve_internal_oxide_suffix(ctx, dict(form.numbering))
        if not ((needs and text is not None) or oxide is not None):
            return None
    attach_locant = form.numbering.get(attach_hint) if attach_hint is not None else None
    ctx.fire("ring")
    return frozenset(ring_atoms), form.parent, dict(form.numbering), attach_locant, form


def _name_chain_spine(
    ctx: _Ctx, component: FrozenSet[int], attach_hint: Optional[int],
) -> Optional[Tuple[FrozenSet[int], str, Dict[int, int], Optional[int]]]:
    mol = ctx.mol
    path = _pick_chain_path(ctx, component, attach_hint)
    # Roadmap N5c: / -- an 'a' chain only when
    # the book allows it; otherwise the spine is the carbon chain and each heteroatom
    # roots a substituent prefix (``_hetero_root_leaf``: 'methoxy', '(R)amino', ...).
    if (ctx.book_forms and path and not a_chain_licensed(mol, path)
            and hetero_roots_composable(mol, path, group_leaves=ctx.chain_forms,
                                        lambda_atoms=ctx.lambda_atoms)
            and (attach_hint is None or mol.GetAtomWithIdx(attach_hint).GetAtomicNum() == 6)
            and any(mol.GetAtomWithIdx(a).GetAtomicNum() == 6 for a in component)):
        ctx.carbon_walk = True
        try:
            carbon_path = _pick_chain_path(ctx, component, attach_hint)
        finally:
            ctx.carbon_walk = False
        if carbon_path and all(mol.GetAtomWithIdx(a).GetAtomicNum() == 6
                               for a in carbon_path):
            path = carbon_path
            ctx.fire("other")
    return _chain_spine_from_path(ctx, component, attach_hint, path)


def _pick_chain_path(ctx: _Ctx, component: FrozenSet[int],
                     attach_hint: Optional[int]) -> Optional[List[int]]:
    """The chain spine's atom path (the walk ``_tree_neighbors`` allows)."""
    mol = ctx.mol
    if attach_hint is not None:
        path = _farthest_path_from(ctx, attach_hint, component)
        if ctx.book_forms:
            path = _longest_chain_through(ctx, attach_hint, component, path)
    else:
        # Two-BFS tree-diameter technique: BFS from an arbitrary atom finds
        # one end (u) of a longest path; BFS from u finds the other end and,
        # via parent pointers, the path itself. The seed atom is chosen by
        # CANONICAL rank (fix a performance pass, finding 4), not raw atom index, so the
        # SAME molecule from a differently-numbered SMILES starts from the
        # same graph-invariant seed.
        # Seed the diameter from the LARGEST spine-walkable piece, not from a
        # global canonical-rank minimum. The walkable graph is a forest once the
        # off-spine leaf roots (nitro/azide/diazo/isocyanide/nitrooxy/phosphinate)
        # are held off-spine, and an internal-charge leaf can STRAND a skeletal
        # carbon in its own singleton piece -- e.g. the carbon of an isocyanide
        # ``R-[N+]#[C-]`` whose only neighbour is the off-spine isocyanide N.
        # Seeding there would pick that carbon as a degenerate 1-atom "methane"
        # parent and thread the REAL chain (R) in as a charge-dropping azachain
        # branch (measured: butyl isocyanide -> ``1-(1-azapentan-1-ylidyne)methane``,
        # which voids). Choosing the senior (largest) piece makes R the parent and
        # the small group falls out as its proper branch leaf. No-op when the
        # walkable graph is connected -- the overwhelmingly common case.
        eligible = component - _offspine_leaf_atoms(mol, component,
                                                       cyano=ctx.chain_forms, ps=ctx.ps_forms)
        if not eligible:
            eligible = component  # degenerate: whole graph is a leaf group
        pieces = _walkable_pieces(ctx, eligible, component)
        main = max(pieces,
                   key=lambda p: (len(p), -min(ctx.canon_rank[a] for a in p)))
        seed = min(main, key=lambda a: ctx.canon_rank[a])
        u = _farthest_from(ctx, seed, component)
        path = _farthest_path_from(ctx, u, component)
        # Free choice of numbering direction: lowest locants to heteroatoms,
        # then unsaturation, then (simplified) substituent attachment
        # points, then a canonical-rank tie-break -- an all-carbon saturated
        # chain ties on the first two, so without the third tier a branch
        # could be numbered from the wrong end (e.g. 2-methylbutane emitted
        # as "3-methylbutane"), and without the final tie-break a fully
        # symmetric tie could still resolve by raw atom index (numbering-
        # dependent, non-deterministic across equivalent SMILES).
        rev = list(reversed(path))
        if _chain_score(ctx, rev, component) < _chain_score(ctx, path, component):
            path = rev
    return path


def _longest_chain_through(ctx: _Ctx, start: int, component: FrozenSet[int],
                           path_from_start: List[int]) -> List[int]:
    """The chain of a substituent group whose free valence is on ``start``, an atom that does not end
    the longest chain: "Names for simple substituent groups other than those described in
    are formed according to method (2) of " (the Blue Book), the free valence
    taking a locant of the chain ('propan-2-yl (preferred prefix)', not '1-methylethyl'; the
    section is "GENERAL METHODOLOGY FOR NAMING SUBSTITUENT GROUPS"). The chain is the
    longest through ``start``: its two longest arms, numbered so that the free valence (with the
    other suffix-like sites, as ``_chain_score`` orders them) and then the heteroatoms, the multiple
    bonds and the branches take the lowest locants. ``path_from_start`` (the longest chain that
    ENDS at ``start``) is the answer when ``start`` has one arm only (the alkyl groups).

    A chain ends on carbon or on P, As, Sb, Bi, Si, Ge, Sn, Pb, B, Al, Ga, In, Tl (
    ), so an arm that would end on O, S or N (a carbonyl oxygen, an imine nitrogen) is cut back
    to its last such atom; and the chain of ``path_from_start`` is kept when it is licensed ('a'
    chains:) and the longer one is not."""
    mol = ctx.mol
    arms = []
    for nb in _tree_neighbors(ctx, start, component):
        arm = _farthest_path_from(ctx, nb, component, avoid=frozenset((start,)))
        while arm and mol.GetAtomWithIdx(arm[-1]).GetSymbol() not in A_CHAIN_ENDS:
            arm = arm[:-1]
        if arm:
            arms.append(arm)
    if len(arms) < 2:
        return path_from_start
    arms.sort(key=lambda a: (-len(a), ctx.canon_rank[a[-1]], ctx.canon_rank[a[0]]))
    forward = list(reversed(arms[1])) + [start] + arms[0]
    through = min((forward, list(reversed(forward))),
                  key=lambda p: _chain_score(ctx, p, component, free_valence=start))
    if a_chain_licensed(mol, path_from_start) and not a_chain_licensed(mol, through):
        return path_from_start
    return through


def _dinuclear_carbon_parent(n: int, unsaturation: Dict) -> Optional[str]:
    """'ethene' / 'ethyne' for a skeleton of two carbon atoms with its one multiple bond, else None:
    (the Blue Book), the bond takes no locant; the decision is
    ``composition_primitives.bond_locant_omitted_on_dinuclear_chain``. The caller has checked that
    no replacement ('a') prefix follows, so the count is a count of carbon atoms."""
    from ..data.chain_names import get_chain_prefix
    from .composition_primitives import bond_locant_omitted_on_dinuclear_chain
    double, triple = unsaturation.get("double_bonds", []), unsaturation.get("triple_bonds", [])
    stem = get_chain_prefix(n)
    if not bond_locant_omitted_on_dinuclear_chain(stem, double, triple):
        return None
    return stem + ("ene" if double else "yne")


def _chain_spine_from_path(ctx: _Ctx, component: FrozenSet[int],
                           attach_hint: Optional[int], path):
    mol = ctx.mol
    if not path:
        return None
    # ALLOW-LIST (M1), builder side: a chain spine may be built ONLY from
    # skeletal elements (carbon + a REPLACEMENT_TERMS-spellable heteroatom).
    # ``_tree_neighbors`` already keeps a non-skeletal atom from being THREADED
    # into a multi-atom spine, but a non-skeletal atom can still arrive here as
    # the FORCED ROOT of a size-1 (or root-only) branch component -- e.g. a
    # ``C=I`` iodine ylidene, whose double-bonded I matches no ``_LEAF_DOUBLE``
    # leaf and so falls through to here. Building a 1-atom "chain" from it would
    # SILENTLY DROP the atom in ``_build_hetero_prefix`` (I not in
    # REPLACEMENT_TERMS) and render a PHANTOM ``methane`` -- a wrong
    # constitution. Fail CLOSED instead (void -> abstain), so the whole
    # non-skeletal class fails closed uniformly rather than a leaf-shortcut
    # subset failing closed and the ylidene/exotic-valence tail leaking a
    # phantom carbon. A legitimate chain path is all-skeletal, so this never
    # fires on a real name.
    if any(not _is_skeletal_spine_element(mol, a) for a in path):
        return None
    n = len(path)
    atom_to_locant = {a: i + 1 for i, a in enumerate(path)}

    double_bonds, triple_bonds = [], []
    for i in range(n - 1):
        bond = mol.GetBondBetweenAtoms(path[i], path[i + 1])
        if bond is None:
            continue
        bt = round(bond.GetBondTypeAsDouble())
        if bt == 2:
            double_bonds.append(i + 1)
        elif bt == 3:
            triple_bonds.append(i + 1)
    unsaturation = {"double_bonds": double_bonds, "triple_bonds": triple_bonds}

    hetero_prefix = _build_hetero_prefix(mol, path, atom_to_locant, ctx.lambda_atoms)
    parent_block = _build_parent_with_unsaturation(n, unsaturation, fg_suffix=None)
    if not hetero_prefix:
        parent_block = _dinuclear_carbon_parent(n, unsaturation) or parent_block
    core = hetero_prefix + parent_block
    if hetero_prefix and not a_chain_licensed(mol, path):
        # (the Blue Book),: an 'a' chain the book does
        # not allow is valid but never part of a PIN (see terminal_fragment)
        from ..data.chain_names import get_chain_prefix
        from ..metrics.provenance import record_non_pin_fragment
        record_non_pin_fragment(f"{hetero_prefix}{get_chain_prefix(n)}")

    attach_locant = atom_to_locant.get(attach_hint) if attach_hint is not None else None
    return frozenset(path), core, atom_to_locant, attach_locant


def _chain_score(ctx: _Ctx, order: List[int], component: Optional[FrozenSet[int]] = None,
                 free_valence: Optional[int] = None):
    mol = ctx.mol
    hetero = [i + 1 for i, a in enumerate(order)
              if mol.GetAtomWithIdx(a).GetAtomicNum() != 6]
    # NUMBERING (the Blue Book), criterion (c) "principal characteristic groups and
    # free valences (suffixes)": a cumulative ionic suffix ('-ylium', '-ium', '-ide',
    #) is decided before unsaturation (e) and the detachable prefixes (f)
    ionic_atoms = {s['atom_idx'] for s in ctx.cation_sites + ctx.anion_sites} | ctx.poly_radical_atoms
    if free_valence is not None:
        ionic_atoms = ionic_atoms | {free_valence}    # the free valence is a suffix of the same criterion (c)
    ionic = [i + 1 for i, a in enumerate(order) if a in ionic_atoms]
    unsat = []
    for i in range(len(order) - 1):
        bond = mol.GetBondBetweenAtoms(order[i], order[i + 1])
        if bond is not None and round(bond.GetBondTypeAsDouble()) >= 2:
            unsat.append(i + 1)
    branch_locants: List[int] = []
    if component is not None:
        spine_set = set(order)
        for i, a in enumerate(order):
            for nb in mol.GetAtomWithIdx(a).GetNeighbors():
                j = nb.GetIdx()
                if nb.GetAtomicNum() > 1 and j in component and j not in spine_set:
                    branch_locants.append(i + 1)
        branch_locants.sort()
    # Fix a performance pass, finding 4: final canonical-rank tie-break -- resolves a
    # fully symmetric remaining tie the SAME way regardless of input atom
    # numbering (never falls back to raw atom index / iteration order).
    canon_tie = tuple(ctx.canon_rank[a] for a in order)
    return (hetero, ionic, unsat, branch_locants, canon_tie)


def _is_offspine_root(mol, j: int, cyano: bool = False, ps: bool = False) -> bool:
    """True if atom *j* is the anchor of an internal-charge / semipolar leaf
    group that is ALWAYS resolved as an off-spine branch (nitro / azide / diazo /
    isocyanide / nitrate-ester / phosphinate). Such an atom is never a chain-spine
    member, so ``_walkable_pieces`` treats it as a piece BOUNDARY -- it does not
    expand a spine-walk through it (mirroring ``_tree_neighbors`` keeping these
    off-spine, but applied to the SOURCE so a piece cannot leak across one)."""
    return (_is_nitro_root(mol, j) or _is_azide_root(mol, j)
            or _is_diazo_root(mol, j) or _is_diazonium_root(mol, j) or _is_isocyano_root(mol, j)
            or _is_nitrooxy_root(mol, j) or _is_phosphinate_oxide_root(mol, j)
            or (cyano and _is_cyano_root(mol, j))
            or (ps and _is_oxoacid_group_root(mol, j)))


def _is_cyano_root(mol, j: int) -> bool:
    """True if atom *j* is the carbon of a nitrile group R-C#N: a neutral, non-ring,
    unlabelled carbon with exactly two heavy neighbours, one of them a neutral terminal
    nitrogen bonded by a triple bond. The group is the 'cyano' prefix when another group
    has priority for citation as the principal characteristic group, which is always so
    in this floor (the Blue Book: "the -CN group is designated by the
    preferred prefix 'cyano'")."""
    atom = mol.GetAtomWithIdx(j)
    if (atom.GetSymbol() != "C" or atom.GetFormalCharge() or atom.GetIsotope()
            or atom.GetNumRadicalElectrons() or atom.IsInRing()):
        return False
    heavy = [nb for nb in atom.GetNeighbors() if nb.GetAtomicNum() > 1]
    if len(heavy) != 2:
        return False
    for nb in heavy:
        if (nb.GetSymbol() == "N" and nb.GetDegree() == 1 and not nb.GetFormalCharge()
                and not nb.GetIsotope() and not nb.GetNumRadicalElectrons()
                and mol.GetBondBetweenAtoms(j, nb.GetIdx()).GetBondType()
                == Chem.BondType.TRIPLE):
            other = next(x for x in heavy if x.GetIdx() != nb.GetIdx())
            # cyano on a carbon of its own (a hetero atom there is a cyanate or a
            # thiocyanate, a second nitrile carbon is cyanogen: neither is 'cyano')
            return (other.GetSymbol() == "C"
                    and not any(m.GetSymbol() == "N" and m.GetDegree() == 1
                                and mol.GetBondBetweenAtoms(other.GetIdx(), m.GetIdx())
                                .GetBondType() == Chem.BondType.TRIPLE
                                for m in other.GetNeighbors()))
    return False


def _offspine_leaf_atoms(mol, component: FrozenSet[int],
                         cyano: bool = False, ps: bool = False) -> FrozenSet[int]:
    """Every atom in *component* that belongs to an internal-charge / semipolar
    leaf group (nitro / azide / diazo / isocyanide / nitrate-ester / phosphinate)
    -- i.e. that will be claimed WHOLE by a branch leaf and must therefore never
    be a chain-spine member OR a spine seed. The isocyanide is the sharp case: its
    terminal CARBON is a skeletal atom stranded off the excluded isocyanide N, so
    without this exclusion it could seed a degenerate 1-atom parent (see
    ``_name_chain_spine``); the nitrate ester's own N/O likewise form a spurious
    2-atom piece larger than a one-carbon parent."""
    leaf: set = set()
    for j in component:
        atoms = None
        if _is_azide_root(mol, j):
            atoms = _azide_nitrogens(mol, j)
        elif _is_diazo_root(mol, j):
            atoms = _diazo_nitrogens(mol, j)
        elif _is_diazonium_root(mol, j):
            atoms = _diazonium_nitrogens(mol, j)[0]
        elif _is_isocyano_root(mol, j):
            atoms = _isocyanide_atoms(mol, j)
        elif _is_nitrooxy_root(mol, j):
            atoms = _nitrooxy_atoms(mol, j)
        elif _is_nitro_root(mol, j):
            atoms = frozenset({j} | {n.GetIdx() for n in mol.GetAtomWithIdx(j).GetNeighbors()
                                     if n.GetSymbol() == "O"})
        elif _is_phosphinate_oxide_root(mol, j):
            atoms = frozenset({j} | {n.GetIdx() for n in mol.GetAtomWithIdx(j).GetNeighbors()
                                     if n.GetSymbol() == "O"})
        elif ps and _is_oxoacid_group_root(mol, j):
            atoms = frozenset({j})
        elif cyano and _is_cyano_root(mol, j):
            atoms = frozenset({j} | {n.GetIdx() for n in mol.GetAtomWithIdx(j).GetNeighbors()
                                     if n.GetSymbol() == "N" and n.GetDegree() == 1})
        if atoms:
            leaf |= set(atoms)
    return frozenset(leaf & component)


def _walkable_pieces(ctx: _Ctx, eligible: FrozenSet[int],
                     component: FrozenSet[int]) -> List[set]:
    """Partition the spine-eligible atoms *eligible* into spine-walkable connected
    pieces. Two atoms are in the same piece iff a chain-spine walk
    (``_tree_neighbors``, over the full *component*) connects them through
    eligible atoms only, without crossing an off-spine leaf root
    (``_is_offspine_root``). Deterministic (canonical-rank visit order). Returns
    one piece for a connected walkable graph (the common case), so the caller's
    seed choice is unchanged there."""
    seen: set = set()
    pieces: List[set] = []
    for a in sorted(eligible, key=lambda x: ctx.canon_rank[x]):
        if a in seen:
            continue
        piece: set = set()
        stack = [a]
        while stack:
            x = stack.pop()
            if x in seen:
                continue
            seen.add(x)
            piece.add(x)
            if _is_offspine_root(ctx.mol, x, cyano=ctx.chain_forms, ps=ctx.ps_forms):
                continue  # boundary: never continue a spine THROUGH this atom
            for nb in _tree_neighbors(ctx, x, component):
                if nb in eligible and nb not in seen:
                    stack.append(nb)
        pieces.append(piece)
    return pieces


def _farthest_from(ctx: _Ctx, start: int, component: FrozenSet[int]) -> int:
    """BFS from *start* over chain-tree neighbors; returns the farthest atom
    reached (ties broken by CANONICAL rank -- fix a performance pass, finding 4 -- never
    raw atom index, so the result is invariant to input atom numbering)."""
    dist = {start: 0}
    order_seen = [start]
    stack = [start]
    while stack:
        cur = stack.pop(0)
        for nb in _tree_neighbors(ctx, cur, component):
            if nb not in dist:
                dist[nb] = dist[cur] + 1
                order_seen.append(nb)
                stack.append(nb)
    maxd = max(dist.values())
    best = min((a for a in order_seen if dist[a] == maxd), key=lambda a: ctx.canon_rank[a])
    return best


def _farthest_path_from(ctx: _Ctx, start: int, component: FrozenSet[int],
                        avoid: FrozenSet[int] = frozenset()) -> List[int]:
    """The longest chain-tree path STARTING at *start* (forced root -- this
    is how a branch's attachment atom always becomes its own locant 1), never
    through an atom of *avoid* (the other arms of ``_longest_chain_through``)."""
    parent: Dict[int, Optional[int]] = {start: None}
    dist = {start: 0}
    order_seen = [start]
    stack = [start]
    while stack:
        cur = stack.pop(0)
        for nb in _tree_neighbors(ctx, cur, component):
            if nb not in dist and nb not in avoid:
                dist[nb] = dist[cur] + 1
                parent[nb] = cur
                order_seen.append(nb)
                stack.append(nb)
    maxd = max(dist.values())
    far = min((a for a in order_seen if dist[a] == maxd), key=lambda a: ctx.canon_rank[a])
    path = []
    cur = far
    while cur is not None:
        path.append(cur)
        cur = parent[cur]
    path.reverse()
    return path


# ===========================================================================
# Skeletal ('a') replacement prefix (citation order)
# ===========================================================================

def _build_hetero_prefix(mol, spine_order: List[int], atom_to_locant: Dict[int, int],
                         lambda_atoms: Optional[Dict[int, int]] = None) -> str:
    # NOTE (NOABSTAIN class 3): a lambda-convention citation was tried
    # here first (a skeletal P/S atom whose actual bonding number exceeds
    # its standard one, e.g. a phosphinate's P or a sulfonic-acid-in-chain
    # S). REVERTED: measured regressions on multiple ALREADY-CORRECT,
    # OPSIN-verified existing names that carry such an atom WITHOUT a lambda
    # citation (e.g. "...2-oxo-1,3-dioxa-2-thiahepta-1,5-diene" for a
    # sulfonic-acid chain, "...3-phosphaoctan-7-ium-1-yl..." for an
    # ammonium-ester phosphate chain) -- OPSIN already round-trips those
    # correctly WITHOUT lambda via its own valence-filling on the SUFFIX/
    # charge-suffix-adjacent atom, so adding one only changed working
    # spelling for no gain. The actual class-3 fix is
    # ``_phosphinate_oxide_leaf_shortcut`` + ``_is_phosphinate_oxide_root``,
    # which divert the ONE shape that genuinely needed different handling
    # (a phosphinate P) OUT of this chain-threading path entirely before it
    # ever reaches here -- so this function stays as it was for every atom but a radical centre.
    # A skeletal atom that is a divalent or trivalent radical centre cites its bonding number after its
    # locant (the Blue Book; the form is that of "Homogeneous acyclic parent
    # hydrides other than hydrocarbons and boron hydrides", the Blue Book, '2,5λ4,8,11-tetrathiadodecane
    # (PIN)',: the symbol follows the locant, an atom of standard valence cites none)``lambda_atoms``
    # is ``_Ctx.lambda_atoms`` and an atom it does not list is cited as it always was.
    from ..rules.lambda_convention import format_lambda_token
    by_element: Dict[str, List[Tuple[int, Optional[int]]]] = {}
    for a in spine_order:
        sym = mol.GetAtomWithIdx(a).GetSymbol()
        if sym in REPLACEMENT_TERMS:
            by_element.setdefault(sym, []).append(
                (atom_to_locant[a], lambda_atoms.get(a) if lambda_atoms else None))
    if not by_element:
        return ""
    elements = sorted(by_element, key=lambda e: _A_CITATION_INDEX_SAFE(e))
    parts = []
    for el in elements:
        entries = sorted(by_element[el], key=lambda e: e[0])
        term = REPLACEMENT_TERMS[el]
        count = len(entries)
        mult = multiplying_prefix(count) if count > 1 else ""
        locant_str = render_locants(format_lambda_token(loc, lam) for loc, lam in entries)
        parts.append(f"{locant_str}-{mult}{term}")
    return "-".join(parts)


def _A_CITATION_INDEX_SAFE(el: str) -> int:
    try:
        return _A_CITATION_ORDER.index(el)
    except ValueError:
        return len(_A_CITATION_ORDER)


# ===========================================================================
# Direct functional-group / leaf shortcuts (branches only)
# ===========================================================================

_LEAF_SINGLE = {
    "F": "fluoro", "Cl": "chloro", "Br": "bromo", "I": "iodo",
    "O": "hydroxy", "N": "amino", "S": "sulfanyl",
    "Se": "selanyl", "Te": "tellanyl",
    "P": "phosphanyl", "As": "arsanyl", "Sb": "stibanyl", "Bi": "bismuthanyl",
    "Si": "silyl", "Ge": "germyl", "Sn": "stannyl", "Pb": "plumbyl", "B": "boranyl",
}
_LEAF_DOUBLE = {
    "O": "oxo", "S": "sulfanylidene", "Se": "selanylidene", "Te": "tellanylidene",
    "N": "imino",
}


# M2: leaf tokens whose atoms carry a internal / semipolar formal
# charge that the leaf itself spells (so ``get_ion_sites`` strips those atoms and
# they never reach the genuine-ion charge machinery). ``_name_component`` records
# such a leaf's atoms in ``_ComponentResult.internal_atoms`` so the top-level and
# prefix-path raw-formal-charge void guards know the charge IS accounted for. Each
# token is produced by exactly one shortcut and covers exactly that group's
# internally-charged atoms -- see the membership check in ``_name_component``.
_INTERNAL_CHARGE_LEAF_TOKENS = frozenset(
    {"nitro", "azido", "diazo", "nitrooxy", "isocyano", "oxido"})


#: The substituent prefix of the mononuclear parent hydride of an element that has a divalent or trivalent
#: radical centre ("Mononuclear and acyclic parent hydrides", the Blue Book: 'boranyl',
#: 'silyl', 'azanyl', 'methyl'), which the lambda convention cites with the bonding number of the
#: centre: 'λ1-boranyl'.
_LAMBDA_LEAF_STEM = {
    "B": "boranyl", "C": "methyl", "N": "azanyl", "Si": "silyl", "Ge": "germyl", "Sn": "stannyl",
    "Pb": "plumbyl", "P": "phosphanyl", "As": "arsanyl", "Sb": "stibanyl",
}


def _leaf_shortcut(mol, component: FrozenSet[int], attach_hint: int,
                   lambda_atoms: Optional[Dict[int, int]] = None):
    """A handful of common small groups named directly rather than via the
    generic chain/replacement machinery. Returns ``(token, atom_ids)`` or
    ``None`` (fall through to generic construction). ``lambda_atoms`` is ``_Ctx.lambda_atoms``: a
    one-atom group whose atom is a divalent or trivalent radical centre cites its bonding number
    (``rules.lambda_convention.radical_lambda_bonding_number``): 'λ1-boranyl'."""
    # Task B2b: nitro is checked FIRST, before the generic charge guard just
    # below -- its charges are INTERNAL (excluded from
    # ``perception.ions.get_ion_sites``'s genuine-ion-site perception), so
    # this is the standard neutral-molecule nitro group's own Lewis
    # structure, not a "genuine ionic centre" the charge-suffix machinery
    # needs to see.
    nitro = _nitro_shortcut(mol, component, attach_hint)
    if nitro is not None:
        return nitro

    # M2: the other internal centres this module can spell as a TERMINAL
    # substituent leaf -- azide (``azido``) and diazo (``diazo``). Like nitro,
    # their charges are internal (get_ion_sites strips them), so they are
    # checked HERE, before the generic charge guard below, and their atoms are
    # tracked as ``internal_atoms`` (via ``_INTERNAL_CHARGE_LEAF_TOKENS``).
    azide = _azide_shortcut(mol, component, attach_hint)
    if azide is not None:
        return azide
    diazo = _diazo_shortcut(mol, component, attach_hint)
    if diazo is not None:
        return diazo
    # M2 inc2: the nitrate ester ``-O-[N+](=O)[O-]`` (preselected
    # ``nitrooxy``; its N+/O- are internal charges get_ion_sites strips).
    # Attached via the ester O, exactly the four ester-O/N/=O/O- atoms.
    nitrooxy = _nitrooxy_shortcut(mol, component, attach_hint)
    if nitrooxy is not None:
        return nitrooxy
    # M2 inc3: the isocyanide ``R-[N+]#[C-]`` (``isocyano``; R-N=C has
    # no uncharged depiction, so its C-/N+ are internal -- reclassified as
    # such in ``perception.ions`` so ``get_ion_sites`` strips them here).
    isocyano = _isocyano_shortcut(mol, component, attach_hint)
    if isocyano is not None:
        return isocyano
    # M2 inc4: the anionic oxygen of a semipolar oxide (aromatic /
    # amine N-oxide, phosphine oxide, sulfoxide) -- a lone terminal ``[O-]``
    # single-bonded to an ``N+``/``P+``/``S+`` -- rendered as the ``oxido``
    # prefix (its INTERNAL charge, paired with the cation's ``-ium`` suffix the
    # spine appends; NOT the genuine-anion ``oxido`` of _charged_leaf_shortcut,
    # which routes a charge-carrying alkoxide/carboxylate via a different path).
    semipolar_oxido = _semipolar_oxido_shortcut(mol, component, attach_hint)
    if semipolar_oxido is not None:
        return semipolar_oxido

    # Task B2b: a GENUINELY charged atom anywhere in this branch (nitro,
    # just checked, is the only exception) must NEVER take one of the
    # NEUTRAL shortcuts below -- none of them checks formal charge, so a
    # lone O- would otherwise be mis-named "hydroxy" (a different, neutral
    # constitution; wrong molecular formula and net charge). Bail to generic
    # spine construction instead, where a charged atom is always forced onto
    # SOME level's own spine and handled by ``_resolve_spine_charge``.
    if any(mol.GetAtomWithIdx(a).GetFormalCharge() != 0 for a in component):
        return None

    atom = mol.GetAtomWithIdx(attach_hint)
    others = [n.GetIdx() for n in atom.GetNeighbors()
              if n.GetIdx() in component and n.GetAtomicNum() > 1]

    # Single heavy atom leaf: F/Cl/Br/I/-OH/=O/-NH2/=NH/-SH/=S/... .
    # Disambiguate single vs. double attachment from the ACTUAL bond order to
    # the (excluded) outside parent atom -- never guessed from H count, which
    # would misclassify monovalent halogens (0 implicit H, always a single
    # bond).
    if len(component) == 1 and not others:
        outside = [n.GetIdx() for n in atom.GetNeighbors() if n.GetIdx() not in component]
        sym = atom.GetSymbol()
        if len(outside) == 1:
            bond = mol.GetBondBetweenAtoms(attach_hint, outside[0])
            order = round(bond.GetBondTypeAsDouble()) if bond is not None else 1
            lam = lambda_atoms.get(attach_hint) if lambda_atoms else None
            if lam is not None:
                from ..rules.lambda_convention import LAMBDA
                stem = _LAMBDA_LEAF_STEM.get(sym)
                if order == 1 and stem is not None:
                    return f"{LAMBDA}{lam}-{stem}", frozenset(component)
                if order == 2 and stem is not None:   # '=[Si]': the group 'λ2-silylidene'
                    return f"{LAMBDA}{lam}-{stem[:-2]}ylidene", frozenset(component)
                return None
            if order == 1 and sym in _LEAF_SINGLE:
                return _LEAF_SINGLE[sym], frozenset(component)
            if order == 2 and sym in _LEAF_DOUBLE:
                return _LEAF_DOUBLE[sym], frozenset(component)
        return None

    # cyano: C bonded only to a terminal triple-bonded N.
    if len(component) == 2 and attach_hint in component:
        other = next((a for a in component if a != attach_hint), None)
        if (other is not None and atom.GetSymbol() == "C"
                and mol.GetAtomWithIdx(other).GetSymbol() == "N"):
            bond = mol.GetBondBetweenAtoms(attach_hint, other)
            if bond is not None and round(bond.GetBondTypeAsDouble()) == 3:
                other_others = [n.GetIdx() for n in
                               mol.GetAtomWithIdx(other).GetNeighbors()
                               if n.GetIdx() in component]
                if other_others == [attach_hint]:
                    return "cyano", frozenset(component)

    # carboxy: C(=O)(OH) attached via the carbon, exactly 3 atoms.
    if len(component) == 3 and atom.GetSymbol() == "C" and len(others) == 2:
        o_atoms = [o for o in others if mol.GetAtomWithIdx(o).GetSymbol() == "O"]
        if len(o_atoms) == 2:
            kinds = []
            ok = True
            for o in o_atoms:
                o_atom = mol.GetAtomWithIdx(o)
                o_nbrs = [n.GetIdx() for n in o_atom.GetNeighbors() if n.GetIdx() in component]
                if o_nbrs != [attach_hint]:
                    ok = False
                    break
                bond = mol.GetBondBetweenAtoms(attach_hint, o)
                bt = round(bond.GetBondTypeAsDouble())
                kinds.append((bt, o_atom.GetTotalNumHs()))
            if ok and sorted(kinds) == sorted([(2, 0), (1, 1)]):
                return "carboxy", frozenset(component)

    # A genuine N(OH)2 branch (real neutral atoms, no nitro shape -- see
    # ``_nitro_shortcut`` above) falls through to the generic
    # skeletal-replacement chain construction (ugly, but correct).
    return None


# (composed-charge): charged terminal-atom substituent prefixes
# (anionic / cationic substituent prefixes). In THIS module's
# skeletal-replacement construction the carbonyl/sulfonyl/phosphoryl ``=O`` of a
# carboxylate/sulfonate/phosphonate is THREADED INTO the parent skeleton (as an
# ``oxa``/etc. atom + ``-ene``), which leaves the anionic ``[O-]`` as a bare,
# single-bonded TERMINAL branch -- structurally identical to an alkoxide/
# phenolate O(-). So every FG anion this module meets decomposes to a lone
# charged terminal atom, and the ONE root-cause fix for the whole class is to
# render that atom with its CHARGED substituent prefix (``oxido`` for ``-O(-)``,
# ``sulfido`` for ``-S(-)``, ``azaniumyl`` for a terminal ``-NH3(+)``) rather
# than bailing to the neutral ``hydroxy``/``amino`` leaf (which drops the charge
# -> a different, neutral molecule -- the exact hazard the ``_leaf_shortcut``
# charge-guard exists to prevent) or voiding. Each prefix was verified to
# OPSIN-round-trip WITH its charge (all confirmed against OPSIN 2.9.0:
# ``2-oxido-1-oxabut-1-ene`` -> propanoate anion, ``1-sulfidoethane`` ->
# ethanethiolate anion, ``1-selenidoethane`` -> ethaneselenolate anion,
# ``2-azaniumyl-1-oxidoethane`` -> the 2-aminoethanolate zwitterion); the
# emission is still gated by the caller's round-trip net, so an
# unverifiable candidate abstains rather than shipping wrong. (NB the Se prefix
# is ``selenido``, NOT ``selanido`` -- OPSIN rejects the latter.)
_ANION_LEAF_SINGLE = {"O": "oxido", "S": "sulfido", "Se": "selenido"}


def _charged_leaf_shortcut(mol, component: FrozenSet[int], attach_hint: int, azanidyl: bool = False):
    """A lone, singly-charged TERMINAL atom named directly as its charged
    substituent prefix. Returns ``(token, atom_ids, charged_atom_ids)`` or
    ``None`` (fall through to generic construction).

    Scope (tight, all validated by the caller's round-trip net):
      * exactly one atom, formal charge +/-1, a SINGLE bond to its one outside
        (parent) neighbour;
      * ANION (-1): a chalcogen ``O``/``S``/``Se`` with no attached H
        -> ``oxido``/``sulfido``/``selenido`` (all OPSIN-RT-verified);
      * CATION (+1): a protonated primary ammonium -- a terminal ``-NH3(+)``,
        i.e. a degree-1 N(+) carrying EXACTLY 3 H -> ``azaniumyl``. The strict
        3-H count is deliberate: it excludes a 2-H terminal N(+) (an
        aminylium/nitrenium ``R-NH2(+)``, a DIFFERENT species ``azaniumyl``
        would mis-spell); such a centre falls through and voids/gate-rejects.

    Anything else (a doubly-charged atom, a =/# multiple-bond attachment, a
    carbanion, a bare halide, a substituted onium that is not a bare terminal
    atom) returns ``None`` and is handled by the generic spine/charge machinery
    or voids there -- never mis-spelled here."""
    diazonium = _diazonium_leaf(mol, component, attach_hint)
    if diazonium is not None:
        return diazonium
    if len(component) != 1:
        return None
    idx = next(iter(component))
    atom = mol.GetAtomWithIdx(idx)
    charge = atom.GetFormalCharge()
    if abs(charge) != 1:
        return None
    outside = [n.GetIdx() for n in atom.GetNeighbors() if n.GetIdx() not in component]
    if len(outside) != 1:
        return None  # not a terminal atom (0 or >=2 heavy neighbours)
    bond = mol.GetBondBetweenAtoms(idx, outside[0])
    sym = atom.GetSymbol()
    if (azanidyl and sym == "N" and charge == -1 and bond is not None
            and mol.GetAtomWithIdx(outside[0]).GetFormalCharge() <= 0):
        # (the Blue Book): '-NH-' azanidyl, '=N-' azanidylidene (both preselected prefixes)
        order = round(bond.GetBondTypeAsDouble())
        if order == 1 and atom.GetTotalNumHs() == 1:
            return "azanidyl", frozenset(component), frozenset(component)
        if order == 2 and atom.GetTotalNumHs() == 0:
            return "azanidylidene", frozenset(component), frozenset(component)
        return None
    if bond is None or round(bond.GetBondTypeAsDouble()) != 1:
        return None  # only a single-bond attachment carries these prefixes
    if charge == -1:
        if atom.GetTotalNumHs() != 0:
            return None
        token = _ANION_LEAF_SINGLE.get(sym)
        if token is None:
            return None
        return token, frozenset(component), frozenset(component)
    # charge == +1: a terminal protonated PRIMARY ammonium (-NH3+, exactly 3 H)
    # -> azaniumyl. A 2-H terminal N+ (aminylium/nitrenium) is a different
    # species and must NOT take this token; it falls through and voids.
    if sym == "N" and atom.GetTotalNumHs() == 3:
        return "azaniumyl", frozenset(component), frozenset(component)
    return None


def _nitro_shortcut(mol, component: FrozenSet[int], attach_hint: int):
    """``-N(+)(=O)[O-]`` attached via N, exactly 3 atoms -- the standard
    neutral-molecule nitro group.

    Task B2b (this replaces the shortcut fix a performance pass DELETED rather than
    fixed-in-place, per that round's own note -- see the comment this
    function's call site now precedes): fix a performance pass's nitro shortcut checked
    NO bond order or charge at all (keyed only on "N bonded to two terminal
    O's"), so it fired on N(OH)2 too and named it "nitro" -- a DIFFERENT,
    wrong-constitution molecule (measured: ``CCCC(CCC)N(O)O`` ->
    "4-nitroheptane", C7H15NO2, not the actual C7H17NO2). This version checks
    EVERY bond order and EVERY formal charge explicitly: the nitrogen must
    carry formal charge +1 and exactly two O neighbours, one DOUBLE-bonded
    and neutral, the other SINGLE-bonded and -1 -- the real nitro Lewis
    structure, and nothing else can match it.

    Nitro's charges are INTERNAL (excluded from
    ``perception.ions.get_ion_sites``), so this leaf is spelled directly,
    never via the genuine-ion charge-suffix machinery in
    ``_resolve_spine_charge`` -- and ``_is_nitro_root``/``_tree_neighbors``
    keeps this nitrogen out of ordinary chain-spine continuation so it is
    always discovered as a branch (where THIS function can see it), never
    mis-threaded into a replacement-nomenclature chain."""
    if len(component) != 3:
        return None
    atom = mol.GetAtomWithIdx(attach_hint)
    if atom.GetSymbol() != "N" or atom.GetFormalCharge() != 1:
        return None
    in_component = [n.GetIdx() for n in atom.GetNeighbors() if n.GetIdx() in component]
    if len(in_component) != 2:
        return None
    outside = [n.GetIdx() for n in atom.GetNeighbors() if n.GetIdx() not in component]
    if len(outside) != 1:
        return None  # nitro's N must have exactly one non-oxygen substituent
    kinds = []
    for o_idx in in_component:
        o_atom = mol.GetAtomWithIdx(o_idx)
        if o_atom.GetSymbol() != "O":
            return None
        o_nbrs = [n.GetIdx() for n in o_atom.GetNeighbors()]
        if o_nbrs != [attach_hint]:
            return None  # each O must bond ONLY to this N (terminal)
        bond = mol.GetBondBetweenAtoms(attach_hint, o_idx)
        bt = round(bond.GetBondTypeAsDouble())
        kinds.append((bt, o_atom.GetFormalCharge(), o_atom.GetTotalNumHs()))
    if sorted(kinds) == sorted([(2, 0, 0), (1, -1, 0)]):
        return "nitro", frozenset(component)
    return None


# --- skeleton-membership ALLOW-LIST (M1: the composition-correctness lever) --
#
# WHICH elements MAY thread the chain spine, as a closed ALLOW-LIST rather than
# a growing list of per-element/per-shape EXCLUSIONS (halogen, ...). Derived
# DIRECTLY from ``REPLACEMENT_TERMS`` -- the same table ``_build_hetero_prefix``
# uses to SPELL a skeletal heteroatom -- plus carbon. This tie is the whole
# point and the 0-wrong-critical invariant:
#
#   * Every element ``_build_hetero_prefix`` can spell IS in the allow-list, so
#     the allow-list can NEVER drop a legitimate skeletal heteroatom (which
#     would regress a correct name) -- membership and spellability are the same
#     set BY CONSTRUCTION, they cannot drift apart.
#   * Every element it CANNOT spell (a halogen, a metal, a noble gas, Al/Ga/In/
#     Tl, At, an exotic-valence centre, ...) is OUT. Such an atom threaded into
#     the spine was COUNTED in the chain length (a phantom carbon) yet SILENTLY
#     SKIPPED by ``_build_hetero_prefix`` (``if sym in REPLACEMENT_TERMS``) --
#     i.e. dropped, yielding a name of a DIFFERENT constitution. The terminal
#     halogen was one instance (CHF2 -> ``1-fluoroethan-1-yl``, commit
#     d3590326); this allow-list closes the WHOLE class in one check.
#
# Excluded atoms become off-spine substituent branches (``_discover_branches``
# -> ``_leaf_shortcut``): a monovalent halogen renders as ``fluoro``/``chloro``/
# ``bromo``/``iodo`` (/); an element with no leaf/branch spelling
# fails CLOSED (the whole call voids -> abstain), never a phantom-carbon name.
# The skeleton is carbon plus the 'a'-replacement elements, with Orthonym's own
# (organic-only) replacement table (organometallic 'a'-replacement is out of
# scope). Blue Book
# / ('a'-replacement skeletal-element set).
_SKELETAL_SPINE_ELEMENTS = frozenset({"C"}) | frozenset(REPLACEMENT_TERMS)


def _is_skeletal_spine_element(mol, j: int) -> bool:
    """True if atom *j*'s element MAY be a chain-spine ('a'-replacement)
    skeletal atom -- carbon or a heteroatom ``REPLACEMENT_TERMS`` (and hence
    ``_build_hetero_prefix``) can actually name. Used by ``_tree_neighbors`` as
    the primary spine-membership gate: an element NOT in this set is kept OUT of
    chain-spine continuation and resolved as an off-spine branch instead, so it
    can never be absorbed into the parent skeleton as a phantom carbon (the
    silent-drop mechanism that mis-rendered every non-skeletal terminal atom;
    see ``_SKELETAL_SPINE_ELEMENTS``)."""
    return mol.GetAtomWithIdx(j).GetSymbol() in _SKELETAL_SPINE_ELEMENTS


def _is_azanide_root(ctx: "_Ctx", j: int) -> bool:
    """An acyclic anionic nitrogen with two single bonds that ``ctx`` lists as an anion site, beside no cationic
    atom (the N- of an ylide, 'S+/N-', 'P+/N-', stays the void of the internal-charge classes): the root of an
    '<R>azanidyl' prefix (``_hetero_root_leaf``)."""
    atom = ctx.mol.GetAtomWithIdx(j)
    if any(nb.GetFormalCharge() > 0 for nb in atom.GetNeighbors()):
        return False
    return (atom.GetSymbol() == "N" and atom.GetFormalCharge() == -1 and not atom.IsInRing()
            and atom.GetDegree() == 2 and atom.GetTotalValence() == 2
            and all(b.GetBondType() == Chem.BondType.SINGLE for b in atom.GetBonds())
            and any(s["atom_idx"] == j for s in ctx.anion_sites))


def _is_nitro_root(mol, j: int) -> bool:
    """True if atom *j* is a nitro group's nitrogen (see ``_nitro_shortcut``
    for the exact shape) -- used by ``_tree_neighbors`` to keep nitro OUT of
    ordinary chain-spine continuation, so it is always resolved as a branch
    via the charge-validated leaf shortcut, never mis-threaded into a
    replacement-nomenclature chain as if it were an uncharged, standard-
    valence heteroatom (which would silently drop its charge)."""
    atom = mol.GetAtomWithIdx(j)
    if atom.GetSymbol() != "N" or atom.GetFormalCharge() != 1 or atom.GetDegree() != 3:
        return False
    o_neighbors = [n for n in atom.GetNeighbors() if n.GetSymbol() == "O"]
    if len(o_neighbors) != 2:
        return False
    kinds = []
    for o_atom in o_neighbors:
        if o_atom.GetDegree() != 1:
            return False
        bond = mol.GetBondBetweenAtoms(j, o_atom.GetIdx())
        bt = round(bond.GetBondTypeAsDouble())
        kinds.append((bt, o_atom.GetFormalCharge(), o_atom.GetTotalNumHs()))
    return sorted(kinds) == sorted([(2, 0, 0), (1, -1, 0)])


# ===========================================================================
# M2: organic azide  -N=[N+]=[N-]  (<-> resonance twin  -[N-]-[N+]#N)
# ===========================================================================

def _azide_nitrogens(mol, alpha_idx: int):
    """If *alpha_idx* is the ATTACHMENT nitrogen (N_alpha) of a terminal organic
    azide ``R-N=[N+]=[N-]`` -- or its charge-separated resonance twin
    ``R-[N-]-[N+]#N``, which RDKit does not normalise -- return the frozenset of
    its three nitrogen indices ``{alpha, beta, gamma}``, else ``None``.

    The centre is defined by CONNECTIVITY + CHARGE, not one literal bond-order
    pattern (so both drawings match): N_alpha has exactly one azide N neighbour
    (N_beta, the central nitrogen, always ``+1`` in an azide); N_beta has exactly
    two N neighbours (alpha, gamma) and no other heavy neighbour and no H; the
    terminal N_gamma is heavy-degree 1 (only bonded to beta) and H-free; and the
    end nitrogens {alpha, gamma} carry ``{0, -1}`` so the group is net-neutral.
    Nitro/nitrogen-hydride/azide-anion shapes fail one of these exactly.

    The group may stand on a nitrogen: N_alpha then has a second N neighbour, a neutral host nitrogen
    ('N-azido-N-methylmethanamine', '3-[4-(azidoamino)phenyl]propanoic acid'). "N-SUBSTITUTION OF
    AMINES AND IMINES BY HETEROATOMS" (the Blue Book): "substitution on the nitrogen atom of amines
    and imines was allowed for all characteristic groups cited as prefixes (see Table 5.1)"; "AZIDES"
    : the group is the prefix 'azido'. Only the host is outside the group``_azide_shortcut``
    takes it as the one outside neighbour."""
    a = mol.GetAtomWithIdx(alpha_idx)
    if a.GetSymbol() != "N" or a.GetTotalNumHs() != 0:
        return None
    a_n = [n for n in a.GetNeighbors() if n.GetSymbol() == "N"]
    centres = [n for n in a_n if n.GetFormalCharge() == 1]
    hosts = [n for n in a_n if n.GetFormalCharge() == 0]
    if len(centres) != 1 or len(hosts) + 1 != len(a_n) or len(hosts) > 1:
        return None
    beta = centres[0]
    if beta.GetTotalNumHs() != 0:
        return None
    b_n = [n for n in beta.GetNeighbors() if n.GetSymbol() == "N"]
    b_heavy = [n for n in beta.GetNeighbors() if n.GetAtomicNum() > 1]
    if len(b_n) != 2 or len(b_heavy) != 2:
        return None  # central N must bond exactly alpha + gamma, nothing else
    gamma = next((n for n in b_n if n.GetIdx() != alpha_idx), None)
    if gamma is None:
        return None
    g_heavy = [n for n in gamma.GetNeighbors() if n.GetAtomicNum() > 1]
    if len(g_heavy) != 1 or g_heavy[0].GetIdx() != beta.GetIdx():
        return None  # gamma must be the true terminus
    if gamma.GetTotalNumHs() != 0:
        return None
    if sorted([a.GetFormalCharge(), gamma.GetFormalCharge()]) != [-1, 0]:
        return None
    return frozenset({alpha_idx, beta.GetIdx(), gamma.GetIdx()})


def _is_azide_root(mol, j: int) -> bool:
    """True if atom *j* is an azide's ATTACHMENT nitrogen (see
    ``_azide_nitrogens``) -- used by ``_tree_neighbors`` to keep the azide out
    of ordinary chain-spine continuation, so its three nitrogens are always
    resolved as ONE branch by ``_azide_shortcut`` (the ``azido`` leaf) rather
    than threaded into a replacement-nomenclature chain as plain ``aza`` atoms
    (which would silently drop the +1/-1 internal charge -- the nitro case,
    generalised)."""
    return _azide_nitrogens(mol, j) is not None


def _azide_shortcut(mol, component: FrozenSet[int], attach_hint: int):
    """``-N=[N+]=[N-]`` (or its resonance twin) attached via N_alpha, exactly
    the three azide nitrogens -- rendered as the ``azido`` substituent prefix
    (/ internal charge; OPSIN-RT-verified: ``azidobenzene`` and
    ``1-azidohexane`` both parse back to the input constitution). Returns
    ``("azido", atom_ids)`` or ``None`` (fall through)."""
    if len(component) != 3:
        return None
    az = _azide_nitrogens(mol, attach_hint)
    if az is None or az != component:
        return None
    # attach_hint must be the real attachment: one heavy neighbour OUTSIDE the
    # azide (the parent R). This also rejects a bare HN3-style fragment.
    outside = [n for n in mol.GetAtomWithIdx(attach_hint).GetNeighbors()
               if n.GetAtomicNum() > 1 and n.GetIdx() not in component]
    if len(outside) != 1:
        return None
    return "azido", frozenset(component)


# ===========================================================================
# M2: diazo  >C=[N+]=[N-]  (<-> resonance twin  >C(-)-[N+]#N)
# ===========================================================================

def _diazo_nitrogens(mol, beta_idx: int):
    """If *beta_idx* is the ATTACHMENT nitrogen (N_beta) of a terminal diazo
    group ``>C=[N+]=[N-]`` -- or its resonance twin ``>C(-)-[N+]#N`` -- return
    the frozenset ``{beta, gamma}`` of its two nitrogens, else ``None``.

    N_beta is the central ``+1`` nitrogen doubly/singly bonded to the parent
    carbon and to the terminal N_gamma; both nitrogens are heavy-degree bounded
    to the diazo skeleton (beta: one C + gamma; gamma: only beta) and H-free,
    and the group is net-neutral (gamma is ``-1``, or ``0`` in the twin where
    beta stays ``+1`` and the carbon carries the ``-1`` -- handled by requiring
    beta ``+1`` and beta+gamma summing with the parent to zero locally)."""
    beta = mol.GetAtomWithIdx(beta_idx)
    if beta.GetSymbol() != "N" or beta.GetFormalCharge() != 1 or beta.GetTotalNumHs() != 0:
        return None
    heavy = [n for n in beta.GetNeighbors() if n.GetAtomicNum() > 1]
    if len(heavy) != 2:
        return None
    n_nbr = [n for n in heavy if n.GetSymbol() == "N"]
    c_nbr = [n for n in heavy if n.GetSymbol() == "C"]
    if len(n_nbr) != 1 or len(c_nbr) != 1:
        return None
    gamma = n_nbr[0]
    g_heavy = [n for n in gamma.GetNeighbors() if n.GetAtomicNum() > 1]
    if len(g_heavy) != 1 or g_heavy[0].GetIdx() != beta_idx or gamma.GetTotalNumHs() != 0:
        return None
    # net-neutral over the two-N terminus: gamma is the -1 end (canonical
    # drawing) or 0 (twin, where the parent carbon holds the -1). Either way the
    # two nitrogens carry a total of 0 or -1; the parent-carbon charge closes it.
    if gamma.GetFormalCharge() not in (-1, 0):
        return None
    if gamma.GetFormalCharge() == 0 and c_nbr[0].GetFormalCharge() != -1:
        return None  # R-[N+]#N with no carbanion: a diazonium cation, not a diazo twin
    return frozenset({beta_idx, gamma.GetIdx()})


def _is_diazo_root(mol, j: int) -> bool:
    """True if atom *j* is a diazo group's attachment nitrogen (see
    ``_diazo_nitrogens``) -- used by ``_tree_neighbors`` to keep it off the
    chain spine (its ``+1`` N would otherwise thread in as a plain ``aza`` atom,
    dropping the internal charge), so the two diazo nitrogens are always
    resolved as one ``diazo`` branch leaf."""
    return _diazo_nitrogens(mol, j) is not None


def _diazo_shortcut(mol, component: FrozenSet[int], attach_hint: int):
    """``=[N+]=[N-]`` (or its resonance twin) attached via N_beta to a parent
    carbon -- rendered as the ``diazo`` substituent prefix (OPSIN-
    RT-verified: ``ethyl 2-diazoacetate`` and ``(diazomethyl)benzene`` both parse
    back to the input). Returns ``("diazo", atom_ids)`` or ``None``.

    ``diazo`` is prefix-ready (``is_prefix_ready``) and already encodes its
    double-bond attachment, so ``_render_as_substituent`` returns it unchanged
    regardless of the discovered bond order (mirrors ``oxo``/``nitro``)."""
    if len(component) != 2:
        return None
    dz = _diazo_nitrogens(mol, attach_hint)
    if dz is None or dz != component:
        return None
    # the parent carbon must be OUTSIDE this two-atom branch
    outside = [n for n in mol.GetAtomWithIdx(attach_hint).GetNeighbors()
               if n.GetAtomicNum() > 1 and n.GetIdx() not in component]
    if len(outside) != 1 or outside[0].GetSymbol() != "C":
        return None
    return "diazo", frozenset(component)


# ===========================================================================
# Diazonium  R-[N+]#N  (<-> resonance twin  R-N=[N+])  (rendered ``diazonio``)
# ===========================================================================

def _diazonium_nitrogens(mol, alpha_idx: int):
    """If *alpha_idx* is the ATTACHMENT nitrogen of a terminal diazonium group
    ``R-[N+]#N`` -- or its resonance twin ``R-N=[N+]`` -- bonded to a parent carbon,
    return ``(frozenset({alpha, beta}), cation_idx)``, else ``None``. Unlike the diazo
    group the charge is genuine: ``get_ion_sites`` lists the cationic nitrogen, so the
    leaf reports it as ``charged``."""
    alpha = mol.GetAtomWithIdx(alpha_idx)
    if alpha.GetSymbol() != "N" or alpha.GetTotalNumHs() != 0 or alpha.GetIsAromatic():
        return None
    heavy = [n for n in alpha.GetNeighbors() if n.GetAtomicNum() > 1]
    c_nbr = [n for n in heavy if n.GetSymbol() == "C"]
    n_nbr = [n for n in heavy if n.GetSymbol() == "N"]
    if len(heavy) != 2 or len(c_nbr) != 1 or len(n_nbr) != 1:
        return None
    beta = n_nbr[0]
    if beta.GetDegree() != 1 or beta.GetTotalNumHs() != 0 or beta.GetIsAromatic():
        return None
    bond = mol.GetBondBetweenAtoms(alpha_idx, beta.GetIdx()).GetBondType()
    charges = (alpha.GetFormalCharge(), beta.GetFormalCharge())
    if bond == Chem.BondType.TRIPLE and charges == (1, 0):
        return frozenset({alpha_idx, beta.GetIdx()}), alpha_idx
    if bond == Chem.BondType.DOUBLE and charges == (0, 1):
        return frozenset({alpha_idx, beta.GetIdx()}), beta.GetIdx()
    return None


def _is_diazonium_root(mol, j: int) -> bool:
    """True if atom *j* is a diazonium group's attachment nitrogen (see
    ``_diazonium_nitrogens``): the group is always the ``diazonio`` branch leaf, never
    threaded into a chain as a plain ``aza`` atom, which would drop its charge."""
    return _diazonium_nitrogens(mol, j) is not None


def _diazonium_leaf(mol, component: FrozenSet[int], attach_hint: int):
    """``R-[N+]#N`` attached via its first nitrogen -- the ``diazonio`` substituent prefix:
    CATIONIC PREFIX NAMES (the Blue Book), example 'diazyn-1-ium-1-yl
    (preselected prefix) diazonio'; OPSIN reads ``5-diazonio-pyrimidine-2,4(1H,3H)-dione`` as
    the cation. Returns ``("diazonio", atom_ids, charged_atom_ids)`` or ``None``."""
    if len(component) != 2:
        return None
    dz = _diazonium_nitrogens(mol, attach_hint)
    if dz is None or dz[0] != component:
        return None
    return "diazonio", frozenset(component), frozenset({dz[1]})


# ===========================================================================
# M2 inc2: nitrate ester -O-[N+](=O)[O-] (rendered ``nitrooxy``)
# ===========================================================================

def _nitrooxy_atoms(mol, ester_o_idx: int):
    """If *ester_o_idx* is the ester oxygen of a nitrate ester
    ``R-O-[N+](=O)[O-]`` (the ester of nitric acid), return the frozenset of its
    four atoms ``{ester_O, N, =O, O-}``, else ``None``.

    The centre is defined by CONNECTIVITY + CHARGE (mirroring ``_nitro_shortcut``
    but anchored at the ESTER oxygen, one atom further out): the ester O is a
    neutral, H-free, degree-2 oxygen bonded to exactly one nitrate nitrogen and
    one other heavy atom (the parent R, a nitrogen too in an O-nitro hydroxylamine);
    the nitrate nitrogen is a genuine nitro nitrogen -- ``+1``, degree 3, its other
    two neighbours both terminal oxygens, one ``=O`` neutral and one single-bonded
    ``[O-]``. A plain nitro (no ester O), a nitrite ester ``-O-N=O``, a dinitrogen
    pentoxide or an orthonitrate fail one of these exactly."""
    o = mol.GetAtomWithIdx(ester_o_idx)
    if o.GetSymbol() != "O" or o.GetFormalCharge() != 0 or o.GetTotalNumHs() != 0:
        return None
    heavy = [n for n in o.GetNeighbors() if n.GetAtomicNum() > 1]
    if len(heavy) != 2:
        return None
    # The nitrate nitrogen is the one neighbour that is a nitro nitrogen; the other is the parent R, which
    # may be a nitrogen itself (an O-nitro hydroxylamine, R2N-O-NO2). Two nitro nitrogens are an anhydride.
    found = [(n, _nitro_nitrogen_oxides(mol, ester_o_idx, n)) for n in heavy if n.GetSymbol() == "N"]
    found = [(n, oxides) for n, oxides in found if oxides is not None]
    if len(found) != 1:
        return None
    n, other_o = found[0]
    parent = next(nb for nb in heavy if nb.GetIdx() != n.GetIdx())
    if parent.GetSymbol() == "N" and not any(a.GetAtomicNum() == 6 for a in mol.GetAtoms()):
        return None   # a carbon-free O-nitro hydroxylamine is a parent of its own (the inorganic route), no substituent
    return frozenset({ester_o_idx, n.GetIdx()} | {oa.GetIdx() for oa in other_o})


def _nitro_nitrogen_oxides(mol, ester_o_idx: int, n):
    """The two terminal oxygens of ``n`` when it is the nitro nitrogen of a nitrate ester whose ester oxygen is
    ``ester_o_idx`` (``+1``, no hydrogen, degree 3, the ester linkage a single bond, one ``=O`` and one ``[O-]``
    that bond to nothing else), else None."""
    bond_on = mol.GetBondBetweenAtoms(ester_o_idx, n.GetIdx())
    if bond_on is None or round(bond_on.GetBondTypeAsDouble()) != 1:
        return None
    if n.GetFormalCharge() != 1 or n.GetTotalNumHs() != 0 or n.GetDegree() != 3:
        return None
    other_o = [nb for nb in n.GetNeighbors() if nb.GetIdx() != ester_o_idx]
    if len(other_o) != 2:
        return None
    kinds = []
    for oa in other_o:
        if oa.GetSymbol() != "O" or oa.GetDegree() != 1:
            return None  # each terminal O must bond ONLY to this N
        bond = mol.GetBondBetweenAtoms(n.GetIdx(), oa.GetIdx())
        bt = round(bond.GetBondTypeAsDouble())
        kinds.append((bt, oa.GetFormalCharge(), oa.GetTotalNumHs()))
    if sorted(kinds) != sorted([(2, 0, 0), (1, -1, 0)]):
        return None
    return other_o


def _is_nitrooxy_root(mol, j: int) -> bool:
    """True if atom *j* is the ester oxygen of a nitrate ester (see
    ``_nitrooxy_atoms``) -- used by ``_tree_neighbors`` to keep it OUT of chain-
    spine continuation, so the whole ``-O-NO2`` group is always resolved as ONE
    ``nitrooxy`` branch leaf (carrying the nitro N+/O- internal charge), never
    threaded into the skeleton as a plain ``oxa`` that strands the charge."""
    return _nitrooxy_atoms(mol, j) is not None


def _nitrooxy_shortcut(mol, component: FrozenSet[int], attach_hint: int):
    """``-O-[N+](=O)[O-]`` attached via the ester O, exactly the four nitrate-
    ester atoms -- rendered as the ``nitrooxy`` substituent prefix (
    preselected; OPSIN-RT-verified: ``nitrooxymethane`` and ``1-(nitrooxy)ethane``
    both parse back to the input constitution). Returns ``("nitrooxy", atom_ids)``
    or ``None`` (fall through). The N+/O- are internal charges (tracked as
    ``internal_atoms`` via ``_INTERNAL_CHARGE_LEAF_TOKENS``)."""
    if len(component) != 4:
        return None
    nit = _nitrooxy_atoms(mol, attach_hint)
    if nit is None or nit != component:
        return None
    # attach_hint (the ester O) must have exactly one heavy neighbour OUTSIDE the
    # group -- the real parent R (also rejects a bare, unattached nitrate ion).
    outside = [n for n in mol.GetAtomWithIdx(attach_hint).GetNeighbors()
               if n.GetAtomicNum() > 1 and n.GetIdx() not in component]
    if len(outside) != 1:
        return None
    return "nitrooxy", frozenset(component)


# ===========================================================================
# M2 inc3: isocyanide R-[N+]#[C-] (rendered ``isocyano``)
# ===========================================================================

def _isocyanide_atoms(mol, n_idx: int):
    """If *n_idx* is the ATTACHMENT nitrogen of an isocyanide ``R-[N+]#[C-]``,
    return the frozenset ``{N, C}`` of its two atoms, else ``None``.

    Defined by CONNECTIVITY + CHARGE (mirroring the azide/diazo leaves): the N is
    ``+1``, H-free, bonded to exactly one carbon that is the terminal isocyanide
    carbon (``-1``, heavy-degree 1, triple-bonded to the N) plus exactly one
    other heavy atom (the parent R). A nitrilium ``R-C#[N+]-R`` (its C is not
    ``-1``) or a cyanide ``[C-]#N`` (its N is not ``+1``) fail this exactly."""
    n = mol.GetAtomWithIdx(n_idx)
    if n.GetSymbol() != "N" or n.GetFormalCharge() != 1 or n.GetTotalNumHs() != 0:
        return None
    heavy = [nb for nb in n.GetNeighbors() if nb.GetAtomicNum() > 1]
    if len(heavy) != 2:
        return None
    c_term = [nb for nb in heavy
              if nb.GetSymbol() == "C" and nb.GetFormalCharge() == -1]
    if len(c_term) != 1:
        return None
    c = c_term[0]
    c_heavy = [nb for nb in c.GetNeighbors() if nb.GetAtomicNum() > 1]
    if len(c_heavy) != 1 or c_heavy[0].GetIdx() != n_idx or c.GetTotalNumHs() != 0:
        return None  # the isocyanide carbon must be the true terminus
    bond = mol.GetBondBetweenAtoms(n_idx, c.GetIdx())
    if bond is None or round(bond.GetBondTypeAsDouble()) != 3:
        return None
    return frozenset({n_idx, c.GetIdx()})


def _is_isocyano_root(mol, j: int) -> bool:
    """True if atom *j* is the attachment nitrogen of an isocyanide (see
    ``_isocyanide_atoms``) -- used by ``_tree_neighbors`` to keep it OUT of
    chain-spine continuation, so the two isocyanide atoms are always resolved as
    ONE ``isocyano`` branch leaf (carrying their internal charge), never
    threaded into the skeleton as a plain ``aza`` that drops the charge."""
    return _isocyanide_atoms(mol, j) is not None


def _isocyano_shortcut(mol, component: FrozenSet[int], attach_hint: int):
    """``R-[N+]#[C-]`` attached via N, exactly the two isocyanide atoms --
    rendered as the ``isocyano`` substituent prefix (OPSIN-RT-verified:
    ``isocyanobenzene`` and ``isocyanomethane`` both parse back to the input).
    Returns ``("isocyano", atom_ids)`` or ``None`` (fall through). The C-/N+ are
    internal charges (get_ion_sites strips them; tracked as
    ``internal_atoms`` via ``_INTERNAL_CHARGE_LEAF_TOKENS``)."""
    if len(component) != 2:
        return None
    iso = _isocyanide_atoms(mol, attach_hint)
    if iso is None or iso != component:
        return None
    # attach_hint (the N) must have exactly one heavy neighbour OUTSIDE the group
    # -- the real parent R (also rejects a bare, unattached isocyanide fragment).
    outside = [nb for nb in mol.GetAtomWithIdx(attach_hint).GetNeighbors()
               if nb.GetAtomicNum() > 1 and nb.GetIdx() not in component]
    if len(outside) != 1:
        return None
    return "isocyano", frozenset(component)


# ===========================================================================
# M2 inc4: semipolar oxide  X(+)-[O-]  (X in N/P/S) -- ``oxido`` + ``-ium``
# aromatic / amine N-oxide, phosphine oxide, sulfoxide
# ===========================================================================

def _semipolar_oxide_partner(mol, x_idx: int) -> Optional[int]:
    """If atom *x_idx* is the CATION of a semipolar oxide -- an
    ``N``/``P``/``S`` carrying formal charge ``+1`` and a TERMINAL anionic oxygen
    ``[O-]`` (heavy-degree 1, H-free, single-bonded, ``-1``) -- return that
    oxygen's index, else ``None``.

    This is the zwitterionic drawing of an N-oxide (aromatic or amine), a
    phosphine oxide, or a sulfoxide (the anion element the Blue Book uses to draw
    the class -- see ``perception.ions._semipolar_chalcogenide_atoms``). A nitro
    or nitrate-ester nitrogen is EXCLUDED (it carries a ``=O`` as well and is
    rendered as its own whole leaf); requiring EXACTLY one oxygen neighbour and no
    double-bonded O on the cation keeps those out."""
    x = mol.GetAtomWithIdx(x_idx)
    if x.GetSymbol() not in ("N", "P", "S") or x.GetFormalCharge() != 1:
        return None
    if _is_nitro_root(mol, x_idx) or _is_nitrooxy_root(mol, x_idx):
        return None
    o_partner = None
    for nb in x.GetNeighbors():
        if nb.GetAtomicNum() <= 1:
            continue
        bond = mol.GetBondBetweenAtoms(x_idx, nb.GetIdx())
        bt = round(bond.GetBondTypeAsDouble()) if bond is not None else 0
        if (nb.GetSymbol() == "O" and nb.GetFormalCharge() == -1
                and nb.GetDegree() == 1 and nb.GetTotalNumHs() == 0 and bt == 1):
            if o_partner is not None:
                return None  # two anionic oxides -> not a plain oxide (out of scope)
            o_partner = nb.GetIdx()
        elif nb.GetSymbol() == "O" and bt >= 2:
            return None  # a =O on the cation -> nitro/nitrate/etc., not this class
    return o_partner


def _semipolar_oxido_shortcut(mol, component: FrozenSet[int], attach_hint: int):
    """A lone terminal ``[O-]`` that is the anionic oxygen of a semipolar oxide
    (its sole heavy neighbour is an ``N+``/``P+``/``S+`` cation, see
    ``_semipolar_oxide_partner``) -- rendered as the ``oxido`` substituent prefix.
    Returns ``("oxido", {O})`` or ``None``. The paired ``-ium`` on the cation is
    appended by the spine (``_resolve_internal_oxide_suffix``); both atoms are
    tracked ``internal_atoms`` (``oxido`` in ``_INTERNAL_CHARGE_LEAF_TOKENS``)."""
    if len(component) != 1:
        return None
    o = mol.GetAtomWithIdx(attach_hint)
    if (o.GetSymbol() != "O" or o.GetFormalCharge() != -1
            or o.GetTotalNumHs() != 0 or o.GetDegree() != 1):
        return None
    heavy = [n for n in o.GetNeighbors() if n.GetAtomicNum() > 1]
    if len(heavy) != 1:
        return None
    if _semipolar_oxide_partner(mol, heavy[0].GetIdx()) != attach_hint:
        return None
    return "oxido", frozenset(component)


def _resolve_internal_oxide_suffix(
    ctx: _Ctx, spine_atom_to_locant: Dict[int, int],
) -> Tuple[Optional[str], FrozenSet[int]]:
    """Does THIS spine carry any semipolar-oxide cation (an ``N+``/
    ``P+``/``S+`` whose terminal ``[O-]`` partner renders as ``oxido``)? If so,
    return the ``-<locants>-[di/tri...]ium`` suffix text and the cation atom ids
    (recorded ``internal_atoms``, NOT ``charged`` -- these are internal charges
    get_ion_sites strips, so they are invisible to ``_resolve_spine_charge``).
    Returns ``(None, frozenset())`` when the spine carries none.

    The paired ``oxido`` anions are rendered as ordinary branch leaves
    (``_semipolar_oxido_shortcut``); this only adds the cation's ``-ium``, so the
    assembled name is ``<n>-oxido...-<n>-ium`` (OPSIN-RT-verified: the kekulized
    ``1-oxido-1-azacyclohexa-1,3,5-trien-1-ium`` is pyridine N-oxide)."""
    locants: List[int] = []
    ids: set = set()
    for atom_idx, loc in spine_atom_to_locant.items():
        if _semipolar_oxide_partner(ctx.mol, atom_idx) is not None:
            locants.append(loc)
            ids.add(atom_idx)
    if not locants:
        return None, frozenset()
    locants.sort()
    n = len(locants)
    if n == 1:
        mult = ""
    else:
        mult = _MULT_SIMPLE.get(n)
        if mult is None:
            return None, frozenset()  # multiplicity beyond the simple table
    text = "-" + render_locants(locants) + "-" + mult + "ium"
    return text, frozenset(ids)


def _phosphinate_oxide_leaf_shortcut(mol, component: FrozenSet[int], attach_hint: int):
    """``-P(=O)([O-])(H)`` (a phosphinate: P-V, one explicit P-H), attached
    via P to exactly one outside atom by a single bond -- 3 atoms, mirroring
    ``_nitro_shortcut``'s shape. Named directly as the SUBSTITUTIVE
    ``(oxido(oxo)phosphanyl)`` prefix (mononuclear-hydride substituent
    group ``phosphanyl`` = ``-PH2``, with ``oxo``/``oxido`` replacing two of
    its three H's, one remaining) rather than through the generic chain /
    ``_build_hetero_prefix`` replacement-nomenclature machinery.

    NOABSTAIN class 3 root cause (measured, NOT the brief's original
    "N-simultaneous-leaves composition" hypothesis): OPSIN does not validate
    the equivalent raw skeletal-replacement spelling for this shape even WITH
    a correct lambda citation -- ``2-oxido-1-oxa-2λ5-phosphaprop-
    1-ene`` (the chain builder's own output for ``C[PH](=O)[O-]`` once
    lambda is wired in) still round-trips to the neutral, P-H-less
    ``O=P(=O)C``. The substitutive ``phosphanyl`` spelling, by contrast, IS
    OPSIN-verified: ``(oxido(oxo)phosphanyl)ethane`` -> ``[O-]P(=O)CC``,
    which RDKit fills to the SAME 1-implicit-H, valence-5 phosphorus as the
    input (the identical "explicit bond order already 4 of an allowed-
    valence-5 element -> 1 implicit H" inference ``methylphosphinate`` /
    ``CP([O-])=O`` already relies on). Returns
    ``(token, atom_ids, charged_atom_ids)`` or ``None``.

    Scope (tight, all validated by the caller's round-trip net): P formal
    charge 0, degree 3 (2 O's in ``component`` + 1 outside), the outside bond
    a SINGLE bond (substituent ``-yl`` attachment), one O double-bonded /
    neutral / 0-H (the ``oxo``) and one O single-bonded / -1 / 0-H (the
    ``oxido``, each terminal -- bonded ONLY to this P), and P itself carrying
    EXACTLY 1 H (the phosphinate's defining P-H -- a phosphonate-style P with
    a SECOND non-H substituent instead is a different species this shortcut
    must not mis-spell, and is not reachable here anyway since that shape has
    2 outside neighbours, not 1)."""
    if len(component) != 3:
        return None
    atom = mol.GetAtomWithIdx(attach_hint)
    if atom.GetSymbol() != "P" or atom.GetFormalCharge() != 0:
        return None
    if atom.GetTotalNumHs() != 1:
        return None
    in_component = [n.GetIdx() for n in atom.GetNeighbors() if n.GetIdx() in component]
    if len(in_component) != 2:
        return None
    outside = [n.GetIdx() for n in atom.GetNeighbors() if n.GetIdx() not in component]
    if len(outside) != 1:
        return None  # substituent attachment: exactly one outside neighbour
    bond_out = mol.GetBondBetweenAtoms(attach_hint, outside[0])
    if bond_out is None or round(bond_out.GetBondTypeAsDouble()) != 1:
        return None  # a "-yl" substituent attaches by a single bond
    oxido_idx = None
    for o_idx in in_component:
        o_atom = mol.GetAtomWithIdx(o_idx)
        if o_atom.GetSymbol() != "O":
            return None
        if [n.GetIdx() for n in o_atom.GetNeighbors()] != [attach_hint]:
            return None  # each O must bond ONLY to this P (terminal)
        bond = mol.GetBondBetweenAtoms(attach_hint, o_idx)
        bt = round(bond.GetBondTypeAsDouble())
        if bt == 2 and o_atom.GetFormalCharge() == 0 and o_atom.GetTotalNumHs() == 0:
            continue  # the neutral "oxo" oxygen
        if bt == 1 and o_atom.GetFormalCharge() == -1 and o_atom.GetTotalNumHs() == 0:
            oxido_idx = o_idx
            continue  # the anionic "oxido" oxygen
        return None
    if oxido_idx is None:
        return None
    return ("oxido(oxo)phosphanyl", frozenset(component), frozenset({oxido_idx}))


def _is_phosphinate_oxide_root(mol, j: int) -> bool:
    """True if atom *j* is a phosphinate P (see
    ``_phosphinate_oxide_leaf_shortcut`` for the exact shape) -- used by
    ``_tree_neighbors`` to keep it OUT of ordinary chain-spine continuation,
    mirroring ``_is_nitro_root``."""
    atom = mol.GetAtomWithIdx(j)
    if (atom.GetSymbol() != "P" or atom.GetFormalCharge() != 0
            or atom.GetDegree() != 3 or atom.GetTotalNumHs() != 1):
        return False
    o_neighbors = [n for n in atom.GetNeighbors() if n.GetSymbol() == "O"]
    if len(o_neighbors) != 2:
        return False
    kinds = []
    for o_atom in o_neighbors:
        if o_atom.GetDegree() != 1:
            return False
        bond = mol.GetBondBetweenAtoms(j, o_atom.GetIdx())
        bt = round(bond.GetBondTypeAsDouble())
        kinds.append((bt, o_atom.GetFormalCharge(), o_atom.GetTotalNumHs()))
    return sorted(kinds) == sorted([(2, 0, 0), (1, -1, 0)])


# ===========================================================================
# P / S oxoacid groups (phosphono, sulfooxy, [(alkoxy)(hydroxy)phosphoryl]oxy, ...)
# ===========================================================================

def _oxoacid_groups_all_nameable(mol) -> bool:
    """True when every P/S acid-like centre of ``mol`` has the shape the prefix namer builds
    (``group_shape_ok``): one centre it cannot name (a chiral P, a P-H, an S=S) leaves the
    whole molecule to the spellings before this kind, so no group is half named."""
    from ..rules.oxoacid_group_prefix import _centre_candidate, group_shape_ok
    return all(group_shape_ok(mol, a.GetIdx()) for a in mol.GetAtoms()
               if a.GetSymbol() in ("P", "S") and _centre_candidate(mol, a.GetIdx()))


def _is_oxoacid_group_root(mol, j: int) -> bool:
    """True if atom *j* is the central P/S atom of an oxoacid group, or the O/NH that links
    one to the rest of the molecule -- kept OUT of chain-spine continuation so the group is
    always one branch prefix (``rules/oxoacid_group_prefix``), never skeletal 'a' atoms."""
    from ..rules.oxoacid_group_prefix import is_oxoacid_centre, is_oxoacid_linker
    return is_oxoacid_centre(mol, j) or is_oxoacid_linker(mol, j)


def _oxoacid_group_leaf(ctx: _Ctx, component: FrozenSet[int], attach_hint: int,
                        emit_branch_stereo: bool = False, relative_ring_override=None):
    """``(token, charged, internal)`` for a P/S oxoacid group (or the O/NH/S linking it),
    or ``None``. The R parts of its ligands are named by this floor's own recursion, their
    stereo blocks and charges carried as in ``_hetero_root_leaf``."""
    mol = ctx.mol
    if not _is_oxoacid_group_root(mol, attach_hint):
        return None
    from ..rules.oxoacid_group_prefix import note_ps_form, oxoacid_group_prefix_ex
    charged = {a for a in component if mol.GetAtomWithIdx(a).GetFormalCharge()}
    internal: set = set()

    def name_r(atoms, root, order=1):
        atoms = frozenset(atoms)
        sub = _name_component(ctx, atoms, attach_hint=root, is_top=False,
                              emit_branch_stereo=emit_branch_stereo,
                              relative_ring_override=relative_ring_override)
        if sub is None:
            return None
        rendered = _render_as_substituent(sub, order)
        if emit_branch_stereo and sub.spine_atom_to_locant:
            outside = [n.GetIdx() for n in mol.GetAtomWithIdx(root).GetNeighbors()
                       if n.GetIdx() not in atoms]
            rel = (relative_ring_override.get(frozenset(sub.spine_atom_to_locant))
                   if relative_ring_override else None)
            block = (f"{rel}-" if rel is not None else
                     (_branch_stereo_block(mol, sub.spine_atom_to_locant, outside[0], root,
                                           ctx.ring_ylidene)
                      if len(outside) == 1 else ""))
            if block:
                rendered = block + rendered
        charged.update(sub.charged)
        internal.update(sub.internal_atoms)
        return rendered

    token, preferred = oxoacid_group_prefix_ex(mol, set(component), attach_hint, name_r)
    if token is None:
        return None
    note_ps_form(token, preferred)
    return token, frozenset(charged), frozenset(internal)
