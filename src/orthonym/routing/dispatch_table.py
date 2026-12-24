"""a phase dispatch table for class-first routing.

Authoritative source for outer-cascade dispatch decisions. The DISPATCH_TABLE
is built at module-import time by 19 explicit ``_register_dispatch(...)`` calls
(18 outer-cascade entries from internal notes-CFR.md + 1 GENERAL catch-all per
internal notes); post-import the table is FROZEN (RuntimeError on further
registration via the ``_REGISTRATION_FROZEN`` sentinel).

Architecture (158-internal notes):
- StoutClass(StrEnum) — explicit type-safe enum; one member per dispatch
  class. sibling-phase slots are commented out per // (NOT
  registered in DISPATCH_TABLE; reserved for a phase / 162 / 163).
- ClassDispatchEntry — frozen dataclass; immutable; serializable for the
  audit log.
- DISPATCH_TABLE: OrderedDict[StoutClass, ClassDispatchEntry] — +
  priority-ordered; OrderedDict makes priority order explicit even though
  Python 3.7+ dict preserves insertion order.
- Per-class predicate factories — 1-3-line wrappers around existing detection
  helpers (pure; line-count discipline).
- Per-class handler shims — 1-line wrappers around existing handler functions
  in src/orthonym/rules/ (no-logic-in-shim discipline).
- Lazy imports inside predicate / handler bodies (PATTERNS + namer.py:853
  pattern) to avoid circular ``routing -> rules -> routing`` imports at
  module-import time.

Anti-pattern hygiene (internal notes-CFR.md AP-block):
- silent fallthrough -> GENERAL @ priority 99999 with ``lambda *_: True``.
- invent-as-you-go entries -> the audit is the locked spec; every entry
  here traces 1:1 to a row.
- predicate body > 3 lines -> all bodies stay 1-3 lines.
- handler logic in shim -> all handler shims are 1-line wrappers (the
  ANION_SMALL / POLY_ANION / MULTI_COMPONENT_NEUTRAL shims preserve the
  byte-identical neutralize-recurse + try/except logic verbatim per the audit + RESEARCH § "Code Examples").
- predicate side effects -> ``side_effect_inventory`` MUST be ``()``
  for every entry (hard invariant).
- padding with inner ``_classify`` classes -> Path-(b) reconciliation
  per RESEARCH; inner classes are a phase / territory.
- predicate that mutates ``mol`` / ``MolecularFeatures`` / global state
  -> the integrity test ``test_side_effect_inventory_is_empty`` (Plan-03)
  parametrizes over ``list(StoutClass)`` and asserts ``()`` for every entry.

IUPAC P-section cites for each StoutClass live in the per-row docstring
(the audit column "iupac_section").
"""

from __future__ import annotations

import logging
from collections import OrderedDict
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Optional, Tuple

logger = logging.getLogger(__name__)

# NOTE: NO eager import of ``orthonym.rules.*`` or ``orthonym.namer``;
# predicate factories + handler shims use lazy imports inside their bodies
# per ``namer.py:853`` precedent to avoid the circular
# ``orthonym.routing -> orthonym.rules -> orthonym.namer -> orthonym.routing``
# load order. ``rdkit.Chem`` is a third-party module so eager import is safe.
from rdkit import Chem  # noqa: F401  -- type annotation only
from ..perception.molcache import inchikey_of

# ---------------------------------------------------------------------------
# Section 2: StoutClass(StrEnum)
#
# One member per the audit row (Path-(b) reconciliation: 18 outer-cascade
# entries + GENERAL catch-all = 19 active members). sibling-phase slots
# are commented out per internal notes / / — they are NOT registered
# in DISPATCH_TABLE in a phase.
# ---------------------------------------------------------------------------


# Python 3.10 compatibility shim: ``StrEnum`` is stdlib only from 3.11+. Build
# an equivalent ``str + Enum`` mixin so the enum members behave like strings
# for serialization (audit log JSON, telemetry dict keys) AND like Enum
# members for exhaustive iteration / mypy checking.
class _StrEnumBase(str, Enum):
    """``str + Enum`` mixin; equivalent to ``enum.StrEnum`` from Python 3.11+."""

    def __str__(self) -> str:  # mirror ``StrEnum.__str__`` value-only repr
        return str(self.value)


class StoutClass(_StrEnumBase):
    """a phase dispatch class identifiers (internal notes).

    Per internal notes + the audit Path-(b) reconciliation: 18 outer-cascade
    entries (rows 1-18 of the audit) + 1 GENERAL catch-all = 19 enum members.
    sibling-phase slots are commented out (the audit) and inserted by
    a phase / 162 / 163 as 1-line ``_register_dispatch(...)`` additions.
    """

    # --- Tier-1 charged-species + dot-disconnected (the audit rows 1-8) ---
    SALT = "salt"                             # row 1; namer.py:852-854; //
    RADICAL = "radical"                       # row 2; namer.py:855-857
    ZWITTERION = "zwitterion"                 # row 3; namer.py:858-860
    ANION_RETAINED = "anion_retained"         # row 4; namer.py:861-871
    CATION_RETAINED = "cation_retained"       # row 5; namer.py:872-875
    CATION_QUATERNARY = "cation_quaternary"   # a phase.1 (quaternary aminium; priority 480, tier 1 — below ZWITTERION@300/LIPID@250, above CATION_RETAINED@500)
    ELEMENT_ATOM = "element_atom"             # lane LONE (was METAL_ATOM, ZN7): one atom without hydrogen of any element -- an atom, a monoatomic ion or an isotope: the element name ('thallium', 'neon', 'sodium(1+)', '(65Zn)zinc'), the radical of a mononuclear parent hydride ('chloranyl') or the hydrogen names of priority 150, tier 1 -- after SALT@100, before RADICAL@200, which claims a bare atom that RDKit gives radical electrons. Predicate-IS-handler: rules.metal_atoms.lone_atom_name.
    ESTER_ANION_ZWITTERION = "ester_anion_zwitterion"  # a phase B1 (choline-family acid-ester-anion zwitterion; priority 301, tier 1 — right after ZWITTERION@300). A mono-ester P-oxoacid DIANION whose owner arm carries a quaternary cation (e.g. R-O-PO3^2-) has NET CHARGE != 0, so `detect_species_type` returns 'ion' (not 'zwitterion') and ZWITTERION@300's predicate never sees it, even though `charged_router`'s OWN internal zwitterion test (site presence, not net charge) already names it correctly once reached. This entry is the missing dispatch-level door for that net-charged variant; predicate-IS-handler pattern (mirrors ANION_RETAINED@400).
    MIXED_SIGN_ZWITTERION = "mixed_sign_zwitterion"  # charged Slice B (azaniumyl PIN; priority 302, tier 1 — right after ESTER_ANION_ZWITTERION@301). The GENERAL net-charged door for a single-fragment, metal-free MIXED-SIGN organic (>=1 cation site AND >=1 anion site) that `detect_species_type` buckets as 'ion' (net charge != 0), e.g. a protonated diamino-acid `[NH3+]CCCC([NH3+])C(=O)[O-]` (net +1) -> `2,5-bis(azaniumyl)pentanoate`. `charged_router.route_charged` routes such a fragment to `_route_zwitterion` (its zwitterion test is site-presence, not net charge), which builds the RT-gated azaniumyl PIN; predicate-IS-handler (mirrors ESTER_ANION_ZWITTERION@301). Net-zero mixed-sign is already ZWITTERION@300's; this is strictly the net-charged variant.
    ANION_SMALL = "anion_small"               # row 6; namer.py:877-914
    POLY_ANION = "poly_anion"                 # row 7; namer.py:916-956
    MULTI_COMPONENT_NEUTRAL = "multi_component_neutral"  # row 8; namer.py:967-998

    # --- Tier-2 multiplicative + class-routed handlers (the audit rows 9-16) ---
    MULTIPLICATIVE = "multiplicative"         # row 9; namer.py:1040-1043
    CARBOHYDRATE_LOOKUP = "carbohydrate_lookup"  # row 10; namer.py:1051-1062
    NATURAL_PRODUCT = "natural_product"       # row 11; namer.py:1070-1073
    PEPTIDE = "peptide"                       # row 12; namer.py:1078-1083
    RETAINED_NAME = "retained_name"           # row 13; namer.py:1085-1088; +
    AMINO_ACID = "amino_acid"                 # row 14; namer.py:1090-1094
    SKELETAL_REPLACEMENT = "skeletal_replacement"  # row 15; namer.py:1099-1102
    CYCLOPHANE = "cyclophane"                 # row 16; namer.py:1110-1113
    LINEAR_PHANE = "linear_phane"             # linear phane PINs (priority 1650, tier 2, only when the OPSIN in use reads phane names; after CYCLOPHANE, before INOSITOL)

    # --- Decomposition + general catch-all (the audit rows 17-18 + GENERAL) ---
    DECOMPOSITION_PRE_GENERAL = "decomposition_pre_general"  # row 17; namer.py:1118-1122
    GENERAL = "general"                       # row 18; namer.py:1124-1131

    # --- sibling-phase reservations (the audit); commented-out -> NOT registered ---
    INORGANIC_ACID = "inorganic_acid"             # (/priority 40, before ORGANOMETALLIC@50)
    ORGANOMETALLIC = "organometallic"             # a phase (priority 50)
    LIPID = "lipid"                               # a phase (lipid backbone; priority 250, tier 1 — before ZWITTERION@300, RESOLVED A1)
    MONONUCLEAR_HYDRIDE = "mononuclear_hydride"    # a phase/7 (/ λ-convention + Group-15 As/Sb/Bi; priority 45, between INORGANIC_ACID@40 and ORGANOMETALLIC@50)
    CHALCOGEN_CHAIN = "chalcogen_chain"           # a phase (homogeneous chalcogen-chain parent hydrides: trisulfane/trioxidane; priority 46)
    POLYAZANE = "polyazane"                       # a phase (hydrazine/diazene/triazane/azo; priority 47)
    FREE_HOMONUCLEAR_G14_HYDRIDE = "free_homonuclear_g14_hydride"  # Wave-3 (/disilane/trisilane/digermene; priority 47.7)
    DINUCLEAR_HYDRIDE = "dinuclear_hydride"        # a phase (Group-14/Group-15 catenated hydride: germylstibane; priority 48)
    KETENE = "ketene"                               # Wave-2 completion (ethenone/dibromoethenone; priority 49)
    RING_CHALCOGEN_OXIDE = "ring_chalcogen_oxide"   # Wave-2 completion (/dibenzothiophene 5-oxide/5,5-dioxide; priority 49.5)
    AZINE_NITROGEN_SUFFIX = "azine_nitrogen_suffix"  # 'quinoline-1(2H)-carboxylic acid'; priority 49.65
    HYDRO_FUSED_PEROXOL = "hydro_fused_peroxol"     # W2E-P1FG (1,2,3,4-tetrahydronaphthalene-1-peroxol; priority 49.6)
    THIOIMIDE = "thioimide"                          # W2E-D3 (acyclic N-H thioimide R-C(=S)-NH-C(=S)-R' -> N-(ethanethioyl)ethanethioamide; priority 49.7 — after HYDRO_FUSED_PEROXOL@49.6, before ORGM@50)
    NITRAMIDE_SUBSTITUTED = "nitramide_substituted"  # B3 (substitutive nitramide/N-nitro: N-(hydroxymethyl)nitramide / N,N-bis(hydroxymethyl)nitramide / N,N'-dinitromethanediamine; priority 49.75 — after THIOIMIDE@49.7, before CYCLIC_POLYESTER@49.8)
    N_HETERO_AMINE = "n_hetero_amine"  # NAZ (N-substitution of amines, carboxamides and sulfonamides by azido, alkoxy/sulfanyl and, on an amide, the nitro/nitroso/halogen groups: N-azido-N-methylmethanamine / N-chloro-N-methylacetamide; priority 98000, tier 1 -- after every class-routed namer, before DECOMPOSITION_PRE_GENERAL; the amides of the acids stay NITRAMIDE_SUBSTITUTED@49.75)
    CHALCONE = "chalcone"                            # ring-substituted chalcone ('2',4'-dihydroxy-3,3'-dimethoxychalcone'; priority 49.9 -- after CYCLIC_POLYESTER@49.8, before ORGM@50). Predicate-IS-handler: rules.chalcones.name_substituted_chalcone.
    CYCLIC_POLYESTER = "cyclic_polyester"            # W3-P08 (lactide / cyclic di-/polyester -> 1,4-dioxane-2,5-dione; priority 49.8 — after THIOIMIDE@49.7, before ORGM@50)
    DIAZENIUM_IDE = "diazenium_ide"                  # the 1,2-dipole R2N(+)=N(-) of a diazene ('1-phenyldiazen-1-ium-2-ide'; priority 48.37, after CUMULATIVE_ZWITTERION@48.35 and YLIDE@48.36, whose names are the PIN of the unbroken nitrogen chain, the species is 'neutral' to the perception of the ions, so no handler of the ions sees it). Predicate-IS-handler: rules.diazenium_ide.emit_diazenium_ide.
    AZINIC_DERIVATIVE = "azinic_derivative"          # Wave-2 completion C (ethylideneazinic acid; priority 48.3), and its anion the azinate (rules.azinate)
    HETERONE = "heterone"                            # Wave-2 completion C (dimethylsilanone/phosphanone; priority 48.4)
    SULFINE = "sulfine"                              # Wave-2 completion C (propylidene-lambda4-sulfanone; priority 48.5)
    CUMULATIVE_ZWITTERION = "cumulative_zwitterion"  # W4-I4 (same-parent -ium-...-ide on a homogeneous heteroatom chain: 1,2,2,2-tetramethylhydrazin-2-ium-1-ide / triaz-2-en-2-ium-1-ide / dioxidan-2-ium-1-ide; priority 48.35 — before HETERONE@48.4)
    YLIDE = "ylide"                                  # W4-I4 (onium cation + adjacent carbanion: 2-(trimethylazaniumyl)propan-2-ide / ...phosphaniumyl / dimethyloxidaniumyl / dimethylsulfaniumyl; priority 48.36 — before HETERONE@48.4)
    PSEUDOKETONE_HETERO = "pseudoketone_hetero"      # Wave-2 completion C (/1-silylethan-1-one; priority 48.6)
    ACYL_CHALCOGENCHAIN_PSEUDOKETONE = "acyl_chalcogenchain_pseudoketone"  # W3-P14 (acyl on a homogeneous >=3-chalcogen chain: CH3CH2-CO-O-O-OH -> 1-trioxidanylpropan-1-one; priority 48.65 — after PSEUDOKETONE_HETERO@48.6, before HETEROIMINE@48.7)
    LAMBDA5_PHOSPHANIMINE = "lambda5_phosphanimine"  # W4-I4 (phosphine imide R3X=N-R at lambda5: N-ethyl-P,P,P-triphenyl-lambda5-phosphanimine; priority 48.66 — before HETEROIMINE@48.7)
    HETEROIMINE = "heteroimine"                      # W2E-P1FG (X=NH -> 1-methylphosphanimine; priority 48.7)
    LAMBDA_SULFANE_IMINE_OXIDE = "lambda_sulfane_imine_oxide"  # W3-P13 (-.8 mononuclear S/Se/Te imine/oxide: sulfimide/sulfoximide/sulfonediimine/sulfur di-/tri-imide; priority 48.75 — after HETEROIMINE@48.7, before KETENE@49)
    POLYCHALCOGEN_OXIDE = "polychalcogen_oxide"      # W3-P13 (di-/polysulfoxide-sulfone: CH3-S(=O)-S(=O)-CH3 -> 1,2-dimethyl-1lambda4,2lambda4-disulfane-1,2-dione; priority 46.5 — after CHALCOGEN_CHAIN@46, before POLYAZANE@47)
    CATENATED_HYDRIDE = "catenated_hydride"          # Wave-2 completion (/disiloxane/trisiloxane/disilazane; priority 47.5 — after CHALCOGEN_CHAIN@46/POLYAZANE@47, before ORGM@50)
    HETEROCHALCOGEN_ABA = "heterochalcogen_aba"      # W3-P14 (/pure-chalcogen a[ba]n parent hydride: HS-O-SH -> dithioxane, CH3-S-O-SH -> methyldithioxane; priority 47.55 — after CATENATED_HYDRIDE@47.5, BEFORE SKELETAL_REPLACEMENT so the preselected dithioxane parent pre-empts the '3-oxa-2,4-dithiapentane' skeletal name)
    HOMONUCLEAR_PNICTOGEN_CHAIN = "homonuclear_pnictogen_chain"  # W3-P14 (homonuclear Group-15 catenated hydride: PP -> diphosphane, pentaarsane, dibismuthane; priority 47.6 — pnictogen analogue of POLYAZANE@47)
    PNICTOGEN_CARBOXYLIC_ACID = "pnictogen_carboxylic_acid"  # W3-P14 (added-carbon -carboxylic acid on a P/As/Sb parent hydride: H2P-COOH -> phosphanecarboxylic acid; priority 47.65 — ahead of the generic acid namer in GENERAL)
    MONONUCLEAR_HYDRIDE_ADDED_CARBON = "mononuclear_hydride_added_carbon"  # v52 P3 (/added-carbon -carbaldehyde/-carbonitrile on a bare Si/Ge/Sn/Pb/P/As/Sb/Bi parent hydride: H2P-CHO -> phosphanecarbaldehyde, H3Si-CN -> silanecarbonitrile; priority 47.66 — right after PNICTOGEN_CARBOXYLIC_ACID@47.65, ahead of the generic chain namer in GENERAL)
    INOSITOL = "inositol"                          # a phase follow-on (cyclitol retained names myo-/scyllo-/.../chiro-inositol; name-exact, OPSIN-unparseable; priority 1700 — above CYCLOPHANE, below DECOMP_PRE_GENERAL; no free dense slot)
    OXOACID_ANION = "oxoacid_anion"                 # ChEBI C1 (anions of the inorganic oxoacids named from their acid: 'hydrogen arsorite', 'orthoperiodate'; priority 98400 — after every class namer)
    HYDRIDE_ION = "hydride_ion"                     # ChEBI C1 (///ions and radicals of homogeneous parent-hydride chains: trisulfanediide, alumaniumyl, λ4-sulfanyl; priority 98500 — after every class namer, before DECOMPOSITION_PRE_GENERAL)
    NUCLEOSIDE = "nucleoside"                       # a phase (/decorated nucleosides/nucleotides: 5'-mono/di/tri-phosphate + O-acyl ester; priority 1800 — after RETAINED so bare nucleosides + AMP/adenylic stay retained; before DECOMP_PRE_GENERAL; strip-and-recognise, OPSIN-RT, fail-closed)
    # a phase FRN attaches via SENIORITY_ORDER extension (for chalcogen
    # acid/amide/aldehyde/ketone analogs that route through GENERAL) +
    # INNER_DISPATCH entry for imidate (functional-class naming for
    # iminoesters). NO new OUTER CFR rows. See internal notes
    # internal notes-FRN.md` for the full intercept analysis. a phase
    # priority-placeholder-correction precedent.


# ---------------------------------------------------------------------------
# Section 3: ClassDispatchEntry + ClassDispatchResult dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ClassDispatchEntry:
    """a phase +: frozen dataclass row of DISPATCH_TABLE.

    ``side_effect_inventory`` MUST be ``()`` per the hard invariant; the
    integrity test ``test_side_effect_inventory_is_empty`` (Plan-03) asserts
    this for every entry. explicitly bans any predicate that mutates
    ``mol``, ``MolecularFeatures``, module-global state, or thread-local state.
    """

    class_id: StoutClass
    priority: int                                                  # spaced in 100s for insertability
    tier: int                                                      # 1 = pre-perception (mol-only); 2 = post-perception
    predicate: Callable[..., bool]
    handler: Callable[..., Optional[str]]                          # may return None to signal cascade-continuation
    iupac_section: str
    description: str
    side_effect_inventory: Tuple[str, ...] = ()                    # hard invariant


@dataclass(frozen=True)
class ClassDispatchResult:
    """a phase: returned by ``ClassFirstRouter.dispatch()``.

    Caller invokes ``result.handler(...)`` to get the name string. Frozen so
    a single dispatch result can be safely passed across recursive call
    boundaries (fresh-instance pattern).
    """

    class_id: StoutClass
    handler: Callable[..., Optional[str]]
    audit_record: dict
    tier: int


# ---------------------------------------------------------------------------
# Section 4: DISPATCH_TABLE + _register_dispatch helper (+)
# ---------------------------------------------------------------------------

DISPATCH_TABLE: "OrderedDict[StoutClass, ClassDispatchEntry]" = OrderedDict()
_REGISTRATION_FROZEN: bool = False


def _register_dispatch(
    class_id: StoutClass,
    priority: int,
    tier: int,
    predicate: Callable[..., bool],
    handler: Callable[..., Optional[str]],
    iupac_section: str,
    description: str,
    side_effect_inventory: Tuple[str, ...] = (),
) -> None:
    """a phase: private helper; module-import time only.

    Raises:
        RuntimeError: if called after ``_REGISTRATION_FROZEN`` is set;
            if the same ``class_id`` is registered twice;
            if the same ``priority`` is registered twice.
    """
    if _REGISTRATION_FROZEN:
        raise RuntimeError(
            f"DISPATCH_TABLE is frozen post-import; cannot register {class_id}."
        )
    if class_id in DISPATCH_TABLE:
        raise RuntimeError(f"Duplicate registration for {class_id}.")
    if any(e.priority == priority for e in DISPATCH_TABLE.values()):
        raise RuntimeError(
            f"Priority {priority} is already assigned; pick a different value "
            f"(priorities are spaced in 100s per CONTEXT D-06)."
        )
    DISPATCH_TABLE[class_id] = ClassDispatchEntry(
        class_id=class_id,
        priority=priority,
        tier=tier,
        predicate=predicate,
        handler=handler,
        iupac_section=iupac_section,
        description=description,
        side_effect_inventory=side_effect_inventory,
    )


# ---------------------------------------------------------------------------
# Section 5: Per-class predicate factories (the audit +; pure)
#
# Every predicate body is 1-3 lines per internal notes +. Lazy imports
# live INSIDE bodies per PATTERNS to avoid circular load order. The
# ``**kwargs`` tail absorbs ``_skip_decomposition`` (and any future kwargs)
# threaded by ``ClassFirstRouter.dispatch()``; no predicate reads it except
# ``_is_decomposition_pre_general`` (option (b)).
# ---------------------------------------------------------------------------


def _is_salt(mol, smiles, canonical_smiles, features=None, **kwargs) -> bool:
    """Tier-1; mirrors namer.py:852 (the audit row 1; purity proof)."""
    from orthonym.perception.ions import detect_species_type
    return detect_species_type(mol) == 'salt'


def _is_radical(mol, smiles, canonical_smiles, features=None, **kwargs) -> bool:
    """Tier-1; mirrors namer.py:855 (the audit row 2; purity proof)."""
    from orthonym.perception.ions import detect_species_type
    return detect_species_type(mol) == 'radical'


def _is_zwitterion(mol, smiles, canonical_smiles, features=None, **kwargs) -> bool:
    """Tier-1; mirrors namer.py:858 (the audit row 3; purity proof).

    Note: this matches FORMAL-CHARGE-NEUTRAL-FALSE zwitterions (species_type
    returns ``'zwitterion'``). The FORMAL-CHARGE-ZERO + true-zwitterion-character
    case (namer.py:1000-1034 in-place mutation) is INLINE in ``_name_impl``
    BEFORE CFR.dispatch per option (c); it is NOT a CFR entry.
    """
    from orthonym.perception.ions import detect_species_type
    return detect_species_type(mol) == 'zwitterion'


def _is_ester_anion_zwitterion(mol, smiles, canonical_smiles, features=None, **kwargs) -> bool:
    """ a phase B1: the missing dispatch door for a NET-
    CHARGED choline-family acid-ester-anion zwitterion (a mono-ester P/S
    oxoacid whose owner arm bears a quaternary cation -- e.g. a phosphate
    mono-ester DIANION, ``C[N+](C)(C)CCOP(=O)([O-])[O-]``). ``get_ion_sites``
    is per-ATOM, so that dianion carries 2 anion "sites" on one P even though
    ZWITTERION@300 requires ``detect_species_type(mol) == 'zwitterion'``,
    which is net-charge-0-gated (this shape's net charge is -1 -> 'ion').

    Predicate-IS-handler pattern (mirrors ANION_RETAINED@400 /
    CATION_RETAINED@500): calls the SAME naming function the handler below
    re-runs, so this predicate can only ever return True for a shape the
    handler will also successfully name -- a False here means the (fully
    fail-closed, atom-coverage-checked) namer already declined, so nothing
    is stolen from GENERAL for any other net-charged mixed-sign shape.
    """
    from orthonym.perception.ions import detect_species_type, get_ion_sites
    if detect_species_type(mol) != 'ion':
        return False
    sites = get_ion_sites(mol)
    if len(sites['cations']) != 1 or not sites['anions']:
        return False
    from orthonym.rules.charged_router import _name_ester_anion_zwitterion
    return bool(_name_ester_anion_zwitterion(
        mol, sites['cations'][0]['atom_idx'], sites['anions'][0]['atom_idx']))


def _is_mixed_sign_zwitterion(mol, smiles, canonical_smiles, features=None, **kwargs) -> bool:
    """ charged Slice B: the GENERAL dispatch door for a NET-
    CHARGED, single-fragment, metal-free MIXED-SIGN organic (a protonated
    diamino-acid, etc.). ``detect_species_type`` buckets any net charge != 0 as
    ``'ion'`` (never ``'zwitterion'``, which is net-0-gated), so ZWITTERION@300's
    predicate never sees it even though ``charged_router``'s OWN zwitterion test
    (site presence, not net charge) names it once reached.

    Predicate-IS-handler (mirrors ESTER_ANION_ZWITTERION@301 / ANION_RETAINED@400):
    calls the SAME ``route_charged`` the handler re-runs, so this returns True only
    for a shape ``route_charged`` (-> the fail-closed, full-InChIKey RT-gated
    azaniumyl builder) will also name -- nothing is stolen from ANION_SMALL /
    POLY_ANION / GENERAL for a net-charged shape route_charged declines. Pure
    read-only. Requires BOTH a cation and an anion site, so a pure anion
    (ANION_SMALL) or pure cation (CATION_*) never matches here.
    """
    from orthonym.perception.ions import detect_species_type, get_ion_sites
    from orthonym.rules.ions import _has_metal
    if detect_species_type(mol) != 'ion':
        return False
    if _has_metal(mol):
        return False
    from rdkit import Chem
    if len(Chem.GetMolFrags(mol)) != 1:
        return False
    sites = get_ion_sites(mol)
    if not (sites['cations'] and sites['anions']):
        return False
    from orthonym.rules.charged_router import _full_inchikey_rt_ok, route_charged
    name = route_charged(mol, "pin")
    # 0-wrong for a NET-CHARGED species: route_charged's azaniumyl builder
    # RT-gates itself, but its betaine/polyacid/ester sub-paths rely on the outer
    # gate, which is constitution-only (InChIKey skeleton block) and would
    # NOT catch a dropped net charge. Gate the whole door on a full-InChIKey RT
    # (charges + stereo) so this net-charged variant can never ship a neutralised
    # or otherwise wrong molecule -- decline (fall through to GENERAL) instead.
    if bool(name) and _full_inchikey_rt_ok(mol, name):
        return True
    # B3: a bare carbon-free oxoanion drawn with an internal +/- pair on
    # its own central atom (chlorite [O-][Cl+][O-], nitrate once its charge
    # centres are correctly un-masked from "internal") has NO neutral
    # parent for route_charged's generic neutralize/re-enter/re-suffix cascade
    # to recurse into, yet is EXACTLY the shape name_anion()'s early
    # carbon-free _name_inorganic_oxoacid_anion branch (+ INORGANIC_ANIONS
    # retained table) already names correctly. Try it as a second, narrower,
    # equally RT-gated fallback -- never widens beyond what the handler below
    # will also re-derive and re-verify.
    from orthonym.rules.ions import name_anion
    anion_name = name_anion(mol, style="pin")
    return bool(anion_name) and _full_inchikey_rt_ok(mol, anion_name)


def _is_anion_retained(mol, smiles, canonical_smiles, features=None, *, _style: str = "pin", **kwargs) -> bool:
    """Tier-1; mirrors namer.py:861-871 (the audit row 4; purity proof).

    Predicate IS handler pattern: name_anion(retained_only=True) returns the
    retained name when the lookup hits, else None. The handler shim re-runs
    the same call to obtain the name string.
    """
    from orthonym.perception.ions import detect_species_type, get_ion_sites
    if detect_species_type(mol) != 'ion':
        return False
    sites = get_ion_sites(mol)
    if not (sites['anions'] and not sites['cations']):
        return False
    from orthonym.rules.ions import name_anion
    return name_anion(mol, style=_style, retained_only=True) is not None


def _is_cation_retained(mol, smiles, canonical_smiles, features=None, *, _style: str = "pin", **kwargs) -> bool:
    """Tier-1; mirrors namer.py:872-875 (the audit row 5; purity proof)."""
    from orthonym.perception.ions import detect_species_type, get_ion_sites
    if detect_species_type(mol) != 'ion':
        return False
    sites = get_ion_sites(mol)
    if not (sites['cations'] and not sites['anions']):
        return False
    from orthonym.rules.ions import name_cation
    return name_cation(mol, style=_style, retained_only=True) is not None


def _is_cation_quaternary(mol, smiles, canonical_smiles, features=None, **kwargs) -> bool:
    """a phase.1: narrow predicate for a STANDALONE quaternary
    ammonium cation that should get the systematic ``-aminium`` PIN.

    Fires ONLY for: exactly one cation site, NO anion sites (a mixed-sign
    zwitterion is owned by ZWITTERION@300), a single fragment (a dot-disconnected
    salt is out of scope), and the cation N satisfies the quaternary shape
    (symbol N, formal charge +1, 0 H, degree >= 4, via ``classify_cation ==
    'quaternary'``). Pure read-only (): does NOT mutate ``mol`` / ``features``.

    Registered BELOW LIPID@250 / ZWITTERION@300 (so phosphatidylcholine + betaine
    are reached first — RESEARCH Pitfall 3) and ABOVE CATION_RETAINED@500 (so it
    beats the non-PIN ``tetramethylammonium`` / ``choline`` trivials).
    """
    from orthonym.perception.ions import detect_species_type, get_ion_sites
    if detect_species_type(mol) != 'ion':
        return False
    if '.' in (canonical_smiles or ''):
        return False  # multi-fragment salt -> out of scope (salts.py owns it)
    sites = get_ion_sites(mol)
    if len(sites['cations']) != 1 or sites['anions']:
        return False
    from orthonym.rules.ions import classify_cation
    return classify_cation(mol, sites['cations'][0]) == 'quaternary'


def _is_element_atom(mol, smiles, canonical_smiles, features=None, **kwargs) -> bool:
    """Tier-1; lane LONE (rules/metal_atoms.py): the molecule is one atom without hydrogen with a name
    (``lone_atom_name``). Predicate-IS-handler, pure: the name is a function of the structure."""
    from orthonym.rules.metal_atoms import lone_atom_name
    return lone_atom_name(mol) is not None


def _is_anion_small(mol, smiles, canonical_smiles, features=None, **kwargs) -> bool:
    """Tier-1; mirrors namer.py:877-914 (the audit row 6; purity proof).

    169.6-04 (Task 3): the ``<= 25 HA`` size-cutoff band-aid was REMOVED — it
    excluded large single anions from this handler so their charge was dropped
    downstream. route_charged (reached via the handler -> name_anion delegation)
    now names large anions structurally (neutralize -> re-enter -> -oate/-olate/
    -sulfonate), so the predicate matches ANY single anion (no upper HA bound).
    The class name ``anion_small`` is retained (it is the dispatch enum key).
    """
    from orthonym.perception.ions import detect_species_type, get_ion_sites
    if detect_species_type(mol) != 'ion':
        return False
    sites = get_ion_sites(mol)
    return (
        len(sites['anions']) == 1
        and not sites['cations']
    )


def _is_poly_anion(mol, smiles, canonical_smiles, features=None, **kwargs) -> bool:
    """Tier-1; mirrors namer.py:916-956 (the audit row 7; purity proof)."""
    from orthonym.perception.ions import detect_species_type, get_ion_sites
    if detect_species_type(mol) != 'ion':
        return False
    sites = get_ion_sites(mol)
    return len(sites['anions']) >= 2 and not sites['cations']


def _is_multi_component_neutral(mol, smiles, canonical_smiles, features=None, **kwargs) -> bool:
    """Tier-1; mirrors namer.py:967-998 (the audit row 8; purity proof).

    Wave-2 P0A: broadened so single-multi-atom + recognized-
    inorganic-single-atom sets (oxalic acid + water; nicotine + HCl) also
    dispatch here. The legacy >=2-multi-atom condition is kept verbatim as
    the first accept. Bare-metal single atoms ([Ni], [Fe]) are NOT
    recognized components -> those inputs keep their current routing
    (ORGANOMETALLIC@50 fires earlier anyway). Charged input never reaches
    here (detect_species_type != 'neutral').
    """
    from orthonym.perception.ions import detect_species_type
    if not ('.' in canonical_smiles and detect_species_type(mol) == 'neutral'):
        return False
    frags = canonical_smiles.split('.')
    if len(frags) < 2:
        return False
    from orthonym.rules.adducts import SINGLE_ATOM_COMPONENT_NAMES
    multi_atom_count = 0
    single_atoms_recognized = True
    for frag_smi in frags:
        frag_mol = Chem.MolFromSmiles(frag_smi)
        if frag_mol is None:
            return False
        if frag_mol.GetNumHeavyAtoms() >= 2:
            multi_atom_count += 1
        elif (Chem.MolToSmiles(frag_mol, canonical=True)
              not in SINGLE_ATOM_COMPONENT_NAMES):
            single_atoms_recognized = False
    if multi_atom_count >= 2:
        return True  # legacy condition — byte-identical accept set
    # P0A extension: exactly the solvate/hydrate/hydracid shape
    return (multi_atom_count >= 1 and single_atoms_recognized
            and len(set(frags)) >= 2)


def _is_multiplicative(mol, smiles, canonical_smiles, features=None, **kwargs) -> bool:
    """Tier-2; predicate IS handler (the audit row 9; purity proof).

    ``name_multiplicative`` is invoked once here (predicate) and once in the
    handler shim — the cascade at namer.py:1040-1043 also calls it twice
    in effect (once via the truthy check, once via assigning the return). The
    cost is paid by Tier-2 perception amortization per internal notes.
    """
    from orthonym.rules.isotope_alternative import alternative_skeleton_active
    from orthonym.rules.multiplicative import name_multiplicative
    # no offer in the second skeleton of the isotope decorator, where labels make the units unlike
    # (``rules.isotope_alternative``)
    return not alternative_skeleton_active() and name_multiplicative(mol) is not None


def _is_carbohydrate_lookup(mol, smiles, canonical_smiles, features=None, **kwargs) -> bool:
    """Tier-2; mirrors namer.py:1051-1062 (the audit row 10; purity proof).

    a phase (/): the carbohydrate tier (priority 1000, above the
    oxane/heterocycle handler) now fires for THREE recognized-sugar cases, gated
    narrowly so it fires ONLY where a sugar is recognized:

    1. cataloged sugars (``lookup_sugar`` is not None — unchanged fast-path);
    2. a clean/decorated SINGLE sugar ring the systematic-mono engine can name
       (``name_monosaccharide_systematic`` is not None — deoxy/amino/uronic);
    3. >= 2 LINKED recognized sugar rings the disaccharide assembler can name
       (``oligosaccharides.name_disaccharide`` via ``_classify_units`` is not None,
       ).

    Every cataloged sugar, Phase-176 simple glycoside, cataloged amino sugar, and
    non-sugar molecule stays byte-identical: clauses 2/3 only ADD firing on
    structures the catalog misses; the handler still falls through (None ->
    cascade-continue) when no engine produces a name. ``classify_compound_class``
    is the cheap pre-gate (sugar-ring SMARTS) that bounds the cost of the
    structural recognizers.
    """
    from orthonym.namer import classify_compound_class
    is_carb = classify_compound_class(mol, canonical_smiles) == 'carbohydrate'
    from orthonym.data.sugar_names import (
        lookup_sugar,
        name_monosaccharide_systematic,
    )
    if is_carb:
        if lookup_sugar(canonical_smiles) is not None:
            return True
        if name_monosaccharide_systematic(mol) is not None:
            return True
    # W6 structural detectors (cheap RDKit ring-walks, NO OPSIN — the handler
    # RT-gates every name).  These run EVEN when the sugar-ring SMARTS pre-gate
    # misses: a fully-O-methylated ring has no free ring-OH for the SMARTS, yet is
    # a bona-fide O-methyl sugar.  Each fast-fails on a non-sugar ring shape.
    from orthonym.data.sugar_names import (
        _find_sugar_acyl_esters,  # W6B- O-acyl ester (acetate/benzoate/...)
        _find_sugar_oxoacid_ester,  # W6-P1 phosphate/sulfate ester
        _has_anomeric_hetero_sugar,  # W6-P2 glycosylamine / glycosyl halide
        _has_o_methyl_sugar,  # W6-P3 O-methyl ether
    )
    if _find_sugar_oxoacid_ester(mol) is not None:
        return True
    if _find_sugar_acyl_esters(mol) is not None:
        return True
    #.4: N-acyl (amide) ring decoration has no O/S/P-ester
    # equivalent, so none of the ester detectors above ever see it.
    from orthonym.data.sugar_names import _has_sugar_n_acyl_amide
    if _has_sugar_n_acyl_amide(mol):
        return True
    # W8-P7b.4 C-substituted sugar (n-C-R / n-deoxy-n-R): a ring carbon bears an
    # extra C/halogen substituent, so the clean-sugar SMARTS pre-gate misses it.
    from orthonym.data.sugar_names import _is_c_substituted_sugar_shape
    if _is_c_substituted_sugar_shape(mol):
        return True
    # W6B- fail-closed veto: claim an uncataloged 2-ulosonic acid so the handler
    # can refuse it (the general ring-carboxylic namer drops its side-chain stereo).
    from orthonym.data.sugar_names import _is_uncataloged_ulosonic_acid
    if _is_uncataloged_ulosonic_acid(mol, canonical_smiles):
        return True
    # W6B- open-chain aldonate/aldarate ester (acyclic sugar-acid ester).
    from orthonym.data.sugar_names import _has_open_chain_acid_ester
    if _has_open_chain_acid_ester(mol):
        return True
    # W6B- N-alkylamino open-chain aldose.
    from orthonym.data.sugar_names import _has_open_chain_amino_aldose
    if _has_open_chain_amino_aldose(mol):
        return True
    # W6B- linear reducing oligosaccharide (3+ units / 1->6 links the binary
    # disaccharide SMARTS misses) -> the handler's name_disaccharide falls back to
    # name_linear_oligosaccharide (RT-gated).
    from orthonym.rules.oligosaccharides import _has_extended_oligo, _has_oligo_chain
    if _has_oligo_chain(mol):
        return True
    # glyco slices 1-2: NON-REDUCING (raffinose) and BRANCHED oligosaccharides
    # -> the handler's name_disaccharide routes to name_nonreducing/branched (RT-gated).
    if _has_extended_oligo(mol):
        return True
    # W6B- glycosyloxy on a senior aglycone (sugar O-linked to a non-sugar
    # aglycone bearing a group senior to hydroxy).
    from orthonym.data.sugar_names import _has_glycosyloxy_aglycone
    if _has_glycosyloxy_aglycone(mol):
        return True
    # W6B- C-glycosyl on a senior aglycone (sugar C-C linked).
    from orthonym.data.sugar_names import _has_c_glycosyl_aglycone
    if _has_c_glycosyl_aglycone(mol):
        return True
    # W6B- fail-closed veto: a sugar with a non-methyl/non-acyl ring-O ether
    # (the n-O-yl shape) whose sugar the general namer would drop.
    from orthonym.data.sugar_names import _is_sugar_o_ether_leak
    if _is_sugar_o_ether_leak(mol):
        return True
    if _has_anomeric_hetero_sugar(mol):
        return True
    if _has_o_methyl_sugar(mol):
        return True
    if is_carb:
        from orthonym.rules.oligosaccharides import _classify_units
        return _classify_units(mol) is not None
    return False


def _is_lipid(mol, smiles, canonical_smiles, features=None, **kwargs) -> bool:
    """Tier-1; predicate IS handler (a phase). PURE: no mol mutation beyond
    the idempotent CIP prop that the deriver owns. RESOLVED A1: registered
    Tier-1 @250 so phosphatidylcholine (zwitterion) is reached before ZWITTERION@300,
    which returns '' (not None) and would otherwise terminate the cascade."""
    if mol is None:
        return False
    from orthonym.perception.lipids import detect_lipid_backbone
    return detect_lipid_backbone(mol) is not None


def _handle_lipid(mol, smiles, canonical_smiles, features=None, *,
                  style: str = "pin", **kwargs) -> Optional[str]:
    """Routes a clean lipid backbone to rules.lipids.name_lipid; None → cascade-continue."""
    from orthonym.rules.lipids import name_lipid
    return name_lipid(mol, style=style)


def _natural_product_name(mol) -> Optional[str]:
    """The name this route gives: the natural-product catalogue entry, else a substituted free-base
    porphyrin. ``porphyrin`` is a semisystematic parent (Table 10.1 (d)); the bare parent is a
    catalogue entry and runs first, a substituted one is built on it (``rules/porphyrin.py``). Pure."""
    from orthonym.rules.natural_products import name_natural_product, natural_product_names_off
    from orthonym.rules.porphyrin import name_substituted_porphyrin
    if natural_product_names_off():
        return None
    return name_natural_product(mol) or name_substituted_porphyrin(mol)


def _is_natural_product(mol, smiles, canonical_smiles, features=None, **kwargs) -> bool:
    """Tier-2; predicate IS handler (the audit row 11; purity proof)."""
    return _natural_product_name(mol) is not None


def _is_peptide(mol, smiles, canonical_smiles, features=None, **kwargs) -> bool:
    """Tier-2; mirrors namer.py:1078-1083 (the audit row 12; purity proof)."""
    from orthonym.rules.amino_acids import is_peptide
    return is_peptide(mol)


def _is_retained_name(mol, smiles, canonical_smiles, features=None, *, _style: str = "pin", **kwargs) -> bool:
    """Tier-1 (dict lookup); mirrors namer.py:1085-1088 (the audit row 13; proof).

    Style is threaded by the dispatcher (caller passes ``_style=self.style``
    through ``dispatch(...)`` kwargs). The predicate returns False when the
    instance is in ``"systematic"`` style — preserving the gate at
    namer.py:1086.
    """
    if _style == "systematic":
        return False
    from orthonym.data import ALL_RETAINED_NAMES
    name = ALL_RETAINED_NAMES.get(canonical_smiles)
    if name is None:
        from orthonym.rules.benzo_peri_parents import benzo_peri_fused_name
        return benzo_peri_fused_name(mol) is not None    # benzo rings on ovalene or coronene
    from orthonym.rules.amino_acids import retained_amino_acid_names_off
    if retained_amino_acid_names_off():
        # the naming of rules.amino_acids.systematic_amino_acid_name: no retained amino-acid name ('glycine')
        from orthonym.data.amino_acids import is_retained_amino_acid_name
        if is_retained_amino_acid_name(name):
            return False
    from orthonym.rules.nucleosides import RETAINED_NUCLEOSIDE_NAMES, nucleoside_names_off
    if nucleoside_names_off() and name in RETAINED_NUCLEOSIDE_NAMES:
        return False    # the naming of rules.nucleosides.systematic_nucleoside_name: no 'adenosine'
    return True


def _is_amino_acid(mol, smiles, canonical_smiles, features=None, *, _style: str = "pin", **kwargs) -> bool:
    """Tier-2; predicate IS handler (the audit row 14; purity proof)."""
    if _style == "systematic":
        return False
    from orthonym.rules.amino_acids import name_amino_acid
    return name_amino_acid(mol, canonical_smiles) is not None


def _is_skeletal_replacement(mol, smiles, canonical_smiles, features=None, **kwargs) -> bool:
    """Tier-2; predicate IS handler (the audit row 15; purity proof)."""
    from orthonym.rules.skeletal_replacement import try_skeletal_replacement_name
    return try_skeletal_replacement_name(mol) is not None


def _is_cyclophane(mol, smiles, canonical_smiles, features=None, **kwargs) -> bool:
    """Tier-2; predicate IS handler (the audit row 16; purity proof). With an OPSIN that reads phane names the
    predicate also holds for a structure the producer of ``rules.phane_pin`` names."""
    from orthonym.rules.phane import name_cyclophane
    if name_cyclophane(mol) is not None:
        return True
    from orthonym.opsin_capabilities import phane_enabled
    if not phane_enabled():
        return False
    from orthonym.rules.phane_pin import general_phane_name
    return general_phane_name(mol) is not None


def _is_linear_phane(mol, smiles, canonical_smiles, features=None, **kwargs) -> bool:
    """Tier-2; the linear phane is the parent of the structure, read from the structure
    by ``validation.spelling.linear_phane``, and the OPSIN in use reads phane names."""
    if mol.GetRingInfo().NumRings() < 4:
        return False
    from orthonym.opsin_capabilities import phane_enabled
    if not phane_enabled():
        return False
    from orthonym.validation.spelling.linear_phane import linear_phane_pin_expected
    verdict = linear_phane_pin_expected(mol)
    return verdict is not None and not verdict.as_prefix and verdict.principal_class != "ion"


def _is_inositol(mol, smiles, canonical_smiles, features=None, **kwargs) -> bool:
    """ a phase follow-on; hard-gated cyclitol recognizer. Fires
    for the seven meso inositols (named) AND the chiral chiro pair (refused — see
    _handle_inositol); both are detected order-stably from the cyclohexanehexol
    skeleton + stereo layer. The undefined-stereo hexol does NOT match (keeps the
    systematic name)."""
    from orthonym.rules.inositols import is_chiral_inositol, name_inositol
    return name_inositol(mol) is not None or is_chiral_inositol(mol)


def _is_decomposition_pre_general(mol, smiles, canonical_smiles, features=None, *,
                                  _skip_decomposition: bool = False, **kwargs) -> bool:
    """Tier-2; mirrors namer.py:1118-1122 (the audit row 17; purity proof).

    option (b) flag-threading: ``_skip_decomposition`` is forwarded by
    the dispatcher as a kwarg; the predicate reads it directly rather than
    binding ``self`` via ``functools.partial``. The truthy-decompose check
    runs in the HANDLER (not predicate) so the predicate stays cheap-pure
    per line-count discipline; on a True predicate the handler may
    still return None (e.g., decomposition produced no result), at which
    point ``_name_impl`` falls through to GENERAL via the next dispatch
    iteration in the cascade equivalent.
    """
    if _skip_decomposition:
        return False
    # hygiene: do not run try_decompose() in the predicate body. The
    # handler shim runs it once and returns its result; if None, the GENERAL
    # entry's catch-all fires. This is byte-identical to the cascade at
    # namer.py:1118-1122 because in the truthy-check ALSO ran the
    # decomposition once and returned its result; the cascade fell through
    # only on None.
    return True


def _is_general(mol, smiles, canonical_smiles, features=None, **kwargs) -> bool:
    """Tier-2 (catch-all); always True per internal notes (the audit row 18; proof).

    Per +: explicit catch-all at priority 99999 means NO silent
    fallthrough is possible by construction.
    """
    return True


def _is_organometallic(mol, smiles, canonical_smiles, features=None, **kwargs) -> bool:
    """Tier-1; CFR priority 50; + purity (the audit).

    PURE per internal notes + a phase hard invariant:
    - mol is None guard early-exit.
    - Lazy-import detect_metal_complex from perception.metals.
    - Returns True iff detect_metal_complex(mol) is not None.
    - NO mol mutation; NO features mutation; NO module-global state R/W;
      NO exception swallowing (RDKit exceptions propagate).
    """
    if mol is None:
        return False
    # W3-P07 (/): a PSEUDOESTER R-CO-O-Z (Z a Group-13/14/15
    # organyl, e.g. CH3-CO-O-Si(CH3)3) is named as an ESTER ('trimethylsilyl
    # acetate'), NOT as a organometallic parent hydride. The ester is the
    # senior characteristic group; ORGM@50 would otherwise claim the Si FIRST and
    # emit a garbage silane ('(acetaldehydoxy)tri(methyl)silane', OPSIN-suppressed
    # to 'unknown'). Decline so the pseudoester principal-group routes to the
    # noncarbon_ester handler. Read-only (/ purity preserved).
    from orthonym.perception.functional_groups import detect_functional_groups
    if detect_functional_groups(mol).get('pseudoester'):
        return False
    # F- (DD3): a single-anion ion centred on a Group-13/14 metalloid is a
    # charged parent-hydride anion owned by the ANION_SMALL -> route_charged
    # emitter path, NOT the neutral organometallic handler (priority 50) which
    # would otherwise claim it FIRST and DROP the charge (`C[Si-](C)C` ->
    # 'trimethylsilane' instead of 'trimethylsilanide'; `C[B-](C)(C)C` -> 'unknown'
    # instead of 'tetramethylboranuide'). Decline here so the charged path wins:
    #   - 'heteroatom_hydride_anion' (P/As/Sb/Si/Ge/Sn/Pb) -> the -ide path;
    #   - 'uide_anion'               (B/Si/P/… ate-complex) -> the -uide path.
    # PURE: only read-only perception/classification calls, no mutation (/).
    from orthonym.perception.ions import detect_species_type, get_ion_sites
    if detect_species_type(mol) == 'ion':
        _sites = get_ion_sites(mol)
        if len(_sites.get('anions', [])) == 1 and not _sites.get('cations'):
            from orthonym.rules.ions import classify_anion
            if classify_anion(mol, _sites['anions'][0]) in (
                    'heteroatom_hydride_anion', 'uide_anion'):
                return False
    # a phase (7a): a neutral mononuclear Group-15 (As/Sb/Bi) parent hydride
    # — trimethylarsane / triphenylarsane / arsane / trichloroarsane — is named
    # SUBSTITUTIVELY, NOT by organometallic nomenclature. The
    # MONONUCLEAR_HYDRIDE handler@45 already intercepts these before ORGM@50, but
    # decline here too so the classification is semantically honest and the
    # gate-OFF path is correct (ORGM otherwise mis-opens C[As](C)C to the carbon
    # chain '(methylmethyl)methane'). The hydride namer fail-closes on anything
    # that is not a clean parent hydride (=O / ring / charge / dot-disconnect), so
    # a genuine As/Sb/Bi coordination complex is unaffected. Cheap pure RDKit
    # graph walk (no OPSIN); mirrors the single-anion decline above.
    from orthonym.rules.mononuclear_hydrides import name_mononuclear_hydride
    if name_mononuclear_hydride(mol) is not None:
        return False
    from orthonym.perception.metals import detect_metal_complex
    if detect_metal_complex(mol) is None:
        return False
    # (`## `, the Blue Book): an acyclic chain of four or more
    # heterounits has an 'a' PIN, and the heteroatom hub (Si, B, ...) is one of the heterounits.
    # `## ` names the organometallic parent hydrides substitutively, and the 'a'
    # rule overrides that name, so the skeletal route (priority 1500) must be reached. Only the
    # PIN is asked for: asked the default tier's way, with the provenance of the probe dropped, the
    # general tier's non-PIN fallback name of a lambda chain ('C[Si]C' -> '2λ2-silapropane') neither
    # takes the molecule from this route nor marks the name of a molecule that contains it.
    from orthonym.assembly.default_tier_scope import default_tier_scope
    from orthonym.metrics.provenance import isolated_provenance
    from orthonym.rules.skeletal_replacement import try_skeletal_replacement_name
    with default_tier_scope(), isolated_provenance():
        return try_skeletal_replacement_name(mol) is None


# ---------------------------------------------------------------------------
# Section 6: Per-class handler shims (the audit; 1-line-wrapper discipline)
#
# The ANION_SMALL / POLY_ANION / MULTI_COMPONENT_NEUTRAL / DECOMPOSITION shims
# preserve the byte-identical neutralize-recurse + try/except logic
# verbatim per the audit (/ invariants) — the "logic" they contain
# is byte-identical replicated code, NOT new invented logic. forbids
# inventing naming logic in shims; preserving verbatim is allowed.
# ---------------------------------------------------------------------------


def _handle_salt(mol, smiles, canonical_smiles, features=None, *,
                 style: str = "pin", **kwargs) -> Optional[str]:
    """Mirrors namer.py:853-854.

    -1b: forward the best-effort flags (populated by the dispatch caller
    at namer.py:5551/5583) so name_salt can name a complex organic ion via a
    fresh best-effort instance. PIN tier passes them all False -> unchanged.
    """
    from orthonym.rules.salts import name_salt
    return name_salt(
        mol, style=style,
        general_fallback=kwargs.get("general_fallback", False),
        general_fallback_unverified=kwargs.get("general_fallback_unverified", False),
        allow_aromatic_general=kwargs.get("allow_aromatic_general", False))


def _handle_radical(mol, smiles, canonical_smiles, features=None, *,
                    style: str = "pin", **kwargs) -> Optional[str]:
    """Mirrors namer.py:856-857.

    169.6-03 (CHOKE-01): delegate to the route_charged chokepoint FIRST (it owns
    the alkyl/-ylidene/-ylidyne radical naming now that radicals.py carbon-counting
    is deleted); fall through to name_radical (which keeps the acyl/oxyl/aryl
    structured helpers + the retained-name lookup) on ''.
    """
    # Task M1 (v51): a radical-SPELLED WHOLE molecule that carries a retained
    # name resolves to it. O2 written as the diradical `[O][O]` is the same
    # molecule (identical InChIKey MYMOFIZGZYHOMD) as `O=O`, which
    # RETAINED_NAME already names 'dioxygen' -- but the RADICAL class
    # (priority 200) claims any radical species FIRST, so without this consult
    # `[O][O]` fell through the substituent-radical machinery to '' and abstained
    # ("inorganic compound (not supported)") while `O=O` named. Keyed by the
    # WHOLE-molecule canonical SMILES, so a substituent radical (`[CH3]` etc.,
    # never a whole-molecule retained key) is unaffected; the emission is still
    # RT-gated downstream (0-wrong).
    from orthonym.data import ALL_RETAINED_NAMES
    _retained = ALL_RETAINED_NAMES.get(canonical_smiles)
    if _retained:
        return _retained
    from orthonym.rules.charged_router import route_charged
    routed = route_charged(mol, style)
    if routed:
        return routed
    from orthonym.rules.radicals import name_radical
    return name_radical(mol, style=style)


def _handle_zwitterion(mol, smiles, canonical_smiles, features=None, *,
                       style: str = "pin", **kwargs) -> Optional[str]:
    """Mirrors namer.py:859-860."""
    from orthonym.rules.salts import name_zwitterion
    return name_zwitterion(mol, style=style)


def _handle_ester_anion_zwitterion(mol, smiles, canonical_smiles, features=None, *,
                                   style: str = "pin", **kwargs) -> Optional[str]:
    """ a phase B1 thin shim: re-runs the SAME naming function
    ``_is_ester_anion_zwitterion`` already validated (predicate-is-handler
    pattern), so this is never called on a shape that would fail."""
    from orthonym.perception.ions import get_ion_sites
    from orthonym.rules.charged_router import _name_ester_anion_zwitterion
    sites = get_ion_sites(mol)
    return _name_ester_anion_zwitterion(
        mol, sites['cations'][0]['atom_idx'], sites['anions'][0]['atom_idx']) or None


def _handle_mixed_sign_zwitterion(mol, smiles, canonical_smiles, features=None, *,
                                  style: str = "pin", **kwargs) -> Optional[str]:
    """ charged Slice B thin shim: the azaniumyl PIN parent decision
    is owned by ``route_charged`` -> ``_route_zwitterion`` (which full-InChIKey
    RT-gates every emission). Re-runs the SAME call ``_is_mixed_sign_zwitterion``
    validated (predicate-is-handler), returning None on no-match so the dispatcher
    falls through to ANION_SMALL@600 / POLY_ANION@700 / GENERAL. Re-applies the
    same full-InChIKey RT gate the predicate used (0-wrong for the net-charged
    species; never ship a neutralised molecule)."""
    from orthonym.rules.charged_router import _full_inchikey_rt_ok, route_charged
    name = route_charged(mol, style)
    if name and _full_inchikey_rt_ok(mol, name):
        return name
    # B3: mirrors the predicate's second fallback above -- a bare
    # carbon-free oxoanion (chlorite, nitrate) has no route_charged neutral
    # parent; name_anion()'s inorganic-oxoacid / retained-table branch does.
    from orthonym.rules.ions import name_anion
    anion_name = name_anion(mol, style=style)
    if anion_name and _full_inchikey_rt_ok(mol, anion_name):
        return anion_name
    return None


def _handle_anion_retained(mol, smiles, canonical_smiles, features=None, *,
                           style: str = "pin", **kwargs) -> Optional[str]:
    """Mirrors namer.py:868-871."""
    from orthonym.rules.ions import name_anion
    return name_anion(mol, style=style, retained_only=True)


def _handle_cation_retained(mol, smiles, canonical_smiles, features=None, *,
                            style: str = "pin", **kwargs) -> Optional[str]:
    """Mirrors namer.py:872-875."""
    from orthonym.rules.ions import name_cation
    return name_cation(mol, style=style, retained_only=True)


def _handle_element_atom(mol, smiles, canonical_smiles, features=None, *,
                         style: str = "pin", **kwargs) -> Optional[str]:
    """Lane LONE: the name of a lone atom, ion or isotope ('zinc(2+)', 'neon', 'chloranyl', '(36Cl)chloranide');
    the namer's gates read it back to the standard InChIKey of the atom or ion, and the tier row labels it (no
    PIN:)."""
    from orthonym.rules.metal_atoms import lone_atom_name
    return lone_atom_name(mol)


def _handle_cation_quaternary(mol, smiles, canonical_smiles, features=None, *,
                              style: str = "pin", **kwargs) -> Optional[str]:
    """a phase.1 thin shim: the parent decision + ``-aminium`` assembly is
    owned by the ``route_charged`` chokepoint (which dispatches the 'quaternary'
    cation kind to ``ions.name_quaternary_aminium`` and applies the mono-cation
    OPSIN RT-gate backstop). Returns None on no-match so the dispatcher falls
    through to CATION_RETAINED@500 (the legacy trivial)."""
    from orthonym.rules.charged_router import route_charged
    return route_charged(mol, style) or None


def _stereo_free_reads_to_constitution(name, mol) -> bool:
    """Does OPSIN read ``name`` with its stereo blocks removed (``rules.stereochemistry.strip_stereo``) to the input
    with its stereo removed (same InChIKey), while it does not read the whole name?"""
    from orthonym.rules.stereochemistry import strip_stereo
    from orthonym.validation.opsin_roundtrip import opsin_parse
    stripped = strip_stereo(name, words=True)
    if not stripped or stripped == name:
        return False
    back = opsin_parse(stripped)
    bm = Chem.MolFromSmiles(back) if back else None
    if bm is None:
        return False
    flat = Chem.Mol(mol)
    Chem.RemoveStereochemistry(flat)
    return Chem.MolToInchiKey(bm) == Chem.MolToInchiKey(flat)


def _handle_anion_small(mol, smiles, canonical_smiles, features=None, *,
                        style: str = "pin", **kwargs) -> Optional[str]:
    """Mirrors namer.py:884-913 — dual-path with neutralize-recurse fallback.

    Per the audit fresh-instance pattern: the recursive
    ``Orthonym(style).name(neutral_smi)`` call hits a FRESH router with
    empty dispatch_stats. Returns None on no-match; the dispatcher falls
    through to the next entry (byte-identical to namer.py:913-914).

    169.6-03 (CHOKE-01): the parent decision is owned by the route_charged
    chokepoint (reached via name_anion's single-anion delegation below); this
    handler stays a thin shim over name_anion + the neutralize-recurse
    fallback.

    a phase (glucosinolate/thiohydroximate O-sulfate anion):
    acid-ester anion (phosphate/sulfate ester ``[O-]``, including the oxime-N-owner
    sibling ``name_oxime_o_sulfate_anion``) is tried FIRST here, mirroring the
    ordering ``name_anion`` already applies INTERNALLY to its own single-anion
    cascade (``ions.py`` -- "Placed before route_charged so a monoester monoanion
    / sulfate ester anion is named"). Without this pre-check, this handler's
    direct ``route_charged`` call (below) reaches it BEFORE that internal
    ordering ever applies, and for ``CC(=NOS(=O)(=O)[O-])S`` route_charged's
    alkoxide/neutralize-reenter-suffix seam does not own this class and
    mis-names it (wrong ``'ethane-1-thiolate'``, caught only by the top-level
    gate -> silent abstention). ``name_acid_ester_anion`` is narrow and
    atom-coverage-audited (fail-closed ``None`` off anything but the exact
    P/S-ester-anion shape), so it cannot fire for, and cannot change, any other
    anion class -- verified byte-identical for the four Slice-A regressions
    (route_charged already returns '' for all four; this pre-check computes the
    same string name_anion's internal fallback would have produced anyway).
    """
    # charged Slice A fix-a performance pass (class closure): this is the ester-anion
    # producer's 0-wrong gate. name_acid_ester_anion is NOT fail-closed at the
    # producer: its name ships on the SAME strict full-InChIKey round-trip
    # (constitution + stereo + charge) already applied to the poly-anion siblings
    # (dispatch_table.py::_handle_poly_anion, ions.py's single- and multi-anion
    # branches). A cyclitol/inositol owner whose stereo OPSIN 2.9.0 cannot
    # CIP-verify goes to the final gate's stereo carve-out instead, which checks
    # every descriptor (ChEBI C3, 2026-11-19; it shipped them unchecked when this
    # handler was written).
    from orthonym.rules.acid_ester_anion import name_acid_ester_anion
    from orthonym.rules.ions import _validate_anion_name
    ester_anion = name_acid_ester_anion(mol)
    if ester_anion:
        from orthonym.validation.opsin_roundtrip import opsin_parse
        back = opsin_parse(ester_anion)
        if back:
            bm = Chem.MolFromSmiles(back)
            if bm is not None and Chem.MolToInchiKey(bm) == inchikey_of(mol):
                validated = _validate_anion_name(mol, ester_anion)
                if validated:
                    return validated
        elif _stereo_free_reads_to_constitution(ester_anion, mol):
            # OPSIN reads the name only without its stereo (an inositol owner: 'Failed to assign CIP stereochemistry').
            # The final gate's stereo carve-out checks every descriptor against the input's CIP labels
            # (validation/stereo_descriptors.checked_block_units; at best-effort both labellers must agree), so the name
            # goes there instead of being dropped for route_charged's '...pentolate', which moves the charge onto a ring
            # oxygen (ChEBI C3, 2026-11-19).
            validated = _validate_anion_name(mol, ester_anion)
            if validated:
                return validated
        # strict RT could not confirm the name -> fall through (abstain / other paths)

    from orthonym.rules.charged_router import route_charged
    routed = route_charged(mol, style)
    if routed:
        return routed
    from orthonym.rules.ions import name_anion
    ion_result = name_anion(mol, style=style)
    if ion_result:
        return ion_result
    # Ion pipeline returned empty -- try neutralize-then-name (the audit)
    try:
        from rdkit.Chem import RWMol

        from orthonym.perception.ions import _get_internal_charge_atoms, get_ion_sites
        from orthonym.rules.ions import _acid_name_to_carboxylate, classify_anion
        sites = get_ion_sites(mol)
        anion_type = classify_anion(mol, sites['anions'][0])
        if anion_type == 'carboxylate':
            internal_charge_atoms = _get_internal_charge_atoms(mol)
            rwmol = RWMol(mol)
            for atom in rwmol.GetAtoms():
                if (atom.GetSymbol() == 'O'
                        and atom.GetFormalCharge() == -1
                        and atom.GetIdx() not in internal_charge_atoms):
                    atom.SetFormalCharge(0)
                    atom.SetNumExplicitHs(atom.GetTotalNumHs() + 1)
            neutral_mol = rwmol.GetMol()
            neutral_smi = Chem.MolToSmiles(neutral_mol, canonical=True)
            from orthonym.namer import Orthonym
            # (169.5): neutral name is an INTERMEDIATE (ionized below) —
            # bypass the validity gate so a malformed intermediate isn't
            # suppressed to a descriptive string before the ionize step.
            neutral_namer = Orthonym(style=style, _disable_opsin_validity_gate=True)
            neutral_name = neutral_namer.name(neutral_smi)
            if neutral_name:
                anion_name = _acid_name_to_carboxylate(neutral_name, 1)
                if anion_name:
                    return anion_name
    except (ValueError, RuntimeError, KeyError, IndexError, RecursionError) as exc:
        # Expected operational fall-through (edge molecule / recursion limit),
        # matching ions.py's explicit lists. Logged, not silent.
        logger.debug("anion_small handler fell through: %s: %s",
                     type(exc).__name__, exc)
    except Exception as exc:
        # (code review 2026-06-02): an UNEXPECTED exception here used to be
        # silently swallowed (bare ``except Exception: pass``), masking real logic
        # bugs (e.g. an AttributeError or a malformed SuffixInfo from the
        # routing change) as a quiet cascade-to-GENERAL with zero telemetry.
        # Surface it LOUDLY (WARNING + stack) but still fall through, because
        # name() has no top-level safety net and the contract is no-crash.
        logger.warning("anion_small handler UNEXPECTED error (possible bug): %s: %s",
                       type(exc).__name__, exc, exc_info=True)
    return None  # signal dispatcher to continue cascade


def _handle_poly_anion(mol, smiles, canonical_smiles, features=None, *,
                       style: str = "pin", **kwargs) -> Optional[str]:
    """POLY_ANION: the ion pipeline of ``_name_poly_anion``, and at the best-effort tier the
    adduct of the drawing's own ions for a drawing of several fragments.

    A drawing of several fragments whose ions all carry one sign (the sulfonate anions of a
    mixture of photoacid generators: net charge -2 to -16, no cation) is not one poly-anion: its
    fragments are separate molecular entities, which (Organic adducts: "Names are formed
    by citing the names of individual compounds in the order of the formula connected by long (em)
    dashes") names one by one. The pipeline below neutralises the drawing and names the acids, a
    name that reads back to other species, and its nested namings of drug-size components run the
    hang budgets of the whole molecule out: ``PerfBudgetExceeded`` unwound to the outermost
    ``name()``, which abstained before the late recovery could offer the adduct of the ions as
    drawn. At the best-effort tier the pipeline now runs with the budgets of one compound
    (``own_hang_budgets``), a trip is a producer that names nothing, and when it names nothing the
    adduct of the CHARGED drawing is offered (``rules.adducts.name_adduct``), read back to the
    drawing's full InChIKey, radical graph and protonation site (``_shipped_name_round_trip``, the
    rule of the exit) before it is returned. Every other tier, and a single-fragment drawing, run
    the pipeline as before.
    """
    if not (kwargs.get("general_fallback_unverified") and "." in (canonical_smiles or "")):
        return _name_poly_anion(mol, smiles, canonical_smiles, features, style=style, **kwargs)
    from orthonym.assembly.fragment_naming import PerfBudgetExceeded, own_hang_budgets
    try:
        with own_hang_budgets():
            named = _name_poly_anion(mol, smiles, canonical_smiles, features, style=style, **kwargs)
    except PerfBudgetExceeded:
        named = None
    if named:
        return named
    from orthonym.namer import _shipped_name_round_trip
    from orthonym.rules.adducts import name_adduct
    try:
        adduct = name_adduct(
            mol, canonical_smiles, style=style,
            general_fallback=kwargs.get("general_fallback", False),
            allow_aromatic_general=kwargs.get("allow_aromatic_general", False),
            general_fallback_unverified=True)
    except PerfBudgetExceeded:
        adduct = None  # an offer, not the molecule: a component no rescue names leaves it unnamed
    if adduct and _shipped_name_round_trip(adduct, smiles) == "verified":
        from orthonym.metrics.provenance import record_source
        record_source("general_engine", opsin="verified")
        return adduct
    return named


def _name_poly_anion(mol, smiles, canonical_smiles, features=None, *,
                     style: str = "pin", **kwargs) -> Optional[str]:
    """Mirrors namer.py:921-955 — dianion neutralize-then-name.

    Per the audit fresh-instance pattern. Returns None on no-match;
    the dispatcher falls through to the next entry (byte-identical to
    namer.py:955-956).

    169.6-03 (CHOKE-01): try the route_charged chokepoint FIRST (it neutralizes
    ALL same-sign centers -> the dicarboxylate/dianion parent bears every ionic
    suffix, GUARD 2); fall through to the oxoacid + carboxylate
    neutralize-recurse body on ''.
    """
    # (charged Slice A): a phosphate/sulfate ester-ANION dianion
    # (e.g. glycerol phosphate O=P([O-])([O-])OC(CO)CO) is named as the functional-
    # class ester-anion WORD ("1,3-dihydroxypropan-2-yl phosphate"), charges intact.
    # route_charged below can only swap a SUFFIX and mis-lands the -2 as `bis(olate)`
    # on the owner polyol (a DIFFERENT molecule -> rejects -> abstain). The
    # single-anion path already orders this before route_charged (ions.py:975-978);
    # mirror it here. Non-ester dianions (propanedioate, methylphosphonate dianion)
    # are untouched: name_acid_ester_anion returns None off the ester shape, so this
    # whole block is skipped and route_charged/_name_oxoacid_anion own them.
    from orthonym.rules.acid_ester_anion import name_acid_ester_anion
    ester_anion = name_acid_ester_anion(mol)
    if ester_anion:
        # 0-wrong (standing rule: never-wrong beats never-silent). The producer's
        # owner-namer is NOT fail-closed: it can mis-number an identical-diacyl owner
        # (a wrong constitution then rejects) or emit a cyclitol/inositol name
        # OPSIN 2.9.0 cannot CIP-parse (stereo unverifiable). Require a STRICT full-
        # InChIKey round-trip (constitution + stereo + charge) HERE, so a name the
        # final-gate stereo carve-out would otherwise ship stereo-unverified instead
        # ABSTAINS. Non-ester dianions (propanedioate, methylphosphonate dianion) are
        # untouched: name_acid_ester_anion returns None off the ester shape, so this
        # whole block is skipped and route_charged/_name_oxoacid_anion own them.
        from orthonym.validation.opsin_roundtrip import opsin_parse
        back = opsin_parse(ester_anion)
        if back:
            bm = Chem.MolFromSmiles(back)
            if bm is not None and Chem.MolToInchiKey(bm) == inchikey_of(mol):
                from orthonym.rules.ions import _validate_anion_name
                validated = _validate_anion_name(mol, ester_anion)
                if validated:            # FINDING 3: _validate_anion_name may return
                    return validated     # '' -> do NOT terminate the cascade on ''
        # strict RT could not confirm the name -> fall through (abstain / other paths)

    from orthonym.rules.charged_router import route_charged
    routed = route_charged(mol, style)
    if routed:
        return routed
    # B3 (mirrors the sibling ANION_SMALL@600 fallback at): try
    # the full retained+systematic name_anion() cascade -- which already owns
    # a carbon-free bare-oxoanion branch (_name_inorganic_oxoacid_anion,
    # ions.py:927) plus the INORGANIC_ANIONS retained-name table -- BEFORE
    # falling into the carboxylate-specific neutralize-recurse rebuild below.
    # Zero new producer code; this only reaches species route_charged already
    # declined on.
    # a review #3 (hardening): mirror the SAME full-InChIKey RT gate the
    # MIXED_SIGN_ZWITTERION door applies to this identical name_anion()
    # fallback (_handle_mixed_sign_zwitterion, / its predicate
    #) -- in-handler, not relying solely on the outer gate
    # (constitution-only) to catch a wrong/neutralised emission here.
    from orthonym.rules.charged_router import _full_inchikey_rt_ok
    from orthonym.rules.ions import name_anion
    ion_result = name_anion(mol, style=style)
    if ion_result and _full_inchikey_rt_ok(mol, ion_result):
        return ion_result
    try:
        from rdkit.Chem import RWMol

        from orthonym.perception.ions import _get_internal_charge_atoms, get_ion_sites
        from orthonym.rules.ions import _acid_name_to_carboxylate, classify_anion
        sites = get_ion_sites(mol)
        # (code review 2026-06-02): a fully-deprotonated S/P-oxoacid dianion
        # (e.g. CP(=O)([O-])[O-], -2) reaches this poly-anion handler and MUST NOT
        # ship the neutral acid name (the carboxylate_count check below is 0 for a
        # phosphonate, so it would `return neutral_name` uncharged). Mirror
        # name_anion's multi-anion oxoacid routing: _name_oxoacid_anion neutralizes
        # ALL non-internal [O-] and applies the canonical ionic suffix
        # ("methanephosphonic acid" -> "methanephosphonate", which OPSIN
        # round-trips to the -2 dianion). Routed only when EVERY anion is an
        # S/P-oxoacid site; carboxylate / mixed cases fall through unchanged.
        anion_sites = sites.get('anions', [])
        if anion_sites and all(
            classify_anion(mol, a) in ('sulfonate', 'sulfinate', 'phosphonate')
            for a in anion_sites
        ):
            from orthonym.rules.ions import _name_oxoacid_anion, _validate_anion_name
            oxo_name = _name_oxoacid_anion(mol, style)
            if oxo_name:
                return _validate_anion_name(mol, oxo_name)
        internal_charge_atoms = _get_internal_charge_atoms(mol)
        rwmol = RWMol(mol)
        neutralized = False
        for atom in rwmol.GetAtoms():
            if (atom.GetSymbol() == 'O'
                    and atom.GetFormalCharge() == -1
                    and atom.GetIdx() not in internal_charge_atoms):
                atom.SetFormalCharge(0)
                atom.SetNumExplicitHs(atom.GetTotalNumHs() + 1)
                neutralized = True
        if neutralized:
            neutral_mol = rwmol.GetMol()
            neutral_smi = Chem.MolToSmiles(neutral_mol, canonical=True)
            from orthonym.namer import Orthonym
            # (169.5): neutral name is an INTERMEDIATE (ionized below) —
            # bypass the validity gate so a malformed intermediate isn't
            # suppressed to a descriptive string before the ionize step.
            neutral_namer = Orthonym(style=style, _disable_opsin_validity_gate=True)
            neutral_name = neutral_namer.name(neutral_smi)
            if neutral_name:
                # IUPAC acid suffix -> carboxylate for deprotonated sites
                carboxylate_count = sum(
                    1 for a in sites['anions']
                    if classify_anion(mol, a) == 'carboxylate'
                )
                if carboxylate_count > 0:
                    anion_name = _acid_name_to_carboxylate(
                        neutral_name, carboxylate_count
                    )
                    if anion_name:
                        # junior anionic groups -> anionic prefix
                        # (carboxylato/oxido), not neutral carboxy/hydroxy.
                        from orthonym.rules.ions import (
                            _apply_anionic_substituent_prefixes,
                        )
                        anion_name = _apply_anionic_substituent_prefixes(
                            mol, sites['anions'], anion_name
                        )
                        # '' = a junior anionic site the prefix step cannot
                        # express (fail closed there); None continues the
                        # cascade, '' would end it with an empty name.
                        return anion_name or None
                    # charged C1 stack (cysteinate class): the O-ONLY
                    # neutralization above leaves any NON-OXYGEN anion
                    # (thiolate/aminide/...) still charged, so `neutral_name`
                    # names an INTERMEDIATE species, not the target skeleton --
                    # its recursive namer call can silently mis-name that
                    # intermediate (the still-charged substituent has no
                    # expressible form there), and even a clean intermediate
                    # name may carry no convertible '-oic acid' suffix.
                    # ions.py's own multi-anion branch (`name_anion`)
                    # neutralizes EVERY charge and RT-gates a systematic-name
                    # fallback (FIX 3b) for exactly this shape -- defer to it
                    # rather than shipping the unconverted/wrong intermediate.
                    from orthonym.rules.ions import name_anion as _full_name_anion
                    full = _full_name_anion(mol, style)
                    if full:
                        return full
                # 0-wrong: `neutral_name` names the RE-PROTONATED skeleton, a
                # different (neutral) molecule; no anionic suffix was applied to
                # it (the Blue Book: the anion replaces the
                # 'ic acid' ending by 'ate'; the acid name never denotes the
                # anion). Same decline as ions.name_anion's multi-anion branch:
                # fall through instead of returning it.
                return None
    except (ValueError, RuntimeError, KeyError, IndexError, RecursionError) as exc:
        # Expected operational fall-through, matching ions.py's explicit lists.
        logger.debug("poly_anion handler fell through: %s: %s",
                     type(exc).__name__, exc)
    except Exception as exc:
        # (code review 2026-06-02): surface a genuinely-unexpected exception
        # loudly instead of the old silent ``except Exception: pass`` that masked
        # -routing logic bugs as a quiet cascade-to-GENERAL. Still falls
        # through (no top-level safety net in name(); contract is no-crash).
        logger.warning("poly_anion handler UNEXPECTED error (possible bug): %s: %s",
                       type(exc).__name__, exc, exc_info=True)
    return None


def _handle_multi_component_neutral(mol, smiles, canonical_smiles, features=None, *,
                                    style: str = "pin", **kwargs) -> Optional[str]:
    """adduct assembly first; frozen space-join for identical-only
    sets; otherwise fail-closed (None -> cascade-continue).

    Wave-2 P0A replaces the legacy per-component ' '.join: distinct
    component sets now emit the em-dash + (n/m) proportion form
    via rules.adducts.name_adduct (each fragment named by a FRESH
    Orthonym(style) — the audit pattern — so the per-fragment
    OPSIN validity gate stays on). The ONLY preserved legacy behavior is
    the all-identical-fragments space-join ('CCO.OCC' -> 'ethanol
    ethanol', the Plan-01 byte-identical representative): identical
    entities are not an adduct of SEPARATE molecular entities (
    definition). The old silent skip of unnameable fragments (a
    structure-dropping hazard) is removed — partial sets refuse.
    """
    from orthonym.rules.adducts import name_adduct
    adduct_name = name_adduct(
        mol, canonical_smiles, style=style,
        general_fallback=kwargs.get("general_fallback", False),
        allow_aromatic_general=kwargs.get("allow_aromatic_general", False),
        general_fallback_unverified=kwargs.get("general_fallback_unverified", False))
    if adduct_name is not None:
        return adduct_name
    # Frozen legacy path: ALL fragments constitutionally identical.
    frags = canonical_smiles.split('.')
    frag_mols = [Chem.MolFromSmiles(f) for f in frags]
    if any(fm is None for fm in frag_mols):
        return None
    if len({Chem.MolToSmiles(fm, canonical=True) for fm in frag_mols}) != 1:
        return None  # distinct set already refused by name_adduct
    if sum(1 for fm in frag_mols if fm.GetNumHeavyAtoms() >= 2) < 2:
        return None
    try:
        from orthonym.namer import Orthonym
        from orthonym.validation.thioperoxol_twin import embedded_name
        with embedded_name():
            frag_name = Orthonym(
                style=style,
                general_fallback=kwargs.get("general_fallback", False),
                general_fallback_unverified=kwargs.get("general_fallback_unverified", False),
                allow_aromatic_general=kwargs.get("allow_aromatic_general", False),
            ).name(frags[0])
    except Exception:
        return None
    from orthonym.errors import is_failure_name
    if not frag_name or is_failure_name(frag_name):
        return None
    # -1e: the reclaim comes from threading the best-effort flags into the
    # fresh instance above (a hard identical fragment -- e.g. a silabicyclic ring --
    # now names, where the PIN-tier instance abstained). The emitted form is the
    # frozen space-join, which OPSIN parses to the multi-copy structure and
    # round-trips to the input full InChIKey (verified). It is byte-identical on the
    # PIN path, so no PIN-tier / labelling change. (An earlier revision emitted a
    # em-dash 'A—A (1/1)' form here on the false premise that the space-join
    # did not parse; the a review review refuted that -- 'ethanol ethanol' RTs FULL --
    # and the em-dash form wrongly asserts an adduct relation excludes for
    # identical entities and shipped labelled PIN, so it was reverted.)
    joined = ' '.join([frag_name] * len(frags))
    from orthonym.rules.adduct_drawn_respelling import repeated_copies_respelling   # the copies OPSIN reads together
    joined = repeated_copies_respelling(frags[0], frag_name, len(frags), canonical_smiles, style, dict(
        general_fallback=kwargs.get("general_fallback", False), allow_aromatic_general=kwargs.get(
            "allow_aromatic_general", False), general_fallback_unverified=kwargs.get(
            "general_fallback_unverified", False))) or joined
    # The Blue Book has no construction that repeats a name for identical
    # components (the Blue Book, defines adducts of SEPARATE
    # molecular entities), so the space-join is a correct systematic name that is
    # not a PIN: recorded as not the PIN, the default tier declines it and
    # best-effort ships it labelled systematic_verified (the paper's label
    # semantics, Methods 'Tiers').
    try:
        from orthonym.metrics.provenance import record_non_pin_fragment
        record_non_pin_fragment(joined)
    except Exception:  # a label record must never break naming
        pass
    return joined


def _handle_multiplicative(mol, smiles, canonical_smiles, features=None, *,
                           style: str = "pin", **kwargs) -> Optional[str]:
    """Mirrors namer.py:1041-1043."""
    from orthonym.rules.multiplicative import name_multiplicative
    return name_multiplicative(mol)


def _handle_carbohydrate_lookup(mol, smiles, canonical_smiles, features=None, *,
                                style: str = "pin", **kwargs) -> Optional[str]:
    """Catalog-first carbohydrate cascade (a phase +).

    The cascade at namer.py:1051-1062 inlined a plain lookup-then-join. This
    handler keeps that fast-path FIRST and extends it with two new
    engines, behind the broadened predicate :func:`_is_carbohydrate_lookup`:

    1. **Catalog (``lookup_sugar``) FIRST.** If it returns ``(anomer, config,
       base_name)``:

       * ** uronic interception.** The free uronic acid SMILES is itself a
         catalog key (``URONIC_ACID_NAMES`` -> ``ALL_SUGAR_NAMES``), so
         ``lookup_sugar`` returns ``base_name == "glucuronopyranose"``. The plain
         ``"-".join`` would emit the OPSIN-UNPARSEABLE ``beta-D-glucuronopyranose``
         (the validity gate then suppresses it to ``unknown``). So when
         ``"urono" in base_name`` we route to
         :func:`~orthonym.data.sugar_names.uronic_free_acid_name`, which emits
         the free-acid form ``beta-D-glucopyranuronic acid``.
         A ``None`` from it cascade-continues (fail-closed).
       * **Otherwise** the existing plain ``"-".join(parts)`` is UNCHANGED, so
         every non-uronic cataloged sugar (incl. simple glycosides handled
         elsewhere and the cataloged amino sugars) stays byte-identical.

    2. **Systematic monosaccharide (/).** On a catalog miss, try
       :func:`~orthonym.data.sugar_names.name_monosaccharide_systematic` so a
       free deoxy/amino/uronic single sugar ring names systematically
       (``6-deoxy-beta-D-glucopyranose``) rather than as a substituted oxane.

    3. **Disaccharide / oligosaccharide.** On a further miss, try
       :func:`~orthonym.rules.oligosaccharides.name_disaccharide` for the
       glycosyl-glycoside / glycosylglycose form.

    The first non-None wins; otherwise ``None`` (cascade-continue -> the existing
    pipeline names it byte-identically). All imports are lazy/in-function.
    """
    # Catalog-join (//F-CATALOG-JOIN) then systematic monosaccharide
    # — factored into sugar_names.name_free_sugar so the free-sugar-ester
    # path names its residual through the SAME cascade (DRY). Byte-identical.
    from orthonym.data.sugar_names import name_free_sugar
    free = name_free_sugar(mol, canonical_smiles)
    if free is not None:
        return free

    # W6-P1: free-sugar mono-phosphate / sulfate ester (BB).
    # Fires only on a single sugar ring bearing exactly one O-phosphate/O-sulfate;
    # fail-closed (None) otherwise -> disaccharide, then cascade-continue.
    from orthonym.data.sugar_names import name_sugar_ester
    ester = name_sugar_ester(mol, canonical_smiles)
    if ester is not None:
        return ester

    #.4: free sugar bearing N-acyl (no functional-class analog for
    # an amide) or O-acyl+N-acyl combined decoration that ``name_sugar_ester``'s
    # functional-class ester route cannot express (see the function's own
    # docstring for why). Tried ONLY after the two functional-class routes
    # above have declined, so it never preempts their preferred spelling.
    from orthonym.data.sugar_names import name_free_sugar_decorated_prefix
    decorated = name_free_sugar_decorated_prefix(mol)
    if decorated is not None:
        return decorated

    # W6-P2: glycosylamine (anomeric -NH2) and glycosyl halide
    # (anomeric halogen). Each fail-closed on any non-exact shape.
    from orthonym.data.sugar_names import name_glycosyl_halide, name_glycosylamine
    for _fn in (name_glycosylamine, name_glycosyl_halide):
        _nm = _fn(mol, canonical_smiles)
        if _nm is not None:
            return _nm

    # W6-P3: O-methyl ether sugar. Fail-closed on non-O-methyl.
    from orthonym.data.sugar_names import name_sugar_o_methyl
    ome = name_sugar_o_methyl(mol, canonical_smiles)
    if ome is not None:
        return ome

    # W6B-T8: open-chain aldonate / aldarate(partial) ester.
    from orthonym.data.sugar_names import name_aldonate_ester
    aldonate = name_aldonate_ester(mol, canonical_smiles)
    if aldonate is not None:
        return aldonate

    # W6B-T9: N-alkylamino open-chain aldose.
    from orthonym.data.sugar_names import name_amino_deoxy_open_sugar
    amino_open = name_amino_deoxy_open_sugar(mol, canonical_smiles)
    if amino_open is not None:
        return amino_open

    # W6B-T12: glycosyloxy on a senior aglycone, ABOVE the glycoside
    # decomposition path so the aglycone-as-parent form wins over the legacy
    # (glycosyloxy)aglycone form.
    from orthonym.data.sugar_names import name_glycosyloxy_aglycone
    glyoxy = name_glycosyloxy_aglycone(mol, canonical_smiles)
    if glyoxy is not None:
        return glyoxy

    # W6B-T13: C-glycosyl on a senior aglycone.
    from orthonym.data.sugar_names import name_c_glycosyl_aglycone
    cgly = name_c_glycosyl_aglycone(mol, canonical_smiles)
    if cgly is not None:
        return cgly

    # W8-P7b.5: glycosyloxy n-O-yl on a senior parent — a sugar bonded
    # via a NON-anomeric ring O -> (<anomer>-<config>-glycopyranos-n-O-yl)<parent>.
    # Fires ABOVE the deferral veto below; fail-closed (None) on any non-exact shape.
    from orthonym.data.sugar_names import name_glycosyloxy_yl_parent
    noyl = name_glycosyloxy_yl_parent(mol, canonical_smiles)
    if noyl is not None:
        return noyl

    # W8-P7b.4: C-substituted monosaccharide -> <n>-C-<sub>- or
    # <n>-deoxy-<n>-<sub>-<sugar>. Fail-closed (None) on any non-exact shape; the
    # substituted-centre config + locant are RT-verified (fail-closed w/o Java).
    from orthonym.data.sugar_names import name_c_substituted_sugar
    csug = name_c_substituted_sugar(mol, canonical_smiles)
    if csug is not None:
        return csug

    # W6B- fail-closed veto (n-O-yl, remainder): a sugar-O-ether the
    # namers cannot handle would otherwise drop the sugar (a wrong name) via the
    # general chain namer -> refuse ('' -> unknown), never ship a sugar-dropping name.
    #
    #.1: KEPT as '' (does NOT cascade to T4), unlike the ulosonic veto
    # below. `name_glycosyloxy_yl_parent` (above) recognises the identical n-O-yl
    # shape and structurally dominates this predicate for every constructed
    # witness tried (plain alkyl/acid aglycones all resolved upstream) -- but that
    # producer's locant pick is a HARD OPSIN round-trip (`opsin_parse` fails
    # CLOSED without Java), so with no jar / a transient OPSIN failure it ALWAYS
    # declines while this cheap RDKit-only predicate still fires True. Flipping to
    # `None` in exactly that gap would let the cascade fall through to the general
    # chain namer, which drops the whole sugar (the wrong name this veto exists to
    # prevent) -- a project rule (a fail-closed removal can unmask a worse
    # generator). No real witness that reaches this site with all upstream
    # producers declined was found in the 413-row glycan backlog (structural
    # signal is 0/413) or constructed by hand, so the flip's safety here is
    # UNVERIFIED; kept fail-closed per the task's own escape clause.
    from orthonym.data.sugar_names import _is_sugar_o_ether_leak
    if _is_sugar_o_ether_leak(mol):
        return ''

    # Disaccharide / oligosaccharide.
    from orthonym.rules.oligosaccharides import name_disaccharide
    disacc = name_disaccharide(mol)
    if disacc is not None:
        return disacc

    # W6B- fail-closed veto: an uncataloged 2-ulosonic acid must NOT fall through
    # to the general ring-carboxylic namer (which drops side-chain stereo -> a
    # wrong, RT-failing name).
    #
    #.1: '' -> None on the BEST-EFFORT tier ONLY (cascades to T4/general
    # instead of terminating); PIN/default stays '' -- BYTE-IDENTICAL, proven by
    # `tests/unit/rules/test_systematic_carbohydrate.py::TestW6bUlosonicAcid::
    # test_uncataloged_ulosonic_fails_closed`, which calls the PIN-tier
    # `name_compound` default and asserts abstention. An earlier untiered attempt
    # at this flip (both tiers -> None) broke exactly that test: PIN-tier then
    # cascaded to the general engine and shipped a stereo-dropped name instead of
    # abstaining -- a real regression against the "PIN/default byte-identical"
    # invariant, caught by the existing suite before this shipped.
    #
    # On best-effort, measured on the 9 real structural positives in the 413-row
    # glycan backlog (`_is_uncataloged_ulosonic_acid` True): under '' this site
    # was NOT actually protecting anything on THAT tier either -- 8/9 already
    # abstained cleanly and the 9th (an O-acetylated N-acetylneuraminic-acid-like
    # ring) shipped a WRONG best-effort name via the UNRELATED general-engine
    # stereo-omission recovery ladder (`_try_general_engine_recovery`, namer.py
    # ~3680-3745) regardless of '' vs None -- that ladder fires whenever the
    # top-level result is a failure sentinel (namer.py:3070
    # `is_failure_name(result)`), independent of which dispatch class produced
    # the sentinel. So '' bought that witness nothing on best-effort. Flipping to
    # None there instead lets LOWER-priority dispatch entries (natural products /
    # peptide / retained-name / GENERAL) get a turn first: 2 of the 9 witnesses
    # that used to abstain now emit a full-InChIKey-verified correct name (`rt`),
    # the 6 others are unchanged (still abstain), and the 1 wrong witness is
    # unchanged (still wrong, from the unrelated general-engine hole above -- NOT
    # something this veto's return value controls either way). 0 new wrong
    # introduced on best-effort. See task-1.1-report.md for the full witness table.
    from orthonym.data.sugar_names import _is_uncataloged_ulosonic_acid
    if _is_uncataloged_ulosonic_acid(mol, canonical_smiles):
        from orthonym.metrics.provenance import best_effort_ctx
        return None if best_effort_ctx.get() else ''
    return None


def _handle_natural_product(mol, smiles, canonical_smiles, features=None, *,
                            style: str = "pin", **kwargs) -> Optional[str]:
    """Mirrors namer.py:1071-1073, with the systematic PIN offered first.

    (the Blue Book): "When the full structure is known, a 'systematic name'
    may be generated in accordance with Rules described in Chapters through ...
    Preferred IUPAC names (PINs) are not identified for the compounds in this Chapter."
    So where the strict path builds the to name of a molecule this route would
    name ('morphine', '(5R,6S,9R,13S,14R)-4,5-epoxy-17-ethylmorphin-7-ene-3,6-diol'),
    that name is the PIN and is returned instead of the trivial or semisystematic name
    (``_systematic_pin_before_natural_product``).

    Where the molecule's PIN is a bridged fused name that the builder does not complete
    (an ester such as diamorphine's, a stereocentre outside the ring system, the
    'azanoethano' bridge of the morphinans that OPSIN 2.9.0 cannot read), the
    natural-product name is still returned for breadth but recorded as not the PIN
    (``record_non_pin_fragment``, name-scoped, as the retained peptide names): the wider
    tiers keep it labelled below the PIN and the default tier declines it (the user's
    decision on natural-product names, PIN class program Task 32: "the default tier
    declines a natural-product name only where no systematic PIN is built"). A parent of
    the exact-match list (``NAME_EXACT_NP_PARENTS``, 'hasubanan') keeps its name and the label
    the namer gives list names, systematic_verified, verified 'identity' (``namer._np_exact_list_name``;
    the Blue Book, "Preferred IUPAC names (PINs) are not identified for the compounds in
    this Chapter"); the default tier emits it as its exception for list names
    (``namer._default_tier_emits``). Every other natural-product name is returned as before."""
    systematic = _systematic_pin_before_natural_product(mol, canonical_smiles)
    if systematic is not None:
        return systematic
    # the systematic name of Chapters to is offered next (user decision 2026-10-31), also for a
    # list parent, except where its numbering is OPSIN's alone (``_keeps_list_parent_name``)
    if not _keeps_list_parent_name(mol, canonical_smiles or Chem.MolToSmiles(mol)):
        from orthonym.rules.natural_products import systematic_name_before_natural_product
        systematic = systematic_name_before_natural_product(mol)
        if systematic is not None:
            return systematic
    name = _natural_product_name(mol)
    if name:
        from orthonym.data.natural_products import NAME_EXACT_NP_PARENTS
        from orthonym.rules.bridged_fused_pin import has_bridged_fused_reading
        if name not in NAME_EXACT_NP_PARENTS and has_bridged_fused_reading(mol):
            from orthonym.data.natural_products import get_natural_product_name
            from orthonym.metrics.provenance import record_non_pin_fragment, record_source
            record_non_pin_fragment(name)
            if get_natural_product_name(canonical_smiles or Chem.MolToSmiles(mol)) == name:
                # a trivial name of the exact-match table ('oxycodone') is a retained
                # trivial name: labelled systematic_verified, source trivial_retained,
                # emitted at the default tier only with '--trivial' (the user's decision:
                # "trivial names as retained trivial names")
                record_source("trivial_retained")
    return name


def _systematic_pin_before_natural_product(mol, canonical_smiles: Optional[str] = None) -> Optional[str]:
    """The bridged fused PIN of a molecule the natural-product route names, or
    None. (the Blue Book) "A bridged fused system (see Section)
    is used to generate names for structures that cannot be named by normal fusion
    nomenclature"; "fused ring systems > bridged fused systems >
    non-fused bridged systems". The 4,5-epoxymorphinans (morphine, codeine, thebaine,
    nalbuphine, ...) and the bridged terpenoid skeletons the natural-product tables
    name are such systems; the builder (``rules.bridged_fused_pin``) names them on a
    certified parent or declines.

    The name is taken only when OPSIN reads it back to the input's full InChIKey
    (``_rt_full_match``), so a name the exit gate would reject never replaces the
    natural-product name (the molecule keeps that name instead of abstaining). An internal
    error of the builder is a decline (``name_bridged_fused_pin`` runs it under
    ``bridged_fused.builder_declining_on_error``), and one of the caller's class check
    ``has_bridged_fused_reading`` answers False under the same guard: either way the route
    returns its natural-product name, never an exception. A Table 10.1 parent of the exact-match
    list whose builder name rests on a numbering OPSIN alone gives keeps its list name
    (``_keeps_list_parent_name``)."""
    from orthonym.rules.bridged_fused import name_bridged_fused_pin
    got = name_bridged_fused_pin(mol)
    if not got or not got[0]:
        return None
    if _keeps_list_parent_name(mol, canonical_smiles or Chem.MolToSmiles(mol)):
        return None
    return got[0] if _rt_full_match(got[0], mol) else None


def _keeps_list_parent_name(mol, canonical_smiles: str) -> bool:
    """True when ``mol`` is exactly a parent of the exact-match list
    (``NAME_EXACT_NP_PARENTS``) and the builder's reading of it rests on a parent whose numbering
    nothing but OPSIN gives (``has_unchecked_parent_numbering``: a tetravalent fusion atom,
    which ``compute_fused_numbering`` has no grid for). the Blue Book "
    Semisystematic names of recommended parent structures are listed in Table 10.1": the list
    name is the book's own string, and the book names no PIN for these compounds (
    ), so a systematic name replaces it only where every part of that name, the
    numbering included, is the engine's. 'lycopodane' keeps its name; the exact-list parents
    named on a skeleton with no such parent (kaurane, sparteine, trichothecane) take theirs, as
    before. A decorated parent is not a list name and is not asked. The general tiers read no
    list name (``get_natural_product_name``), so the builder's name stands in their second run."""
    from orthonym.data.natural_products import NAME_EXACT_NP_PARENTS, get_natural_product_name
    from orthonym.rules.bridged_fused_pin import has_unchecked_parent_numbering
    return (get_natural_product_name(canonical_smiles) in NAME_EXACT_NP_PARENTS
            and has_unchecked_parent_numbering(mol))


# Re-entrancy flag for _handle_peptide's substitutive sub-namer (see its body). While it is set, the peptide module
# offers no backbone-substitutive name (``rules.peptides.name_peptide(backbone=False)``): the sub-namer is the PIN path,
# and a piece of it named by the module's splice ('2-(glycinamido)propanoic acid') would enter the PIN path's name.
_PEPTIDE_SUBST_ACTIVE = False

# True while the second attempt of that sub-namer names a molecule that has a peptide name: the
# demoted N-acyl float is then not offered on an amino acid with a systematic name
# (decomposition.engine.gate_nonsuffix_nacyl_float). Part of every memo key that carries
# _PEPTIDE_SUBST_ACTIVE.
_PEPTIDE_NAME_STANDS = False

# Size ceiling for the substitutive sub-namer attempt. Above it, the general
# path cannot build a clean substitutive PIN anyway (it drops backbone atoms on
# big/branched peptides -> RT-fails -> retained fallback), so a full general pass
# on, say, a 30-residue lysinamide (~240 heavy atoms) is pure wasted cost (~50 s).
# Small di/tri-peptides (the ones that DO build a substitutive PIN) are well
# under this. Skip the attempt above it and go straight to the retained name.
# Set at 120 to skip ONLY the pathological giants (a 30-residue ~internal notes peptide)
# while leaving every realistic di–deca-peptide's behaviour byte-identical (the
# sub-namer run also warms stereo perception the retained fallback then reuses,
# so a too-low cap would silently drop stereo descriptors from a mid-size
# peptide's retained name).
_PEPTIDE_SUBST_MAX_HEAVY = 120


def _rt_full_match(name: str, mol) -> bool:
    """True iff ``name`` OPSIN-parses to the SAME full InChIKey as ``mol``.
    Fail-closed: any parse/RDKit error returns False. Used by _handle_peptide to
    reject a substitutive sub-name that silently dropped a backbone atom before
    trusting it over the retained peptide name (0-wrong), and by
    _systematic_pin_before_natural_product before a bridged fused name replaces a
    natural-product name."""
    try:
        from rdkit import Chem

        from orthonym.validation.opsin_roundtrip import opsin_parse
        osmi = opsin_parse(name)
        if not osmi:
            return False
        om = Chem.MolFromSmiles(osmi)
        if om is None:
            return False
        return Chem.MolToInchiKey(om) == inchikey_of(mol)
    except Exception:
        return False


def _breaks_pin_spelling(name: str, mol) -> bool:
    """True when the PIN spelling check finds a rule ``name`` breaks other than. The marker
    ("INTRODUCTION", the Blue Book: no PINs are identified for the compounds of Chapter) lowers every
    name of an amino acid or peptide, retained or systematic, so it says nothing of the form of a substitutive name;
    any other failure is a rule of the systematic name itself ("Maximum number of substituents
    corresponding to the principal characteristic group",: a parent that carries fewer amide groups than
    another chain of the structure). Fail-open: a check that raises finds no failure."""
    try:
        from orthonym.validation.pin_spelling import check_pin_spelling
        rules = {f.rule for f in check_pin_spelling(mol, name)} - {"P-100"}
        if rules == {"P-51.4.1.1"}:
            # the 'a' PIN of a long chain is built by no producer, so neither the substitutive name
            # nor the peptide name is the PIN; leaves that choice open. The peptide name stands for a
            # chain of retained residues, the substitutive name for any other
            from orthonym.rules.peptides import retained_residue_name_applies
            return retained_residue_name_applies(mol)
        return bool(rules)
    except Exception:
        return False


def _caller_tier_flags() -> dict:
    """The engine switches of the tier a peptide sub-namer is called at, as ``name`` published them (an empty
    dict for the PIN tier: the sub-namer is then the PIN tier's, as it always was)."""
    from orthonym.metrics.provenance import (allow_aromatic_general_ctx, best_effort_ctx,
                                             full_coverage_ctx, general_fallback_ctx)
    flags = {"general_fallback": general_fallback_ctx.get(),
             "general_fallback_unverified": best_effort_ctx.get(),
             "allow_aromatic_general": allow_aromatic_general_ctx.get(),
             "full_coverage": full_coverage_ctx.get()}
    return flags if flags["general_fallback"] else {}


def _handle_peptide(mol, smiles, canonical_smiles, features=None, *,
                    style: str = "pin", **kwargs) -> Optional[str]:
    """: peptide / N-acyl-amino-acid PINs are the SUBSTITUTIVE form.

    Chapter identifies NO preferred IUPAC names (the Blue Book:
    "Preferred IUPAC names (PINs) for the natural products in Chapter are
    not identified"), and the rule's exhaustive PIN functional-parent lists exclude
    every amino acid -- so the retained acyl-prefix peptide name (glycylglycine)
    and retained amino-acid parents are NON-PIN. PREFER the general substitutive
    amido PIN by re-naming with the PEPTIDE class excluded (which routes the
    molecule through the general/composer path -> '(pyrrolidine-2-carboxamido)
    acetic acid', '(2S)-2-[(2S)-2-aminopropanamido]propanoic acid', ...). The
    sub-name is RT-gated AND independently full-InChIKey re-verified (the
    general/composer path can SILENTLY DROP a backbone substituent --
    universal_pipeline_unnameable_substituent --
    and ship a partial name the PIN-path gate misses, the E1-scoping hole; e.g.
    Arg-Gly -> 'aminoguanidinoacetic acid', a DIFFERENT molecule). A residue the
    general path cannot yet build a clean PIN for (branched/exotic side chains --
    leucyl, arginyl, ...) fails that check and falls back to the retained peptide
    name, so the peptide never silently abstains (breadth-preserving). 0-wrong is
    unaffected."""
    from orthonym.errors import is_failure_name
    from orthonym.rules.peptides import name_peptide
    # Re-entrancy guard: the substitutive sub-namer routes the whole molecule
    # through the general/composer path, whose fragment-level naming can re-reach
    # this handler on a sub-fragment that is itself a small peptide. Without this
    # guard each level would spawn a fresh sub-namer -> exponential blow-up/hang.
    # Only the TOP-level peptide gets the substitutive attempt.
    global _PEPTIDE_SUBST_ACTIVE, _PEPTIDE_NAME_STANDS
    _in = canonical_smiles or smiles
    _subst = None       # the systematic name of a spelling-flawed attempt, held until the peptide name is looked up
    _attempt_state = None   # what that attempt left (provenance, stored candidate), put back if its name ships after all
    if (_in and not _PEPTIDE_SUBST_ACTIVE
            and mol.GetNumHeavyAtoms() <= _PEPTIDE_SUBST_MAX_HEAVY):
        try:
            from orthonym.decomposition.engine import _NACYL_FLOAT_REFUSALS
            from orthonym.namer import Orthonym

            def _sub_name(**tier_flags):
                return Orthonym(
                    style=style,
                    _seed_excluded_dispatch_classes=frozenset({StoutClass.PEPTIDE}),
                    **tier_flags,
                ).name(_in)

            def _usable(name):
                return (name and not is_failure_name(name)
                        and _rt_full_match(name, mol))

            def _attempt():
                global _PEPTIDE_SUBST_ACTIVE, _PEPTIDE_NAME_STANDS
                _PEPTIDE_SUBST_ACTIVE = True
                try:
                    # User decision A (2026-09-26): an amino acid substituted on its
                    # nitrogen takes the systematic substitutive name at the PIN tier
                    # (the Blue Book "Method (1) generates preferred
                    # IUPAC names"; '[(methanesulfinothioyl)amino]acetic acid (PIN)'
                    #). Pass 1 withholds the bare 'N-<acyl>' float onto a
                    # non-suffix nitrogen ('N-acetamidoacetylglycine'), so the composer can
                    # build '(2-acetamidoacetamido)acetic acid'.
                    _refused: list = []
                    _tok = _NACYL_FLOAT_REFUSALS.set(_refused)
                    try:
                        _subst = _sub_name()
                    finally:
                        _NACYL_FLOAT_REFUSALS.reset(_tok)
                    _demoted = False
                    if not _usable(_subst) and _refused:
                        # Pass 2 (only when pass 1 failed because the gate withheld a
                        # float): the float ships as an honest demotion -- still validated,
                        # but not a PIN ('N-(4-hydroxyoctanoyl)glycine', a general
                        # name). A molecule that has a peptide name keeps it where the
                        # float would cite N on an amino acid with a systematic name
                        #.
                        _peptide_name = name_peptide(mol, backbone=not _PEPTIDE_SUBST_ACTIVE)
                        _PEPTIDE_NAME_STANDS = bool(
                            _peptide_name and not is_failure_name(_peptide_name))
                        from orthonym.metrics import provenance as _pv
                        _prov_before_float = _pv.get_provenance()
                        _subst = _sub_name()
                        _demoted = True
                        _tier_flags = _caller_tier_flags()
                        if _usable(_subst) and _tier_flags:
                            # Pass 3, a wider tier only, for a float that pass 2 ships. The PIN vocabulary of the
                            # sub-namer has no producer for a prefix of the molecule (a ring the promoted producers
                            # of the PIN tier name, '4-methylpiperazin-1-yl'), and the float cites the locant N on a
                            # parent that has no amide or amine suffix, where N relates to no part of the name:
                            # Position of locants (the Blue Book, "Locants (numerals and/or letters)
                            # are placed immediately before that part of the name to which they relate"); the
                            # locant N of an N-substituted amide is the nitrogen of its amide suffix
                            # N-Substitution. The molecule is named once more by the tier's own engine,
                            # the float withheld, and, when that name is not accepted, by the engine of the tier
                            # below that has no unverified opt-in (best-effort offers complete's). The name that
                            # is accepted is the one the engine builds: the amido prefix of (method
                            # (1) generates preferred IUPAC names) where it can, or a method (2) acylamino
                            # name, which is a valid systematic name and not a PIN ('2-[(4-amino-4-oxo-2-
                            # sulfobutanoyl)(octadecyl)amino]butanedioic acid'); the float stays the name of a
                            # molecule that no engine names otherwise (an offer, not a return).
                            # The float is a rejected candidate when a wider name wins: the provenance its naming
                            # left (the producer, the gate outcome) is put back before that naming
                            # (``restore_provenance``), and the float's own back when none wins.
                            _prov_with_float = _pv.get_provenance()
                            _offers = [_tier_flags]
                            if _tier_flags["general_fallback_unverified"]:
                                _offers.append({**_tier_flags, "general_fallback_unverified": False,
                                                "full_coverage": False})
                            for _offer in _offers:
                                _pv.restore_provenance(_prov_before_float)
                                _tok = _NACYL_FLOAT_REFUSALS.set([])
                                try:
                                    _wider = _sub_name(**_offer)
                                finally:
                                    _NACYL_FLOAT_REFUSALS.reset(_tok)
                                # It wins when it is in PIN form: a name that cites 'oxo' for an acyl or a recorded
                                # non-PIN part (the last-resort floor, '1-oxopentane') does not displace a float
                                # whose parent is a retained residue ('N-acylglutamyl-D-proline').
                                if _usable(_wider) and not _pv.name_carries_non_pin_part(
                                        _pv.get_provenance(), _wider):
                                    _subst, _demoted = _wider, False
                                    break
                            else:
                                _pv.restore_provenance(_prov_with_float)
                finally:
                    _PEPTIDE_SUBST_ACTIVE = False
                    _PEPTIDE_NAME_STANDS = False
                _ok = _usable(_subst)
                # a systematic name that breaks a rule of the PIN spelling is offered, not preferred: the handler
                # prefers the substitutive name because it is the PIN (decision A), and this one is not
                _flawed = bool(_ok and not _demoted and _breaks_pin_spelling(_subst, mol))
                return (_subst if _ok else None), _demoted, _flawed

            # One substitutive attempt per peptide per top-level naming call. The
            # decomposition re-reaches this handler for the same peptide fragment
            # from many cut contexts, and every visit ran one or two fresh
            # whole-pipeline sub-namers: 1,096 of them (243 of 267 s) for a ChEBI
            # siderophore that the measured code named in 17 s, 85 for the ChEBI
            # glycopeptides (the NATIVE_HANG rows). The replay-memo is scope-bound
            # (assembly.nested_memo: provenance side effects replayed on a hit,
            # ORTHONYM_MEMO=verify recomputes), and its key carries every input the
            # sub-namer reads: the molecule, the style and the ambient naming state
            # (nested_memo.renaming_state) the fresh instance inherits. A hit charges no
            # budget (replay_budgets=False): the unmemoised repeat it replaces ran
            # warm (145 analysis calls cold, then 0, 0, 0 for a ChEBI 12-residue
            # peptide), and replaying the cold cost per hit spent the 500-call
            # budget, so the peptide abstained instead of shipping its name.
            from orthonym.assembly.nested_memo import cached_nested_call, renaming_state
            _key = (_in, style, renaming_state())
            from orthonym.assembly.coverage_scoring import _confidence_store
            from orthonym.metrics.provenance import get_provenance, restore_provenance
            _before = (get_provenance(), getattr(_confidence_store, "last_candidate", None))
            _subst, _demoted, _flawed = cached_nested_call(
                "peptide_substitutive_attempt", _key, _attempt,
                replay_budgets=False)
            if _flawed:
                # the name is offered, not returned: what the attempt recorded (its provenance, the stored
                # candidate whose locant map the stereo backstop reads) is not that of the name returned below
                _attempt_state = (get_provenance(), getattr(_confidence_store, "last_candidate", None))
                restore_provenance(_before[0])
                _confidence_store.last_candidate = _before[1]
            if _subst and not _flawed:
                if _demoted:
                    # Name-scoped record in THIS context: the float site records its
                    # own string, but the sub-namer may have reshaped the whole name.
                    from orthonym.metrics.provenance import record_non_pin_fragment
                    record_non_pin_fragment(_subst)
                return _subst
        except Exception:
            _subst = None
            _PEPTIDE_SUBST_ACTIVE = False
            _PEPTIDE_NAME_STANDS = False
    _retained = name_peptide(mol, backbone=not _PEPTIDE_SUBST_ACTIVE)
    if _subst and not (_retained and not is_failure_name(_retained)):
        # no peptide name to prefer: the systematic name that breaks a spelling rule still ships (a name is never lost),
        # with what its attempt recorded: its producer, its gate outcome, the candidate of the stereo backstop
        from orthonym.assembly.coverage_scoring import _confidence_store
        from orthonym.metrics.provenance import restore_provenance
        if _attempt_state:
            restore_provenance(_attempt_state[0])
            _confidence_store.last_candidate = _attempt_state[1]
        return _subst
    if _retained and not is_failure_name(_retained):
        # The retained acyl-prefix peptide name ('prolylalanylalanine') is kept
        # for breadth, but it is not a PIN: controller ruling (2026-09-24, TRIAGE.md
        # 'Controller rulings'): "D-a does NOT extend to peptides ... the PIN is the
        # substitutive name"; (the Blue Book) identifies no PIN for
        # Chapter. Name-scoped record: a shipped name that carries this string
        # is labelled below pin_verified; the name itself is unchanged.
        from orthonym.metrics.provenance import record_non_pin_fragment
        record_non_pin_fragment(_retained)
    return _retained


def _handle_retained_name(mol, smiles, canonical_smiles, features=None, *,
                          style: str = "pin", **kwargs) -> Optional[str]:
    """Mirrors namer.py:1086-1088 — direct dict lookup.

    A table name that the curated PIN list denies and the hand-curated side keeps
    (``pin: false`` with ``hc_override``: the three adenylic acids, glycine, the
    nucleosides, pentazolidine, see ``data/iupac_2013_pin_list.json``) is a name the
    project knows is not a PIN. It still ships at the wider tiers, so the hit is
    recorded as a non-PIN fragment (name-scoped, ``record_non_pin_fragment``): the
    shipped name is labelled below pin_verified and the default tier declines it.
    """
    from orthonym.data import ALL_RETAINED_NAMES
    from orthonym.data.pin_policy import PIN_DENY
    name = ALL_RETAINED_NAMES.get(canonical_smiles)
    if name is None:
        from orthonym.rules.benzo_peri_parents import benzo_peri_fused_name
        return benzo_peri_fused_name(mol)
    from orthonym.rules.benzene_unnumbered import retained_benzene_group_is_labelled
    if name and retained_benzene_group_is_labelled(mol, name):      # 'benzonitrile' numbers no group carbon
        return None
    if name:
        # (the Blue Book): the systematic name of a retained amino acid ('aminoacetic acid') is
        # offered first (rules.amino_acids.systematic_amino_acid_name); the retained name is the fallback.
        from orthonym.data.amino_acids import is_retained_amino_acid_name
        if is_retained_amino_acid_name(name):
            from orthonym.rules.amino_acids import systematic_amino_acid_name
            offered = systematic_amino_acid_name(mol)
            if offered:
                return offered
        # INTRODUCTION: likewise the systematic name of a retained nucleoside or nucleotide
        # ('adenosine', '5'-adenylic acid') is offered first (rules.nucleosides.systematic_nucleoside_name)
        from orthonym.rules.nucleosides import RETAINED_NUCLEOSIDE_NAMES
        if name in RETAINED_NUCLEOSIDE_NAMES:
            from orthonym.rules.nucleosides import systematic_nucleoside_name
            offered = systematic_nucleoside_name(mol)
            if offered:
                return offered
    if name and name.lower().strip() in PIN_DENY:
        from orthonym.metrics.provenance import record_non_pin_fragment
        record_non_pin_fragment(name)
    return name


def _handle_amino_acid(mol, smiles, canonical_smiles, features=None, *,
                       style: str = "pin", **kwargs) -> Optional[str]:
    """Mirrors namer.py:1091-1094. A retained name of the tables ('L-alanine', 'homocystine') gives way to the
    systematic name of the molecule when one is offered (``rules.amino_acids.systematic_amino_acid_name``); else it
    ships, labelled below the PIN by the spelling check: INTRODUCTION (the Blue Book),
    "Preferred IUPAC names (PINs) are not identified for the compounds in this Chapter"."""
    from orthonym.rules.amino_acids import name_amino_acid
    name = name_amino_acid(mol, canonical_smiles)
    from orthonym.data.amino_acids import is_retained_amino_acid_name
    if name and is_retained_amino_acid_name(name):
        from orthonym.rules.amino_acids import systematic_amino_acid_name
        return systematic_amino_acid_name(mol) or name
    return name


def _handle_skeletal_replacement(mol, smiles, canonical_smiles, features=None, *,
                                 style: str = "pin", **kwargs) -> Optional[str]:
    """Mirrors namer.py:1100-1102."""
    from orthonym.rules.skeletal_replacement import try_skeletal_replacement_name
    return try_skeletal_replacement_name(mol)


def _handle_cyclophane(mol, smiles, canonical_smiles, features=None, *,
                       style: str = "pin", **kwargs) -> Optional[str]:
    """Mirrors namer.py:1111-1113.

    Wave-8 P8 (Task 8.12): OPSIN 2.9.0 still cannot parse ANY phane name, so
    there is no RT oracle -- but `rules.phane.build_phane_pin` now builds a
    BB-name-exact, correct-by-construction simplified-skeletal PIN
    for the monocyclic all-benzene-homophane class (verified against the Blue
    Book directly; guarded by `_phane_formula_veto`, a source-level atom-
    conservation check, since the RT-gate would otherwise fail OPEN with no
    Java). `_PHANE_PIN_RE` (namer.py) carves this PIN grammar out of the
    OPSIN validity gate so it isn't suppressed to a descriptive fallback.

    `name_cyclophane` falls back to the legacy semi-systematic bracket-prefix
    composer (`[m.n]paracyclophane`) for `is_cyclophane`-positive topologies
    `build_phane_pin` doesn't (yet) cover (heteroatom bridges, fused/hetero
    amplificants, von Baeyer/spiro skeletons, mixed amplificants, substituted
    phanes) -- that legacy form is UNVERIFIABLE (no BB-name-exact fixture, no
    RT oracle), so it is still withheld here: raise the G0
    UNSUPPORTED_RING_SYSTEM signal (jar-independent 'unknown') rather than
    emit it. Only a genuine `build_phane_pin` PIN is emitted.
    """
    from orthonym.opsin_capabilities import phane_enabled
    if phane_enabled():
        # the producer of offers a name; the round trip keeps or voids it (a void goes on to the code below)
        from orthonym.rules.phane_pin import general_phane_name, verified_or_none
        name = verified_or_none(general_phane_name(mol), smiles)
        if name is not None:
            return name
    from orthonym.rules.phane import build_phane_pin, name_cyclophane
    pin = build_phane_pin(mol)
    if pin is not None:
        return pin
    if name_cyclophane(mol) is not None:
        from orthonym.errors import unsupported_ring_system
        raise unsupported_ring_system()
    return None


def _handle_linear_phane(mol, smiles, canonical_smiles, features=None, *,
                         style: str = "pin", **kwargs) -> Optional[str]:
    """the linear phane name of ``rules.phane_pin``, kept only when OPSIN reads it back to the input. A
    structure the producer cannot name, or whose name the round trip voids, goes on to the next class."""
    from orthonym.rules.phane_pin import linear_phane_name, verified_or_none
    return verified_or_none(linear_phane_name(mol), smiles)


def _handle_inositol(mol, smiles, canonical_smiles, features=None, *,
                     style: str = "pin", **kwargs) -> Optional[str]:
    """ a phase follow-on: retained inositol PIN for the seven
    meso inositols; the chiral chiro pair is REFUSED to a deterministic
    descriptive fallback (RDKit perceives its absolute config non-deterministically,
    so a systematic CIP name would flip the enantiomer by atom order)."""
    from orthonym.rules.inositols import is_chiral_inositol, name_inositol
    nm = name_inositol(mol)
    if nm is not None:
        return nm
    if is_chiral_inositol(mol):
        from orthonym.namer import _descriptive_fallback
        return _descriptive_fallback(smiles)
    return None


def _is_nucleoside(mol, smiles, canonical_smiles, features=None, **kwargs) -> bool:
    """ a phase — decorated nucleoside / nucleotide recogniser (/).
    Fires only for a furanose-N-glycoside bearing a recognised sugar decoration
    (5'-phosphate chain or O-acyl ester) whose bare nucleoside is a retained
    name; bare nucleosides + the retained adenylic/inosinic monophosphates are
    NOT claimed here (they hit RETAINED_NAME first). Fail-closed."""
    from orthonym.rules.nucleosides import name_nucleoside
    from orthonym.rules.oligonucleotides import name_oligonucleotide
    return name_nucleoside(mol) is not None or name_oligonucleotide(mol) is not None


def _handle_nucleoside(mol, smiles, canonical_smiles, features=None, *,
                       style: str = "pin", **kwargs) -> Optional[str]:
    """ a phase — decorated nucleoside/nucleotide name (/). INTRODUCTION (the Blue Book)
    identifies no PIN for it, so the systematic name of the molecule is offered first
    (``rules.nucleosides.systematic_nucleoside_name``); the nucleoside name is the fallback. A linear 3'->5' chain
    of nucleosides has the name of ``rules.oligonucleotides`` (adenylyl-(3'->5')-uridine) in its place."""
    from orthonym.rules.nucleosides import name_nucleoside, systematic_nucleoside_name
    from orthonym.rules.oligonucleotides import name_oligonucleotide
    name = name_nucleoside(mol) or name_oligonucleotide(mol)
    if name is None:
        return None
    return systematic_nucleoside_name(mol) or name


def _handle_decomposition_pre_general(mol, smiles, canonical_smiles, features=None, *,
                                       style: str = "pin",
                                       _skip_decomposition: bool = False,
                                       **kwargs) -> Optional[str]:
    """Mirrors namer.py:1118-1122 — bond-cleavage decomposition.

    Returns None on decomposition-failed; the dispatcher falls through to
    GENERAL (byte-identical to namer.py:1118-1122 — the cascade
    falls through to the perceive/classify/assemble path on None).
    """
    if _skip_decomposition:
        return None
    from orthonym.decomposition import try_decompose
    from orthonym.metrics.producer_trail import noted
    return noted("decomposition", try_decompose(mol, style=style), mol)


def _handle_general(mol, smiles, canonical_smiles, features=None, *,
                    style: str = "pin", **kwargs) -> Optional[str]:
    """GENERAL pipeline catch-all per internal notes.

    Returns None to signal that ``_name_impl`` runs the legacy
    ``_perceive -> _classify -> assemble_name`` pipeline INLINE (Task
    158-02-01 design choice (a)). This decouples ``routing/`` from
    ``composer.py`` (boundary respect). The ``_name_impl`` body
    detects ``result.class_id == StoutClass.GENERAL and name is None``
    and runs the legacy pipeline directly.
    """
    return None


def _is_inorganic_acid(mol, smiles, canonical_smiles, features=None, **kwargs) -> bool:
    """; priority 40 (before ORGANOMETALLIC@50 so silicic acid is
    not claimed as a Si organometallic).

    Table arms: exact full-molecule canonical-SMILES match (charged conjugate bases never match); the ester arms
    (silicates, P-halide esters, boron and phosphorus(III) esters) name the caller's molecule by its structure.
    """
    if mol is None:
        return False
    from orthonym.rules.inorganic_acids import name_inorganic_acid
    return name_inorganic_acid(mol) is not None


def _handle_inorganic_acid(mol, smiles, canonical_smiles, features=None, **kwargs) -> Optional[str]:
    """Return the retained free-inorganic-oxoacid PIN (/), else None
    (cascade-continuation per internal notes)."""
    from orthonym.rules.inorganic_acids import name_inorganic_acid
    return name_inorganic_acid(mol)


def _is_mononuclear_hydride(mol, smiles, canonical_smiles, features=None, **kwargs) -> bool:
    """ a phase/7 (/ /); priority 45 (after
    INORGANIC_ACID@40 so an oxoacid is never claimed here, before ORGANOMETALLIC@50
    so a Group-15 As/Sb/Bi parent hydride is named substitutively, not as ORGM).

    PURE graph classifier (a phase generalised a phase): a mononuclear parent
    hydride — all-halogen hub (SF6/PF5 -> λ; PCl3/SF2/AsCl3 -> no λ) OR an
    organyl/bare Group-15 As/Sb/Bi hub (trimethylarsane / triphenylarsane /
    arsane). Fail-closed; no mutation.
    """
    if mol is None:
        return False
    from orthonym.rules.mononuclear_hydrides import name_mononuclear_hydride
    return name_mononuclear_hydride(mol) is not None


def _handle_mononuclear_hydride(mol, smiles, canonical_smiles, features=None, **kwargs) -> Optional[str]:
    """Return the λ-convention mononuclear-hydride PIN (/), else
    None (cascade-continuation per internal notes)."""
    from orthonym.rules.mononuclear_hydrides import name_mononuclear_hydride
    return name_mononuclear_hydride(mol)


def _is_chalcogen_chain(mol, smiles, canonical_smiles, features=None, **kwargs) -> bool:
    """ a phase; priority 46. A homogeneous O/S/Se/Te chain parent
    hydride (trisulfane/trioxidane). PURE graph classifier, fail-closed."""
    if mol is None:
        return False
    from orthonym.rules.polychalcogen import name_chalcogen_chain
    return name_chalcogen_chain(mol) is not None


def _handle_chalcogen_chain(mol, smiles, canonical_smiles, features=None, **kwargs) -> Optional[str]:
    """Return the chalcogen-chain PIN, else None (cascade-continuation)."""
    from orthonym.rules.polychalcogen import name_chalcogen_chain
    return name_chalcogen_chain(mol)


def _is_polychalcogen_oxide(mol, smiles, canonical_smiles, features=None, **kwargs) -> bool:
    """W3-P13; priority 46.5. A di-/polysulfoxide-sulfone: a chain
    of >=2 identical S/Se/Te (each lambda4/lambda6) every one bearing >=1 =O
    (CH3-S(=O)-S(=O)-CH3 -> ...disulfane-1,2-dione). PURE graph classifier,
    fail-closed."""
    if mol is None:
        return False
    from orthonym.rules.polychalcogen import name_polysulfoxide_sulfone
    return name_polysulfoxide_sulfone(mol) is not None


def _handle_polychalcogen_oxide(mol, smiles, canonical_smiles, features=None, **kwargs) -> Optional[str]:
    """Return the di-/polysulfoxide-sulfone PIN, else None
    (cascade-continuation)."""
    from orthonym.rules.polychalcogen import name_polysulfoxide_sulfone
    return name_polysulfoxide_sulfone(mol)


def _is_polyazane(mol, smiles, canonical_smiles, features=None, **kwargs) -> bool:
    """ a phase; priority 47. A polyazane-family parent hydride
    (hydrazine/diazene/triazane/azo). PURE graph classifier, fail-closed."""
    if mol is None:
        return False
    from orthonym.rules.polyazane import name_polyazane
    return name_polyazane(mol) is not None


def _handle_polyazane(mol, smiles, canonical_smiles, features=None, **kwargs) -> Optional[str]:
    """Return the polyazane-family PIN, else None (cascade-continuation)."""
    from orthonym.rules.polyazane import name_polyazane
    return name_polyazane(mol)


def _is_free_homonuclear_g14_hydride(mol, smiles, canonical_smiles, features=None, **kwargs) -> bool:
    """Wave-3 (/); priority 47.7. A free homonuclear Group-14
    catenated parent hydride (disilane / trisilane / digermene). PURE graph
    classifier, fail-closed."""
    if mol is None:
        return False
    from orthonym.rules.multiplicative import name_free_homonuclear_group14_hydride
    return name_free_homonuclear_group14_hydride(mol) is not None


def _handle_free_homonuclear_g14_hydride(mol, smiles, canonical_smiles, features=None, **kwargs) -> Optional[str]:
    """Return the free homonuclear Group-14 catenated-hydride PIN (/
    ), else None (cascade-continuation per internal notes)."""
    from orthonym.rules.multiplicative import name_free_homonuclear_group14_hydride
    return name_free_homonuclear_group14_hydride(mol)


def _is_dinuclear_hydride(mol, smiles, canonical_smiles, features=None, **kwargs) -> bool:
    """ a phase; priority 48. A two-atom Group-14/Group-15 catenated
    parent hydride (germylstibane). PURE graph classifier, fail-closed."""
    if mol is None:
        return False
    from orthonym.rules.mononuclear_hydrides import name_dinuclear_hydride
    return name_dinuclear_hydride(mol) is not None


def _handle_dinuclear_hydride(mol, smiles, canonical_smiles, features=None, **kwargs) -> Optional[str]:
    """Return the di-nuclear catenated-hydride PIN, else None (cascade-continuation)."""
    from orthonym.rules.mononuclear_hydrides import name_dinuclear_hydride
    return name_dinuclear_hydride(mol)


def _is_ketene(mol, smiles, canonical_smiles, features=None, **kwargs) -> bool:
    """Wave-2 completion; priority 49. The exact (halo)ketene
    heterocumulene O=C=C(H/X)2 (ethenone parent). PURE graph classifier,
    fail-closed."""
    if mol is None:
        return False
    from orthonym.rules.ketenes import name_ketene
    return name_ketene(mol) is not None


def _is_azinic_derivative(mol, smiles, canonical_smiles, features=None,
                          **kwargs) -> bool:
    """Wave-2 completion C; priority 48.3. Ylidene azinic acid
    (aci-nitro) parents. PURE graph classifier, fail-closed."""
    if mol is None:
        return False
    from orthonym.rules.azinate import emit_azinate
    from orthonym.rules.inorganic_acids import name_azinic_derivative
    return name_azinic_derivative(mol) is not None or bool(emit_azinate(mol))


def _handle_azinic_derivative(mol, smiles, canonical_smiles, features=None,
                              **kwargs) -> Optional[str]:
    from orthonym.rules.azinate import emit_azinate
    from orthonym.rules.inorganic_acids import name_azinic_derivative
    return name_azinic_derivative(mol) or emit_azinate(mol) or None


def _is_diazenium_ide(mol, smiles, canonical_smiles, features=None, **kwargs) -> bool:
    """Priority 48.37: the diazene zwitterion R2N(+)=N(-). Predicate-IS-handler, fail-closed."""
    from orthonym.rules.diazenium_ide import emit_diazenium_ide
    return bool(emit_diazenium_ide(mol))


def _handle_diazenium_ide(mol, smiles, canonical_smiles, features=None, **kwargs) -> Optional[str]:
    from orthonym.rules.diazenium_ide import emit_diazenium_ide
    return emit_diazenium_ide(mol) or None


def _is_cumulative_zwitterion(mol, smiles, canonical_smiles, features=None,
                              **kwargs) -> bool:
    """W4-I4; priority 48.35. Same-parent '-ium-...-ide' zwitterion on
    a homogeneous heteroatom chain parent hydride (hydrazine / triazane->triazene
    / dioxidane). PURE graph classifier, fail-closed."""
    if mol is None:
        return False
    from orthonym.rules.ions import emit_cumulative_ium_ide
    return emit_cumulative_ium_ide(mol) is not None


def _handle_cumulative_zwitterion(mol, smiles, canonical_smiles, features=None,
                                  **kwargs) -> Optional[str]:
    from orthonym.rules.ions import emit_cumulative_ium_ide
    return emit_cumulative_ium_ide(mol)


def _is_ylide(mol, smiles, canonical_smiles, features=None,
              **kwargs) -> bool:
    """W4-I4; priority 48.36. Onium cation (N/P/O/S+, no free H)
    bonded to an adjacent carbanion -> the carbanion '-ide' parent with the onium
    '-aniumyl' prefix. PURE graph classifier, fail-closed."""
    if mol is None:
        return False
    from orthonym.rules.ions import emit_ylide
    return emit_ylide(mol) is not None


def _handle_ylide(mol, smiles, canonical_smiles, features=None,
                  **kwargs) -> Optional[str]:
    from orthonym.rules.ions import emit_ylide
    return emit_ylide(mol)


def _is_heterone(mol, smiles, canonical_smiles, features=None,
                 **kwargs) -> bool:
    """Wave-2 completion C (/); priority 48.4. Si/Ge/P/As
    =O heterone parents (dimethylsilanone). PURE graph classifier."""
    if mol is None:
        return False
    from orthonym.rules.mononuclear_hydrides import name_heterone
    return name_heterone(mol) is not None


def _handle_heterone(mol, smiles, canonical_smiles, features=None,
                     **kwargs) -> Optional[str]:
    from orthonym.rules.mononuclear_hydrides import name_heterone
    return name_heterone(mol)


def _is_sulfine(mol, smiles, canonical_smiles, features=None,
                **kwargs) -> bool:
    """Wave-2 completion C; priority 48.5. Acyclic thiocarbonyl
    S-oxides (propylidene-lambda4-sulfanone). PURE graph classifier."""
    if mol is None:
        return False
    from orthonym.rules.mononuclear_hydrides import name_sulfine
    return name_sulfine(mol) is not None


def _handle_sulfine(mol, smiles, canonical_smiles, features=None,
                    **kwargs) -> Optional[str]:
    from orthonym.rules.mononuclear_hydrides import name_sulfine
    return name_sulfine(mol)


def _is_pseudoketone_hetero(mol, smiles, canonical_smiles, features=None,
                            **kwargs) -> bool:
    """Wave-2 completion C (/); priority 48.6. Acyl
    on Si/Ge/P/As hub (1-silylethan-1-one). PURE graph classifier."""
    if mol is None:
        return False
    from orthonym.rules.pseudoketones import name_acyl_hetero_pseudoketone
    return name_acyl_hetero_pseudoketone(mol) is not None


def _handle_pseudoketone_hetero(mol, smiles, canonical_smiles, features=None,
                                **kwargs) -> Optional[str]:
    from orthonym.rules.pseudoketones import name_acyl_hetero_pseudoketone
    return name_acyl_hetero_pseudoketone(mol)


def _is_acyl_chalcogenchain_pseudoketone(mol, smiles, canonical_smiles,
                                         features=None, **kwargs) -> bool:
    """W3-P14; priority 48.65. An acyl on a homogeneous >=3-chalcogen
    chain (CH3CH2-CO-O-O-OH -> 1-trioxidanylpropan-1-one). PURE graph classifier,
    fail-closed (declines ordinary esters/thioesters)."""
    if mol is None:
        return False
    from orthonym.rules.pseudoketones import name_acyl_chalcogenchain_pseudoketone
    return name_acyl_chalcogenchain_pseudoketone(mol) is not None


def _handle_acyl_chalcogenchain_pseudoketone(mol, smiles, canonical_smiles,
                                             features=None, **kwargs) -> Optional[str]:
    """Return the acyl-chalcogenchain pseudoketone PIN, else None
    (cascade-continuation)."""
    from orthonym.rules.pseudoketones import name_acyl_chalcogenchain_pseudoketone
    return name_acyl_chalcogenchain_pseudoketone(mol)


def _is_lambda5_phosphanimine(mol, smiles, canonical_smiles, features=None,
                              **kwargs) -> bool:
    """W4-I4; priority 48.66. Phosphine imide R3X=N-R (X=P/As/Sb) at
    the lambda5 bonding number -> lambda5-phosphanimine PIN. PURE, fail-closed."""
    if mol is None:
        return False
    from orthonym.rules.mononuclear_hydrides import name_lambda5_phosphanimine
    return name_lambda5_phosphanimine(mol) is not None


def _handle_lambda5_phosphanimine(mol, smiles, canonical_smiles, features=None,
                                  **kwargs) -> Optional[str]:
    from orthonym.rules.mononuclear_hydrides import name_lambda5_phosphanimine
    return name_lambda5_phosphanimine(mol)


def _is_heteroimine(mol, smiles, canonical_smiles, features=None,
                    **kwargs) -> bool:
    """W2E-P1FG; priority 48.7. X=NH where X is a mononuclear
    P/As/Si hub (CH3-P=NH -> 1-methylphosphanimine). PURE graph classifier."""
    if mol is None:
        return False
    from orthonym.rules.mononuclear_hydrides import name_heteroimine
    return name_heteroimine(mol) is not None


def _handle_heteroimine(mol, smiles, canonical_smiles, features=None,
                        **kwargs) -> Optional[str]:
    from orthonym.rules.mononuclear_hydrides import name_heteroimine
    return name_heteroimine(mol)


def _is_lambda_sulfane_imine_oxide(mol, smiles, canonical_smiles, features=None,
                                   **kwargs) -> bool:
    """W3-P13 (-.8); priority 48.75. Mononuclear S/Se/Te hub of
    non-standard valence bearing >=1 imine (=N-H/=N-R) plus optional =O and
    organyls: sulfimide/sulfoximide/sulfonediimine/sulfur di-/tri-imide
    (S,S-diethyl-N-phenyl-lambda4-sulfanimine). PURE graph classifier."""
    if mol is None:
        return False
    from orthonym.rules.mononuclear_hydrides import name_lambda_sulfane_imine_oxide
    return name_lambda_sulfane_imine_oxide(mol) is not None


def _handle_lambda_sulfane_imine_oxide(mol, smiles, canonical_smiles, features=None,
                                       **kwargs) -> Optional[str]:
    from orthonym.rules.mononuclear_hydrides import name_lambda_sulfane_imine_oxide
    return name_lambda_sulfane_imine_oxide(mol)


def _is_ring_chalcogen_oxide(mol, smiles, canonical_smiles, features=None,
                             **kwargs) -> bool:
    """Wave-2 completion (/); priority 49.5. A neutral ring
    S/Se/Te bearing 1-2 exocyclic =O on an otherwise-bare nameable ring system
    (dibenzothiophene 5-oxide / 5,5-dioxide). Fail-closed classifier+namer."""
    if mol is None:
        return False
    from orthonym.rules.ring_chalcogen_oxide import name_ring_chalcogen_oxide
    return name_ring_chalcogen_oxide(mol) is not None


def _handle_ring_chalcogen_oxide(mol, smiles, canonical_smiles, features=None,
                                 **kwargs) -> Optional[str]:
    """Return the additive ring-chalcogen oxide name, else None
    (cascade-continuation)."""
    from orthonym.rules.ring_chalcogen_oxide import name_ring_chalcogen_oxide
    return name_ring_chalcogen_oxide(mol)


def _is_chalcone(mol, smiles, canonical_smiles, features=None, **kwargs) -> bool:
    """priority 49.9. A (E)-chalcone with ring substituents of the classes the retained name
    takes ('2',4'-dihydroxy-3,3'-dimethoxychalcone'); the bare chalcone is the retained table's. PURE graph
    classifier, fail-closed."""
    from orthonym.rules.chalcones import name_substituted_chalcone
    return mol is not None and name_substituted_chalcone(mol) is not None


def _handle_chalcone(mol, smiles, canonical_smiles, features=None, **kwargs) -> Optional[str]:
    from orthonym.rules.chalcones import name_substituted_chalcone
    return name_substituted_chalcone(mol)


def _is_cyclic_polyester(mol, smiles, canonical_smiles, features=None,
                         **kwargs) -> bool:
    """W3-P08; priority 49.8. A saturated monocyclic C/O ring
    with >=2 ester carbonyls (lactide) -> 1,4-dioxane-2,5-dione. Fail-closed
    graph classifier (declines single lactone / carbonate / anhydride)."""
    if mol is None:
        return False
    from orthonym.rules.lactones import name_cyclic_polyester
    return name_cyclic_polyester(mol) is not None


def _handle_cyclic_polyester(mol, smiles, canonical_smiles, features=None,
                             **kwargs) -> Optional[str]:
    """Return the lactide / cyclic-polyester dione PIN, else
    None (cascade-continuation)."""
    from orthonym.rules.lactones import name_cyclic_polyester
    return name_cyclic_polyester(mol)


def _is_azine_nitrogen_suffix(mol, smiles, canonical_smiles, features=None, **kwargs) -> bool:
    """added hydrogen for a suffix on the ring nitrogen of an azine; priority 49.65."""
    from orthonym.rules.ring_nitrogen_suffix import name_azine_nitrogen_suffix
    return mol is not None and name_azine_nitrogen_suffix(mol) is not None


def _handle_azine_nitrogen_suffix(mol, smiles, canonical_smiles, features=None, **kwargs) -> Optional[str]:
    from orthonym.rules.ring_nitrogen_suffix import name_azine_nitrogen_suffix
    return name_azine_nitrogen_suffix(mol)


def _is_hydro_fused_peroxol(mol, smiles, canonical_smiles, features=None,
                            **kwargs) -> bool:
    """W2E-P1FG; priority 49.6. -OOH on an sp3 carbon of a
    partially saturated fused carbocycle (1,2,3,4-tetrahydronaphthalene-1-
    peroxol). Fail-closed classifier+namer."""
    if mol is None:
        return False
    from orthonym.rules.partial_saturation import name_hydro_fused_chalcogen_suffix
    return name_hydro_fused_chalcogen_suffix(mol) is not None


def _handle_hydro_fused_peroxol(mol, smiles, canonical_smiles, features=None,
                                **kwargs) -> Optional[str]:
    """Return the ring peroxol PIN, else None (cascade-continuation)."""
    from orthonym.rules.partial_saturation import name_hydro_fused_chalcogen_suffix
    return name_hydro_fused_chalcogen_suffix(mol)


def _handle_ketene(mol, smiles, canonical_smiles, features=None, **kwargs) -> Optional[str]:
    """Return the ethenone-parent ketene PIN, else None (cascade-continuation)."""
    from orthonym.rules.ketenes import name_ketene
    return name_ketene(mol)


def _is_thioimide(mol, smiles, canonical_smiles, features=None, **kwargs) -> bool:
    """W2E-D3; priority 49.7. The exact acyclic N-H thioimide
    R-C(=S)-NH-C(=S)-R' with plain alkanethioyl branches. The decomposition
    engine never reaches this class (its amide-bond SMARTS requires C(=O)), so
    this dedicated graph classifier fills the gap. PURE graph classifier,
    fail-closed."""
    if mol is None:
        return False
    from orthonym.rules.thioimides import name_thioimide
    return name_thioimide(mol) is not None


def _handle_thioimide(mol, smiles, canonical_smiles, features=None, **kwargs) -> Optional[str]:
    """Return the N-(alkanethioyl)alkanethioamide PIN, else None."""
    from orthonym.rules.thioimides import name_thioimide
    return name_thioimide(mol)


def _is_nitramide_substituted(mol, smiles, canonical_smiles, features=None,
                              *, _style: str = "pin", **kwargs) -> bool:
    """ B3; priority 49.75. An N-substituted nitramide
    (``nitramide`` parent + N-substituent prefixes) or an N,N'-dinitro
    methylenediamine. PURE graph classifier, fail-closed."""
    if mol is None:
        return False
    from orthonym.rules.nitramide import name_substituted_nitramide
    return name_substituted_nitramide(mol, style=_style) is not None


def _handle_nitramide_substituted(mol, smiles, canonical_smiles, features=None, *,
                                  style: str = "pin", **kwargs) -> Optional[str]:
    """Return the substitutive nitramide/N-nitro PIN, else None."""
    from orthonym.rules.nitramide import name_substituted_nitramide
    return name_substituted_nitramide(mol, style=style)


def _is_n_hetero_amine(mol, smiles, canonical_smiles, features=None,
                       *, _style: str = "pin", **kwargs) -> bool:
    """priority 98000. An amine, carboxamide or sulfonamide whose nitrogen carries one
    azido, alkoxy/sulfanyl-type or (on an amide) nitro, nitroso or halogen group. Predicate-IS-handler:
    it asks the namer the handler asks, so it is True only for a shape the handler names."""
    if mol is None:
        return False
    from orthonym.rules.n_hetero_amines import name_n_hetero_substituted
    return name_n_hetero_substituted(mol, style=_style) is not None


def _handle_n_hetero_amine(mol, smiles, canonical_smiles, features=None, *,
                           style: str = "pin", **kwargs) -> Optional[str]:
    """Return the N-substituted amine / carboxamide / sulfonamide PIN, else None."""
    from orthonym.rules.n_hetero_amines import name_n_hetero_substituted
    return name_n_hetero_substituted(mol, style=style)


def _is_catenated_hydride(mol, smiles, canonical_smiles, features=None, **kwargs) -> bool:
    """Wave-2 completion (/); priority 47.5. An alternating
    homonuclear Group-14 OR Group-15 hub + bridge catenated hydride
    (disiloxane/trisiloxane/disilazane/diphosphaselenane). PURE graph
    classifier, fail-closed."""
    if mol is None:
        return False
    from orthonym.rules.catenated_hydrides import name_catenated_hydride
    return name_catenated_hydride(mol) is not None


def _handle_catenated_hydride(mol, smiles, canonical_smiles, features=None, **kwargs) -> Optional[str]:
    """Return the catenated Group-14/Group-15 hub + bridge hydride PIN
    , else None."""
    from orthonym.rules.catenated_hydrides import name_catenated_hydride
    return name_catenated_hydride(mol)


def _is_heterochalcogen_aba(mol, smiles, canonical_smiles, features=None, **kwargs) -> bool:
    """W3-P14 (/); priority 47.55. A pure-chalcogen a[ba]n
    parent hydride (HS-O-SH -> dithioxane, CH3-S-O-S-CH3 -> dimethyldithioxane).
    PURE graph classifier, fail-closed; pre-empts SKELETAL_REPLACEMENT."""
    if mol is None:
        return False
    from orthonym.rules.catenated_hydrides import name_heterochalcogen_aba
    return name_heterochalcogen_aba(mol) is not None


def _handle_heterochalcogen_aba(mol, smiles, canonical_smiles, features=None, **kwargs) -> Optional[str]:
    """Return the pure-chalcogen a[ba]n PIN (/ dithioxane),
    else None (cascade-continuation)."""
    from orthonym.rules.catenated_hydrides import name_heterochalcogen_aba
    return name_heterochalcogen_aba(mol)


def _is_homonuclear_pnictogen_chain(mol, smiles, canonical_smiles, features=None, **kwargs) -> bool:
    """W3-P14; priority 47.6. A homonuclear Group-15 catenated parent
    hydride (PP -> diphosphane, pentaarsane, dibismuthane). PURE graph classifier,
    fail-closed."""
    if mol is None:
        return False
    from orthonym.rules.catenated_hydrides import name_homonuclear_pnictogen_chain
    return name_homonuclear_pnictogen_chain(mol) is not None


def _handle_homonuclear_pnictogen_chain(mol, smiles, canonical_smiles, features=None, **kwargs) -> Optional[str]:
    """Return the homonuclear Group-15 catenated-hydride PIN, else
    None (cascade-continuation)."""
    from orthonym.rules.catenated_hydrides import name_homonuclear_pnictogen_chain
    return name_homonuclear_pnictogen_chain(mol)


def _is_pnictogen_carboxylic_acid(mol, smiles, canonical_smiles, features=None, **kwargs) -> bool:
    """W3-P14; priority 47.65. An added-carbon -carboxylic acid on
    a P/As/Sb parent hydride (H2P-COOH -> phosphanecarboxylic acid). PURE graph
    classifier, fail-closed; runs ahead of the generic acid namer (GENERAL)."""
    if mol is None:
        return False
    from orthonym.rules.phosphorus import name_phosphane_carboxylic_acid
    return name_phosphane_carboxylic_acid(mol) is not None


def _handle_pnictogen_carboxylic_acid(mol, smiles, canonical_smiles, features=None, **kwargs) -> Optional[str]:
    """Return the pnictogen -carboxylic acid PIN, else None
    (cascade-continuation)."""
    from orthonym.rules.phosphorus import name_phosphane_carboxylic_acid
    return name_phosphane_carboxylic_acid(mol)


def _is_mononuclear_hydride_added_carbon(mol, smiles, canonical_smiles, features=None, **kwargs) -> bool:
    """v52 P3 (/); priority 47.66. An added-carbon
    -carbaldehyde/-carbonitrile on a bare Si/Ge/Sn/Pb/P/As/Sb/Bi parent hydride
    (H2P-CHO -> phosphanecarbaldehyde, H3Si-CN -> silanecarbonitrile). PURE
    graph classifier, fail-closed."""
    if mol is None:
        return False
    from orthonym.rules.mononuclear_hydrides import name_mononuclear_hydride_added_carbon
    return name_mononuclear_hydride_added_carbon(mol) is not None


def _handle_mononuclear_hydride_added_carbon(mol, smiles, canonical_smiles, features=None, **kwargs) -> Optional[str]:
    """Return the added-carbon -carbaldehyde/-carbonitrile PIN on a bare
    Group-14/-15 parent hydride (/), else None
    (cascade-continuation)."""
    from orthonym.rules.mononuclear_hydrides import name_mononuclear_hydride_added_carbon
    return name_mononuclear_hydride_added_carbon(mol)


def _handle_organometallic(mol, smiles, canonical_smiles, features=None, *,
                           style: str = "pin", **kwargs) -> Optional[str]:
    """Mirrors handlers.organometallic.name_organometallic (the audit row ORGM).

    Cascade-continuation on None per internal notes: if name_organometallic
    returns None (compound not actually ORGM or cannot be named), the CFR
    cascade falls through to SALT@100 → ... → GENERAL.
    """
    from orthonym.assembly.default_tier_offer import default_tier_first, defer_handler, handler_admitted
    from orthonym.assembly.default_tier_scope import wider_tier_running
    from orthonym.assembly.handlers.organometallic import name_organometallic
    from orthonym.assembly.strict_ring_prefix import principal_group
    from orthonym.perception.metals import has_only_class_2_metals
    # (the Blue Book): a compound of the elements of Groups 13 through 16 is named substitutively, and
    # (Table 4.1) puts a principal characteristic group (a suffix: classes 1-20) above the compound
    # classes of those elements (classes 22-34): '3-[(trimethylsilyl)oxy]propan-1-amine', not
    # '(3-aminopropoxy)tri(methyl)silane'. The routes after this handler name the molecule on the carbon parent; where
    # the wider tier runs, the organometallic reading stays the last offer (:func:`defer_handler`).
    if has_only_class_2_metals(mol) and principal_group(mol)[0] is not None:
        if wider_tier_running() and not handler_admitted("organometallic"):
            defer_handler("organometallic")
            return None
        if not handler_admitted("organometallic"):
            return None
    # a principal characteristic group (a ketone, an acid, an ester) is senior to a parent hydride, so the
    # molecule is not named on its hub where the default tier's cascade declines a ligand of the hub: the routes
    # after this handler are asked first. Without such a group the hub is the parent and the wider reading
    # of the ligand is asked now.
    result = default_tier_first(lambda: name_organometallic(features, mol, style=style), "organometallic", "ligand",
                                lambda: principal_group(mol)[0] is not None)
    return result.name if result is not None else None


# ---------------------------------------------------------------------------
# Section 7: _register_dispatch(...) calls — the audit 1:1 translation
#
# Priorities are spaced in 100s per internal notes to leave room for
# sibling-phase insertions. The cascade order mirrors namer.py:852-1131
# byte-identical.
# ---------------------------------------------------------------------------

# ---: INORGANIC_ACID at priority 40 (intercepts BEFORE ---
# ORGANOMETALLIC@50 so silicic acid O[Si](O)(O)O is named, not claimed as a Si
# organometallic; and before GENERAL so free phosphoric/sulfuric/carbonic acids
# stop returning 'trihydrophosphate'/'unknown'/'methane'). Exact canonical-SMILES
# match -> zero false positives; cascade-continuation on None per. ---
_register_dispatch(
    class_id=StoutClass.INORGANIC_ACID, priority=40, tier=1,
    predicate=_is_inorganic_acid, handler=_handle_inorganic_acid,
    iupac_section="Blue Book P-67 / P-65.2.1 / P-68.2",
    description="Free mononuclear/simple-polynuclear inorganic oxoacid with a "
                "retained/preselected PIN (phosphoric/sulfuric/carbonic/silicic/"
                "nitric/diphosphoric/disulfuric acid); exact canonical-SMILES lookup",
)


# --- a phase/7: MONONUCLEAR_HYDRIDE at priority 45 (intercepts BETWEEN ---
# INORGANIC_ACID@40 and ORGANOMETALLIC@50). A mononuclear parent hydride (/
# /): an all-halogen hub on any of S/Se/Te/P/As/Sb/Bi/I (SF6 ->
# hexafluoro-lambda6-sulfane, PF5 -> pentafluoro-λ5; standard valence PCl3 ->
# trichlorophosphane, SF2 -> difluorosulfane, AsCl3 -> trichloroarsane), OR an
# organyl/bare Group-15 As/Sb/Bi hub (C[As](C)C -> trimethylarsane, [AsH3] ->
# arsane) — all 'unknown' / ORGM-mangled before these phases. Graph classifier,
# fail-closed; cascade-continuation on None per. a phase dropped a phase's
# "λ REQUIRED" gate and added the As/Sb/Bi stems + the organyl regime. ---
_register_dispatch(
    class_id=StoutClass.MONONUCLEAR_HYDRIDE, priority=45, tier=1,
    predicate=_is_mononuclear_hydride, handler=_handle_mononuclear_hydride,
    iupac_section="Blue Book P-68 / P-21.1 / P-31.1.4.2 (λ-convention)",
    description="Mononuclear parent hydride: all-halogen hub "
                "(S/Se/Te/P/As/Sb/Bi/I) with optional λ-convention "
                "(hexafluoro-lambda6-sulfane / trichlorophosphane / trichloroarsane) "
                "or an organyl/bare Group-15 As/Sb/Bi hub (trimethylarsane / arsane); "
                "graph classifier, fail-closed",
)


# --- a phase: CHALCOGEN_CHAIN at priority 46 (after MONONUCLEAR_HYDRIDE@45). ---
# A homogeneous O/S/Se/Te chain parent hydride: SS -> disulfane,
# OOO -> trioxidane, SSSS -> tetrasulfane, CSSS -> 1-methyltrisulfane (all
# 'unknown' before this phase). Carbon substitution admitted only for >=3
# chalcogens (avoids the sulfide/disulfide functional classes). Graph classifier,
# fail-closed; cascade-continuation on None per. ---
_register_dispatch(
    class_id=StoutClass.CHALCOGEN_CHAIN, priority=46, tier=1,
    predicate=_is_chalcogen_chain, handler=_handle_chalcogen_chain,
    iupac_section="Blue Book P-21.2.2 / P-68.3",
    description="Homogeneous chalcogen-chain parent hydride (disulfane / trioxidane "
                "/ tetrasulfane / 1-methyltrisulfane); graph classifier, fail-closed",
)


# --- W3-P13: POLYCHALCOGEN_OXIDE at priority 46.5 (after CHALCOGEN_CHAIN@46, ---
# before POLYAZANE@47). A di-/polysulfoxide-sulfone: a chain of >=2
# identical S/Se/Te (each lambda4/lambda6) every one bearing >=1 =O, named by
# adding '-one' to the lambda-<multiplier>sulfane parent — CH3-S(=O)-S(=O)-CH3 ->
# 1,2-dimethyl-1lambda4,2lambda4-disulfane-1,2-dione ('unknown' before this).
# CHALCOGEN_CHAIN@46 already declines it (the =O makes O a non-chain heteroatom),
# and the single-S sulfoxide/sulfone (n=1) stays with the sulfur handler.
# Graph classifier, fail-closed; cascade-continuation on None per. ---
_register_dispatch(
    class_id=StoutClass.POLYCHALCOGEN_OXIDE, priority=46.5, tier=1,
    predicate=_is_polychalcogen_oxide, handler=_handle_polychalcogen_oxide,
    iupac_section="Blue Book P-68.4.3.2",
    description="Di-/polysulfoxide-sulfone chain named on the lambda-disulfane "
                "parent (1,2-dimethyl-1lambda4,2lambda4-disulfane-1,2-dione); "
                "graph classifier, fail-closed",
)


# --- a phase: POLYAZANE at priority 47 (after CHALCOGEN_CHAIN@46). ---
# The polyazane parent-hydride family (/): NN -> hydrazine,
# N=N -> diazene, NNN -> triazane, N=NN -> triazene, CN=NC -> dimethyldiazene,
# PhN=NPh -> diphenyldiazene (all 'unknown' before this phase). Graph classifier
# over N-N bonds; fail-closed on amines/diamines/hydroxylamine/hydrazones/azides;
# cascade-continuation on None per. ---
_register_dispatch(
    class_id=StoutClass.POLYAZANE, priority=47, tier=1,
    predicate=_is_polyazane, handler=_handle_polyazane,
    iupac_section="Blue Book P-68.3.1.1 / P-68.3.1.3 / P-21.2.2",
    description="Polyazane-family parent hydride (hydrazine / diazene / triazane / "
                "triazene / diphenyldiazene); graph classifier, fail-closed",
)


# --- Wave-2 completion: CATENATED_HYDRIDE at priority 47.5 (after POLYAZANE@47, ---
# before DINUCLEAR_HYDRIDE@48 / ORGM@50). Alternating homonuclear Group-14 OR
# Group-15/bridge catenated parent hydride (/): [SiH3]O[SiH3]
# -> disiloxane, [SiH3]O[SiH2]O[SiH3] -> trisiloxane, [SiH3]N[SiH3] -> disilazane,
# [SnH3]O[SnH3] -> distannoxane, P[Se]P -> diphosphaselenane (the Blue Book PIN). These
# are exactly what skeletal_replacement Gate 3b declines (terminal Group-14/15)
# to avoid the dimethoxysilane structure-loss. Graph classifier, fail-closed;
# cascade-continuation on None. ---
_register_dispatch(
    class_id=StoutClass.CATENATED_HYDRIDE, priority=47.5, tier=1,
    predicate=_is_catenated_hydride, handler=_handle_catenated_hydride,
    iupac_section="Blue Book P-21.2.3.1 / P-52.1.3",
    description="Alternating Group-14/Group-15 hub + bridge catenated parent "
                "hydride (disiloxane / trisiloxane / disilazane / distannoxane / "
                "diphosphaselenane); graph classifier, fail-closed",
)


# --- W3-P14: HETEROCHALCOGEN_ABA at priority 47.55 (after CATENATED_HYDRIDE@47.5, ---
# before HOMONUCLEAR_PNICTOGEN_CHAIN@47.6). A pure-chalcogen a[ba]n parent hydride
# (/): HS-O-SH -> dithioxane, CH3-S-O-SH -> methyldithioxane,
# CH3-S-O-S-CH3 -> dimethyldithioxane. These preselected parent hydrides receive
# the PIN and MUST pre-empt SKELETAL_REPLACEMENT (CH3-S-O-S-CH3 would else be
# the valid-but-non-PIN '3-oxa-2,4-dithiapentane'). NARROW (every backbone atom a
# chalcogen, both termini the same JUNIOR chalcogen) so carbon-in-chain skeletal
# names (2,4,7,10-tetraoxaundecane, methoxymethane) are untouched. Graph
# classifier, fail-closed; cascade-continuation on None. ---
_register_dispatch(
    class_id=StoutClass.HETEROCHALCOGEN_ABA, priority=47.55, tier=1,
    predicate=_is_heterochalcogen_aba, handler=_handle_heterochalcogen_aba,
    iupac_section="Blue Book P-68.4.2.1 / P-21.2.3.1",
    description="Pure-chalcogen a[ba]n parent hydride "
                "(dithioxane / methyldithioxane / dimethyldithioxane); "
                "graph classifier, fail-closed",
)


# --- W3-P14: HOMONUCLEAR_PNICTOGEN_CHAIN at priority 47.6 (after ---
# CATENATED_HYDRIDE@47.5, before FREE_HOMONUCLEAR_G14_HYDRIDE@47.7 / DINUCLEAR@48).
# The Group-15 pnictogen analogue of POLYAZANE@47 (N -> polyazane): a homonuclear
# unbranched H-saturated chain of >=2 identical P/As/Sb/Bi atoms:
# PP -> diphosphane, pentaarsane, dibismuthane. All 'unknown organic compound'
# before (MONONUCLEAR@45 declines a >=2-atom chain, the heteronuclear DINUCLEAR@48
# declines a homonuclear one, ORGM@50 declines a nonmetal). Graph classifier,
# fail-closed; cascade-continuation on None. ---
_register_dispatch(
    class_id=StoutClass.HOMONUCLEAR_PNICTOGEN_CHAIN, priority=47.6, tier=1,
    predicate=_is_homonuclear_pnictogen_chain,
    handler=_handle_homonuclear_pnictogen_chain,
    iupac_section="Blue Book P-68.3.2.2 / P-21.2.2",
    description="Homonuclear Group-15 catenated parent hydride "
                "(diphosphane / pentaarsane / dibismuthane); graph classifier, "
                "fail-closed",
)


# --- W3-P14: PNICTOGEN_CARBOXYLIC_ACID at priority 47.65 (after ---
# HOMONUCLEAR_PNICTOGEN_CHAIN@47.6, before FREE_HOMONUCLEAR_G14_HYDRIDE@47.7).
# An added-carbon -carboxylic acid on a Group-15 P/As/Sb parent hydride
# H2P-COOH -> phosphanecarboxylic acid. Runs AHEAD of the generic
# acid namer (GENERAL), which otherwise picks the carboxyl C as parent and
# emits the non-PIN '1-phosphanylmethanoic acid'. Graph classifier, fail-closed
# (a P=O phosphonic/phosphinic acid keeps its retained acid); cascade-continuation
# on None. ---
_register_dispatch(
    class_id=StoutClass.PNICTOGEN_CARBOXYLIC_ACID, priority=47.65, tier=1,
    predicate=_is_pnictogen_carboxylic_acid,
    handler=_handle_pnictogen_carboxylic_acid,
    iupac_section="Blue Book P-68.3.2.3.1",
    description="Added-carbon -carboxylic acid on a P/As/Sb parent hydride "
                "(phosphanecarboxylic acid); graph classifier, fail-closed",
)


# --- v52 P3 T6: MONONUCLEAR_HYDRIDE_ADDED_CARBON at priority 47.66 (right ---
# after PNICTOGEN_CARBOXYLIC_ACID@47.65, before FREE_HOMONUCLEAR_G14_HYDRIDE@47.7).
# An added-carbon -carbaldehyde/-carbonitrile on a bare Si/Ge/Sn/Pb/P/As/Sb/Bi
# parent hydride (the Blue Book): H2P-CHO ->
# phosphanecarbaldehyde, H3Si-CN -> silanecarbonitrile. Runs AHEAD of the
# generic chain namer (GENERAL), which otherwise picks the CHO/CN carbon
# as a one-carbon parent and emits the non-PIN '1-phosphanylmethanal' /
# 'silylmethanenitrile'. Graph classifier, fail-closed; cascade-continuation
# on None. ---
_register_dispatch(
    class_id=StoutClass.MONONUCLEAR_HYDRIDE_ADDED_CARBON, priority=47.66, tier=1,
    predicate=_is_mononuclear_hydride_added_carbon,
    handler=_handle_mononuclear_hydride_added_carbon,
    iupac_section="Blue Book P-66.6.1.1.3 / P-66.5.1.1.3",
    description="Added-carbon -carbaldehyde/-carbonitrile on a bare "
                "Si/Ge/Sn/Pb/P/As/Sb/Bi parent hydride (phosphanecarbaldehyde / "
                "silanecarbonitrile); graph classifier, fail-closed",
)


# --- Wave-3: FREE_HOMONUCLEAR_G14_HYDRIDE at priority 47.7 (after ---
# CATENATED_HYDRIDE@47.5, before DINUCLEAR_HYDRIDE@48 / ORGM@50). A free-molecule
# homonuclear Group-14 catenated parent hydride (/): disilane,
# trisilane, digermane, and the unsaturated digermene / disilene. These
# reached the terminal 'inorganic compound (not supported)' fallback before
# (detect_metal_complex declines the multimetal single fragment, ORGM@50 never
# engages). Graph classifier, fail-closed; cascade-continuation on None. ---
_register_dispatch(
    class_id=StoutClass.FREE_HOMONUCLEAR_G14_HYDRIDE, priority=47.7, tier=1,
    predicate=_is_free_homonuclear_g14_hydride,
    handler=_handle_free_homonuclear_g14_hydride,
    iupac_section="Blue Book P-21.2.3 / P-68.2.3",
    description="Free homonuclear Group-14 catenated parent hydride "
                "(disilane / trisilane / digermene); graph classifier, fail-closed",
)


# --- a phase: DINUCLEAR_HYDRIDE at priority 48 (after POLYAZANE@47, before ---
# ORGANOMETALLIC@50). A two-atom Group-14/Group-15 catenated parent hydride
# (two-class-2-metal substitutive): [GeH3][SbH2] -> germylstibane,
# [SiH3][AsH2] -> silylarsane, [PbH3][BiH2] -> plumbylbismuthane (Group-15 is the
# -senior parent; Group-14 is the -yl substituent). All 'X compound (not
# supported)' before this phase (detect_metal_complex returns None for the
# multimetal single fragment, so ORGM@50 never engages). Graph classifier,
# fail-closed (exactly one Group-14 + one Group-15 hub, H-saturated, single bond);
# cascade-continuation on None per. ---
_register_dispatch(
    class_id=StoutClass.DINUCLEAR_HYDRIDE, priority=48, tier=1,
    predicate=_is_dinuclear_hydride, handler=_handle_dinuclear_hydride,
    iupac_section="Blue Book P-69.5.3 / P-68 / P-41",
    description="Di-nuclear Group-14/Group-15 catenated parent hydride "
                "(germylstibane / silylarsane / plumbylbismuthane); graph "
                "classifier, fail-closed",
)


_register_dispatch(
    class_id=StoutClass.AZINIC_DERIVATIVE, priority=48.3, tier=1,
    predicate=_is_azinic_derivative, handler=_handle_azinic_derivative,
    iupac_section="Blue Book P-61.5.3",
    description="Ylidene azinic acid (aci-nitro) parents "
                "(ethylideneazinic acid); graph classifier, fail-closed",
)
_register_dispatch(
    class_id=StoutClass.DIAZENIUM_IDE, priority=48.37, tier=1,
    predicate=_is_diazenium_ide, handler=_handle_diazenium_ide,
    iupac_section="Blue Book P-74.1.1",
    description="The diazene zwitterion R2N(+)=N(-) (1-phenyldiazen-1-ium-2-ide); graph classifier, fail-closed",
)
_register_dispatch(
    class_id=StoutClass.CUMULATIVE_ZWITTERION, priority=48.35, tier=1,
    predicate=_is_cumulative_zwitterion, handler=_handle_cumulative_zwitterion,
    iupac_section="Blue Book P-74.1.1 / P-74.2.1.3 / P-74.2.2.1.1 / .2 / .6",
    description="Same-parent -ium-...-ide zwitterion on a homogeneous heteroatom "
                "chain (1,2,2,2-tetramethylhydrazin-2-ium-1-ide / triaz-2-en-2-"
                "ium-1-ide / dioxidan-2-ium-1-ide); graph classifier, fail-closed",
)
_register_dispatch(
    class_id=StoutClass.YLIDE, priority=48.36, tier=1,
    predicate=_is_ylide, handler=_handle_ylide,
    iupac_section="Blue Book P-74.2.1.1",
    description="Ylide: onium cation + adjacent carbanion -> carbanion -ide parent "
                "with onium -aniumyl prefix (2-(trimethylazaniumyl)propan-2-ide); "
                "graph classifier, fail-closed",
)
_register_dispatch(
    class_id=StoutClass.HETERONE, priority=48.4, tier=1,
    predicate=_is_heterone, handler=_handle_heterone,
    iupac_section="Blue Book P-64.1.2.2 / P-64.4.1",
    description="Si/Ge/P/As heterone parents (dimethylsilanone / "
                "methylsilanone); graph classifier, fail-closed",
)
_register_dispatch(
    class_id=StoutClass.SULFINE, priority=48.5, tier=1,
    predicate=_is_sulfine, handler=_handle_sulfine,
    iupac_section="Blue Book P-64.4.2",
    description="Acyclic thiocarbonyl S-oxides (propylidene-lambda4-"
                "sulfanone); graph classifier, fail-closed",
)
_register_dispatch(
    class_id=StoutClass.PSEUDOKETONE_HETERO, priority=48.6, tier=1,
    predicate=_is_pseudoketone_hetero, handler=_handle_pseudoketone_hetero,
    iupac_section="Blue Book P-64.1.2.1 (b) / P-64.5.2.2",
    description="Acyl on Si/Ge/P/As hub (1-silylethan-1-one / "
                "1-phosphanylbutan-1-one); graph classifier, fail-closed",
)
# --- W3-P14: ACYL_CHALCOGENCHAIN_PSEUDOKETONE at priority 48.65 (after ---
# PSEUDOKETONE_HETERO@48.6, before HETEROIMINE@48.7). An acyl group terminating a
# homogeneous chain of >=3 identical chalcogens: CH3CH2-CO-O-O-OH ->
# 1-trioxidanylpropan-1-one (the chalcogen chain is the 'trioxidanyl' substituent
# on the carbonyl parent). The >=3-chalcogen gate keeps ordinary esters (R-CO-O-C),
# thioesters (R-CO-S-C), carboxylic acids (-CO-OH) and peroxy acids (-CO-O-OH) out.
# Was 'unknown organic compound'. Graph classifier, fail-closed. ---
_register_dispatch(
    class_id=StoutClass.ACYL_CHALCOGENCHAIN_PSEUDOKETONE, priority=48.65, tier=1,
    predicate=_is_acyl_chalcogenchain_pseudoketone,
    handler=_handle_acyl_chalcogenchain_pseudoketone,
    iupac_section="Blue Book P-68.4.1.3",
    description="Acyl on a homogeneous >=3-chalcogen chain "
                "(1-trioxidanylpropan-1-one); graph classifier, fail-closed",
)
_register_dispatch(
    class_id=StoutClass.LAMBDA5_PHOSPHANIMINE, priority=48.66, tier=1,
    predicate=_is_lambda5_phosphanimine, handler=_handle_lambda5_phosphanimine,
    iupac_section="Blue Book P-74.2.1.5",
    description="Phosphine imide R3X=N-R at lambda5 (N-ethyl-P,P,P-triphenyl-"
                "lambda5-phosphanimine); graph classifier, fail-closed",
)
_register_dispatch(
    class_id=StoutClass.HETEROIMINE, priority=48.7, tier=1,
    predicate=_is_heteroimine, handler=_handle_heteroimine,
    iupac_section="Blue Book P-62.3.1.3",
    description="Heteroatom imine X=NH on a P/As/Si mononuclear hub "
                "(1-methylphosphanimine); graph classifier, fail-closed",
)
# --- W3-P13: LAMBDA_SULFANE_IMINE_OXIDE at priority 48.75 (after HETEROIMINE@48.7,
# before KETENE@49). The mononuclear lambda-sulfane imine/oxide family
# (-.8): a single non-ring S/Se/Te hub of non-standard valence bearing
# >=1 imine (=N-H/=N-R) plus optional =O and organyls — sulfimide / sulfonediimine
# / sulfoximide / sulfur di-/tri-imide. =O outranks =N: oxo -> -one/-dione
# suffix + (R-imino) prefix; imine-only -> -imine/-diimine/-triimine suffix. All
# 'unknown' before this; the earlier chalcogen/imine handlers (heterone@48.4,
# sulfine@48.5, heteroimine@48.7) all decline these (no S hub / wrong degree).
# Graph classifier, fail-closed; cascade-continuation on None per. ---
_register_dispatch(
    class_id=StoutClass.LAMBDA_SULFANE_IMINE_OXIDE, priority=48.75, tier=1,
    predicate=_is_lambda_sulfane_imine_oxide,
    handler=_handle_lambda_sulfane_imine_oxide,
    iupac_section="Blue Book P-68.4.3.3 / .4 / .5 / .6 / .7 / .8",
    description="Mononuclear lambda-sulfane imine/oxide (S,S-diethyl-N-phenyl-"
                "lambda4-sulfanimine / diphenyl-lambda6-sulfanediimine / "
                "dimethyl(phenylimino)-lambda6-sulfanone); graph classifier, "
                "fail-closed",
)

# --- Wave-2 completion: KETENE at priority 49 (after DINUCLEAR_HYDRIDE@48, ---
# before ORGANOMETALLIC@50). The exact (halo)ketene heterocumulene named on the
# ethenone parent: C=C=O -> ethenone, BrC(Br)=C=O ->
# dibromoethenone (both BB verbatim; 'unknown' before this). Alkyl/aryl and
# ylidene ketenes fail the classifier and cascade (general ketone principles,
# not built). Graph classifier, fail-closed; cascade-continuation on None. ---
_register_dispatch(
    class_id=StoutClass.KETENE, priority=49, tier=1,
    predicate=_is_ketene, handler=_handle_ketene,
    iupac_section="Blue Book P-64.2.2.4",
    description="(Halo)ketene heterocumulene on the ethenone parent "
                "(ethenone / dibromoethenone); graph classifier, fail-closed",
)


# --- Wave-2 completion: RING_CHALCOGEN_OXIDE at priority 49.5 (after
# KETENE@49, before ORGANOMETALLIC@50). A neutral ring S/Se/Te with 1-2
# exocyclic =O on an otherwise-bare ring system, named additively on the
# intact ring parent (/): dibenzo[b,d]thiophene 5-oxide /
# 5,5-dioxide (the ring-S sibling of pyridine 1-oxide). The de-oxidised base
# must resolve both a name AND an authoritative chalcogen locant; anything
# else cascades. Fail-closed; cascade-continuation on None. ---
_register_dispatch(
    class_id=StoutClass.RING_CHALCOGEN_OXIDE, priority=49.5, tier=1,
    predicate=_is_ring_chalcogen_oxide, handler=_handle_ring_chalcogen_oxide,
    iupac_section="Blue Book P-25.6 / P-74.3.1.3",
    description="Ring-chalcogen oxide named additively on the ring parent "
                "(dibenzo[b,d]thiophene 5-oxide / 5,5-dioxide); fail-closed",
)
# --- W2E-P1FG: HYDRO_FUSED_PEROXOL at priority 49.6 (before ORGM@50). The
# -OOH suffix on an sp3 carbon of a partially saturated fused carbocycle
# (1,2,3,4-tetrahydronaphthalene-1-peroxol, BB verbatim) — the
# fallback ring-parent path silently DROPPED the -OOH before this. Fail-
# closed classifier+namer; cascade-continuation on None. ---
_register_dispatch(
    class_id=StoutClass.HYDRO_FUSED_PEROXOL, priority=49.6, tier=1,
    predicate=_is_hydro_fused_peroxol, handler=_handle_hydro_fused_peroxol,
    iupac_section="Blue Book P-63.4.1",
    description="-OOH suffix on a partially saturated fused carbocycle "
                "(1,2,3,4-tetrahydronaphthalene-1-peroxol); fail-closed",
)
_register_dispatch(
    class_id=StoutClass.AZINE_NITROGEN_SUFFIX, priority=49.65, tier=1,
    predicate=_is_azine_nitrogen_suffix, handler=_handle_azine_nitrogen_suffix,
    iupac_section="Blue Book P-14.7.2 / P-58.2.2.2",
    description="Suffix on the ring nitrogen of an azine with added hydrogen "
                "(quinoline-1(2H)-carboxylic acid); fail-closed",
)
# --- W2E-D3: THIOIMIDE at priority 49.7 (after HYDRO_FUSED_PEROXOL@49.6,
# before ORGM@50). The acyclic N-H thioimide R-C(=S)-NH-C(=S)-R' (BB verbatim
# CH3-CS-NH-CS-CH3 -> N-(ethanethioyl)ethanethioamide). The
# O-imide analogue is named by the decomposition engine, which never reaches
# the thio case because its amide-bond SMARTS requires C(=O); this dedicated
# graph classifier + namer fills exactly that gap. Fail-closed; cascade-
# continuation on None (N-substituted / branched / aryl / mixed-O forms). ---
_register_dispatch(
    class_id=StoutClass.THIOIMIDE, priority=49.7, tier=1,
    predicate=_is_thioimide, handler=_handle_thioimide,
    iupac_section="Blue Book P-66.1.4.2",
    description="Acyclic N-H thioimide R-C(=S)-NH-C(=S)-R' on the "
                "N-(alkanethioyl)alkanethioamide PIN; fail-closed",
)
# --- B3: NITRAMIDE_SUBSTITUTED at priority 49.75 (after THIOIMIDE@49.7,
# before CYCLIC_POLYESTER@49.8). ``nitramide`` (H2N-NO2) exists only as an
# exact-whole-molecule retained-name entry, so any N-substituted nitramide
# (or N,N'-dinitro methylenediamine) had a different canonical SMILES, missed
# the table entirely, and fell through to GENERAL/decomposition (which named
# a fragment, dropping the nitro-amide unit -- 'unknown organic compound'
# after). Mirrors THIOIMIDE's excise/N-substituent-cascade pattern
#. NAZ: the same route names the amides of every other
# acid -- nitrous amide and the amides of the halogen acids.
# Fail-closed; cascade-continuation on None. ---
_register_dispatch(
    class_id=StoutClass.NITRAMIDE_SUBSTITUTED, priority=49.75, tier=1,
    predicate=_is_nitramide_substituted, handler=_handle_nitramide_substituted,
    iupac_section="Blue Book P-66.1.1.3.1.1",
    description="Amides of the nitrogen and halogen oxoacids: nitramide, nitrous amide, "
                "hypochlorous amide ... + the N-substituent prefixes (P-62.4, P-67.1.2.6.3, "
                "P-68.5.3), or N,N'-dinitromethanediamine; fail-closed",
)
# --- CHALCONE at priority 49.9 (after CYCLIC_POLYESTER@49.8, before ORGANOMETALLIC@50). The
# (E)-1,3-diarylprop-2-en-1-one of two benzene rings with hydroxy / alkoxy / sulfanyl / amino ring
# substituents is named on the retained parent ('2',4'-dihydroxy-3,3'-dimethoxychalcone (PIN)').
# Graph classifier, fail-closed; cascade-continuation on None. ---
_register_dispatch(
    class_id=StoutClass.CHALCONE, priority=49.9, tier=1,
    predicate=_is_chalcone, handler=_handle_chalcone,
    iupac_section="Blue Book P-64.2.1.1",
    description="Ring-substituted (E)-chalcone on the retained parent; graph classifier, fail-closed",
)

# --- W3-P08: CYCLIC_POLYESTER at priority 49.8 (after THIOIMIDE@49.7, before
# ORGM@50). A lactide / cyclic di-/polyester -- a saturated monocyclic C/O ring
# with >=2 ester carbonyls -- named as a Hantzsch-Widman heterocycle with the
# acyl carbons as a -dione/-trione suffix: glycolide
# O=C1COC(=O)CO1 -> 1,4-dioxane-2,5-dione ('unknown' before this; the single-
# carbonyl lactone namer fails closed on the 2nd ring ester O). Fail-closed
# classifier+namer (declines single lactone / carbonate / anhydride); cascade-
# continuation on None. ---
_register_dispatch(
    class_id=StoutClass.CYCLIC_POLYESTER, priority=49.8, tier=1,
    predicate=_is_cyclic_polyester, handler=_handle_cyclic_polyester,
    iupac_section="Blue Book P-65.6.3.5.3",
    description="Lactide / cyclic di-/polyester named as an HW heterocycle "
                "-dione (glycolide -> 1,4-dioxane-2,5-dione); fail-closed",
)


# --- a phase: ORGANOMETALLIC at priority 50 (intercepts BEFORE SALT@100) ---
# Per internal notes: ferrocene/ruthenocene/all sandwich complexes are
# dot-separated [M+n].[ligand-]...[ligand-] SMILES that would otherwise
# route to SALT@100 and produce nonsense (verified empirically:
# Orthonym().name('[Fe+2].c1cc[cH-]c1.c1cc[cH-]c1') returns
# 'iron(II) dipentanide' today; Orthonym().name('C[Li]') returns
# 'methane'; etc. per RESEARCH executive summary line 89).
# Priority 50 sits BELOW the prior CFR minimum (SALT@100); free per a phase
# audit log. Cascade-continuation on None preserved per.
_register_dispatch(
    class_id=StoutClass.ORGANOMETALLIC, priority=50, tier=1,
    predicate=_is_organometallic, handler=_handle_organometallic,
    iupac_section="Blue Book P-69 + IR-10 + Salzer 1999",
    description="Organometallic complex (metal-carbon direct bond or sandwich/half-sandwich); routes to handlers.organometallic.name_organometallic",
    side_effect_inventory=(),
)

# --- Tier-1 charged-species + dot-disconnected (the audit rows 1-8) ---
_register_dispatch(
    class_id=StoutClass.SALT, priority=100, tier=1,
    predicate=_is_salt, handler=_handle_salt,
    iupac_section="impl routing — salt construction P-65.6.2.1/P-63.8.1/P-77 (cation word(s) + anion); ion names P-72/P-73 (D-09: corrected 169.6-04 from the wrong conjunctive-nomenclature cite)",
    description="Multi-component salt; routes to rules.salts.name_salt",
    side_effect_inventory=(),
)
_register_dispatch(
    class_id=StoutClass.RADICAL, priority=200, tier=1,
    predicate=_is_radical, handler=_handle_radical,
    iupac_section="impl routing — radical-electron detection per Blue Book P-15.7",
    description="Single radical species; routes to rules.radicals.name_radical",
    side_effect_inventory=(),
)
_register_dispatch(
    class_id=StoutClass.LIPID, priority=250, tier=1,
    predicate=_is_lipid, handler=_handle_lipid,
    iupac_section="Blue Book P-107 lipids (glycerides P-107.2 / phosphatidic acids P-107.3 / glycolipids P-107.4)",
    description="Lipid backbone (glycerol / glycero-phospho-X / sphingoid); routes to rules.lipids.name_lipid",
    side_effect_inventory=(),
)
_register_dispatch(
    class_id=StoutClass.ZWITTERION, priority=300, tier=1,
    predicate=_is_zwitterion, handler=_handle_zwitterion,
    iupac_section="impl routing — formal-charge>0 zwitterion detection per Blue Book P-74",
    description="Formal-charge zwitterion; routes to rules.salts.name_zwitterion",
    side_effect_inventory=(),
)
_register_dispatch(
    class_id=StoutClass.ESTER_ANION_ZWITTERION, priority=301, tier=1,
    predicate=_is_ester_anion_zwitterion, handler=_handle_ester_anion_zwitterion,
    iupac_section="Blue Book P-72.2.2.2.1.2 acid-ester anion + P-74.0 zwitterion anion-is-parent override",
    description="NET-CHARGED choline-family acid-ester-anion zwitterion (e.g. a phosphate mono-ester dianion with a quaternary-cation owner arm); routes to rules.charged_router._name_ester_anion_zwitterion",
    side_effect_inventory=(),
)
_register_dispatch(
    class_id=StoutClass.MIXED_SIGN_ZWITTERION, priority=302, tier=1,
    predicate=_is_mixed_sign_zwitterion, handler=_handle_mixed_sign_zwitterion,
    iupac_section="Blue Book P-74.2.1.2 zwitterion ionic-form PIN (anion parent + azaniumyl cation prefix)",
    description="NET-CHARGED single-fragment mixed-sign organic (protonated diamino-acid etc.; net charge != 0 -> 'ion', so ZWITTERION@300 misses it); routes to rules.charged_router.route_charged -> RT-gated azaniumyl builder",
    side_effect_inventory=(),
)
_register_dispatch(
    class_id=StoutClass.ANION_RETAINED, priority=400, tier=1,
    predicate=_is_anion_retained, handler=_handle_anion_retained,
    iupac_section="Blue Book P-72 retained anion names (acetate, benzoate, etc.)",
    description="Retained anion name lookup; routes to rules.ions.name_anion(retained_only=True)",
    side_effect_inventory=(),
)
_register_dispatch(
    class_id=StoutClass.CATION_QUATERNARY, priority=480, tier=1,
    predicate=_is_cation_quaternary, handler=_handle_cation_quaternary,
    iupac_section="Blue Book P-73.1.2.1 + Table 7.4 quaternary ammonium -> systematic -aminium PIN",
    description="Standalone quaternary cation (single N+, 0 H, degree>=4, no anion, single fragment); routes to rules.charged_router.route_charged",
    side_effect_inventory=(),
)
_register_dispatch(
    class_id=StoutClass.ELEMENT_ATOM, priority=150, tier=1,
    predicate=_is_element_atom, handler=_handle_element_atom,
    iupac_section="element name with the charge number (P-69.2.3) and the nuclide symbol (P-82.2.1); parent-hydride radical (P-71.2.1.2) and anion (P-72.2.2.2); hydrogen names (P-81.3); no PIN (P-12.1)",
    description="One atom without hydrogen of any element: the atom, a monoatomic ion or an isotope; routes to rules.metal_atoms.lone_atom_name",
    side_effect_inventory=(),
)
_register_dispatch(
    class_id=StoutClass.CATION_RETAINED, priority=500, tier=1,
    predicate=_is_cation_retained, handler=_handle_cation_retained,
    iupac_section="Blue Book P-73 retained cation names",
    description="Retained cation name lookup; routes to rules.ions.name_cation(retained_only=True)",
    side_effect_inventory=(),
)
_register_dispatch(
    class_id=StoutClass.ANION_SMALL, priority=600, tier=1,
    predicate=_is_anion_small, handler=_handle_anion_small,
    iupac_section="Blue Book P-72.2.1 carboxylate -oate suffix",
    description="Single-anion ≤25 HA; ion pipeline + neutralize-recurse fallback",
    side_effect_inventory=(),
)
_register_dispatch(
    class_id=StoutClass.POLY_ANION, priority=700, tier=1,
    predicate=_is_poly_anion, handler=_handle_poly_anion,
    iupac_section="Blue Book P-72.2.1 polycarboxylate -oate suffix",
    description="Poly-anion (≥2 anionic sites); RWMol-neutralize + recursive name",
    side_effect_inventory=(),
)
_register_dispatch(
    class_id=StoutClass.MULTI_COMPONENT_NEUTRAL, priority=800, tier=1,
    predicate=_is_multi_component_neutral, handler=_handle_multi_component_neutral,
    iupac_section="impl routing — dot-disconnected neutral SMILES with ≥2 multi-atom fragments",
    description="Cocrystal/solvate; per-component recursive naming; ' '.join",
    side_effect_inventory=(),
)

# --- Tier-2 multiplicative + class-routed handlers (the audit rows 9-16) ---
_register_dispatch(
    class_id=StoutClass.MULTIPLICATIVE, priority=900, tier=2,
    predicate=_is_multiplicative, handler=_handle_multiplicative,
    iupac_section="Blue Book P-51.3 multiplicative nomenclature",
    description="Symmetric bridged dimers; routes to rules.multiplicative.name_multiplicative",
    side_effect_inventory=(),
)
_register_dispatch(
    class_id=StoutClass.CARBOHYDRATE_LOOKUP, priority=1000, tier=2,
    predicate=_is_carbohydrate_lookup, handler=_handle_carbohydrate_lookup,
    iupac_section="Blue Book P-10 retained carbohydrate names",
    description="Carbohydrate lookup via data.sugar_names.lookup_sugar; assembles anomer/config/base",
    side_effect_inventory=(),
)
_register_dispatch(
    class_id=StoutClass.NATURAL_PRODUCT, priority=1100, tier=2,
    predicate=_is_natural_product, handler=_handle_natural_product,
    iupac_section="Blue Book P-10 natural product retained names",
    description="Natural product (steroid/alkaloid/terpene); routes to rules.natural_products.name_natural_product",
    side_effect_inventory=(),
)
_register_dispatch(
    class_id=StoutClass.PEPTIDE, priority=1200, tier=2,
    predicate=_is_peptide, handler=_handle_peptide,
    iupac_section="Blue Book P-66.6.3 peptide grammar",
    description="Peptide; routes to rules.peptides.name_peptide",
    side_effect_inventory=(),
)
_register_dispatch(
    class_id=StoutClass.RETAINED_NAME, priority=1300, tier=1,
    predicate=_is_retained_name, handler=_handle_retained_name,
    iupac_section="Blue Book retained PIN per P-22 + P-25 retained names catalog",
    description="Retained-name dict lookup; gated on style != 'systematic'",
    side_effect_inventory=(),
)
_register_dispatch(
    class_id=StoutClass.AMINO_ACID, priority=1400, tier=2,
    predicate=_is_amino_acid, handler=_handle_amino_acid,
    iupac_section="Blue Book P-66 amino acid grammar",
    description="Amino acid lookup; routes to rules.amino_acids.name_amino_acid; gated on style != 'systematic'",
    side_effect_inventory=(),
)
_register_dispatch(
    class_id=StoutClass.SKELETAL_REPLACEMENT, priority=1500, tier=2,
    predicate=_is_skeletal_replacement, handler=_handle_skeletal_replacement,
    iupac_section="Blue Book P-15.4 skeletal replacement nomenclature",
    description="Skeletal replacement; routes to rules.skeletal_replacement.try_skeletal_replacement_name",
    side_effect_inventory=(),
)
_register_dispatch(
    class_id=StoutClass.CYCLOPHANE, priority=1600, tier=2,
    predicate=_is_cyclophane, handler=_handle_cyclophane,
    iupac_section="Blue Book P-26.4 phane nomenclature",
    description="Cyclophane topology; routes to rules.phane_pin.general_phane_name when OPSIN reads phane names, "
                "else to rules.phane.name_cyclophane",
    side_effect_inventory=(),
)

# --- LINEAR_PHANE at priority 1650: after the P10 classes (1000-1400: carbohydrates, natural products, peptides, ---
# retained names, amino acids), which name a structure first and keep the spelling-check skip, and after
# CYCLOPHANE; before INOSITOL. VERIFIED: no class of priority 1650 or below names the linear phane gold rows
# today (their winning class is GENERAL or DECOMPOSITION_PRE_GENERAL), and the class is silent unless the OPSIN in use
# reads phane names.
_register_dispatch(
    class_id=StoutClass.LINEAR_PHANE, priority=1650, tier=2,
    predicate=_is_linear_phane, handler=_handle_linear_phane,
    iupac_section="Blue Book P-52.2.5.3 linear phane names",
    description="Linear phane parent (four or more rings or ring systems, two terminal, seven or more nodes); routes "
                "to rules.phane_pin.linear_phane_name, verified by the round trip",
    side_effect_inventory=(),
)

# --- a phase follow-on: INOSITOL at priority 1700 (after CYCLOPHANE, ---
# before DECOMPOSITION_PRE_GENERAL / GENERAL). The nine inositol
# (cyclohexane-1,2,3,4,5,6-hexol) retained names are the PIN and are
# OPSIN-UNPARSEABLE, so this is a NAME-EXACT recogniser. Hard-gated InChIKey
# lookup over the cyclohexanehexol skeleton -> fail-closed (only one of the nine
# fully-stereodefined inositols matches; an undefined-stereo or substituted hexol
# keeps the systematic name). Placed at 1700 because the dense 100-1600 region has
# no free hundreds-slot; it sits ABOVE the retained/skeletal/cyclophane block but
# still intercepts before the systematic cyclohexanehexol naming in GENERAL.
_register_dispatch(
    class_id=StoutClass.INOSITOL, priority=1700, tier=2,
    predicate=_is_inositol, handler=_handle_inositol,
    iupac_section="Blue Book P-104.2.1 (cyclitols / inositol retained names)",
    description="Inositol cyclitol retained PIN (myo-/scyllo-/cis-/epi-/neo-/allo-/"
                "muco-/D-chiro-/L-chiro-inositol); name-exact (OPSIN-unparseable), "
                "hard-gated InChIKey lookup, fail-closed; routes to rules.inositols.name_inositol",
    side_effect_inventory=(),
)

# --- a phase: NUCLEOSIDE/NUCLEOTIDE decoration at priority 1800 ---
# After RETAINED_NAME (so bare nucleosides + the retained adenylic/inosinic
# monophosphates keep their catalog names) and INOSITOL, before
# DECOMPOSITION_PRE_GENERAL (which would otherwise mis-decompose ATP/ADP
# into 'adenosine diphosphoric acid'). strip-and-recognise engine; OPSIN-RT;
# fail-closed (declines any molecule it cannot fully account for).
_register_dispatch(
    class_id=StoutClass.NUCLEOSIDE, priority=1800, tier=2,
    predicate=_is_nucleoside, handler=_handle_nucleoside,
    iupac_section="Blue Book P-105.2 / P-106 (nucleoside/nucleotide decoration)",
    description="Decorated nucleoside/nucleotide (5'-mono/di/tri-phosphate + O-acyl "
                "ester) and linear 3'->5' oligonucleotide (P-106.3.4); strip-and-recognise; routes to "
                "rules.nucleosides.name_nucleoside and rules.oligonucleotides.name_oligonucleotide",
    side_effect_inventory=(),
)

# --- NAZ: N_HETERO_AMINE at priority 98000 (after the class-routed namers, before
# DECOMPOSITION_PRE_GENERAL). An N with one azido / alkoxy / sulfanyl-type group (or, on a
# carboxamide or sulfonamide, a nitro / nitroso / halogen group) has no perceived amine or amide for
# the inner handlers to claim, so the whole molecule fell to the general catch-all and the default
# tier declined it. The producer names the HOST (the molecule without the group) with the engine and
# cites the group among its N-prefixes (rules/n_hetero_amines.py). Fail-closed; cascade-continuation
# on None. ---
_register_dispatch(
    class_id=StoutClass.N_HETERO_AMINE, priority=98000, tier=1,
    predicate=_is_n_hetero_amine, handler=_handle_n_hetero_amine,
    iupac_section="Blue Book P-62.4",
    description="N-substitution of amines, carboxamides and sulfonamides by azido, alkoxy/sulfanyl "
                "and (on an amide) nitro, nitroso, halogen groups: N-prefixes on the host's name; "
                "fail-closed",
)

# --- ChEBI C1: OXOACID_ANION at priority 98400 (after every class namer, so a molecule named today keeps its name).
# An anion of an inorganic oxoacid named from its acid: 'ic acid' -> 'ate', 'ous acid' -> 'ite', the hydroxy hydrogen
# atoms left cited as 'hydrogen' ('hydrogen arsorite', 'tetrahydrogen orthoperiodate'; rules/oxoacid_anions.py).
# Carbon-free: preselected at most; the read-back decides. Fail-closed; cascade-continuation on None. ---
def _is_oxoacid_anion(mol, smiles, canonical_smiles, features=None, **kwargs) -> bool:
    """An anion of an inorganic oxoacid with a name in rules.inorganic_acids."""
    if mol is None:
        return False
    from orthonym.rules.oxoacid_anions import name_oxoacid_anion
    return name_oxoacid_anion(mol) is not None


def _handle_oxoacid_anion(mol, smiles, canonical_smiles, features=None, **kwargs) -> Optional[str]:
    """The name of an anion of an inorganic oxoacid, from its acid; else None. An anion of an acid the Blue Book does
    not name (orthoperiodic, orthotelluric: Red Book) is recorded as a non-PIN part, so a salt that cites it is
    labelled below the PIN."""
    from orthonym.rules.oxoacid_anions import name_oxoacid_anion, red_book_word
    name = name_oxoacid_anion(mol)
    word = red_book_word(name)
    if word:
        from orthonym.metrics.provenance import record_non_pin_label
        record_non_pin_label(word, rule="P-67.1.1.1",
                             detail="an acid of the IUPAC Red Book (IR-8), not of the Blue Book's list")
    return name


_register_dispatch(
    class_id=StoutClass.OXOACID_ANION, priority=98400, tier=1,
    predicate=_is_oxoacid_anion, handler=_handle_oxoacid_anion,
    iupac_section="Blue Book P-72.2.2.2.1 / P-67.1.1.1",
    description="Anions of the inorganic oxoacids named from their acid ('ate'/'ite', 'hydrogen' prefixes); "
                "graph classifier, fail-closed",
)


# --- ChEBI C1: HYDRIDE_ION at priority 98500 (after every class namer; before the general engine, so the general engine's
# skeletal names of H2P+ / HS+ / HO+ / HN+ give way to 'phosphanylium', 'sulfanylium', 'oxidanylium', 'azanyliumyl'; before
# DECOMPOSITION_PRE_GENERAL). One unbranched chain (or one atom) of one parent-hydride element with ionic and
# radical centres: 'trisulfanediide', 'alumaniumyl', 'λ4-sulfanyl', 'azanebis(ylium)' (rules/hydride_ions.py).
# Carbon-free: preselected at most; the read-back decides. Fail-closed; cascade-continuation on None. ---
def _is_hydride_ion(mol, smiles, canonical_smiles, features=None, **kwargs) -> bool:
    """A homogeneous parent-hydride chain with ionic and/or radical centres (to)."""
    if mol is None:
        return False
    from orthonym.rules.hydride_ions import name_hydride_ion
    return name_hydride_ion(mol) is not None


def _handle_hydride_ion(mol, smiles, canonical_smiles, features=None, **kwargs) -> Optional[str]:
    """The to name of a homogeneous parent-hydride ion or radical, else None."""
    from orthonym.rules.hydride_ions import name_hydride_ion
    return name_hydride_ion(mol)


_register_dispatch(
    class_id=StoutClass.HYDRIDE_ION, priority=98500, tier=1,
    predicate=_is_hydride_ion, handler=_handle_hydride_ion,
    iupac_section="Blue Book P-71 / P-72 / P-73 / P-75",
    description="Ions and radicals of a homogeneous parent-hydride chain (cumulative suffixes 'ium', 'ylium', "
                "'ide', 'uide', 'yl'); graph classifier, fail-closed",
)

# --- Decomposition + GENERAL catch-all (the audit rows 17-18) ---
_register_dispatch(
    class_id=StoutClass.DECOMPOSITION_PRE_GENERAL, priority=99000, tier=2,
    predicate=_is_decomposition_pre_general, handler=_handle_decomposition_pre_general,
    iupac_section="impl routing — bond cleavage; v4.0 Phase 39 decomposition engine",
    description="Decomposition fallback; gated on _skip_decomposition (RL-7 option (b))",
    side_effect_inventory=(),
)
_register_dispatch(
    class_id=StoutClass.GENERAL, priority=99999, tier=2,
    predicate=_is_general, handler=_handle_general,
    iupac_section="impl routing — GENERAL pipeline (composer.assemble_name); D-08 catch-all",
    description="Catch-all per D-08; handler returns None to signal _name_impl runs legacy pipeline",
    side_effect_inventory=(),
)

# --- Lock the table at module-import end (mutation prevention) ---
_REGISTRATION_FROZEN = True
