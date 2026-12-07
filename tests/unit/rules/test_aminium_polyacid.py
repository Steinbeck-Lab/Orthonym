"""Aminium/betaine zwitterions with a MULTI-carboxylate (poly-anion) parent
(a phase).

Generalizes the GUARD-4 zwitterion path
(`charged_router._route_zwitterion` -> `_name_polyacid_zwitterion`) from
exactly-one-anion to >= 2 carboxylate anions on one acyclic skeleton, so a
single cation riding on a poly-acid parent (the glutamate/aspartate
zwitterion ANION -- net charge -1, both carboxyls deprotonated, the amine
still protonated) gets a real name instead of abstaining
("unknown organic compound").

Root cause (measured, a trace): TWO stacked gaps, not the one hypothesized.
1. `detect_species_type` classifies a net-NONZERO mixed-sign fragment as
   `'ion'`, not `'zwitterion'` (its own docstring: "Zwitterion - net zero
   charge but has both + and - atoms"), so `assemble_ion_name`'s `'ion'`
   branch (composer.py) never called `name_zwitterion`/`route_charged` for
   this shape at all -- neither its "cations only" nor "anions only" branch
   matches a MIXED ion_sites, so it fell straight to the empty-string
   fallback.
2. Even if reached, `_route_zwitterion`'s exactly-one-anion scope check
   (`len(cations) != 1 or len(anions) != 1: return ''`) would still have
   declined the 2-carboxylate shape.

Both are fixed: composer.py routes a mixed cation+anion `'ion'` through
`name_zwitterion` (pure ADD, RT-gated); `_name_polyacid_zwitterion` is tried
BEFORE the exactly-one-anion guard for >= 2 carboxylate anions.

RT-gated (`@pytest.mark.opsin_gate`); the top-level /OPSIN gate
(which also checks net-charge preservation) is the 0-wrong backstop.
"""
import pytest
from orthonym import Orthonym
from tests.support.default_tier import (  # noqa: E402
    declined_pin_row,
    default_tier_rule_applies,
)
from tests.support.opsin_marks import by_aminiumyl

# Default tier: the paper, Methods, "Tiers" (L73): "The default configuration emits a
# name only when the pipeline can build the preferred IUPAC name (PIN); otherwise, it
# declines." User decision 2026-09-30 ("Ship it in 1.0.2"): a name the code records
# as not the PIN is declined at the default tier with NO_VERIFIED_PIN; for the
# molecules below the test asserts that decline, the strict path's name and label,
# and the same name at the best-effort tier (tests/support/default_tier.py).
DEFAULT_TIER_DECLINES = frozenset({
    # the zwitterion arms of the acid-salt branch (merged after the rule): the
    # 'azaniumyl' of a carbon-substituted N+ is recorded as not the PIN (
    # the Blue Book '(N,N-dimethylmethanaminiumyl)acetate (PIN)')
    "C[NH+](C)CC(CC(=O)[O-])C(=O)[O-]",
    "NC(N)=[NH+]CC(CC(=O)[O-])C(=O)[O-]",
    # a monosubstituted butanedioate has two readings: the symmetric-parent rule omits the locant (the Blue Book),
    # the book's 'diacetic 2-methylbutanedioic dianhydride (PIN)' keeps it; no spelling is the PIN
    # (tests/unit/validation/test_symmetric_diacid_locant.py)
    "[NH3+]C(CC(=O)[O-])C(=O)[O-]",
    "C[N+](C)(C)C(CC(=O)[O-])C(=O)[O-]",
    "[NH3+]CC(CC(=O)[O-])C(=O)[O-]",
    "[NH3+]CC(CC(=O)[O-])C(=O)[O-].[Na+]",
    "[NH3+]CCC(CC(=O)[O-])C(=O)[O-]",
    "C[N+](C)(C)CC(CC(=O)[O-])C(=O)[O-]",
})
# ... whose best-effort name is another one (it reads back exactly)
# Leads item 29: 'NC(N)=[NH+]CC(CC(=O)[O-])C(=O)[O-]' and '[NH2+]=C(N)NCC(CC(=O)[O-])C(=O)[O-]' are
# one species (the +1 on either of the three guanidinium nitrogens, one standard InChIKey). The
# strict path names the first '2-[(diaminomethylideneazaniumyl)methyl]butanedioate' and the second
# '2-({[amino(azaniumylidene)methyl]amino}methyl)butanedioate', both systematic_verified. The wider
# tiers give one name for both drawings, that of the form whose canonical SMILES comes first, so the
# best-effort name of the first drawing is the second's, read back to the full InChIKey by the helper;
# tests/unit/namer/test_leads_l1_29_charge_forms.py pins it. No Blue Book rule ranks these two spellings
# (neither is the PIN: the default tier declines both, 'azaniumyl' is the unmarked prefix): the choice of
# the form whose canonical SMILES comes first is a determinism choice (one species, one name whatever
# the drawing), not a nomenclature one, and the structure is right either way.
# The two quaternary rows of the two-reading butanedioates: best-effort cites the cation as '(trimethylazaniumyl)', as it
# did before they left the PIN tier.
BEST_EFFORT_NAMES_IT_OTHERWISE = frozenset({"NC(N)=[NH+]CC(CC(=O)[O-])C(=O)[O-]",
                                            "C[N+](C)(C)C(CC(=O)[O-])C(=O)[O-]",
                                            "C[N+](C)(C)CC(CC(=O)[O-])C(=O)[O-]"})


def _declined_pin_row(smiles):
    return declined_pin_row(
        smiles, best_effort_same=smiles not in BEST_EFFORT_NAMES_IT_OTHERWISE)


def _dt_obj_name(namer_obj, smiles):
    if smiles in DEFAULT_TIER_DECLINES and default_tier_rule_applies():
        return _declined_pin_row(smiles)["name"]
    return namer_obj.name(smiles, on_failure="label")


def _dt_obj_row(namer_obj, smiles):
    if smiles in DEFAULT_TIER_DECLINES and default_tier_rule_applies():
        return _declined_pin_row(smiles)
    return namer_obj.name_tiered(smiles)


def _dt_row(smiles):
    from orthonym import Orthonym
    if smiles in DEFAULT_TIER_DECLINES and default_tier_rule_applies():
        return _declined_pin_row(smiles)
    return Orthonym(style="pin").name_tiered(smiles)


# --- the 2 goal molecules (RT-verified via OPSIN 2026-08-17) --------------
@pytest.mark.opsin_gate
@pytest.mark.parametrize("smi,expected", [
    # Glutamate zwitterion anion: [NH3+]-CH(-COO-)-CH2-CH2-COO-.
    # Parent = pentanedioic acid (severed cation); attach locant = min(4, 2) = 2.
    ("[NH3+]C(CCC(=O)[O-])C(=O)[O-]", "2-azaniumylpentanedioate"),
    # Aspartate zwitterion anion: [NH3+]-CH(-COO-)-CH2-COO-.
    # Parent = butanedioic acid (severed cation); attach locant = min(3, 2) = 2.
    ("[NH3+]C(CC(=O)[O-])C(=O)[O-]", "2-azaniumylbutanedioate"),
])
def test_aminium_polyacid_zwitterion(namer, smi, expected):
    assert _dt_obj_name(namer, smi) == expected


# --- regressions: untouched paths ----------------------------------------
@pytest.mark.opsin_gate
def test_carboxylate_betaine_unchanged(namer):
    # Single-anion GUARD-4 betaine path is a completely separate
    # branch (len(anions) == 1) -- must stay byte-identical.
    assert _dt_obj_name(namer, "C[N+](C)(C)CCC(=O)[O-]") == "3-(N,N-dimethylmethanaminiumyl)propanoate"


@pytest.mark.opsin_gate
def test_l_carnitine_is_no_pin_and_takes_the_composed_name(namer):
    # 'carnitine' has 0 Blue Book hits and the PIN tier verifies no name for the L zwitterion
    # (tests/unit/rules/test_decision_a_n_substituted_amino_acids.py); the best-effort tier gives the
    # name with the cation prefix among the parent's prefixes (the Blue Book).
    from tests.support.pin_tiers import tier_row
    smiles = "C[N+](C)(C)C[C@H](O)CC(=O)[O-]"
    assert _dt_obj_row(namer, smiles)["is_pin"] is False
    assert tier_row(smiles, "best-effort")["name"] == by_aminiumyl(
        "(3R)-3-hydroxy-4-(trimethylazaniumyl)butanoate", "(3R)-4-(N,N-dimethylmethanaminiumyl)-3-hydroxybutanoate")


@pytest.mark.opsin_gate
def test_l_serine_zwitterion_is_the_azaniumyl_name(namer):
    # Single-anion protonated-amine zwitterion (len(anions) == 1, unaffected by the multi-anion branch above).
    # "Zwitterionic amino acids are named in two ways" (the Blue Book): method (1), the cationic
    # prefix on the anionic parent (example 'azaniumylacetate'). gives no PIN
    # in Chapter for the retained 'serine', which names the neutral acid (ruling R6, RULINGS-ANION.md). OPSIN
    # reads (2S)-2-azaniumyl-3-hydroxypropanoate to the input's full InChIKey.
    from orthonym.cli import _emit_tier_flags
    be = Orthonym(style="pin", **_emit_tier_flags("best-effort"))
    assert be.name("[NH3+][C@@H](CO)C(=O)[O-]") == "(2S)-2-azaniumyl-3-hydroxypropanoate"
    assert _dt_obj_name(namer, "[NH3+][C@@H](CO)C(=O)[O-]") == "(2S)-2-azaniumyl-3-hydroxypropanoate"


@pytest.mark.opsin_gate
def test_dicarboxylate_dianion_no_cation_unchanged(namer):
    # Pure poly-anion (no cation at all): route_charged never calls
    # _route_zwitterion when there is no cation site -- a completely
    # separate dispatch path, must stay byte-identical.
    assert _dt_obj_name(namer, "[O-]C(=O)CCC(=O)[O-]") == "butanedioate"


@pytest.mark.opsin_gate
def test_phase3_choline_sulfate_unchanged(namer):
    assert _dt_obj_name(namer, "C[N+](C)(C)CCOS(=O)(=O)[O-]") == "2-(N,N-dimethylmethanaminiumyl)ethyl sulfate"


@pytest.mark.opsin_gate
def test_phase3_bis_quaternary_ammonium_unchanged(namer):
    # / the substitutive '-bis(aminium)' name is the PIN
    # (the Blue Book); the multiplicative
    # 'hexane-1,6-diylbis(trimethylazanium)' is its general-tier fallback.
    assert _dt_obj_name(namer, "C[N+](C)(C)CCCCCC[N+](C)(C)C") == \
        "N1,N1,N1,N6,N6,N6-hexamethylhexane-1,6-bis(aminium)"


@pytest.mark.opsin_gate
def test_phase3_sulfonatobenzoate_unchanged(namer):
    assert _dt_obj_name(namer, "[O-]C(=O)c1ccc(cc1)S(=O)(=O)[O-]") == "4-sulfonatobenzoate"


# --- fail-closed: out-of-scope shapes must never emit a wrong name --------
@pytest.mark.opsin_gate
def test_mixed_carboxylate_sulfonate_zwitterion_failclosed(namer):
    # 1 cation + 1 carboxylate anion + 1 sulfonate anion -- mixed anion
    # types are out of scope for the new poly-carboxylate branch (it only
    # fires when EVERY anion classifies 'carboxylate'). Abstain (or some
    # non-fabricated fallback) is acceptable; a WRONG name is not.
    from orthonym.errors import is_failure_name
    out = _dt_obj_name(namer, "[NH3+]C(CS(=O)(=O)[O-])C(=O)[O-]")
    assert out is not None
    assert is_failure_name(out), f"expected an honest abstain, got: {out!r}"


@pytest.mark.opsin_gate
def test_two_cations_build_bis_azaniumyl(namer):
    # >1 cation is out of scope for the single-cation GUARD-4 path
    # and for `_name_polyacid_zwitterion` (both require exactly one cation),
    # but charged Slice B's `_name_primary_amine_azaniumyl_zwitterion`
    # (tried BEFORE the single-cation scope check) handles the multi-cation
    # shape: the anion is the parent and each primary -NH3+ is an `azaniumyl`
    # prefix, two of the same kind -> `bis(azaniumyl)`. This is the
    # ionic PIN, replacing the 4782742f neutral over-reach
    # (`2,3-diaminopentanedioic acid`). The builder full-InChIKey RT-gates its
    # own emission (0-wrong); verified independently via OPSIN below.
    from rdkit import Chem
    from orthonym.validation.opsin_roundtrip import opsin_parse
    smi = "[NH3+]C(CC(=O)[O-])C([NH3+])C(=O)[O-]"
    out = _dt_obj_name(namer, smi)
    assert out == "2,3-bis(azaniumyl)pentanedioate"
    assert "dioic acid" not in out  # not the non-PIN neutral form
    g = opsin_parse(out)
    assert g and Chem.MolToInchiKey(Chem.MolFromSmiles(g)) == \
        Chem.MolToInchiKey(Chem.MolFromSmiles(smi))


def test_ring_cation_declines_the_new_branch_directly():
    # Unit-level (no JVM needed): a ring-borne cation must be declined by
    # _name_polyacid_zwitterion itself (is out of scope here), not
    # silently accepted with a wrong locant/prefix.
    from rdkit import Chem
    from orthonym.perception.ions import get_ion_sites
    from orthonym.rules.charged_router import _name_polyacid_zwitterion

    smi = "C[n+]1ccc(CC(CC(=O)[O-])C(=O)[O-])cc1"
    mol = Chem.MolFromSmiles(smi)
    assert mol is not None
    sites = get_ion_sites(mol)
    result = _name_polyacid_zwitterion(
        mol, sites['cations'], sites['anions'], 'pin')
    assert result == ''


# --- a phase review follow-up (Findings A/B/C) -----------------------
@pytest.mark.opsin_gate
def test_tricarboxylate_parent_cites_the_locant(namer):
    # Finding B: a 3-carboxylate parent (`propane-1,2,3-tricarboxylic acid`
    # --) is named `...tricarboxylate` by `name_carboxylate_anion`,
    # which `_parent_has_chain_locants` does NOT recognize (only
    # anoate/enoate/ynoate/dioate). The cation sits on C2 (locant 2, NOT the
    # licensed-omission position), so shipping the prefix unlocanted would
    # silently cite the wrong ring/chain position. RT-verified 2026-08-17
    # (`.venv/bin/python -m orthonym`): before the Finding-B tightening this
    # emitted the unlocanted 'azaniumylpropane-1,2,3-tricarboxylate', which
    # OPSIN parses as a DIFFERENT molecule (NH3+ defaults onto C1).
    # `_name_polyacid_zwitterion` declines this shape itself (the unit test
    # below). The builder `_name_primary_amine_azaniumyl_zwitterion`
    # then takes it: it names the neutral acid, whose locants are its own
    # (the citric-acid pattern, the Blue Book "2-hydroxypropane-1,2,3-
    # tricarboxylic acid (PIN)"), and re-expresses 'amino' as 'azaniumyl'
    # ((e): the anion is the parent, the cation a prefix).
    from rdkit import Chem
    from rdkit.Chem import inchi
    from tests.support.jars import jar_or_skip
    from tests.support.rt_assert import _independent_parse
    jar_or_skip()
    smi = "[NH3+]C(CC(=O)[O-])(CC(=O)[O-])C(=O)[O-]"
    out = namer.name(smi)
    assert out == "2-azaniumylpropane-1,2,3-tricarboxylate"
    parsed = _independent_parse(out)
    fixed_h = lambda s: inchi.MolToInchi(Chem.MolFromSmiles(s), options="/FixedH /SNon")
    assert parsed and fixed_h(parsed) == fixed_h(smi)


def test_tricarboxylate_parent_declines_the_new_branch_directly():
    # Unit-level companion to the RT-gated test above: confirm the DECLINE
    # happens inside `_name_polyacid_zwitterion` itself (Finding B), not
    # merely downstream in the outer gate.
    from rdkit import Chem
    from orthonym.perception.ions import get_ion_sites
    from orthonym.rules.charged_router import _name_polyacid_zwitterion

    smi = "[NH3+]C(CC(=O)[O-])(CC(=O)[O-])C(=O)[O-]"
    mol = Chem.MolFromSmiles(smi)
    assert mol is not None
    sites = get_ion_sites(mol)
    result = _name_polyacid_zwitterion(
        mol, sites['cations'], sites['anions'], 'pin')
    assert result == ''


@pytest.mark.opsin_gate
def test_compound_cation_prefix_polyacid_branch(namer):
    # Finding C: a COMPOUND (substituted) cation prefix -- a quaternary
    # trimethylazaniumyl, not the bare 'azaniumyl' of the goal molecules --
    # on the poly-acid branch, pinning `enclose_if_compound`'s parens arm
    # here (RT-verified 2026-08-17).
    assert _dt_obj_name(namer, "C[N+](C)(C)C(CC(=O)[O-])C(=O)[O-]") == \
        "2-(N,N-dimethylmethanaminiumyl)butanedioate"


def test_multi_branch_onium_atom_drop_declines_directly():
    # Finding A: a quaternary onium with the two carboxylate anions on
    # DIFFERENT branches (methyl, methyl, -CH2COO- [anions[0]], -CH2COO-
    # [anions[1]]). Before the atom-coverage guard, `parent_attach_idx` was
    # computed from `anions[0]` alone, so severing at that bond stranded
    # anions[1]'s whole branch on the CATION side -- `cation_to_prefix`
    # would happily absorb it as a neutral 'carboxymethyl' N-substituent
    # (measured: `cation_to_prefix(mol, 1, 3)` == 'carboxymethyldimethyl-
    # azaniumyl'), silently dropping that anion's charge. The new
    # `_atom_coverage_ok_for_polyacid_zwitterion` guard must decline this
    # shape before `cation_to_prefix` is even called.
    from rdkit import Chem
    from orthonym.perception.ions import get_ion_sites
    from orthonym.rules.charged_router import _name_polyacid_zwitterion

    smi = "C[N+](C)(CC(=O)[O-])CC(=O)[O-]"
    mol = Chem.MolFromSmiles(smi)
    assert mol is not None
    sites = get_ion_sites(mol)
    result = _name_polyacid_zwitterion(
        mol, sites['cations'], sites['anions'], 'pin')
    assert result == ''


# --- a cation on a substituent ARM of the dicarboxylate chain ------------------
# The sever path's composition '{locant}-{prefix}{parent}' is right only for a
# prefix on the parent chain and a parent without prefixes of its own: severing
# only the N of [NH3+]CH2- on butanedioate left 'methylbutanedioic acid' and gave
# '3-azaniumylmethylbutanedioate' (a compound prefix without its enclosing marks,
# and the locant of the arm's carbon). BB: "3-(azaniumylmethyl)-
# pentane-1,5-bis(aminium) (PIN)"; "[6-(trimethylazaniumyl)hexyl]"
# "2-[(4-bromophenyl)methyl]pyridine (PIN)".
@pytest.mark.opsin_gate
@pytest.mark.parametrize("smi,expected", [
    ("[NH3+]CC(CC(=O)[O-])C(=O)[O-]", "2-(azaniumylmethyl)butanedioate"),
    ("[NH3+]CC(CC(=O)[O-])C(=O)[O-].[Na+]", "sodium 2-(azaniumylmethyl)butanedioate"),
    ("[NH3+]CCC(CC(=O)[O-])C(=O)[O-]", "2-(2-azaniumylethyl)butanedioate"),
    ("[NH3+]CC(CC(=O)[O-])CC(=O)[O-]", "3-(azaniumylmethyl)pentanedioate"),
    ("C[N+](C)(C)CC(CC(=O)[O-])C(=O)[O-]", "2-[(N,N-dimethylmethanaminiumyl)methyl]butanedioate"),
    ("C[NH+](C)CC(CC(=O)[O-])C(=O)[O-]", "2-[(dimethylazaniumyl)methyl]butanedioate"),
    # a parent with a prefix of its own: the neutral name carries both
    ("[NH3+]C(C)(CCC(=O)[O-])C(=O)[O-]", "2-azaniumyl-2-methylpentanedioate"),
])
def test_cation_on_an_arm_is_one_compound_prefix(namer, smi, expected):
    from rdkit import Chem
    from rdkit.Chem import inchi
    from tests.support.jars import jar_or_skip
    from tests.support.rt_assert import _independent_parse
    jar_or_skip()
    out = _dt_obj_name(namer, smi)
    assert out == expected
    parsed = _independent_parse(out)
    fixed_h = lambda s: inchi.MolToInchi(Chem.MolFromSmiles(s), options="/FixedH /SNon")
    assert parsed and fixed_h(parsed) == fixed_h(smi)


@pytest.mark.parametrize("smi", [
    "[NH3+]CC(CC(=O)[O-])C(=O)[O-]",      # primary -NH3+ on an arm: the builder's
    "[NH3+]C(C)(CCC(=O)[O-])C(=O)[O-]",   # the parent keeps a methyl prefix
])
def test_sever_path_declines_an_arm_or_a_prefixed_parent(smi):
    from rdkit import Chem
    from orthonym.perception.ions import get_ion_sites
    from orthonym.rules.charged_router import _name_polyacid_zwitterion
    mol = Chem.MolFromSmiles(smi)
    sites = get_ion_sites(mol)
    assert _name_polyacid_zwitterion(mol, sites['cations'], sites['anions'], 'pin') == ''


@pytest.mark.opsin_gate
def test_amidinium_arm_is_named_below_the_pin():
    """An amidinium N+ on an arm: the onium composer encloses the compound
    N-substituent ('(diaminomethylidene)azaniumyl', the Blue Book "Parentheses are used
    around compound ... prefixes"; '(diaminomethylidene)amino (preferred prefix)', and
    '4-[(diaminomethylidene)amino]butanoic acid (PIN)') and the arm with it, so the name ships
    labelled below the PIN, with the arm enclosed and the chain atom's locant."""
    from rdkit import Chem
    from rdkit.Chem import inchi
    from tests.support.jars import jar_or_skip
    from tests.support.rt_assert import _independent_parse
    jar_or_skip()
    smi = "NC(N)=[NH+]CC(CC(=O)[O-])C(=O)[O-]"
    # the default tier declines it (NO_VERIFIED_PIN); the strict path's name is the
    # best-effort name, labelled systematic_verified: a name the code records as not
    # the PIN (the paper, Methods, "Tiers", L73; user decision 2026-09-30)
    r = _dt_row(smi)
    assert r["name"] == "2-{[(diaminomethylidene)azaniumyl]methyl}butanedioate", r
    assert r["tier"] == "systematic_verified", r
    parsed = _independent_parse(r["name"])
    fixed_h = lambda s: inchi.MolToInchi(Chem.MolFromSmiles(s), options="/FixedH /SNon")
    assert parsed and fixed_h(parsed) == fixed_h(smi)
