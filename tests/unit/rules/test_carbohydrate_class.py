"""Carbohydrates and their derivatives carry no PIN label (decision 2026-12-17: the user asked a review and the Blue Book).

INTRODUCTION (the Blue Book): "Preferred IUPAC names (PINs) are not identified for the compounds in this
Chapter." Carbohydrates: carbohydrates include alditols, aldonic acids, deoxy and amino sugars "and
derivatives of these compounds". The book's own (PIN) marks on three-carbon compounds (glycerol, glyceric acid
, glyceraldehyde, triacetin), on tartaric acid and on four ring skeletons
stay. Nucleosides and nucleotides keep the label (user decision 2026-12-17, lane K). The test is
``rules/carbohydrate_class.py``; the record SUGAR-PIN-REVIEW.md.
"""
import pytest
from rdkit import Chem

from orthonym.rules.carbohydrate_class import is_carbohydrate_derivative, no_pin_carbohydrate

pytestmark = pytest.mark.unit

CARBOHYDRATES = {
    "methyl a-D-glucopyranoside": "CO[C@H]1O[C@H](CO)[C@@H](O)[C@H](O)[C@H]1O",
    "glucopyranose": "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O",
    "sucrose octaacetate": "CC(=O)OC[C@H]1O[C@H](O[C@]2(COC(C)=O)O[C@H](COC(C)=O)[C@@H](OC(C)=O)[C@@H]2OC(C)=O)"
                           "[C@H](OC(C)=O)[C@@H](OC(C)=O)[C@@H]1OC(C)=O",
    "levoglucosan": "O[C@@H]1[C@@H](O)[C@H]2CO[C@@H](O2)[C@@H]1O",
    "glucitol": "OC[C@H](O)[C@@H](O)[C@H](O)[C@H](O)CO",
    "erythritol": "OC[C@H](O)[C@@H](O)CO",
    "Kdo (:53767)": "OC[C@@H](O)[C@H]1O[C@@](O)(C[C@@H](O)[C@H]1O)C(O)=O",
    "2-deoxyribofuranose": "OC[C@H]1OC(O)C[C@@H]1O",
    "desosamine glycoside": "CO[C@@H]1O[C@H](C)C[C@H](N(C)C)[C@H]1O",
    "glucosyl acetate": "CC(=O)O[C@@H]1O[C@H](CO)[C@@H](O)[C@H](O)[C@H]1O",
    "gluconic acid": "OC[C@@H](O)[C@@H](O)[C@H](O)[C@@H](O)C(O)=O",
    "open glucose": "OC[C@@H](O)[C@@H](O)[C@H](O)[C@@H](O)C=O",
    "glucosyl bromide tetraacetate": "CC(=O)OC[C@H]1O[C@H](Br)[C@H](OC(C)=O)[C@@H](OC(C)=O)[C@@H]1OC(C)=O",
    # the rows of other test files whose expected label follows this verdict (review rv10, 2026-12-17)
    "lincomycin-type thioglycoside": "CC(O)C(NC(=O)C1CCCN1C)C1OC(SCCOC(=O)c2ccccc2N)C(O)C(O)C1O",
    "glucarate": "O=C([O-])[C@@H](O)[C@@H](O)[C@H](O)[C@H](O)C(=O)[O-]",
    "tetrose hydrate": "OC(O)[C@@H](O)[C@H](O)CO",
    "xylarate": "O=C([O-])[C@H](O)[C@H](O)[C@@H](O)C(=O)[O-]",
    "hexarate 2": "O=C([O-])[C@@H](O)[C@@H](O)[C@H](O)[C@@H](O)C(=O)[O-]",
    "hexarate 3": "O=C([O-])[C@H](O)[C@@H](O)[C@@H](O)[C@H](O)C(=O)[O-]",
    "4-phosphoerythronate": "O=C([O-])[C@H](O)[C@H](O)COP(=O)([O-])[O-]",
    "octitol": "OCC(O)C(O)C(O)C(O)C(O)C(O)CO",
    "8-C-ethenyl octitol": "C=CC(O)C(O)C(O)C(O)C(O)C(O)C(O)CO",
    "2-C-(phosphonooxymethyl) pentonic acid": "O=C(O)[C@@](O)(COP(=O)(O)O)[C@H](O)[C@H](O)CO",
    "erythritol tetraacetate": "CC(=O)OCC(OC(C)=O)C(OC(C)=O)COC(C)=O",
    "erythritol triacetate propanoate": "CC(=O)OCC(OC(C)=O)C(OC(C)=O)COC(=O)CC",
    "pentitol pentaacetate": "CC(=O)OCC(OC(C)=O)C(OC(C)=O)C(OC(C)=O)COC(C)=O",
    "hexitol hexaacetate": "CC(=O)OCC(OC(C)=O)C(OC(C)=O)C(OC(C)=O)C(OC(C)=O)COC(C)=O",
    "erythritol tetrabenzoate": "C(OC(=O)c1ccccc1)C(OC(=O)c1ccccc1)C(OC(=O)c1ccccc1)COC(=O)c1ccccc1",
    "erythritol tetrakis(chloroacetate)": "ClCC(=O)OCC(OC(=O)CCl)C(OC(=O)CCl)COC(=O)CCl",
    "6-sulfo-6-deoxyhexopyranose": "O=S(=O)(O)C[C@H]1O[C@@H](O)[C@H](O)[C@@H](O)[C@@H]1O",
    "1-phospho-6-sulfo-6-deoxyhexulofuranose": "O=P(O)(O)OCC1(O)O[C@H](CS(=O)(=O)O)[C@@H](O)[C@@H]1O",
}

NOT_CARBOHYDRATES = {
    "8-oxabicyclo[3.2.1]octene ketal acetate": "COC12C=CC(O1)CC(OC(C)=O)C2",
    "artemisinin": "C[C@@H]1CC[C@H]2[C@H](C(=O)O[C@H]3[C@@]24[C@H]1CC[C@](O3)(OO4)C)C",
    "macrolide hemiketal oxane": "CC1CC(O)CC(O)(O1)CC(O)CC(O)CCCCCCCCCC(=O)OC",
    "triacetin (PIN, :31687)": "CC(=O)OCC(OC(C)=O)COC(C)=O",
    "glycerol (PIN, :26776)": "OCC(O)CO",
    "glyceraldehyde (PIN, :44219)": "OC[C@@H](O)C=O",
    "tartaric acid (PIN, :29834)": "OC(=O)C(O)C(O)C(O)=O",
    "2-methoxyoxane": "COC1CCCCO1",
    "myo-inositol (a cyclitol, :52685)": "OC1C(O)C(O)C(O)C(O)C1O",
    "spiroketal": "C1CCC2(OC1)CCCCO2",
    "citric acid": "OC(=O)CC(O)(CC(O)=O)C(O)=O",
    "trioxatricyclooctane (PIN, :48763)": "[C@@H]12[C@H]3O[C@H]3[C@@H](OC1)O2",
    "adenosine (nucleoside, lane K)": "Nc1ncnc2c1ncn2[C@@H]1O[C@H](CO)[C@@H](O)[C@H]1O",
    # O1: a saturated end carbon continues the chain as a deoxy position (9,10-dideoxydecitol, a stated limit)
    "decane-1,2,3,4,5,6,7,8-octol": "OCC(O)C(O)C(O)C(O)C(O)C(O)C(O)CC",
    # O4: alpha-amino acids and peptides keep their label (decision 2026-12-17)
    "4-hydroxythreonine": "OCC(O)C(N)C(=O)O",
    "2-amino-2-deoxygluconic acid": "OC[C@@H](O)[C@@H](O)[C@H](O)[C@@H](N)C(O)=O",
    "N-acetyl amino acid glycine amide": "OC[C@@H](O)[C@@H](O)[C@H](O)[C@@H](NC(C)=O)C(=O)NCC(O)=O",
}


@pytest.mark.parametrize("smiles", list(CARBOHYDRATES.values()), ids=list(CARBOHYDRATES))
def test_a_carbohydrate_is_found(smiles):
    assert is_carbohydrate_derivative(Chem.MolFromSmiles(smiles))
    assert no_pin_carbohydrate(smiles)


@pytest.mark.parametrize("smiles", list(NOT_CARBOHYDRATES.values()), ids=list(NOT_CARBOHYDRATES))
def test_another_compound_is_not(smiles):
    assert not is_carbohydrate_derivative(Chem.MolFromSmiles(smiles))
    assert not no_pin_carbohydrate(smiles)


def test_an_unreadable_structure_keeps_its_label():
    assert no_pin_carbohydrate("not a smiles") is False


@pytest.mark.opsin_gate
def test_a_sugar_name_is_no_pin_and_best_effort_keeps_it():
    from orthonym.cli import _tiered_namer
    sucrose = CARBOHYDRATES["sucrose octaacetate"]
    pin = _tiered_namer("pin", "pin").name_tiered(sucrose)
    assert (pin["tier"], pin["limit_code"]) == ("abstain", "NO_VERIFIED_PIN")
    best = _tiered_namer("pin", "best-effort").name_tiered(sucrose)
    assert best["tier"] == "systematic_verified" and best["name"].endswith("oxan-3-yl acetate")


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [
    ("CC(=O)OCC(OC(C)=O)COC(C)=O", "propane-1,2,3-triyl triacetate"),
    ("Nc1ncnc2c1ncn2[C@@H]1O[C@H](CO)[C@@H](O)[C@H]1O",
     "(2R,3R,4S,5R)-2-(6-amino-9H-purin-9-yl)-5-(hydroxymethyl)oxolane-3,4-diol"),
])
def test_a_book_marked_pin_and_a_nucleoside_keep_the_label(smiles, name):
    from orthonym.cli import _tiered_namer
    row = _tiered_namer("pin", "pin").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (name, "pin_verified")


@pytest.mark.parametrize("smiles", [
    "OC12CCOC1COC2",                    # tetrahydrofuro[3,4-b]furan-3a(4H)-ol
    "OC(=O)CC1CC2CCOC2O1",              # (hexahydrofuro[2,3-b]furan-2-yl)acetic acid
])
def test_a_ring_closed_through_a_carbon_branch_is_no_sugar(smiles):
    """The book closes rings on a sugar chain through oxygen only and marks
    such fused skeletons as PINs ('hexahydro-2H,5H-pyrano[2,3-b]pyran (PIN)'): rule C5."""
    assert not no_pin_carbohydrate(smiles)


def test_an_amino_sugar_aldehyde_and_an_aldonamide_stay_carbohydrates():
    # O4 reads an acid end with an N on the next carbon; an aldehyde end (glucosamine) and an aldonamide are sugars
    assert no_pin_carbohydrate("OC[C@@H](O)[C@@H](O)[C@H](O)[C@@H](N)C=O")
    assert no_pin_carbohydrate("OC[C@@H](O)[C@@H](O)[C@H](O)[C@@H](O)C(N)=O")


@pytest.mark.opsin_gate
def test_the_label_step_changes_no_name_a_wider_tier_takes_from_the_pin_tier():
    """A wider tier that asks the PIN tier (assembly/pin_first) takes the name the PIN tier builds without the label
    step, with the label of the step: the name it gave before the step existed (review rv10, 2026-12-17)."""
    from orthonym import Orthonym
    from orthonym.cli import _emit_tier_flags, _tiered_namer
    smiles = "COC(=O)C(O)C1OC(=O)C(OC(=O)c2cc(O)c(O)c(O)c2)C1O"
    name = "methyl hydroxy{3-hydroxy-5-oxo-4-[(3,4,5-trihydroxybenzoyl)oxy]oxolan-2-yl}acetate"
    assert _tiered_namer("pin", "pin").name_tiered(smiles)["tier"] == "abstain"
    for tier in ("valid", "complete", "best-effort"):
        row = _tiered_namer("pin", tier).name_tiered(smiles)
        assert (row["name"], row["tier"], row["is_pin"]) == (name, "systematic_verified", False), (tier, row)
    engine = Orthonym(style="pin", **_emit_tier_flags("best-effort"))
    assert engine.name(smiles) == name
    record = engine.name_with_confidence(smiles)
    assert (record["name"], record["tier"]) == (name, "systematic_verified"), record
