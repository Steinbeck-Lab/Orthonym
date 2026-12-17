"""The parent's terminal 'e' is elided before a complete suffix that begins with a vowel, a multiplier included.

Heading "Characteristic groups" (the Blue Book),: "If, and only if, the complete suffix (that is, the
suffix plus its multiplying prefixes, if any) begins with a vowel, a terminal letter 'e' (if any) of the parent hydride
name is elided. For example, ethanol (not ethaneol). Elision or retention of the terminal letter 'e' is independent of
the presence of numerals between it and the following letter, for example, propan-2-ol (not propane-2-ol)." Heading
"ELISION OF VOWELS", (a): the 'e' of a parent hydride or of an 'ene'/'yne' ending. So 'octol', 'octone',
'undecone' and 'octacarbonitrile' elide it; 'diol', 'hexol' and 'dione' keep it.
"""
import pytest
from rdkit import Chem

from orthonym.assembly.naming_utils import elides_terminal_e, format_suffix_with_locants
from orthonym.cli import _tiered_namer
from orthonym.validation.spelling.checks_multiplier_elision import parent_e_elision_check


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [
    # (locants a parent needs: a ring whose every position is substituted omits them all, the Blue Book)
    ("OC1(O)CC(O)(O)C(O)(O)C1(O)O", "cyclopentan-1,1,2,2,3,3,4,4-octol"),
    ("OC1C(O)C(O)C(O)C(O)C(O)C(O)C1O", "cyclooctan-1,2,3,4,5,6,7,8-octol"),
    ("OCC(O)C(O)C(O)C(O)C(O)C(O)CO", "octan-1,2,3,4,5,6,7,8-octol"),
    # the 'e' of an 'ene' ending
    ("C=CC(O)C(O)C(O)C(O)C(O)C(O)C(O)CO", "dec-9-en-1,2,3,4,5,6,7,8-octol"),
    # von Baeyer
    ("C12C(=O)C(=O)C(=O)C(C(=O)C(=O)C1=O)C(=O)C2=O", "bicyclo[3.3.2]decan-2,3,4,6,7,8,9,10-octone"),
    # the chain writer of 'carb...' suffixes
    ("N#CC(C#N)(C#N)C(C#N)(C#N)CC(C#N)(C#N)C#N", "butan-1,1,1,2,2,4,4,4-octacarbonitrile"),
    ("OC(=O)C(C(O)=O)(C(O)=O)C(C(O)=O)(C(O)=O)CC(C(O)=O)(C(O)=O)C(O)=O", "butan-1,1,1,2,2,4,4,4-octacarboxylic acid"),
    # fused (the parent of a cyclic peptide)
    ("CC(C)CC1NC(=O)C(C(C)C)NC(=O)CNC(=O)CNC(=O)C2CCCN2C(=O)C(Cc2ccc(O)cc2)NC(=O)C(Cc2ccc(O)cc2)NC(=O)C(CO)NC1=O",
     "...octaazacyclotetracosin-1,4,7,10,13,16,19,22-octone"),
])
def test_a_vowel_initial_multiplier_elides_the_parent_e(opsin_gate, smiles, name):
    from orthonym.rules.carbohydrate_class import no_pin_carbohydrate
    if no_pin_carbohydrate(smiles):     # an octitol or an 8-C-ethenyl octitol: the name is kept at best-effort, below the PIN
        # CHANGED ASSERTED VALUE (2026-12-17, lane sugar): a carbohydrate derivative carries no PIN label (
        # INTRODUCTION; internal notes independent check:
        # no sugar ring with a hydroxy group and no alditol/aldonic chain of four or more carbons among the book's PIN
        # examples; mutation: the old value holds without rules/carbohydrate_class in the namer)
        assert _tiered_namer("pin", "pin").name_tiered(smiles)["tier"] == "abstain"
        row = _tiered_namer("pin", "best-effort").name_tiered(smiles)
        assert (row["name"], row["tier"]) == (name, "systematic_verified"), row
        return
    for tier in ("pin", "best-effort"):
        row = _tiered_namer("pin", tier).name_tiered(smiles)
        whole = row["name"].endswith(name[3:]) if name.startswith("...") else row["name"] == name
        assert whole and (row["tier"], row["is_pin"]) == ("pin_verified", True), (tier, row["name"])


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [
    # a 'carb...' suffix after a vowel-initial multiplier (named below the PIN on both sides)
    ("N#CC1(C#N)C2(C#N)CC3(C#N)CC1(C#N)CC(C#N)(C#N)C3(C#N)2", "tricyclo[3.3.1.0^2,7]nonan-1,2,3,3,5,6,6,7-octacarbonitrile"),
])
def test_a_carb_suffix_after_a_vowel_initial_multiplier(opsin_gate, smiles, name):
    row = _tiered_namer("pin", "best-effort").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (name, "systematic_verified")


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [
    ("OCC(O)CO", "propane-1,2,3-triol"),
    ("OC1C(O)C(O)C(O)C(O)C1O", "cyclohexane-1,2,3,4,5,6-hexol"),
    ("CC(=O)CC(C)=O", "pentane-2,4-dione"),
    # the ring writer already tested the complete suffix
    ("Oc1c(O)c(O)c2cc3c(O)c(O)c(O)c(O)c3cc2c1O", "anthracen-1,2,3,4,5,6,7,8-octol"),
    ("N#Cc1c(C#N)c(C#N)c2cc3c(C#N)c(C#N)c(C#N)c(C#N)c3cc2c1C#N", "anthracen-1,2,3,4,5,6,7,8-octacarbonitrile"),
])
def test_names_that_were_right_are_unchanged(opsin_gate, smiles, name):
    for tier in ("pin", "best-effort"):
        assert _tiered_namer("pin", tier).name_tiered(smiles)["name"] == name, tier


def test_the_complete_suffix_decides():
    assert elides_terminal_e("ol") and elides_terminal_e("octol") and elides_terminal_e("undecone")
    assert elides_terminal_e("octacarbonitrile")
    assert not (elides_terminal_e("diol") or elides_terminal_e("hexol") or elides_terminal_e("carbonitrile"))
    # a free valence: the 'e' goes "when followed immediately by the letter 'y'" (the Blue Book)
    assert elides_terminal_e("yl") and not (elides_terminal_e("octayl") or elides_terminal_e("diyl"))
    assert not (elides_terminal_e("octaylium") or elides_terminal_e("octaylylidene") or elides_terminal_e("undecaylidyne"))
    assert format_suffix_with_locants("oct", "an", "thioic acid", [1, 8], "octakis") == "octan-1,8-octakis(thioic acid)"
    assert format_suffix_with_locants("cyclobut", "an", "ol", [1, 1, 2, 2, 3, 3, 4, 4], "octa") == \
        "cyclobutan-1,1,2,2,3,3,4,4-octol"
    assert format_suffix_with_locants("prop", "an", "ol", [1, 2], "di") == "propane-1,2-diol"


@pytest.mark.parametrize("name", [
    "cyclobutane-1,1,2,2,3,3,4,4-octol", "dec-9-ene-1,2,3,4,5,6,7,8-octol",
    "bicyclo[3.3.2]decane-2,3,4,6,7,8,9,10-octone", "naphthalene-1,2,3,4,5,6,7,8-octacarbonitrile",
    "1,4,7,10,13,16,19,22,25,28,31-undecaazacyclotritriacontane-2,5,8,11,14,17,20,23,26,29,32-undecone",
    "octahydrodipyrrolo[1,2-a:1',2'-g][1,4,7,10,13,16,19,22]octaazacyclotetracosine-5,8,11,14,17,20,23,28(28aH)-octone",
    "octadecane-1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18-octadecol", "octane-1,8-octakis(thioic acid)",
    "5α-cholestane-1α,2β,3β,4β,5,6α,7β,8-octol", "cyclooctane-1,2,3,4,5,6,7,8-octatellurol",
    "octane-1,1,2,3,4,5,6,8-octahydrazide", "cyclooctane-1,2,3,4,5,6,7,8-octasulfinamide",
    # the one printed name of this shape keeps the 'e' (the Blue Book, an example of chirality centres); the rule
    # sentence at names the case, so the check fails it on purpose (a book inconsistency, PLAN-eel)
    "(2r,4r,6r,8r)-2,4,6,8-tetranonyl-1,3,5,7(1,3)-tetrabenzenacyclooctaphane-1^4,1^6,3^4,3^6,5^4,5^6,7^4,7^6-octol",
])
def test_a_kept_e_is_not_the_pin(name):
    assert parent_e_elision_check(Chem.MolFromSmiles("C"), name) is not None


@pytest.mark.parametrize("name", [
    "cyclobutan-1,1,2,2,3,3,4,4-octol", "propane-1,2-diol", "cyclohexane-1,2,3,4,5,6-hexol", "pentane-2,4-dione",
    "naphthalen-1,2,3,4,5,6,7,8-octacarbonitrile", "propan-2-ol",
    # a prefix after an 'ylidene', and a conjunctive name, are not a parent and its suffix
    "5-ethylidene-1,2,3,4,6,7,8,9-octamethylcyclononane", "naphthalene-1,2,3,4,5,6,7,8-octaacetic acid",
    "icosan-1-ol", "octadecane", "cyclobutane-1,1,2,2,3,3,4,4-octayl", "hexane-1,1,2,2,3,3,4,4,5,5,6,6-dodecol",
    "cyclobutane-1,1,2,2,3,3,4,4-octaylium", "1,2,3,4,5,6,7,8-octahydronaphthalene",
])
def test_other_spellings_pass(name):
    assert parent_e_elision_check(Chem.MolFromSmiles("C"), name) is None
