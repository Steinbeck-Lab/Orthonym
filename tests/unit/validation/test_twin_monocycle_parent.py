"""Two identical single rings other than benzene (validation/spelling/checks_twin_monocycle_parent.py).

The book's criteria related to number and location of substituent groups (the Blue Book): the parent is the ring
"that has the maximum number of substituents cited as prefixes" (the Blue Book), then the one "that has the lower
locant or set of locants for substituents cited as prefixes" (the Blue Book). Each ring is numbered as its own
parent: the senior heteroatom first (furan O1, morpholine O1), then the prefixes.

Before this check only two benzene rings were read, so a name on the other furan, thiophene, pyridine, 1,3-dioxolane or
cyclohexane passed every check: '2-nitro-5-[(3-nitrothiophen-2-yl)sulfanyl]thiophene' (locant set {2,5}, the other
thiophene {2,3}) was labelled a PIN, and a PIN-tier re-run name such as '4-methyl-2-[...(3-methylfuran-2-yl)but-1-en-
1-yl]furan' could be certified. A tie on both criteria is left to the book's later criteria, which this check does not
judge (ABSTAIN)."""
import pytest
from rdkit import Chem

from orthonym.validation.spelling.checks_twin_monocycle_parent import twin_monocycle_parent_check as check

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("smiles, name, rule", [
    ("C/C(=C/c1cc(C)co1)CCc1occc1C", "4-methyl-2-[(1Z)-2-methyl-4-(3-methylfuran-2-yl)but-1-en-1-yl]furan", "P-45.2.2"),
    ("c1ccoc1CCc1ccoc1", "3-[2-(furan-2-yl)ethyl]furan", "P-45.2.2"),
    ("C1=CSC(=C1[N+](=O)[O-])SC2=CC=C(S2)[N+](=O)[O-]", "2-nitro-5-[(3-nitrothiophen-2-yl)sulfanyl]thiophene",
     "P-45.2.2"),
    ("CC1CCC(CCC2CCCCC2)CC1", "[2-(4-methylcyclohexyl)ethyl]cyclohexane", "P-45.2.1"),
    ("c1cc(C)ncc1CCc1cnccc1", "3-[2-(6-methylpyridin-3-yl)ethyl]pyridine", "P-45.2.1"),
    # ring names written with locants
    ("CC1(OCCO1)CCCCCCCCCCC2OCCO2", "2-[10-(2-methyl-1,3-dioxolan-2-yl)decyl]-1,3-dioxolane", "P-45.2.1"),
    ("CC1CCOC(CCC2(C)OCCCO2)O1", "4-methyl-2-[2-(2-methyl-1,3-dioxan-2-yl)ethyl]-1,3-dioxane", "P-45.2.2"),
    # locant 1 to the senior heteroatom (O of morpholine), then the lowest set (the Blue Book)
    ("CC1CN(CCN2CCOCC2C)CCO1", "3-methyl-4-[2-(2-methylmorpholin-4-yl)ethyl]morpholine", "P-45.2.2"),
])
def test_the_other_ring_is_the_parent(smiles, name, rule):
    verdict = check(Chem.MolFromSmiles(smiles), name)
    assert getattr(verdict, "rule", None) == rule, verdict


@pytest.mark.parametrize("smiles, name", [
    ("C/C(=C/c1cc(C)co1)CCc1occc1C", "3-methyl-2-[(3Z)-3-methyl-4-(4-methylfuran-2-yl)but-3-en-1-yl]furan"),
    ("c1ccoc1CCc1ccoc1", "2-[2-(furan-3-yl)ethyl]furan"),
    ("C1=CSC(=C1[N+](=O)[O-])SC2=CC=C(S2)[N+](=O)[O-]", "3-nitro-2-[(5-nitrothiophen-2-yl)sulfanyl]thiophene"),
    ("CC1CCC(CCC2CCCCC2)CC1", "1-(2-cyclohexylethyl)-4-methylcyclohexane"),
    ("c1cc(C)ncc1CCc1cnccc1", "2-methyl-5-[2-(pyridin-3-yl)ethyl]pyridine"),
    ("CC1(OCCO1)CCCCCCCCCCC2OCCO2", "2-methyl-2-[10-(1,3-dioxolan-2-yl)decyl]-1,3-dioxolane"),
    ("CC1CN(CCN2CCOCC2C)CCO1", "2-methyl-4-[2-(3-methylmorpholin-4-yl)ethyl]morpholine"),
])
def test_the_ring_the_criteria_choose_passes(smiles, name):
    assert check(Chem.MolFromSmiles(smiles), name) == "pass"


def test_a_tie_on_both_criteria_is_not_judged():
    # each oxirane carries two prefixes at {2,3}: the later criteria of the book decide
    assert check(Chem.MolFromSmiles("O1C(CC=CCCCC=C)C1CC=CCC2OC2CCCCC"),
                 "2-(octa-2,7-dien-1-yl)-3-[4-(3-pentyloxiran-2-yl)but-2-en-1-yl]oxirane") == "abstain"


@pytest.mark.parametrize("smiles, name", [
    # the two rings are equivalent: either gives the same name
    ("Cc1ccsc1C(=CCCBr)c1sccc1C", "2-[4-bromo-1-(3-methylthiophen-2-yl)but-1-en-1-yl]-3-methylthiophene"),
    ("C1CCCCC1CCC1CCCCC1", "(2-cyclohexylethyl)cyclohexane"),
    # two benzene rings are read by checks_twin_ring_parent
    ("Cc1ccccc1CCc1ccccc1", "1-methyl-2-(2-phenylethyl)benzene"),
    # a ring atom with a nonstandard bonding number makes its ring senior first (the Blue Book)
    ("CS1(C)CCCC(CCC2CC(C)C(C)SC2C)C1", "1,1-dimethyl-3-[2-(2,5,6-trimethylthian-3-yl)ethyl]-1λ4-thiane"),
    # a suffix group decides the parent
    ("OC(=O)c1ccoc1CCc1ccoc1", "2-[2-(furan-3-yl)ethyl]furan-3-carboxylic acid"),
])
def test_other_shapes_are_not_read(smiles, name):
    assert check(Chem.MolFromSmiles(smiles), name) is None


@pytest.mark.opsin_gate
def test_the_twin_thiophene_name_is_no_longer_a_pin():
    from orthonym.cli import _tiered_namer
    smiles = "C1=CSC(=C1[N+](=O)[O-])SC2=CC=C(S2)[N+](=O)[O-]"
    assert _tiered_namer("pin", "pin").name_tiered(smiles)["tier"] != "pin_verified"
    row = _tiered_namer("pin", "best-effort").name_tiered(smiles)
    assert (row["name"], row["tier"]) == ("2-nitro-5-[(3-nitrothiophen-2-yl)sulfanyl]thiophene", "systematic_verified")
