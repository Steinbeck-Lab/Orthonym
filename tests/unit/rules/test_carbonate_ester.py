"""An ester of carbonic acid whose senior class is the ester gets its functional class name ('dimethyl carbonate').

Heading "General methodology" (the Blue Book): "All preferred IUPAC names for esters are named by functional class
nomenclature"; carbonic acid is a functional parent (heading "Carbonic acid", "Substitution of formic acid is
not recommended for generation of these names"; 'carbonic acid (PIN)'); a printed ester: '*O*-ethyl
18*O*-methyl (18O2)carbonate (PIN)'. The organyl groups are separate words in alphanumerical order before
'carbonate'.
"""
import pytest
from rdkit import Chem

from orthonym.cli import _tiered_namer
from orthonym.rules.carbonic_ester import carbonate_unit, name_carbonate_diester

pytestmark = pytest.mark.unit

# SMILES -> the functional class name (each read back by OPSIN 2.9.0 to the input's InChIKey)
ESTERS = {
    "COC(=O)OC": "dimethyl carbonate",
    "CCOC(=O)Oc1ccccc1": "ethyl phenyl carbonate",
    "COC(=O)OCCO": "2-hydroxyethyl methyl carbonate",
    "CC(C)(C)OC(=O)Oc1c(C)cccc1C": "tert-butyl 2,6-dimethylphenyl carbonate",
    "COCCOC(=O)OCCOC": "bis(2-methoxyethyl) carbonate",
    "COC(=O)OC=C": "ethenyl methyl carbonate",
    "COC(=O)OCC1CCC(=O)O1": "methyl (5-oxooxolan-2-yl)methyl carbonate",
    "COC(=O)Oc1ccc(cc1)[N+](=O)[O-]": "methyl 4-nitrophenyl carbonate",
    # two identical substituted owners: 'bis' (the name string alone reads '3-formyl-4-nitrophenyl' as unsubstituted)
    "O=Cc1cc(OC(=O)Oc2ccc([N+](=O)[O-])c(C=O)c2)ccc1[N+](=O)[O-]": "bis(3-formyl-4-nitrophenyl) carbonate",
    "CC(C)OC(=O)OC(C)C": "di(propan-2-yl) carbonate",
}


@pytest.mark.parametrize("smiles, name", ESTERS.items())
def test_the_rule_spells_the_ester(smiles, name):
    mol = Chem.MolFromSmiles(smiles)
    carbon, o1, _c1, o2, _c2 = carbonate_unit(mol)
    assert name_carbonate_diester(mol, carbon, o1, o2) == name


def test_one_carbonate_carbon_only():
    assert carbonate_unit(Chem.MolFromSmiles("COC(=O)OCCOC(=O)OC")) is None      # a polycarbonate
    assert carbonate_unit(Chem.MolFromSmiles("O=C1OCCO1")) is None               # a cyclic carbonate
    assert carbonate_unit(Chem.MolFromSmiles("CCOC(=O)O")) is None               # a hydrogen carbonate


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", ESTERS.items())
def test_the_ester_name_is_the_pin(opsin_gate, smiles, name):
    row = _tiered_namer("pin", "pin").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (name, "pin_verified")


# named today by other entries, unchanged: a cyclic carbonate, a chloroformate, a carbamate
OTHER_PINS = {
    "O=C1OCCO1": "1,3-dioxolan-2-one",
    "COC(=O)Cl": "methyl carbonochloridate",
    "COC(=O)N": "methyl carbamate",
}


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", OTHER_PINS.items())
def test_other_carbonic_derivatives_keep_their_pin(opsin_gate, smiles, name):
    row = _tiered_namer("pin", "pin").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (name, "pin_verified")


# left alone in this phase (no PIN today): a senior or same-class group beside the carbonate (a sulfonate ester, a
# carbamate, a carboxylic acid, a thiocarbamate O-ester, a borinate), a thioacyl owner (an anhydride), a stereo layer,
# an isotope label, a second part, an ion, a polycarbonate, a dicarbonate
LEFT_ALONE = ["CCOC(=O)OC(C)OS(C)(=O)=O", "CCOC(=O)OCCNC(=O)OC", "COC(=O)OC(C1=CC=CC=C1)C(=O)O",
              "CCOC(=O)OCCOC(=S)N(C)C", "CCB(CC)OCCOC(=O)OC", "CCOC(=O)OC(=S)N(C)C", "CC[C@H](C)OC(=O)OC",
              "[2H]C([2H])([2H])OC(=O)OC([2H])([2H])[2H]", "Nc1ccc(OC(=O)Oc2ccc(N)cc2)cc1.Cl",
              "COC(=O)OCC[N+](C)(C)C", "COC(=O)OCCOC(=O)OC", "COC(=O)OC(=O)OC",
              # a polyol with a second anion (method (2) names are no PIN): a nitrite, a silicate; an
              # N-substituted imidic ester (class 7a, senior)
              "COC(=O)OCCON=O", "COC(=O)Oc1ccc(ON=O)cc1", "COC(=O)OCCO[Si](OC)(OC)OC", "COC(=O)OCCOC(C)=NC"]


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles", LEFT_ALONE)
def test_shapes_left_to_later_phases_get_no_pin(opsin_gate, smiles):
    row = _tiered_namer("pin", "pin").name_tiered(smiles)
    assert row["tier"] != "pin_verified", row


# the oxoacid floor still stops a formic-acid spelling of a carbonate the handler leaves alone (its exemption covers
# the handler's own name only): "Substitution of formic acid is not recommended"
NOT_FORMATES = ["COC(=O)OC(C)=O", "COC(=O)OC(=O)OC", "COC(=O)OCCOC(=O)OC", "CCOC(=O)OC(C)OS(C)(=O)=O",
                "CCOC(=O)OCCNC(=O)OC"]


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles", NOT_FORMATES)
def test_no_formic_acid_spelling_at_best_effort(opsin_gate, smiles):
    name = _tiered_namer("pin", "best-effort").name_tiered(smiles)["name"] or ""
    assert "methanoate" not in name and "methanoic" not in name, name
