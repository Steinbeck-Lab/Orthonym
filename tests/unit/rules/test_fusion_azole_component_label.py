"""In preferred fusion names the oxazole and thiazole components are the Hantzsch-Widman names with their locants in
square brackets ("the locants are enclosed in square brackets in the completed fusion name", the Blue Book;
'2H-[1,2]oxazolo[5,4-c][1,3]oxazolo[3,2-a]pyridine (PIN)',:13074). A name without them is no PIN
(validation/spelling/checks_fusion_azole_component.py).
"""
import pytest
from rdkit import Chem

from orthonym.validation.spelling.checks_fusion_azole_component import fusion_azole_component_check

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("smiles,name", [
    ("C1=CN=CC2=C1OC(=O)N2", "oxazolo[4,5-c]pyridin-2(3H)-one"),
    ("C1CNCC2=C1ON=C2", "4,5,6,7-tetrahydroisoxazolo[4,5-c]pyridine"),
    ("C1CC2=C(C1)SC(=N2)N", "5,6-dihydro-4H-cyclopenta[d]thiazol-2-amine"),
    ("CN1C(=O)C2=C(S1)N=CC=C2", "2-methylisothiazolo[5,4-b]pyridin-3(2H)-one"),
    ("CC1Cn2c(nccc2=O)S1", "2-methyl-2,3-dihydro-5H-thiazolo[3,2-a]pyrimidin-5-one"),
    ("c1cc2nc3scnc3cc2nc1", "dithiazolo[4,5-b:5',4'-e]pyridine"),                     # a multiplied component
])
def test_an_unbracketed_azole_component_is_flagged(smiles, name):
    failure = fusion_azole_component_check(Chem.MolFromSmiles(smiles), name)
    assert failure is not None and failure.rule == "P-25.3.2.1.2", name


@pytest.mark.parametrize("smiles,name", [
    ("C1=CN=CC2=C1OC(=O)N2", "[1,3]oxazolo[4,5-c]pyridin-2(3H)-one"),
    ("C1CC2=C(C1)SC(=N2)N", "5,6-dihydro-4H-cyclopenta[d][1,3]thiazol-2-amine"),
    ("Nc1nccs1", "1,3-thiazol-2-amine"),
    ("c1ccc2scnc2c1", "1,3-benzothiazole"),
    ("C1=NOCO1", "1,4,2-dioxazole"),
    ("c1nnco1", "1,3,4-oxadiazole"),
    ("C1=CC=C2C(=C1)C(=O)N3C4=CC=CC=C4SC3=N2", "12H-[1,3]benzothiazolo[2,3-b]quinazolin-12-one"),
    ("c1ccc2c(c1)ccc1cc3ocnc3cc12", "[1,2]benzoxazolo[6,5-g]quinoline"),                #:13447 (name form only)
    ("c1cc2nc3scnc3cc2nc1", "di[1,3]thiazolo[4,5-b:5',4'-e]pyridine"),
])
def test_other_names_pass(smiles, name):
    assert fusion_azole_component_check(Chem.MolFromSmiles(smiles), name) is None, name
