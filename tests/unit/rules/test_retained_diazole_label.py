"""Pyrazole, imidazole, pyrazolidine and imidazolidine are retained names used in PINs ('the PIN is 1H-pyrazole',
the Blue Book; ':8131', ':8198', ':8207'); their other isomers keep the retained name with their indicated
hydrogen. A Hantzsch-Widman name for these rings is no PIN (validation/spelling/checks_retained_diazole.py).
"""
import pytest
from rdkit import Chem

from orthonym.validation.spelling.checks_retained_diazole import retained_diazole_check

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("smiles,name", [
    ("C1C=NN=C1", "4H-1,2-diazole"),
    ("C1N=CC=N1", "2H-1,3-diazole"),
    ("OC(=O)C1=NN=CC1", "4H-1,2-diazole-3-carboxylic acid"),
    ("CC1(C)CCN=N1", "3,3-dimethyl-4,5-dihydro-3H-1,2-diazole"),
    ("CC1=NN=C(C)C1c1ccccc1", "(3,5-dimethyl-4H-1,2-diazol-4-yl)benzene"),
    ("C[n+]1ccn(C)c1", "1,3-dimethyl-1H-1,3-diazol-3-ium"),
    ("C1CNNC1", "1,2-diazolidine"),
    ("O=C(C1=NNCC1SC1CNN=C1C(=O)c1ccccc1)c1ccccc1", "1,7-diphenyl-4-thia-3(3,4)-pyrazola-5(4,3)-[1,2]diazolaheptaphane-2,6-dione"),
])
def test_a_hantzsch_widman_diazole_name_is_flagged(smiles, name):
    failure = retained_diazole_check(Chem.MolFromSmiles(smiles), name)
    assert failure is not None and failure.rule == "P-22.2.1", name


@pytest.mark.parametrize("smiles,name", [
    ("C1C=NN=C1", "4H-pyrazole"),
    ("c1cn[nH]c1", "1H-pyrazole"),
    ("c1nnco1", "1,3,4-oxadiazole"),
    ("c1nncs1", "1,3,4-thiadiazole"),
    ("c1cn[nH]n1", "2H-1,2,3-triazole"),
    ("c1ccc2[nH]cnc2c1", "1H-benzimidazole"),
])
def test_other_names_pass(smiles, name):
    assert retained_diazole_check(Chem.MolFromSmiles(smiles), name) is None, name
