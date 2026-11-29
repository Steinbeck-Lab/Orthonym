"""If any locant is essential all are cited (the Blue Book); the PINs of N-substituted aldimines cite the carbon
locant ('N,1-bis(4-chlorophenyl)methanimine (PIN)',:26524; '(1E)-1-[...]-N-[...]methanimine (PIN)',:50452), while a
carbon with two prefixes has none ('(Z)-N-hydroxy(4-chlorophenyl)(phenyl)methanimine (PIN)',:47666)
(validation/spelling/checks_methanimine_locant.py).
"""
import pytest
from rdkit import Chem

from orthonym.validation.spelling.checks_methanimine_locant import methanimine_locant_check

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("smiles,name", [
    ("CCN=Cc1ccco1", "N-ethyl(furan-2-yl)methanimine"),
    ("Cc1cccc(/C=N/Cc2ccccc2)n1", "(E)-N-benzyl(6-methylpyridin-2-yl)methanimine"),
    ("Clc1ccc(N=Cc2ccccc2)cc1", "N-(4-chlorophenyl)(phenyl)methanimine"),
    ("CN=Cc1ccc(-c2ccccc2)cc1", "([1,1'-biphenyl]-4-yl)-N-methylmethanimine"),
    ("C[N+]([O-])=Cc1ccccc1", "N-methyl(phenyl)methanimine N-oxide"),
])
def test_an_unlocanted_carbon_prefix_is_flagged(smiles, name):
    failure = methanimine_locant_check(Chem.MolFromSmiles(smiles), name)
    assert failure is not None and failure.rule == "P-14.3.3", name


@pytest.mark.parametrize("smiles,name", [
    ("CCN=Cc1ccco1", "N-ethyl-1-(furan-2-yl)methanimine"),
    ("Clc1ccc(N=Cc2ccc(Cl)cc2)cc1", "N,1-bis(4-chlorophenyl)methanimine"),                         #:26524
    ("O/N=C(\\c1ccccc1)c1ccc(Cl)cc1", "(Z)-N-hydroxy(4-chlorophenyl)(phenyl)methanimine"),     #:47666
    ("CC(=O)N=C(c1ccccc1)c1ccccc1", "N-acetyl(diphenyl)methanimine"),                          # a filled carbon
    ("CN(C)Cc1ccncc1", "N,N-dimethyl(pyridin-4-yl)methanamine"),                               # an amine
])
def test_other_names_pass(smiles, name):
    assert methanimine_locant_check(Chem.MolFromSmiles(smiles), name) is None, name
