"""Imidic and hydrazonic acids are 'suffix' acids ("7a 'Suffix' acids... each followed in turn by the corresponding
peroxy, imidic, and hydrazonic acids", the Blue Book; 'propanimidic acid (PIN)',:17574), senior to amides,
ketones, alcohols, thiols and amines. A name that cites an acyclic C(=N)-OH or C(=N)-SH group by prefixes on a junior
parent is no PIN (validation/spelling/checks_parent.py).
"""
import pytest
from rdkit import Chem

from orthonym.validation.spelling.checks_parent import principal_class_check

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("smiles,name", [
    ("Cc1ccc(C(S)=Nc2ccc(Br)cc2)cc1", "[(4-bromophenyl)imino](4-methylphenyl)methanethiol"),
    ("COc1ccccc1N=C(C)S", "1-[(2-methoxyphenyl)imino]ethane-1-thiol"),
    ("CN(C)N=C(S)C(F)(F)F", "1-(dimethylhydrazinylidene)-2,2,2-trifluoroethane-1-thiol"),
    ("C=CC(O)=NC(C)(C)CC(C)=O", "4-[(1-hydroxyprop-2-en-1-ylidene)amino]-4-methylpentan-2-one"),
    ("CC(O)=NN=CC", "(ethylidene)(1-hydroxyethylidene)hydrazine"),           # a name with no suffix
    ("N=C(S)n1cccn1", "imino(1H-pyrazol-1-yl)methanethiol"),
])
def test_an_imidic_acid_on_a_junior_parent_is_flagged(smiles, name):
    failure = principal_class_check(Chem.MolFromSmiles(smiles), name)
    assert failure is not None and failure.rule == "P-41", name


@pytest.mark.parametrize("smiles,name", [
    ("COc1ccccc1N=C(C)S", "N-(2-methoxyphenyl)ethanimidothioic acid"),
    ("CCC(=N)O", "propanimidic acid"),                                       #:17574
    ("Oc1ccccn1", "pyridin-2-ol"),                                           # a ring C(OH)=N
    ("CC(=N)OC", "methyl ethanimidate"),                                     # no OH on the carbon
    ("CC(N)=NO", "N'-hydroxyethanimidamide"),                                # an amidoxime
    ("CC(=NN=C(C)C(=O)O)O", "2-[(1-hydroxyethylidene)hydrazinylidene]propanoic acid"),   # the carboxylic acid is the suffix
    ("OC(=O)CC(O)=N", "3-hydroxy-3-iminopropanoic acid"),                    # equal rank: not judged here
])
def test_other_names_pass(smiles, name):
    assert principal_class_check(Chem.MolFromSmiles(smiles), name) is None, name
