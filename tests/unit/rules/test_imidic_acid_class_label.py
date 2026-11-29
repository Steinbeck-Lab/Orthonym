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


def test_an_adduct_part_with_the_imidic_acid_as_a_prefix_is_flagged():
    from orthonym.validation.spelling.checks_parent import adduct_imidic_acid_prefix_check
    mol = Chem.MolFromSmiles("C=CC(O)=NC(C)(C)CC(C)=O.CC(=O)O")
    assert adduct_imidic_acid_prefix_check(
        mol, "acetic acid\u20144-[(1-hydroxyprop-2-en-1-ylidene)amino]-4-methylpentan-2-one (1/1)") is not None
    assert adduct_imidic_acid_prefix_check(
        mol, "acetic acid\u2014N-(2-methyl-4-oxopentan-2-yl)prop-2-enimidic acid (1/1)") is None
    mol2 = Chem.MolFromSmiles("NCC(O)=NC(Cc1ccccc1)C(O)=N.CC(=O)O")
    assert adduct_imidic_acid_prefix_check(
        mol2, "acetic acid\u20142-[(2-amino-1-hydroxyethylidene)amino]-3-phenylpropanimidic acid (1/1)") is None
    mol3 = Chem.MolFromSmiles("C=CC(O)=NC(C)(CC)S(=O)(=O)O.C=CC(=O)O")
    assert adduct_imidic_acid_prefix_check(
        mol3, "prop-2-enoic acid\u20142-[(1-hydroxyprop-2-en-1-ylidene)amino]butane-2-sulfonic acid (1/1)") is not None
    mol4 = Chem.MolFromSmiles("C=CC(O)=NCN(C)C.C=CC(O)=N")
    assert adduct_imidic_acid_prefix_check(
        mol4, "prop-2-enimidic acid\u2014[(1-hydroxyprop-2-en-1-ylidene)amino]-N,N-dimethylmethanamine (1/1)") is not None
    mol5 = Chem.MolFromSmiles("CC(O)=NC(Cc1ccccc1)C(=O)O.C1CCC(CC1)NC1CCCCC1")
    assert adduct_imidic_acid_prefix_check(
        mol5, "(2S)-2-[(1-hydroxyethylidene)amino]-3-phenylpropanoic acid\u2014N-cyclohexylcyclohexanamine (1/1)") is None
    mol6 = Chem.MolFromSmiles("OC(=NCC(=O)O)c1ccccc1O.OCCNCCO")
    assert adduct_imidic_acid_prefix_check(
        mol6, "{[hydroxy(2-hydroxyphenyl)methylidene]amino}acetic acid\u20142,2'-azanediyldi(ethan-1-ol) (1/1)") is None


@pytest.mark.parametrize("smiles,name", [
    ("C=CC(O)=NC(C)(C)CS(=O)(=O)O", "2-[(1-hydroxyprop-2-en-1-ylidene)amino]-2-methylpropane-1-sulfonic acid"),
    ("CC(O)=NCCC(O)=NN", "3-[(1-hydroxyethylidene)amino]propanehydrazonic acid"),
    ("CC(O)=NCCS(=O)(=N)O.CC(=O)O", "acetic acid\u20142-[(1-hydroxyethylidene)amino]ethane-1-sulfonimidic acid (1/1)"),
])
def test_an_imidic_prefix_on_a_junior_acid_is_flagged(smiles, name):
    from orthonym.validation.spelling.checks_parent import adduct_imidic_acid_prefix_check
    assert adduct_imidic_acid_prefix_check(Chem.MolFromSmiles(smiles), name) is not None, name
