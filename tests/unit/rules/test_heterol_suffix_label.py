"""Heterols are hydroxy compounds "named using the suffix 'ol'"... "Names formed using a suffix are preferred to those
formed by means of the prefix 'hydroxy'" (the Blue Book; 'piperidin-1-ol (PIN)',:27238; '(methylamino)
silanetriol (PIN)',:38186), and hydroxy compounds are senior to amines and imines (:18190-18193). A name that cites
an OH on a ring nitrogen or on silicon as 'hydroxy' under an amine or imine suffix is no PIN
(validation/spelling/checks_parent.py).
"""
import pytest
from rdkit import Chem

from orthonym.validation.spelling.checks_parent import principal_class_check

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("smiles,name", [
    ("C1=CN(C=CC1=N)O", "1-hydroxypyridin-4(1H)-imine"),
    ("N=c1nccc(N)n1O", "3-hydroxy-2-imino-2,3-dihydropyrimidin-4-amine"),
    ("ON1C=C(C=2C=CC=CC21)CN(C)C", "(1-hydroxy-1H-indol-3-yl)-N,N-dimethylmethanamine"),
    ("C[Si](C)(CCCN)O", "3-[hydroxydi(methyl)silyl]propan-1-amine"),
])
def test_a_heterol_cited_as_hydroxy_under_an_amine_is_flagged(smiles, name):
    failure = principal_class_check(Chem.MolFromSmiles(smiles), name)
    assert failure is not None and failure.rule == "P-41", name


@pytest.mark.parametrize("smiles,name", [
    ("C1=CN(C=CC1=N)O", "4-iminopyridin-1(4H)-ol"),
    ("C[Si](C)(CCCN)O", "(3-aminopropyl)di(methyl)silanol"),
    ("ON1CCCCC1", "piperidin-1-ol"),                                         #:27238
    ("O=C1C=CC(=O)N1O", "1-hydroxy-1H-pyrrole-2,5-dione"),                   # a ketone is senior (:29597)
    ("CN(O)CCN", "N1-hydroxy-N1-methylethane-1,2-diamine"),                  # an acyclic N-OH is not read
    ("C[N+]1([O-])CCCCC1", "1-methylpiperidin-1-ium-1-olate"),
])
def test_other_names_pass(smiles, name):
    assert principal_class_check(Chem.MolFromSmiles(smiles), name) is None, name
