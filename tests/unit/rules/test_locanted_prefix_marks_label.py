""""Parentheses are placed also around prefixes denoting simple substituent groups qualified by locants"
(the Blue Book; '(pyridin-2-yl)oxy (preferred prefix)',:27641; '(propan-2-yl)cyanamide (PIN)',:33535). A
locanted '-yl' / '-ylidene' prefix joined bare to the next part is no PIN (validation/spelling/checks_marks.py).
"""
import pytest

from orthonym.validation.spelling.checks_marks import locanted_simple_prefix_enclosure_check

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("name", [
    "(1,3-thiazol-2-ylamino)acetic acid",
    "1-[2-(prop-2-en-1-ylamino)phenyl]ethan-1-one",
    "N'-propan-2-ylbenzohydrazide",
    "cyclopenta-2,4-dien-1-ylidenemethanone",
    "N-propan-2-yl-N'-phenylurea",
    "2-oxo-2-(propan-2-yloxy)ethyl acetate",
    "methyl butan-2-ylphosphonate",
    "3-hexadec-2-en-1-yloxolane-2,5-dione",
])
def test_a_bare_locanted_prefix_is_flagged(name):
    failure = locanted_simple_prefix_enclosure_check(None, name)
    assert failure is not None and failure.rule == "P-16.5.1.3", name


@pytest.mark.parametrize("name", [
    "[(1,3-thiazol-2-yl)amino]acetic acid",
    "N'-(propan-2-yl)benzohydrazide",
    "(cyclopenta-2,4-dien-1-ylidene)methanone",
    "propan-2-yl thiocyanate",                           #:32033, an ester word
    "naphthalen-3-yl-1(2H)-ylidene",                     #:17612, a composite free valence
    "1-methylpyridin-1-ium",
    "cyclohexylamino",                                   # no locant
    "2-[di(butan-2-yl)amino]butan-2-ol",                 #:28170
    "3-(1-yloethyl)cyclopentyl",                         #:40833, a radical '-ylo' prefix
])
def test_other_names_pass(name):
    assert locanted_simple_prefix_enclosure_check(None, name) is None, name


@pytest.mark.parametrize("smiles,name", [
    ("C=CCN(CC=C)CP", "N-(phosphanylmethyl)-N-(prop-2-en-1-yl)prop-2-en-1-amine"),     # a compound N-prefix enclosed
    ("CC(C)NCCCOC1=CC=CC=C1", "3-phenoxy-N-(propan-2-yl)propan-1-amine"),
    ("OC(=O)CNc1nccs1", "[(1,3-thiazol-2-yl)amino]acetic acid"),
    ("CCC(C)P(=O)([O-])[O-]", "(butan-2-yl)phosphonate"),                                 # the phosphonate stem
])
def test_the_producers_enclose_the_prefix(smiles, name):
    from tests.support.pin_tiers import name_breadth
    assert name_breadth(smiles)["name"] == name
