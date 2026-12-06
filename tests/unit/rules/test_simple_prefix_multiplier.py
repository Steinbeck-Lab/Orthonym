"""A simple prefix with locants takes 'di', not 'bis' ('di(propan-2-yl)'); a catenation prefix takes 'bis' ('bis(sulfanyl)').

Heading "Parentheses (round brackets) are used to enclose multiplied components that are"
(the Blue Book): "(a) simple substituent prefixes having locants; di(propan-2-yl) (preferred prefix)";
"(b) simple substituent prefixes modified by 'ene' and 'yne' endings and that have locants; di(prop-1-en-2-yl)".
Printed: '1,4-di(propan-2-yl)cyclohexane (PIN)', 'di(naphthalen-2-yl)ethanedione (PIN)',
'1,2-di(furan-2-yl)-2-hydroxyethan-1-one (PIN)'. Heading "The prefixes 'bis', 'tris', 'tetrakis', etc.
are also used to avoid ambiguity:": "(a) before a mononuclear subset of a polynuclear acyclic structure",
'bis(sulfanyl) (preferred prefix; defines two -SH groups ... whereas disulfanyl defines the -SSH group'; "(e)
before names beginning with a multiplicative prefix 'di'", 'bis(disulfanyl) ... (not didisulfanyl)'.

The general engine, the phane writer and the ring-amide writer share ``general_engine._mult_prefix``, which chose 'bis'
by the enclosure test. The 'di' forms are closed (``assembly.simple_locanted_prefix``): a substituted prefix keeps 'bis'
whether or not its name shows locants ('dichloro-1,3,5-triazin-2-yl').
"""
import pytest

from orthonym.assembly import simple_locanted_prefix as slp
from orthonym.assembly.general_engine import _mult_prefix
from orthonym.assembly.monocycle_ring_amide import prefix_parts
from orthonym.assembly.naming_utils import CATENATION_AMBIGUOUS_PREFIXES
from orthonym.validation.spelling import checks_simple_multiplier as csm
from orthonym.validation.spelling.checks_marks import _IH_SIMPLE_COMPONENT

pytestmark = pytest.mark.unit

# (count, prefix) -> the multiplied form
DI = {
    (2, "propan-2-yl"): "di(propan-2-yl)",
    (3, "propan-2-yl"): "tri(propan-2-yl)",
    (4, "prop-2-en-1-yl"): "tetra(prop-2-en-1-yl)",
    (6, "butan-2-yl"): "hexa(butan-2-yl)",
    (2, "prop-1-en-2-yl"): "di(prop-1-en-2-yl)",
    (2, "(2S)-butan-2-yl"): "di[(2S)-butan-2-yl]",
    (2, "(1E)-prop-1-en-1-yl"): "di[(1E)-prop-1-en-1-yl]",
    (2, "buta-1,3-dien-2-yl"): "di(buta-1,3-dien-2-yl)",
    (2, "cyclohex-2-en-1-yl"): "di(cyclohex-2-en-1-yl)",
    (2, "pyridin-2-yl"): "di(pyridin-2-yl)",
    (2, "naphthalen-2-yl"): "di(naphthalen-2-yl)",
    (2, "furan-2-yl"): "di(furan-2-yl)",
    (2, "1H-pyrrol-2-yl"): "di(1H-pyrrol-2-yl)",
    (2, "1H-indol-3-yl"): "di(1H-indol-3-yl)",
    (2, "propan-2-ylidene"): "di(propan-2-ylidene)",
    (2, "pyridin-2-ylidene"): "di(pyridin-2-ylidene)",
    (2, "but-3-yn-2-yl"): "di(but-3-yn-2-yl)",
    (2, "pent-3-en-1-yn-1-yl"): "di(pent-3-en-1-yn-1-yl)",
}

# (count, prefix) -> the form that stays as it was
KEPT = {
    (2, "dichloro-1,3,5-triazin-2-yl"): "bis(dichloro-1,3,5-triazin-2-yl)",     # substituted, locants omitted
    (2, "pentamethylcyclopenta-2,4-dien-1-yl"): "bis(pentamethylcyclopenta-2,4-dien-1-yl)",
    (2, "tetrahydrofuran-2-yl"): "bis(tetrahydrofuran-2-yl)",                   # hydro
    (2, "perfluoropropan-2-yl"): "bis(perfluoropropan-2-yl)",
    (2, "3-formyl-4-nitrophenyl"): "bis(3-formyl-4-nitrophenyl)",
    (2, "6-bromo-1H-indol-3-yl"): "bis(6-bromo-1H-indol-3-yl)",
    (2, "2-methylpropyl"): "bis(2-methylpropyl)",
    (2, "disulfan-1-yl"): "bis(disulfan-1-yl)",                                 # begins with 'di'
    (2, "diazen-1-yl"): "bis(diazen-1-yl)",
    (2, "1,2-oxazol-3-yl"): "bis(1,2-oxazol-3-yl)",                             # 'a' prefixes
    (2, "1,3-benzothiazol-2-yl"): "bis(1,3-benzothiazol-2-yl)",                 # fusion
    (2, "2H-tetrazol-5-yl"): "bis(2H-tetrazol-5-yl)",
    (2, "4,5-dihydrothiophen-2-yl"): "bis(4,5-dihydrothiophen-2-yl)",           # hydro, printed
    (2, "λ4-sulfanyl"): "bis(λ4-sulfanyl)",                                     # printed
    (2, "hydrazinesulfonyl"): "bis(hydrazinesulfonyl)",                         # acyl, not read here
    (2, "bicyclo[2.2.1]heptan-2-yl"): "bis(bicyclo[2.2.1]heptan-2-yl)",
    (2, "pyridin-1-ium-2-yl"): "bis(pyridin-1-ium-2-yl)",                       # an ion
    (2, "dimethylamino"): "bis(dimethylamino)",
    (2, "tert-butyl"): "di-tert-butyl",
    (2, "methyl"): "dimethyl",
    (2, "cyclohexyl"): "dicyclohexyl",
    (2, "pyridin-2-ylmethyl"): "bis(pyridin-2-ylmethyl)",       # not a closed form: unchanged by this lane (the
    (2, "propan-2-yloxy"): "bis(propan-2-yloxy)",               # book prints neither multiplied form)
    (2, "phosphanylidene"): "diphosphanylidene",                                # not in the catenation set
}

# a catenation prefix (clauses a and e of the ambiguity rule)
BIS = {
    (2, "sulfanyl"): "bis(sulfanyl)",
    (3, "sulfanyl"): "tris(sulfanyl)",
    (2, "sulfanylidene"): "bis(sulfanylidene)",
    (2, "disulfanyl"): "bis(disulfanyl)",
    (2, "diazenyl"): "bis(diazenyl)",
    (2, "selanyl"): "bis(selanyl)",
    (2, "phosphanyl"): "bis(phosphanyl)",
}


@pytest.mark.parametrize("key, form", list(DI.items()) + list(KEPT.items()) + list(BIS.items()))
def test_the_multiplier_of_the_shared_prefix_writer(key, form):
    assert _mult_prefix(*key) == form


def test_a_count_beyond_the_table_has_no_multiplier():
    assert _mult_prefix(11, "propan-2-yl") is None
    assert _mult_prefix(11, "sulfanyl") is None


def test_the_ring_amide_writer_takes_di_through_the_shared_writer():
    # monocycle_ring_amide.prefix_parts has no corpus row with two identical simple prefixes; direct call only
    assert prefix_parts({"propan-2-yl": [3, 6]}, [], False) == ["3,6-di(propan-2-yl)"]
    assert prefix_parts({"sulfanyl": [3, 4]}, [], False) == ["3,4-bis(sulfanyl)"]


FAILS = {
    "2,4-bis(propan-2-yl)spiro[5.5]undeca-1,4,8-trien-3-one": "P-16.3.4",
    "2,6-bis[(2S)-butan-2-yl]phenol": "P-16.3.4",
    "2^6,8^6-bis(pyridin-2-yl)-3,7-dioxa-1,9(2),2(2,4),8(4,2)-tetrapyridinanonaphane": "P-16.3.4",
    "1^2,7^2-bis(prop-2-en-1-yl)-2,6-dioxa-1,7(1),3,5(1,4)-tetrabenzenaheptaphan-4-one": "P-16.3.4",
    "2,4-disulfanylspiro[5.5]undeca-1,4,8-trien-3-one": "P-16.3.6",
    "2,4-didisulfanylspiro[5.5]undeca-1,4,8-trien-3-one": "P-16.3.6",
    "1,3-diphenyl-1,3-disulfanylidenepropan-2-one": "P-16.3.6",
}
PASSES = [
    "2,4-di(propan-2-yl)spiro[5.5]undeca-1,4,8-trien-3-one",
    "1,4-di(propan-2-yl)cyclohexane",                         # printed PIN
    "N,N-bis(2-chloroethyl)aniline",
    "N,N'-bis(dichloro-1,3,5-triazin-2-yl)urea",
    "1,1'-oxybis(propane)",
    "2,4-bis(sulfanyl)spiro[5.5]undeca-1,4,8-trien-3-one",
    "5,7-bis(sulfanylidene)-5,7-dihydro-1H,3H-thieno[3,4-f][2]benzofuran-1,3-dione",   # printed PIN
    "2-disulfanylpropane",                                     # one -SSH group
    "1,3-dithiolane-2-thione",
    "1,3-dioxolane",
    "2,4-diphosphanylidenespiro[5.5]undecane",                 # 'phosphanylidene', not 'phosphanyl' + 'idene'
]


@pytest.mark.parametrize("name, rule", FAILS.items())
def test_the_checks_fail_the_old_spellings(name, rule):
    got = [f for f in (csm.simple_prefix_derived_multiplier_check(None, name),
                       csm.catenation_prefix_multiplier_check(None, name)) if f]
    assert [f.rule for f in got] == [rule]


@pytest.mark.parametrize("name", PASSES)
def test_the_checks_pass_the_right_spellings(name):
    assert csm.simple_prefix_derived_multiplier_check(None, name) is None
    assert csm.catenation_prefix_multiplier_check(None, name) is None


def test_the_check_holds_the_same_lists_as_the_producer():
    assert csm._CARBON_STEMS == slp.CARBON_STEMS
    assert csm._RETAINED_RINGS == slp.RETAINED_RINGS
    assert csm._HYDROCARBON.pattern == slp._HYDROCARBON.pattern
    assert csm._RING.pattern == slp._RING.pattern
    assert set(csm._CATENATION) == set(CATENATION_AMBIGUOUS_PREFIXES)


@pytest.mark.parametrize("key", list(DI) + list(KEPT))
def test_the_producer_writes_di_exactly_where_a_check_fails_bis(key):
    count, prefix = key
    produced_simple = _mult_prefix(count, prefix).startswith(("di(", "di[", "tri(", "tetra(", "hexa("))
    check_says_simple = csm.simple_form(prefix) or (
        bool(_IH_SIMPLE_COMPONENT.fullmatch(prefix)) and prefix.endswith(("yl", "ylidene")))
    assert produced_simple == check_says_simple


def test_the_checks_are_registered():
    from rdkit import Chem
    from orthonym.validation.pin_spelling import BUILTIN_CHECK_MODULES, check_pin_spelling
    assert csm.__name__ in BUILTIN_CHECK_MODULES      # this file imports the module itself, which registers it too
    mol = Chem.MolFromSmiles("CC(C)C1=CC2(C=C(C(C)C)C1=O)CC=CCC2")
    assert "P-16.3.4" in {f.rule for f in check_pin_spelling(mol, "2,4-bis(propan-2-yl)spiro[5.5]undeca-1,4,8-trien-3-one")}
    assert check_pin_spelling(mol, "2,4-di(propan-2-yl)spiro[5.5]undeca-1,4,8-trien-3-one") == []
    mol = Chem.MolFromSmiles("SC1=CC2(C=C(S)C1=O)CC=CCC2")
    assert "P-16.3.6" in {f.rule for f in check_pin_spelling(mol, "2,4-disulfanylspiro[5.5]undeca-1,4,8-trien-3-one")}
