"""PIN class program, Task 22: adducts (ADDUCT_ORDER, mixed organic - inorganic adducts).

"Organic adducts" (the Blue Book), "For adducts composed solely of organic compounds, the
individual components are cited in the order of seniority of classes in formulas, no longer
according to the number of species in the adduct, nor in accordance with the alphanumerical order"
. The class of a component is that of its principal characteristic group; two components of one
class are ranked as the parent structures that carry the group are: more principal groups first
, then the senior ring system (: a heterocycle, one with nitrogen, more
rings, more skeletal atoms ...): 'benzene-1,2,3-triol—quinolin-8-ol (1/2)' (three -ol groups against one)
and '1H-indole-2-carboxylic acid—3,5-dinitrobenzoic acid (1/1)' (the indole is a nitrogen heterocycle).
The Blue Book's own pairs hold: 'coronene—1,3,5-trinitrobenzene (1/1) (PIN)' and '9H-fluorene—1-methyl-
naphthalene (1/1) (PIN)' (more rings), 'ethanol—pyridine (1/1) (PIN)' (an alcohol before a ring with no
group).

"Mixed organic - inorganic adducts": "Although organic components are preferred IUPAC
names, preferred IUPAC names cannot be assigned to mixed adducts because preferred IUPAC names have not yet
been determined for inorganic components." The name of such an adduct is labelled below the PIN, so the
PIN tier declines it and the default tier keeps it (a name that reads back to the input). "Retained names"
settles water: the name 'water' "is used in these recommendations but its use as a preferred IUPAC name is
deferred ...; thus, no PIN label will be assigned in names including them ": a hydrate has no PIN label either.

Two components with no principal characteristic group (PINC lane, 2026-10-26) are ordered by the classes of
Table 4.1, "Nitrogen compounds: heterocycles ..." (21) before "Oxygen compounds: heterocycles ..." (35) before
"Carbon compounds: rings, chains" (40), then by the rings of: '1H-pyrrole—2H-1-benzopyran (1/1)'
('1H-pyrrole (PIN) > 2H-1-benzopyran (PIN)'), 'pyridine—benzene (1/1)'. The size rule that put
'benzene' first (decision 2 of WAVE2-SCOPE-DECISIONS-RESOLVED) is no rule of the book; the gold row W2E-P0A-03 moved with it.
"""
import pytest

from tests.support.pin_tiers import assert_declined_at_default, assert_pin_at_both_tiers

pytestmark = pytest.mark.opsin_gate

PIN_ROWS = [
    #
    ("Oc1cccc(O)c1O.Oc1cccc2cccnc12.Oc1cccc2cccnc12", "benzene-1,2,3-triol—quinolin-8-ol (1/2)"),
    ("O=C(O)c1cc([N+](=O)[O-])cc([N+](=O)[O-])c1.O=C(O)c1cc2ccccc2[nH]1",
     "1H-indole-2-carboxylic acid—3,5-dinitrobenzoic acid (1/1)"),
]

# The Blue Book pairs and the project's rows that the new key has to keep.
CONTROL_ROWS = [
    ("c1cc2ccc3ccc4ccc5ccc6ccc1c1c2c3c4c5c61.O=[N+]([O-])c1cc([N+](=O)[O-])cc([N+](=O)[O-])c1",
     "coronene—1,3,5-trinitrobenzene (1/1)"),
    ("C1c2ccccc2-c2ccccc12.Cc1cccc2ccccc12", "9H-fluorene—1-methylnaphthalene (1/1)"),
    ("CCO.c1ccncc1", "ethanol—pyridine (1/1)"),
    ("c1ccccc1.c1ccncc1", "pyridine—benzene (1/1)"),      # PINC lane: class 21 before class 40 (see the header)
]

# an organic component with an inorganic one (not water) has no PIN.
MIXED_ROWS = [
    "C(CCC(=N)N)C[C@@H](C(=O)O)N.Cl",      # (2S)-2,7-diamino-7-iminoheptanoic acid—hydrogen chloride (1/1)
    # the book's salt of indefinite structure, '2-ethylbenzene-1,4-diamine—hydrogen chloride (1/1)'; the
    # morpholine row that stood here has one N, so its site is definite and it is named as its salt (test below)
    "CCc1cc(N)ccc1N.Cl",
    "CN1CCCC1c1cccnc1.Cl",                 # nicotine—hydrogen chloride, the pattern of
    # "Retained names": "no PIN label will be assigned in names including" 'water'
    "O.OC(=O)C(=O)O",                      # oxalic acid—water (1/1)
    "OC(=O)C(=O)O.NCCN.O.O.OC(=O)C(=O)O.NCCN.O",   # oxalic acid—ethane-1,2-diamine—water (2/2/3)
    "CCO.O",
]


@pytest.mark.parametrize("smiles,pin", PIN_ROWS + CONTROL_ROWS)
def test_pin_at_both_tiers(smiles, pin):
    assert_pin_at_both_tiers(smiles, pin)


@pytest.mark.parametrize("smiles", MIXED_ROWS)
def test_mixed_adduct_is_declined_at_the_pin_tier(smiles):
    assert_declined_at_default(smiles)


def test_mixed_adduct_keeps_its_name_at_the_default_tier():
    from tests.support.rt_assert import name_best_effort
    row = name_best_effort(MIXED_ROWS[1])
    assert row["name"] == "2-ethylbenzene-1,4-diamine—hydrogen chloride (1/1)", row
    assert row["tier"] == "systematic_verified" and row["is_pin"] is False, row
    assert any(f.get("rule") == "P-14.8.2" for f in row.get("spelling_failures") or ()), row


def test_an_amine_hydrogen_halide_with_one_site_is_named_as_its_salt():
    """One N: the salt's site is definite and the binary salt name is the PIN ('methanaminium chloride (PIN)',
    ). Changed 2026-12-03 from '2-methyl-6-(morpholin-4-yl)heptan-2-ol—hydrogen chloride (1/1)' below the
    PIN; OPSIN 2.9.0 reads the new name with the hydron on the morpholine N (fixed-H InChI equal to the salt drawn by
    hand) and to the input's standard InChIKey."""
    assert_pin_at_both_tiers("CC(CCCC(C)(C)O)N1CCOCC1.Cl", "4-(6-hydroxy-6-methylheptan-2-yl)morpholin-4-ium chloride")
