"""The PIN re-run guard leaves out a molecule whose carbohydrate units are all nucleoside units.

The PIN tier names a molecule a second time, with the strict ring-yl prefixes admitted, when its first name is one
the default tier declines (``Orthonym._name_with_pin_promotion``). Over such a first name the re-run name is dropped
for a carbohydrate (``assembly.pin_rerun.rerun_class_guard``): "INTRODUCTION" (the Blue Book) identifies
no PIN for the compounds of Chapter. The guard tested a wider ring pattern (an oxolane or oxane with a ring O
and two ring carbons that carry O or N) and the router's 'carbohydrate' scaffold, so it also took nucleosides, whose
systematic name is the PIN (ruling 2026-12-17: nucleosides keep their systematic PIN), and the PIN tier gave no name
for a nucleoside ester or amide. It now keeps both tests for every other molecule and leaves out one whose every
carbohydrate unit is a nucleoside unit (``rules.carbohydrate_class.carbohydrate_units``, kind 'N', the units the label
step exempts). OPSIN 2.9.0 reads each name back to the input's full InChIKey. With the nucleoside rows back in the
guard they abstain at the PIN tier again.
"""
import pytest
from rdkit import Chem

from orthonym import Orthonym
from orthonym.assembly.pin_rerun import rerun_class_guard
from tests.support.rt_assert import assert_full_rt

pytestmark = pytest.mark.opsin_gate

NUCLEOSIDE_PINS = [
    ("CCCCOC(=O)[C@@H]1[C@H](C[C@@H](O1)N2C=C(C(=O)NC2=O)F)O",
     "butyl (2S,3S,5R)-5-(5-fluoro-2,4-dioxo-3,4-dihydropyrimidin-1(2H)-yl)-3-hydroxyoxolane-2-carboxylate"),
    ("CC1=C(C=C(C=C1)OCCNC(=O)[C@@H]2[C@H]([C@H]([C@@H](O2)N3C=CC(=O)NC3=O)O)O)C",
     "(2S,3S,4R,5R)-N-[2-(3,4-dimethylphenoxy)ethyl]-5-(2,4-dioxo-3,4-dihydropyrimidin-1(2H)-yl)-3,4-"
     "dihydroxyoxolane-2-carboxamide"),
]

# carbohydrate derivatives: no PIN, the default tier keeps its name below the PIN
SUGARS = [
    ("CCCCOC(=O)[C@@H]1O[C@@H](O)[C@H](O)[C@@H]1O", "butyl (2R,3S,4R,5R)-3,4,5-trihydroxyoxolane-2-carboxylate"),
    ("CNC(=O)[C@@H]1O[C@@H](O)[C@H](O)[C@@H]1O", "(2R,3S,4R,5R)-3,4,5-trihydroxy-N-methyloxolane-2-carboxamide"),
]


@pytest.mark.unit
@pytest.mark.parametrize("smiles,expected", NUCLEOSIDE_PINS)
def test_a_nucleoside_keeps_its_pin(smiles, expected):
    row = Orthonym(style="pin").name_tiered(smiles)
    assert (row["name"], row["tier"], row["is_pin"]) == (expected, "pin_verified", True), row
    assert_full_rt(expected, smiles)


@pytest.mark.unit
@pytest.mark.parametrize("smiles,expected", SUGARS)
def test_a_carbohydrate_gets_no_pin(smiles, expected):
    assert Orthonym(style="pin").name_tiered(smiles)["tier"] == "abstain"
    from orthonym.cli import _tiered_namer
    row = _tiered_namer("pin", "best-effort").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (expected, "systematic_verified"), row


@pytest.mark.unit
@pytest.mark.parametrize("smiles,carbohydrate", [(s, False) for s, _ in NUCLEOSIDE_PINS]
                         + [(s, True) for s, _ in SUGARS])
def test_the_guard(smiles, carbohydrate):
    reason = rerun_class_guard(Chem.MolFromSmiles(smiles), "x")
    assert (reason is not None and reason.startswith("sugar ring")) is carbohydrate, reason
