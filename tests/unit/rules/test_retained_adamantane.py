"""A substituted adamantane is named on the retained parent hydride, at every tier.

"RETAINED NAMES FOR VON BAEYER PARENT HYDRIDES" (the Blue Book): "The retained names adamantane and
cubane are used in general nomenclature and as preferred IUPAC names"; Table 2.6 'adamantane (PIN)
tricyclo[3.3.1.1^3,7]decane'. A substituted adamantane keeps the von Baeyer locants:
'(1S,3R,5R,7R)-3-amino-5-bromoadamantan-1-ol (PIN)' beside '(1S,3R,5R,7R)-3-amino-5-bromotricyclo[3.3.1.1^3,7]decan-
1-ol'; the group is 'adamantan-2-yl (preferred prefix)'. The parent writer of the von Baeyer cages
(``rules.polycyclic.name_polycyclic_complete``) wrote the descriptor and the alkane stem for every substituted cage and
recorded it as not the PIN, so the default tier declined amantadine and best-effort shipped
'tricyclo[3.3.1.1^3,7]decan-1-amine'; and the PIN route of the ring-group writer had no producer for the cage, so
'2-(adamantan-1-yl)-N-(propan-2-yl)acetamide' was declined (lane lamd, 2026-12-17).
"""
import random

import pytest
from rdkit import Chem

pytestmark = pytest.mark.unit


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [
    ("N[C@]12C[C@@H]3C[C@](O)(C1)C[C@@](Br)(C3)C2", "(1S,3R,5R,7R)-3-amino-5-bromoadamantan-1-ol"),   #
    ("NC12CC3CC(CC(C3)C1)C2", "adamantan-1-amine"),
    ("CC12CC3CC(C)(C1)CC(N)(C3)C2", "3,5-dimethyladamantan-1-amine"),
    ("OC(=O)C12CC3CC(CC(C3)C1)C2", "adamantane-1-carboxylic acid"),
    ("OC1C2CC3CC(C2)CC1C3", "adamantan-2-ol"),
    ("CC(C)NC(=O)CC12CC3CC(C1)CC(C3)C2", "2-(adamantan-1-yl)-N-(propan-2-yl)acetamide"),
    ("CC(N)C12CC3CC(CC(C3)C1)C2", "1-(adamantan-1-yl)ethan-1-amine"),
])
def test_an_adamantane_is_named_on_the_retained_parent(smiles, name):
    from orthonym.cli import _tiered_namer
    for tier in ("pin", "best-effort"):
        row = _tiered_namer("pin", tier).name_tiered(smiles)
        assert (row["name"], row["tier"]) == (name, "pin_verified"), (tier, row)


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles", [
    "NC12C3C4C1C5C2C3C45",            # cubane: a monosubstituted one omits its locant
    "FC12C(F)(F)C3(F)C(F)(F)C(F)(C1(F)F)C(F)(F)C(F)(C2(F)F)C3(F)F",   # every position substituted
    "C1C2CC3CC1CC(C2)O3",             # 2-oxa: a heteroadamantane name is not built here
    "C1C2CC3CC1CC(C2)(C3)C12CC3CC(CC(C3)C1)C2",   # two identical cages joined by a bond: a ring assembly
    # a ring system of as many rings and ring atoms: the bridged fused one is senior (before (e)),
    # so adamantane is no parent here ('octahydro-1H-4,7-methanoindene' is; a review review 2026-12-17, blocker 1)
    "C1CC2C3CCC(C3)C2C1C12CC3CC(CC(C3)C1)C2",
    "C1C(CC2C3CCC(C3)C12)C12CC3CC(CC(C3)C1)C2",
    "OC12CC3CC(C1)CC(C3)(C2)c1ccccn1",            # a heterocycle beside the cage: not decided here (deny by default)
])
def test_a_cage_the_retained_name_does_not_decide_stays_below_the_pin(smiles):
    from orthonym.cli import _tiered_namer
    for tier in ("pin", "best-effort"):
        row = _tiered_namer("pin", tier).name_tiered(smiles)
        assert row["tier"] != "pin_verified", (tier, row)


@pytest.mark.opsin_gate
def test_four_bridgehead_groups_get_one_name_whatever_the_drawing():
    # the suffix takes locant 1, the prefixes the set {3,5,7}, the first cited prefix the lowest of it
    from orthonym import Orthonym
    mol = Chem.MolFromSmiles("CC12CC3(O)CC(Cl)(C1)CC(Br)(C3)C2")
    rng = random.Random(7)
    names = set()
    for _ in range(8):
        order = list(range(mol.GetNumAtoms()))
        rng.shuffle(order)
        names.add(Orthonym().name(Chem.MolToSmiles(Chem.RenumberAtoms(mol, order), canonical=False)))
    assert names == {"3-bromo-5-chloro-7-methyladamantan-1-ol"}


@pytest.mark.opsin_gate
def test_a_decorated_adamantyl_prefix_gets_one_name_whatever_the_drawing():
    # the prefix side: 'adamantan-2-yl (preferred prefix)', the chloro group at the lowest locant left
    from orthonym.cli import _tiered_namer
    mol = Chem.MolFromSmiles("ClC12CC3CC(C1)C(CC(O)=O)C(C3)C2")
    rng = random.Random(11)
    rows = set()
    for _ in range(8):
        order = list(range(mol.GetNumAtoms()))
        rng.shuffle(order)
        row = _tiered_namer("pin", "pin").name_tiered(Chem.MolToSmiles(Chem.RenumberAtoms(mol, order), canonical=False))
        rows.add((row["name"], row["tier"]))
    assert rows == {("(5-chloroadamantan-2-yl)acetic acid", "pin_verified")}
