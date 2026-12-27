"""Organosiloxanes with groups that start with oxygen or a halogen, ether carbon groups and (silyl)oxy leaves.

"Heterogeneous parent hydrides composed of alternating heteroatoms" (the Blue Book): the chain of alternating Si
and O atoms is a preselected parent with "priority to receive preferred IUPAC names, as long as they are used to name
compounds containing carbon". Silicon is senior to O and C as the atom of a parent ('tert-butyldi-
(methyl)(oxiranylmethoxy)silane (PIN) (Si is senior to O)'), so alkoxy, aryloxy, halogen, carbon-ring and ether
groups are prefixes of the siloxane, a branch of the Si-O tree is '(silyl)oxy' ('silyloxy (preselected prefix) (not
siloxy)'), and only silicic acid is a functional parent. An acyclic chain through carbon with four or
more heterounits takes an 'a' name instead, an Si-O-Si group counting as one unit; several Si-O-Si
parts take a multiplicative name. Before, the a(ba)n group namer accepted only groups that start with carbon, and the
PIN tier gave no name to these.
"""
import pytest
from rdkit import Chem

from orthonym.rules.catenated_hydrides import _parent_name
from orthonym.rules.siloxane_groups import _max_units, _principal_chains, _tree, name_siloxane_tree
from tests.support.pin_tiers import assert_pin_at_both_tiers, name_default

pytestmark = pytest.mark.opsin_gate

# No name at the PIN tier before.
GAINED = [
    ("C[Si](C)(OC)O[Si](C)(C)C", "1-methoxy-1,1,3,3,3-pentamethyldisiloxane"),
    ("CC(C)(C)O[Si](C)(C)O[Si](C)(C)OC(C)(C)C", "1,3-di-tert-butoxy-1,1,3,3-tetramethyldisiloxane"),
    ("CO[Si](c1ccccc1)(c1ccccc1)O[Si](c1ccccc1)(c1ccccc1)OC", "1,3-dimethoxy-1,1,3,3-tetraphenyldisiloxane"),
    ("C[Si](C)(Cl)O[Si](C)(C)C", "1-chloro-1,1,3,3,3-pentamethyldisiloxane"),
    ("C1CCC(C1)[Si](C1CCCC1)(O[Si](C1CCCC1)(C1CCCC1)Cl)Cl", "1,3-dichloro-1,1,3,3-tetracyclopentyldisiloxane"),
    ("C[Si](C)(C)O[Si](C=C)(O[Si](C)(C)C)O[Si](C)(C)C",
     "3-ethenyl-1,1,1,5,5,5-hexamethyl-3-[(trimethylsilyl)oxy]trisiloxane"),
    ("C[Si](C)(C)O[Si](C)(O[Si](C)(C)C)O[Si](C)(C)C",
     "1,1,1,3,5,5,5-heptamethyl-3-[(trimethylsilyl)oxy]trisiloxane"),
    ("CCC1(COC1)COCCC[Si](C)(C)O[Si](C)(C)C",
     "1-{3-[(3-ethyloxetan-3-yl)methoxy]propyl}-1,1,3,3,3-pentamethyldisiloxane"),
    # three different arms: the chain that gives the first-cited prefix (ethyl) the lowest locant
    ("C[Si](O[Si](C)(C)C)(O[Si](C)(C)c1ccccc1)O[Si](C)(C)CC",
     "1-ethyl-1,1,3,5,5-pentamethyl-5-phenyl-3-[(trimethylsilyl)oxy]trisiloxane"),
]

# Named by the a(ba)n group namer before; it still runs first.
UNCHANGED = [
    ("C[Si](C)(C)O[Si](C)(C)C", "hexamethyldisiloxane"),
    ("C[Si](C)(C)O[Si](C)(C)C=C", "1-ethenyl-1,1,3,3,3-pentamethyldisiloxane"),
    ("C[Si](C)(C)O[Si](C)(C)O[Si](C)(C)C", "octamethyltrisiloxane"),
]

# Left to other namers or to no name (each refusal of the scope, one row each).
DECLINED = [
    "CO[Si](OC)(OC)O[Si](C)(C)C",                                   # an Si with four O: silicic acid ester
    "C[Si](C)(C)O[Si](C)(C)CC[Si](C)(C)O[Si](C)(C)C",               # two Si-O-Si parts: multiplicative
    "C[Si](C)(C)C#C[Si](C)(C)O[Si](C)(C)C",                         # an Si inside a carbon group
    "COCCOCCOCCC[Si](C)(C)O[Si](C)(C)C",                            # an ether chain: four units, an 'a' chain
    "CO[Si](C)(C)O[Si](C)(C)O[Si](C)(C)C",                          # a methoxy trisiloxane: four units
    "CO[Si](C)(C)O[Si](C)(C)O[Si](C)(C)O[Si](C)(C)O[Si](C)(C)C",    # five Si in a row
    "C[Si](C)(O)O[Si](C)(C)C",                                      # a silanol
    "CC(=O)O[Si](C)(C)O[Si](C)(C)C",                                # an ester of acetic acid
    "C[Si](C)(c1ccco1)O[Si](C)(C)C",                                # an aromatic O
    "C[Si](C)(OC)O[Si](C)(C)C.CCO",                                 # two fragments
    "Cl[SiH2]O[SiH2]Cl",                                            # no carbon
]


@pytest.mark.parametrize("smiles,pin", GAINED)
def test_gained_pin(smiles, pin):
    assert_pin_at_both_tiers(smiles, pin)


@pytest.mark.parametrize("smiles,pin", UNCHANGED)
def test_unchanged_pin(smiles, pin):
    assert_pin_at_both_tiers(smiles, pin)


@pytest.mark.parametrize("smiles", DECLINED)
def test_producer_declines(smiles):
    assert name_siloxane_tree(Chem.MolFromSmiles(smiles), _parent_name) is None


@pytest.mark.parametrize("smiles", DECLINED[:6])
def test_declined_rows_get_no_siloxane_pin(smiles):
    row = name_default(smiles)
    assert not (row["tier"] == "pin_verified" and "siloxane" in (row.get("name") or "")), row


def test_atom_order_gives_one_name():
    import random
    mol = Chem.MolFromSmiles(GAINED[-1][0])
    names = set()
    for seed in range(5):
        order = list(range(mol.GetNumAtoms()))
        random.Random(seed).shuffle(order)
        names.add(name_siloxane_tree(Chem.RenumberAtoms(mol, order), _parent_name))
    assert names == {GAINED[-1][1]}


def test_unit_count():
    # Si-O-Si is one unit wherever it can be formed; where the groupings overlap, the highest count
    assert _max_units(Chem.MolFromSmiles("C[Si](C)(OC)O[Si](C)(C)C")) == 2
    assert _max_units(Chem.MolFromSmiles("CC(C)(C)O[Si](C)(C)O[Si](C)(C)OC(C)(C)C")) == 3
    assert _max_units(Chem.MolFromSmiles("C[Si](C)(C)O[Si](C)(C)O[Si](C)(C)C")) == 3
    assert _max_units(Chem.MolFromSmiles("C[Si](C)(C)O[Si](C)(C)O[Si](C)(C)O[Si](C)(C)C")) >= 4


def test_deeper_branch_has_no_principal_chain():
    mol = Chem.MolFromSmiles("C[Si](C)(C)O[Si](C)(C)O[Si](C)(O[Si](C)(C)O[Si](C)(C)C)O[Si](C)(C)O[Si](C)(C)C")
    silicon, _bridges, adjacency = _tree(mol)
    assert _principal_chains(silicon, adjacency) == []


def test_full_key_tie_declines(monkeypatch):
    # two chains with one key and two names: the alphanumerical order of the prefixes is not read, so no name
    import orthonym.rules.siloxane_groups as sg
    monkeypatch.setattr(sg, "_chain_name", lambda mol, seq, *a: ((0,), f"name{seq[0]}"))
    assert sg.name_siloxane_tree(Chem.MolFromSmiles(GAINED[-1][0]), _parent_name) is None


def test_long_chain_declines_fast():
    # a principal chain of four or more Si is declined before the units are counted (no enumeration of groupings)
    import time
    smiles = "CO" + "[Si](C)(C)O" * 40 + "[Si](C)(C)C"
    start = time.perf_counter()
    assert name_siloxane_tree(Chem.MolFromSmiles(smiles), _parent_name) is None
    assert time.perf_counter() - start < 5


def test_large_tree_declines_fast():
    # more than four Si atoms: declined before the pairs of Si atoms are listed
    import time
    smiles = "C" + "[Si](C)(C)O" * 1000 + "[Si](C)(C)OC"
    start = time.perf_counter()
    assert name_siloxane_tree(Chem.MolFromSmiles(smiles), _parent_name) is None
    assert time.perf_counter() - start < 10


def test_alternating_parents_are_noncarbon_parent_hydrides():
    # a fragment named on an alternating chain gets its prefix from the structure, never by cutting '-ane' to '-yl'
    from orthonym.assembly.hetero_chain_prefix import NONCARBON_PARENT_HYDRIDE_STEMS
    from orthonym.rules.catenated_hydrides import _BRIDGE_SUFFIX, _HUB_STEM
    for hub in _HUB_STEM:
        for bridge in _BRIDGE_SUFFIX:
            if bridge != 'N':
                assert _parent_name(hub, bridge, 3).endswith(NONCARBON_PARENT_HYDRIDE_STEMS), (hub, bridge)


# A group of an alternating chain on a carbon of another parent: its book prefix is the chain's own ('disiloxanyl
# (preselected prefix)', the Blue Book), so the silyl form names the structure below the PIN.
CHAIN_GROUP_BELOW_PIN = [
    "C[Si](C)(C)O[Si](C)(C)CP(=O)(OC)OC",
    "C[Si](C)(C)O[Si](C)(C)CCCP(=O)(OCC)OCC",
    "C[Si](C)(C)O[Si](C)(C)O[Si](C)(C)CP(=O)(OC)OC",
    "C[SiH2]O[SiH2]CP(=O)(OC)OC",
    "C[Si](C)(C)O[Si](C)(C)CCP(=O)(C)OC",
    "C[Si](C)(C)S[Si](C)(C)CP(=O)(OC)OC",
    "CO[Si](C)(C)O[Si](C)(C)CP(=O)(OC)OC",
    "C[Ge](C)(C)O[Ge](C)(C)CP(=O)(OC)OC",
    "CB(C)OB(C)CP(=O)(OC)OC",                          # a diboroxane group ('tetramethyldiboroxane (PIN)')
]

# The partner atom in a ring is no atom of an unbranched chain: the '(ring-yl)oxy' group on the silyl root stays the
# prefix of the PIN.
RING_PARTNER_PINS = [
    ("C[Si](C)(O[Si]1(C)CCCCC1)CP(=O)(OC)OC",
     "dimethyl ({dimethyl[(1-methylsilinan-1-yl)oxy]silyl}methyl)phosphonate"),
    ("C[Ge](C)(O[Ge]1(C)CCCCC1)CP(=O)(OC)OC",
     "dimethyl ({dimethyl[(1-methylgerminan-1-yl)oxy]germyl}methyl)phosphonate"),
]


@pytest.mark.parametrize("smiles,pin", RING_PARTNER_PINS)
def test_ring_partner_keeps_the_silyl_prefix_pin(smiles, pin):
    assert_pin_at_both_tiers(smiles, pin)


@pytest.mark.parametrize("smiles", CHAIN_GROUP_BELOW_PIN)
def test_chain_group_prefix_stays_below_pin(smiles):
    from tests.support.pin_tiers import name_breadth
    assert name_default(smiles)["tier"] != "pin_verified"
    row = name_breadth(smiles)
    assert row["tier"] not in ("pin_verified", "abstain") and row.get("name"), row


# Pieces named on an alternating chain get their prefix from the structure: these best-effort names are the ones the
# tree without the siloxane namer gives (the converter once cut '...trisiloxane' to '...trisiloxyl').
PIECE_NAMES = [
    ("C[Si](C)(C)O[Si](CCCNC(=O)C=C)(O[Si](C)(C)C)O[Si](C)(C)C",
     "N-(3-{tris[(trimethylsilyl)oxy]silyl}propyl)prop-2-enamide"),
    ("CC(=C)C(=O)OC[Si](O[Si](C)(C)C)(O[Si](C)(C)C)O[Si](C)(C)C",
     "{tris[(trimethylsilyl)oxy]silyl}methyl 2-methylprop-2-enoate"),
    ("C[Si](C)(C)O[Si](CCC1COC(=O)O1)(O[Si](C)(C)C)O[Si](C)(C)C",
     "4-(2-{tris[(trimethylsilyl)oxy]silyl}ethyl)-1,3-dioxolan-2-one"),
    ("C[Si](C)(C)O[Si](CCCOC(=O)C=C)(O[Si](C)(C)C)O[Si](C)(C)C",
     "3-{tris[(trimethylsilyl)oxy]silyl}propyl prop-2-enoate"),
]


@pytest.mark.parametrize("smiles,name", PIECE_NAMES)
def test_piece_on_a_chain_keeps_its_best_effort_name(smiles, name):
    from tests.support.pin_tiers import name_breadth
    row = name_breadth(smiles)
    assert row.get("name") == name and row["tier"] != "pin_verified", row


def test_hypervalent_halogen_is_outside_the_scope():
    assert name_siloxane_tree(Chem.MolFromSmiles("C[Si](C)(C)O[Si](C)(C)I(Cl)Cl"), _parent_name) is None


def test_labelled_methoxy_group():
    # the outer isotope layer names the unlabelled skeleton and cites the nuclide before its group
    assert_pin_at_both_tiers("C[Si](C)(C)O[Si](C)(C)OC([2H])([2H])[2H]",
                             "1-(2H3)methoxy-1,1,3,3,3-pentamethyldisiloxane")
