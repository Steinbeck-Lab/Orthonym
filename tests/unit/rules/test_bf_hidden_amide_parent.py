"""A bridged fused ring system with a ring carbonyl of its own and an N-acyl group on one of its ring
nitrogen atoms (a 'hidden amide'): the ring system is the parent, its carbonyl the '-one' suffix, and the
N-acyl group an acyl prefix (``rules/bridged_fused_pin._hidden_amide_beside_ring_carbonyl``).

 'Hidden' amides (the Blue Book): an N-acyl group on a ring nitrogen "is now preferably named
as a pseudoketone". (:29628): "There is no seniority order difference between ketones and
pseudoketones. When necessary, the maximum number of carbonyl groups or doubly bonded oxygen atoms, the
seniority order between chains and rings, and between rings and ring systems, are considered".
(:24096): at the same number of principal groups "a ring is always selected as the parent hydride"
('3-(2-oxopropyl)piperidin-2-one (PIN)',:29486). (2) (:29451): "carbonyl groups in position 1 of a
side chain, i.e., -CO-R, are described by the appropriate acyl group name".
Without a ring carbonyl the chain ketone is the PIN ('1-(piperidin-1-yl)ethan-1-one (PIN)',:33127), and an
acyl group with more carbonyls than the ring system makes its own ring or chain the parent: the builder
declines both.
"""
import pytest
from rdkit import Chem

from orthonym.rules.bridged_fused_pin import principal_suffix, selection

# cytisine skeleton: (1R,5S)-1,2,3,4,5,6-hexahydro-8H-1,5-methanopyrido[1,2-a][1,5]diazocin-8-one
N_ACETYL_CYTISINE = "CC(=O)N1C[C@@H]2C[C@H](C1)c1cccc(=O)n1C2"


def _suffix(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return principal_suffix(mol, selection.ring_system(mol))


def test_ring_carbonyl_is_the_suffix_beside_a_hidden_amide():
    got = _suffix(N_ACETYL_CYTISINE)
    assert got is not None and got[0] == "suffix" and got[1] == "one"


@pytest.mark.parametrize("smiles", [
    # no ring carbonyl: the chain ketone is the PIN, not this builder's parent
    "CC(=O)N1C[C@@H]2C[C@H](C1)c1ccccc1C2",
    # the acyl ring (a pyrimidinedione) carries two carbonyls against the ring system's one
    "O=C(c1cc(=O)[nH]c(=O)[nH]1)N1C[C@@H]2C[C@H](C1)c1cccc(=O)n1C2",
    # a second carbonyl on the acyl chain: a count the builder does not decide
    "CC(=O)CC(=O)N1C[C@@H]2C[C@H](C1)c1cccc(=O)n1C2",
    # a urea on the ring N is not a hidden amide
    "CNC(=O)N1C[C@@H]2C[C@H](C1)c1cccc(=O)n1C2",
    # a thiourea or a guanidine on the acyl side: a parent class the builder does not rank
    "NC(=S)NCC(=O)N1C[C@@H]2C[C@H](C1)c1cccc(=O)n1C2",
    "NC(=N)NCC(=O)N1C[C@@H]2C[C@H](C1)c1cccc(=O)n1C2",
    # a carboxylic acid outranks the ketones
    "OC(=O)CCC(=O)N1C[C@@H]2C[C@H](C1)c1cccc(=O)n1C2",
])
def test_declines_when_the_ring_system_does_not_win(smiles):
    assert _suffix(smiles) is None


@pytest.mark.opsin_gate
def test_n_acetyl_cytisine_pin():
    from orthonym import Orthonym
    res = Orthonym(style="pin").name_tiered(N_ACETYL_CYTISINE)
    assert res["tier"] == "pin_verified"
    assert res["name"] == ("(1R,5S)-3-acetyl-1,2,3,4,5,6-hexahydro-8H-1,5-methanopyrido[1,2-a][1,5]diazocin-8-one")


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [
    # an acyl group holding a ring: the strict fragment namer spells none, the acid-derived acyl prefix does
    # (2), the Blue Book: -CO-R "described by the appropriate acyl group name")
    ("O=C(c1ccccc1)N1C[C@@H]2C[C@H](C1)c1cccc(=O)n1C2",
     "(1R,5S)-3-benzoyl-1,2,3,4,5,6-hexahydro-8H-1,5-methanopyrido[1,2-a][1,5]diazocin-8-one"),
    ("O=C(c1ccc(F)cc1)N1C[C@@H]2C[C@H](C1)c1cccc(=O)n1C2",
     "(1R,5S)-3-(4-fluorobenzoyl)-1,2,3,4,5,6-hexahydro-8H-1,5-methanopyrido[1,2-a][1,5]diazocin-8-one"),
])
def test_ring_acyl_prefix_on_the_ring_nitrogen(smiles, name):
    from orthonym import Orthonym
    res = Orthonym(style="pin").name_tiered(smiles)
    assert res["tier"] == "pin_verified"
    assert res["name"] == name


@pytest.mark.opsin_gate
def test_pyrimidinedione_acyl_is_not_named_on_the_bridged_parent():
    # the acyl ring carries two carbonyls against the ring system's one (sample row 1386 shape)
    from orthonym import Orthonym
    res = Orthonym(style="pin").name_tiered(
        "O=C(c1cc(=O)[nH]c(=O)[nH]1)N1C[C@@H]2C[C@H](C1)c1cccc(=O)n1C2")
    assert not (res["tier"] == "pin_verified" and "diazocin-8-one" in (res["name"] or ""))


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [
    # two identical acyl groups multiply ('di(furan-2-carbonyl)', the Blue Book)
    ("O=C(c1cccs1)N1C[C@@H]2C[C@H](C1)c1c(C(=O)c3cccs3)ccc(=O)n1C2",
     "(1R,5S)-3,11-di(thiophene-2-carbonyl)-1,2,3,4,5,6-hexahydro-8H-1,5-methanopyrido[1,2-a][1,5]diazocin-8-one"),
    # the shared prefix builder of the partially saturated ring producers ('2-acyl-3,4-dihydronaphthalen-1(2H)-one')
    ("O=C1c2ccccc2CCC1C(=O)[C@@H](N)Cc1ccccc1",
     "2-[(2S)-2-amino-3-phenylpropanoyl]-3,4-dihydronaphthalen-1(2H)-one"),
])
def test_acid_derived_acyl_prefix_names(smiles, name):
    from orthonym import Orthonym
    res = Orthonym(style="pin").name_tiered(smiles)
    assert res["tier"] == "pin_verified"
    assert res["name"] == name
