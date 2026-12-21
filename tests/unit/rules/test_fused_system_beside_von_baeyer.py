"""A fused ring system beside a separate von Baeyer system is routed as fused.

The composer asks ``fused_rings.classify_fused_system`` whether a molecule is fused. Asked of the whole molecule, the
two rings of a separate von Baeyer system (norbornane, quinuclidine) share three atoms and make the answer
'bridged-fused', which is not fused, so the molecule was not routed as a fused ring system and the PIN tier gave no
name, unlike its monocycle twin ('N-cyclohexyl-9-methyl-9H-purin-6-amine'). These PINs used to come through a false
'bridged-fused' reading of the whole molecule, which the per-core ``bridged_fused.detect_bridged_fused`` removed.
``ring_selection.fused_class_by_ring_system`` asks it of the ring systems: a von Baeyer system is not a fused ring
system, so it counts like a monocycle. The parent is the senior ring system, "general criteria
for determining ring seniority" (the Blue Book): a purine or a quinoline before a norbornane by (a) "is a
heterocycle", a quinoline before a quinuclidine by (e) "the greater number of skeletal atoms" (10 to 8). OPSIN 2.9.0
reads each name back to the input's full InChIKey.
"""
import pytest
from rdkit import Chem

from orthonym import Orthonym
from orthonym.rules.ring_selection import fused_class_by_ring_system
from tests.support.rt_assert import assert_full_rt

pytestmark = pytest.mark.opsin_gate

PINS = [
    ("Cn1cnc2c(N[C@H]3C[C@H]4CC[C@@H]3C4)ncnc21",
     "N-[(1R,2S,4S)-bicyclo[2.2.1]heptan-2-yl]-9-methyl-9H-purin-6-amine"),
    ("C=CC1CN2CCC1CC2[C@H](O)c1ccnc2ccc(O)cc12",
     "4-[(R)-(5-ethenyl-1-azabicyclo[2.2.2]octan-2-yl)(hydroxy)methyl]quinolin-6-ol"),
    ("C=C[C@H]1C[N@]2CC[C@H]1C[C@@H]2[C@H](O)c1ccnc2ccc(O)cc12",
     "4-{(R)-[(2R,4S,5R)-5-ethenyl-1-azabicyclo[2.2.2]octan-2-yl](hydroxy)methyl}quinolin-6-ol"),
    ("C(c1ccnc2ccccc12)C1CC2CCC1C2", "4-[(bicyclo[2.2.1]heptan-2-yl)methyl]quinoline"),
    # a saturated ortho-fused system beside a bicyclo[2.2.2]octane: (d) "the greater number of rings" (3 to 2); its
    # hydro-fusion name, not the von Baeyer name 'tricyclo[7.4.0.0^2,6]tridecane' the general engine gave before
    ("C1CC2CCC1(CC2)C3CCC4(CCC5(CCCC5C4C3)C)C",
     "8-(bicyclo[2.2.2]octan-1-yl)-3a,5a-dimethyldodecahydro-1H-cyclopenta[a]naphthalene"),
]

# the monocycle twin: always fused, the same name as before
CONTROLS = [
    ("Cn1cnc2c(NC3CCCCC3)ncnc21", "N-cyclohexyl-9-methyl-9H-purin-6-amine"),
]


@pytest.mark.unit
@pytest.mark.parametrize("smiles,expected", PINS + CONTROLS)
def test_the_fused_system_is_the_parent(smiles, expected):
    row = Orthonym(style="pin").name_tiered(smiles)
    assert (row["name"], row["tier"], row["is_pin"]) == (expected, "pin_verified", True), row
    assert_full_rt(expected, smiles)


@pytest.mark.unit
@pytest.mark.parametrize("smiles,parent", [
    # the quinuclidine is senior to the naphthalene by (a) "is a heterocycle"
    ("C(c1cccc2ccccc12)C1CN2CCC1CC2", "1-azabicyclo[2.2.2]octane"),
    # the acid makes the norbornane the parent (the Blue Book)
    ("OC(=O)C1CC2CCC1C2Cc1ccnc2ccccc12", "bicyclo[2.2.1]heptane-2-carboxylic acid"),
])
def test_a_senior_von_baeyer_system_is_never_named_as_a_substituent(smiles, parent):
    row = Orthonym(style="pin").name_tiered(smiles)
    assert row["tier"] == "abstain" or row["name"].endswith(parent), row


@pytest.mark.unit
@pytest.mark.parametrize("smiles,expected", [
    ("Cn1cnc2c(NC3CC4CCC3C4)ncnc21", "ortho-fused"),          # a purine beside a norbornane
    ("c1ccc2ccccc2c1C1CC2CCC1C2", "ortho-fused"),             # a naphthalene bonded to a norbornane
    ("c1ccccc1CC1CC2CCC1C2", "bridged-fused"),                # no fused system: the whole molecule's answer
    ("c1ccc2c(c1)C1CCC2C1", "bridged-fused"),                 # one bridged fused system
    ("Cn1cnc2c(NC3CCCCC3)ncnc21", "ortho-fused"),             # the monocycle twin
    # notoamide: its own cage is a spiro system that holds the bridge, so the indole beside it does not decide
    ("C=CC(C)(C)c1[nH]c2ccccc2c1C=C1NC(=O)[C@]23C[C@H](c4c(c(C)cc(O)c4C(=O)OC)O2)[C@]2(CC(=O)C=C(OC)C2=O)N3C1=O",
     "bridged-fused"),
])
def test_the_fused_class_by_ring_system(smiles, expected):
    assert fused_class_by_ring_system(Chem.MolFromSmiles(smiles)) == expected


@pytest.mark.unit
def test_the_ring_information_is_left_as_it_is():
    # typing the ring systems perceives rings again (6 symmetrized rings -> 5); the caller's molecule keeps its own
    mol = Chem.MolFromSmiles("CCCn1c(=O)c2[nH]c(C34CC5CC(CC3C5)C4)nc2n(CCC)c1=O")
    rings = mol.GetRingInfo().AtomRings()
    fused_class_by_ring_system(mol)
    assert mol.GetRingInfo().AtomRings() == rings
