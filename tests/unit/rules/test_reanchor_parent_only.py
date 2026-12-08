"""The stereo re-anchor renumbers the parent's atoms only.

A descriptor is "preceded by a numerical or letter locant ... when such locants are present" (the Blue Book):
the descriptor of a substituent's centre stays with the substituent. OPSIN's atom-to-locant map of a name also numbers
a substituent's own atoms ('3-oxiranyl-1H-indole': the oxirane carbon is its '2'), so a re-anchor on that whole map put
the substituent's descriptor at the front of the parent's name ('(2R)-3-oxiranyl-1H-indole', read back by OPSIN only
because the molecule has one centre). Such a name carries no PIN label.
"""
import pytest

from orthonym.cli import _tiered_namer

pytestmark = pytest.mark.unit


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [
    # the hoisted '(2R)-3-oxiranyl-1H-indole' never ships as a PIN; the ring-yl writer cites the descriptor inside its
    # own prefix (the Blue Book, 'oxiranyl' without a locant:)
    ("c1ccc2c([C@@H]3CO3)c[nH]c2c1", "3-[(R)-oxiranyl]-1H-indole"),
    ("C1[C@@H](O1)COC2=CC=CC3=C2C=CC=N3", "5-{[(R)-oxiranyl]methoxy}quinoline"),
])
def test_a_substituent_descriptor_is_not_cited_at_the_front(opsin_gate, smiles, name):
    row = _tiered_namer("pin", "pin").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (name, "pin_verified")


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [
    ("N#Cc1cccc([C@@H]2CO2)c1", "3-[(R)-oxiranyl]benzonitrile"),
])
def test_the_substituent_descriptor_inside_its_marks_keeps_the_pin(opsin_gate, smiles, name):
    row = _tiered_namer("pin", "pin").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (name, "pin_verified")


# a descriptor block inside a multiplied prefix is cited once per copy: '5,7-bis[(2E)-3,7-dimethylocta-2,6-dien-1-yl]'
# carries two E descriptors; counted once, the parent block was declined and the whole-map re-anchor hoisted the two
# E at the front ('(1R,2E,2'E,5R,7R)-...-5,7-bis[3,7-dimethylocta-2,6-dien-1-yl]-...', a false PIN)
@pytest.mark.parametrize("name, count", [
    ("(1R,5R,7R)-3-(3,4-dihydroxybenzoyl)-5,7-bis[(2E)-3,7-dimethylocta-2,6-dien-1-yl]-4-hydroxy", 5),
    ("14,23-di[(2S)-butan-2-yl]", 2),
    ("bis{4-[(1R)-1-hydroxyethyl]phenyl}", 2),
    ("(2R,3S)-2,3-dihydroxybutanedioic acid", 2),
])
def test_a_multiplied_block_counts_once_per_copy(name, count):
    from orthonym.rules.stereochemistry import count_expressed_stereo_descriptors
    assert count_expressed_stereo_descriptors(name) == count


@pytest.mark.opsin_gate
def test_the_e_descriptor_stays_inside_the_multiplied_prefix(opsin_gate):
    row = _tiered_namer("pin", "pin").name_tiered(r"CC(C)=CCC/C(C)=C/C[C@@H]1C[C@@]2(C/C=C(\C)CCC=C(C)C)C(=O)[C@](CC=C(C)C)(C(=O)C(C(=O)c3ccc(O)c(O)c3)=C2O)C1(C)C")
    assert (row["name"], row["tier"]) == ("(1R,5R,7R)-3-(3,4-dihydroxybenzoyl)-5,7-bis[(2E)-3,7-dimethylocta-2,6-dien-1-yl]-4-hydroxy-8,8-dimethyl-1-(3-methylbut-2-en-1-yl)bicyclo[3.3.1]non-3-ene-2,9-dione", "pin_verified")
