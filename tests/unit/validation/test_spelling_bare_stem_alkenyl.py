"""The spelling reader models a substituent unit written on a bare chain stem with one double or triple bond and one
free valence ('prop-2-en-1-yl', 'prop-1-en-2-yl', 'but-3-en-2-yl', 'pent-4-yn-1-yl'):, the substituent groups
of unsaturated acyclic hydrocarbons, 'but-3-en-2-yl (preferred prefix)' (the Blue Book). The stem carries no
euphonic 'a' there, because the first ending begins with a vowel.

Before, such a unit had no model, so a check that reads the positions of the unit abstained on it, and the PIN-tier
re-run certificate (which needs every check to decide) withheld names such as
'2-{methyl[(2E)-3-phenylprop-2-en-1-yl]amino}-1-phenylpropan-1-ol'.

Shapes that stay without a model: a saturated bare stem ('but-2-yl'; 'butan-2-yl (preferred prefix) (not but-2-yl)'
in the Blue Book), a two-carbon stem ('eth-1-en-1-yl' for 'ethen-1-yl'), a stem that needs its 'a'
('hex-2,4-dien-1-yl'), a replacement chain ('2-oxa-1-thiaeth-1-en-1-yl'), an ylidene, a diyl and a unit with two
kinds of multiple bond."""
import pytest
from rdkit import Chem

from orthonym.validation.spelling.models import read_units, ring_or_chain_model

pytestmark = pytest.mark.unit


def _prefix_unit(name):
    _s, _encs, units = read_units(name)
    return [u for u in units if u.unit.encl is not None][-1]


@pytest.mark.parametrize("name, n, double_b, free_valence", [
    ("4-[(2E)-3-phenylprop-2-en-1-yl]phenol", 3, [2], [1]),
    ("4-[(1E)-1-phenylprop-1-en-2-yl]benzoic acid", 3, [1], [2]),
    ("4-(but-3-en-2-yl)phenol", 4, [3], [2]),
    ("4-(pent-4-yn-1-yl)phenol", 5, [], [1]),
])
def test_a_one_bond_unit_on_a_bare_stem_is_a_chain(name, n, double_b, free_valence):
    model = ring_or_chain_model(_prefix_unit(name), True)
    assert model is not None, name
    kind, size, _perms, feats = model
    assert (kind, size, feats['double_b'], feats['suffix']) == ('chain', n, double_b, free_valence)


@pytest.mark.parametrize("name", [
    "1-{4-[(2R)-but-2-yl]piperazin-1-yl}butan-1-one",     # saturated: 'butan-2-yl'
    "4-(prop-1-yl)phenol",
    "4-[(1Z)-2-phenyleth-1-en-1-yl]phenol",               # two carbons: 'ethen-1-yl'
    "4-[(2E,4E)-hex-2,4-dien-1-yl]phenol",                # needs its 'a': 'hexa-2,4-dien-1-yl'
    "4-(2-oxa-1-thiaeth-1-en-1-yl)phenol",                # replacement chain
    "4-(3-oxabut-3-en-1-yl)phenol",
    "4-(prop-2-en-1-ylidene)cyclohexan-1-ol",
    "4-(pent-1-en-4-yn-1-yl)phenol",
    "4-(prop-1-ene-1,3-diyl)phenol",
    "4-(meth-1-yl)phenol",
    "4-(prop-3-en-1-yl)phenol",                           # a bond locant past the chain end
])
def test_other_shapes_on_a_bare_stem_keep_no_model(name):
    assert ring_or_chain_model(_prefix_unit(name), True) is None, name


def test_the_descriptor_check_decides_on_the_unit():
    from orthonym.validation.spelling.checks_placement import descriptor_locant_at_a_parent_without_positions
    mol = Chem.MolFromSmiles("CC")      # the check reads the name only
    assert descriptor_locant_at_a_parent_without_positions(
        mol, "2-{methyl[(2E)-3-phenylprop-2-en-1-yl]amino}-1-phenylpropan-1-ol") == "pass"


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [
    ("CC(C(C1=CC=CC=C1)O)N(C)C/C=C/C2=CC=CC=C2", "2-{methyl[(2E)-3-phenylprop-2-en-1-yl]amino}-1-phenylpropan-1-ol"),
    ("CCC(=O)N1[C@@H](CN(C[C@@H]1C)C/C=C/C2=CC=CC=C2)C",
     "1-{(2R,6S)-2,6-dimethyl-4-[(2E)-3-phenylprop-2-en-1-yl]piperazin-1-yl}propan-1-one"),
])
def test_the_pin_tier_certifies_the_re_run_name(smiles, name):
    from orthonym.cli import _tiered_namer
    row = _tiered_namer("pin", "pin").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (name, "pin_verified"), row


@pytest.mark.opsin_gate
def test_the_re_run_certificate_certifies_the_quinone():
    """The former witness of 'an abstaining check is never certified' (test_pin_rerun_certificate.py): its unit is read
    now, every check decides, and the name is the PIN of its quinone parent ('2-chlorocyclohexa-2,5-diene-1,4-dione
    (PIN)' in the Blue Book)."""
    from orthonym.assembly.pin_rerun import rerun_name_certified
    smiles = "COc1cc(C)c(CC/C(C)=C/CC2=CC(=O)C=CC2=O)c(C)c1C"
    name = "2-[(2E)-5-(4-methoxy-2,3,6-trimethylphenyl)-3-methylpent-2-en-1-yl]cyclohexa-2,5-diene-1,4-dione"
    assert rerun_name_certified(Chem.MolFromSmiles(smiles), name) is True


@pytest.mark.opsin_gate
def test_a_twin_ring_name_on_the_wrong_ring_stays_uncertified():
    """The reader now decides the descriptor check on the alkenyl unit, so the certificate rests on the other checks:
    of the two furans the parent is the one with the lower locant set (the Blue Book), {2,3} not {2,4};
    the twin-ring check FAILs the name on the other furan and the certificate stays False."""
    from orthonym.assembly.pin_rerun import rerun_name_certified
    mol = Chem.MolFromSmiles("C/C(=C/c1cc(C)co1)CCc1occc1C")
    assert rerun_name_certified(mol, "4-methyl-2-[(1Z)-2-methyl-4-(3-methylfuran-2-yl)but-1-en-1-yl]furan") is False
