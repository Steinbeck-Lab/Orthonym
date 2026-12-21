"""The 'a' writer of an acid whose second acid no parent holds with it.

When the path between two free acids holds a heteroatom (no carbon chain holds both) and fewer than four heterounits (no
'a' chain holds both), every parent holds one acid (the Blue Book): the 'a' chain of one acid comes before
the carbon chain of the other, and between 'a' chains the greater number of heteroatoms decides. The
spelling check already reads these molecules so (``checks_skeletal_chain._principal_apart``); the writer
(``skeletal_chain._one_acid_chains``) now builds the name, with the other acid as a 'carboxy' prefix (as
'2-(2-carboxyethyl)disilane-1-carboxylic acid (PIN)'). UNVERIFIED by a printed example: the book prints no 'a'
acid chain with a carboxy prefix; the reading is the one of the 2026-11-22 ruling (a chain of four or more amide nitrogens
under an acid has an 'a' PIN). OPSIN 2.9.0 reads each name back to the input's full InChIKey.

The writer declines when the other acid sits on the chain (the chain then holds it as a suffix too), when the two acids
are alike (a multiplicative name may be the PIN; and, give no order), when the spelling
check reads no 'a' chain, and in an acyl group that a prefix route names as an acid: there one "acid" is an amide carbon
of the input, so only the molecule the caller asked about is read.
"""
import pytest
from rdkit import Chem

from orthonym.cli import _tiered_namer
from orthonym.rules.skeletal_chain import name_acyl_a_chain
from tests.support.rt_assert import assert_full_rt

pytestmark = pytest.mark.opsin_gate

PINS = [
    # ci-041, Oct-Val-Phe-Glu-Leu-OH: the leucine acid's chain holds four amide nitrogens, the glutamyl acid's three
    ("CCCCCCCC(=O)N[C@H](C(=O)N[C@@H](Cc1ccccc1)C(=O)N[C@@H](CCC(=O)O)C(=O)N[C@@H](CC(C)C)C(=O)O)C(C)C",
     "(2S,5S,8S,11S)-8-benzyl-5-(2-carboxyethyl)-2-(2-methylpropyl)-4,7,10,13-tetraoxo-11-(propan-2-yl)-3,6,9,12-"
     "tetraazaicosan-1-oic acid"),
    # Ala-Lys-Asn-Leu-Asn-Glu-Ala: both acids have a chain of four or more; the alanine acid's has six (the richer wins)
    ("CC(C)CC(C(=O)NC(CC(=O)N)C(=O)NC(CCC(=O)O)C(=O)NC(C)C(=O)O)NC(=O)C(CC(=O)N)NC(=O)C(CCCCN)NC(=O)C(C)N",
     "20-amino-17-(4-aminobutyl)-8,14-bis(2-amino-2-oxoethyl)-5-(2-carboxyethyl)-2-methyl-11-(2-methylpropyl)-"
     "4,7,10,13,16,19-hexaoxo-3,6,9,12,15,18-hexaazahenicosan-1-oic acid"),
]

# one acid: the name the writer gave before
CONTROLS = [
    ("CCCCCCCC(=O)N[C@H](C(=O)N[C@@H](Cc1ccccc1)C(=O)N[C@@H](C)C(=O)N[C@@H](CC(C)C)C(=O)O)C(C)C",
     "(2S,5S,8S,11S)-8-benzyl-5-methyl-2-(2-methylpropyl)-4,7,10,13-tetraoxo-11-(propan-2-yl)-3,6,9,12-"
     "tetraazaicosan-1-oic acid"),
    # a carbon chain holds both acids: the substitutive name is the PIN
    ("CC(=O)NC(CCC(=O)O)C(=O)O", "2-acetamidopentanedioic acid"),
]


@pytest.mark.unit
@pytest.mark.parametrize("smiles,expected", PINS + CONTROLS)
def test_the_pin(smiles, expected):
    row = _tiered_namer("pin", "pin").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (expected, "pin_verified"), row
    assert_full_rt(expected, smiles)


@pytest.mark.unit
@pytest.mark.parametrize("smiles", [
    # Glu-Arg-Gly-Met: the winning chain runs through the Met sulfur and the Met acid sits on it
    "CSCC[C@H](NC(=O)CNC(=O)[C@H](CCCNC(=N)N)NC(=O)[C@@H](N)CCC(=O)O)C(=O)O",
    # a urea between the acids: the spelling check reads no 'a' chain
    "CC(=O)NCC(=O)NCC(=O)NCCCCC(NC(=O)NC(CC(C)C)C(=O)O)C(=O)O",
    # two alike acids
    "NC(=O)COCCOCCOCC(SC(COCCOCCOCC(N)=O)C(=O)O)C(=O)O",
    # two methyl esters apart
    "CCCCCCCC(=O)N[C@H](C(=O)N[C@@H](Cc1ccccc1)C(=O)N[C@@H](CCC(=O)OC)C(=O)N[C@@H](CC(C)C)C(=O)OC)C(C)C",
    # three acids: an 'a' chain holds two of them, the writer builds none (and the substitutive name is no PIN)
    "OC(=O)CC(C(=O)O)NC(=O)CNC(=O)CNC(=O)CNC(=O)C(CCC(=O)O)NC(C)=O",
    # an acyl group with two acids apart on a ring acid: the prefix route names the acyl group as an acid, where the
    # writer would keep the far acid; it does not read it there
    "OC(=O)C1CCCN1C(=O)CC(NC(C)=O)CCC(=O)NCC(=O)NCC(=O)NCC(=O)O",
    "OC(=O)c1ccc(cc1)NC(=O)CC(NC(C)=O)CCC(=O)NCC(=O)NCC(=O)NCC(=O)O",
])
def test_the_pin_tier_declines(smiles):
    row = _tiered_namer("pin", "pin").name_tiered(smiles)
    assert row["tier"] == "abstain", row


@pytest.mark.unit
@pytest.mark.parametrize("smiles,parent", [
    ("OC(=O)C1CCCN1C(=O)CC(NC(C)=O)CCC(=O)NCC(=O)NCC(=O)NCC(=O)O", "pyrrolidine-2-carboxylic acid"),
    ("OC(=O)c1ccc(cc1)NC(=O)CC(NC(C)=O)CCC(=O)NCC(=O)NCC(=O)NCC(=O)O", "benzoic acid"),
])
def test_an_acyl_group_keeps_its_acid_parent(smiles, parent):
    # read as an acid, the acyl group has two acids apart; read there, the writer kept the far one as the suffix and the
    # best-effort name lost its ring acid parent
    row = _tiered_namer("pin", "best-effort").name_tiered(smiles)
    assert row["name"].endswith(parent), row


@pytest.mark.unit
def test_a_component_of_the_asked_molecule_is_read():
    # a salt names each component as asked: the peptide component of the trifluoroacetate gets its 'a' name
    smiles = PINS[0][0] + ".OC(=O)C(F)(F)F"
    expected = PINS[0][1] + "—trifluoroacetic acid (1/1)"
    row = _tiered_namer("pin", "pin").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (expected, "pin_verified"), row


@pytest.mark.unit
def test_only_the_asked_molecule_is_read():
    # outside a naming call there is no molecule the caller asked about: the acids-apart branch builds nothing
    mol = Chem.MolFromSmiles(PINS[0][0])
    assert name_acyl_a_chain(mol) is None
