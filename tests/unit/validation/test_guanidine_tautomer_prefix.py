"""A guanidino prefix names the drawn tautomer (the Blue Book): H2N-C(=NH)-NH- is
'carbamimidoylamino (preferred prefix)', (H2N)2C=N- '(diaminomethylidene)amino (preferred prefix)',
'4-[(diaminomethylidene)amino]butanoic acid (PIN)'. The read-back cannot tell the two apart."""
import pytest
from rdkit import Chem

from orthonym.validation.spelling.checks_guanidine_tautomer import guanidino_tautomer_check

pytestmark = pytest.mark.unit

YLIDENE_DRAWN = "NC(N)=NCCCC(=O)O"
IMINO_DRAWN = "N=C(N)NCCCC(=O)O"


def _check(smiles, name):
    return guanidino_tautomer_check(Chem.MolFromSmiles(smiles), name)


def test_the_book_example_passes():
    assert _check(YLIDENE_DRAWN, "4-[(diaminomethylidene)amino]butanoic acid") is None


def test_the_other_tautomer_spelling_fails():
    failure = _check(YLIDENE_DRAWN, "4-(carbamimidoylamino)butanoic acid")
    assert failure is not None and failure.rule == "P-66.4.1.2.1.3"


def test_the_imino_drawing_takes_carbamimidoylamino():
    assert _check(IMINO_DRAWN, "4-(carbamimidoylamino)butanoic acid") is None
    assert _check(IMINO_DRAWN, "4-[(diaminomethylidene)amino]butanoic acid").rule == "P-66.4.1.2.1.3"


# Arg(-N=C(NH2)2)-Arg(-NH-C(=NH)NH2): each prefix as often as its form is drawn
ARG_YL_ARG_IM = "NC(CCCN=C(N)N)C(=O)NC(CCCNC(N)=N)C(O)=O"


def test_both_forms_drawn_and_each_spelled_as_drawn_passes():
    name = "2-{2-amino-5-[(diaminomethylidene)amino]pentanamido}-5-(carbamimidoylamino)pentanoic acid"
    assert _check(ARG_YL_ARG_IM, name) is None


def test_both_forms_drawn_and_one_spelled_twice_fails():
    name = "2-[2-amino-5-(carbamimidoylamino)pentanamido]-5-(carbamimidoylamino)pentanoic acid"
    assert _check(ARG_YL_ARG_IM, name).rule == "P-66.4.1.2.1.3"


def test_a_multiplied_prefix_counts_each_group():
    smiles = "NC(=N)NCC(CNC(N)=N)C(=O)O"
    assert _check(smiles, "3-(carbamimidoylamino)-2-[(carbamimidoylamino)methyl]propanoic acid") is None
    assert _check("NC(=N)NC(NC(N)=N)C(=O)O", "bis(carbamimidoylamino)acetic acid") is None
    assert _check("NC(N)=NC(N=C(N)N)C(=O)O", "bis(carbamimidoylamino)acetic acid").rule == "P-66.4.1.2.1.3"


def test_a_group_on_a_ring_nitrogen_counts():
    name = "1-(carbamimidoylamino)-4-[(diaminomethylidene)amino]pyrrolidine-3-carboxylic acid"
    assert _check("OC(=O)C1CN(NC(N)=N)CC1N=C(N)N", name) is None


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [
    # Leu-Arg-Thr-Met, the arginine drawn -N=C(N)N: the residue named as its own acid on the PIN path spells the drawn
    # form ('_handler_shared._fg_prefix_specs' reads each guanidino group's drawing)
    ("CC(C)CC(C(=O)NC(CCCN=C(N)N)C(=O)NC(C(C)O)C(=O)NC(CCSC)C(=O)O)N",
     "2-(2-{2-(2-amino-4-methylpentanamido)-5-[(diaminomethylidene)amino]pentanamido}-3-hydroxybutanamido)-4-"
     "(methylsulfanyl)butanoic acid"),
    ("NC(CCCN=C(N)N)C(=O)NC(CCCN=C(N)N)C(O)=O",
     "2-{2-amino-5-[(diaminomethylidene)amino]pentanamido}-5-[(diaminomethylidene)amino]pentanoic acid"),
    (ARG_YL_ARG_IM, "2-{2-amino-5-[(diaminomethylidene)amino]pentanamido}-5-(carbamimidoylamino)pentanoic acid"),
    ("NC(CCCNC(N)=N)C(=O)NC(CCCN=C(N)N)C(O)=O",
     "2-[2-amino-5-(carbamimidoylamino)pentanamido]-5-[(diaminomethylidene)amino]pentanoic acid"),
    (YLIDENE_DRAWN, "4-[(diaminomethylidene)amino]butanoic acid"),
    (IMINO_DRAWN, "4-(carbamimidoylamino)butanoic acid"),
    # a group in a branch is spelled by the branch's name; only the parent's groups are split by drawing (an azide in
    # the branch kept a second, locant-less prefix and the PIN was lost)
    ("[N-]=[N+]=N[C@@H](CCCN=C(N)N)C(=O)N[C@@H](CCCNC(N)=N)C(=O)O",
     "(2S)-2-{(2S)-2-azido-5-[(diaminomethylidene)amino]pentanamido}-5-(carbamimidoylamino)pentanoic acid"),
    ("[N-]=[N+]=NCC(=O)N[C@@H](CCCN=C(N)N)C(=O)N[C@@H](CCCNC(N)=N)C(=O)O",
     "(2S)-2-{(2S)-2-(2-azidoacetamido)-5-[(diaminomethylidene)amino]pentanamido}-5-(carbamimidoylamino)pentanoic "
     "acid"),
])
def test_an_arginine_peptide_spells_each_guanidino_group_as_drawn(smiles, name):
    from orthonym.cli import _tiered_namer
    row = _tiered_namer("pin", "pin").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (name, "pin_verified"), row
