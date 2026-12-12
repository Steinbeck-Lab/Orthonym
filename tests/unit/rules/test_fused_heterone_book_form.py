"""The fused ring sulfur heterones of the ketone builder are a book form the wider tiers drop when it leaves no name.

``rules.ring_chalcogen_oxide._fused_heterone_by_the_ketone_builder`` spells a fused ring S-oxide like a fused ring ketone
('...-9lambda6-pyrrolo[1,2-b]thieno[3,2-e][1,2]thiazine-9,9(4H)-dione'); OPSIN reads some of those names only in another
spelling, and a wider tier is then left without a name. The builder's name is a book form of the kind 'heterone'
(``assembly.book_prefixes``): the default tier keeps it, a wider tier names the molecule again with it dropped.
"""
import pytest
from rdkit import Chem

from orthonym.assembly.book_prefixes import book_forms_minus, watch_book_forms
from orthonym.rules import ring_chalcogen_oxide as rco

pytestmark = pytest.mark.unit


def test_the_builder_is_a_noted_book_form(monkeypatch):
    monkeypatch.setattr(rco, "_fused_heterone_by_the_ketone_builder", lambda mol: "built")
    mol = Chem.MolFromSmiles("O=S1(=O)CCc2ccccc21")
    with watch_book_forms() as fired:
        assert rco._fused_heterone_book_form(mol) == "built"
    assert "heterone" in fired[1]
    with book_forms_minus({"heterone"}):
        assert rco._fused_heterone_book_form(mol) is None


@pytest.mark.opsin_gate
def test_a_mixture_the_builder_left_without_a_name_is_named_at_best_effort():
    # 34 cyclic amines, ethers, sulfides and their S-oxides (a PubChem row lost in the 1.2.0 run)
    from tests.support.rt_assert import name_best_effort
    row = name_best_effort(_MIXTURE)
    assert row["tier"] == "systematic_verified", row


_MIXTURE = ('C1CCC2CC2C1.C1CCC2CC2C1.C1CCC2C(C1)N2.C1CC2CC2C1.C1CC2CNCC(C1)O2.C1CC2CC2OC1.C1CC2CC2SC1.C1CC2CC2S(=O)C1.C1CC2CC2S(=O)(=O)C1.C1CC2=CC=CC=C2NC1.C1CC2=CC=CC=C2OC1.C1CC2=CC=CC=C2SC1.C1CC2=CC=CC=C2S(=O)C1.C1CC2=CC=CC=C2S(=O)(=O)C1.C1CNCC2C1N2.C1COCC2C1N2.C1CSCC2C1N2.C1CS(=O)CC2C1N2.C1CS(=O)(=O)CC2C1N2.C1CNCC2=CC=CC=C21.C1CNC2=CC=CC=C21.C1COCC2=CC=CC=C21.C1COC2=CC=CC=C21.C1CSCC2=CC=CC=C21.C1CS(=O)CC2=CC=CC=C21.C1CS(=O)(=O)CC2=CC=CC=C21.C1C=COC2=CC=CC=C21.C1C2C1CNC2.C1C2C(N2)CS1(=O)=O.C1C2=CC=CC=C2NC1=O.C1C2=CC=CC=C2NC1=O.C1C2=CC=CC=C2CN1.C1C2=CC=CC=C2CS1=O')
