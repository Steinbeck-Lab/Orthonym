"""A 'formamide' parent whose carbon carries a prefix is no PIN: the amide of a ring or a heteroacyclic parent takes the
suffix 'carboxamide' ('piperidine-1-carboxamide (PIN)', the Blue Book)."""
import pytest
from rdkit import Chem

from orthonym.validation.spelling.checks_formamide_carbon import formamide_carbon_prefix_check as check


@pytest.mark.parametrize("name, fails", [
    ("1-(8-fluoro-1,3,4,5-tetrahydro-2H-pyrido[4,3-b]indol-2-yl)formamide", True),
    ("N-phenyl-1-(1,3,4,5-tetrahydro-2H-pyrido[4,3-b]indol-2-yl)formamide", True),
    ("N-methylformamide", False),
    ("N,N-dimethylformamide", False),
    ("N-methylmorpholine-4-carboxamide", False),
    ("formamide", False),
])
def test_a_group_on_the_carbon_of_formamide_is_flagged(name, fails):
    assert (check(Chem.MolFromSmiles("C"), name) is not None) is fails


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles", [
    "NC(=O)N1CCc2[nH]c3ccc(F)cc3c2C1",
    "O=C(Nc1ccccc1)N1CCc2[nH]c3ccccc3c2C1",
])
def test_a_ring_n_urea_named_on_formamide_is_no_pin(opsin_gate, smiles):
    from orthonym import Orthonym
    assert Orthonym(style="pin").name_tiered(smiles)["tier"] != "pin_verified"
