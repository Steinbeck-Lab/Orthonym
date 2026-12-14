"""The free-valence gate skips only the fragment it reads as '-yl', not a group nested in it.

the '-ylidene' of a decorated group is the group's '-yl' name with the free-valence ending exchanged, so the
gate asks the fragment namer for that name and must not apply itself to the same fragment again. The mark used to be
one flag for the thread, and a =CH2 nested in the group was named 'methyl': the '(methylideneamino)' of the ligand of
CC(=[W])C=C(N)N=C came out as '(methylamino)', a different compound, and the read-back refused the molecule."""
import pytest
from rdkit import Chem

from orthonym.assembly.free_valence_reentry import (MAX_MARKS, _gate_is_reentrant, gate_active_for,
                                                    marks_exhausted, reading_as_yl)
from orthonym.assembly.substituent_naming import name_substituent_fragment
from orthonym.cli import _tiered_namer


def test_the_mark_names_one_fragment_and_is_restored():
    mol = Chem.MolFromSmiles("CCC=C")
    assert not _gate_is_reentrant()
    with reading_as_yl(mol, [0, 1], 1):
        assert gate_active_for(mol, (1, 0), 1)
        assert not gate_active_for(mol, [0], 0)                     # a nested group keeps the gate
        assert not gate_active_for(Chem.Mol(mol), [0, 1], 1)        # another molecule object
        with reading_as_yl(mol, [3], 3):
            assert gate_active_for(mol, [3], 3) and gate_active_for(mol, [0, 1], 1)
        assert not gate_active_for(mol, [3], 3)
    assert not _gate_is_reentrant()


def test_the_nesting_is_bounded():
    """Copies of one molecule are new objects with new keys; the readings stop at MAX_MARKS."""
    from contextlib import ExitStack
    mol = Chem.MolFromSmiles("CCC=C")
    with ExitStack() as stack:
        for _ in range(MAX_MARKS):
            assert not marks_exhausted()
            stack.enter_context(reading_as_yl(Chem.Mol(mol), [0, 1], 1))
        assert marks_exhausted()
    assert not _gate_is_reentrant()


def test_a_nested_double_bond_keeps_its_ending():
    """The =CH2 group (atom 0) of C=NC(N)=CCC on the nitrogen (atom 1) is 'methylidene' even while an outer
    fragment holding it is read as '-yl'."""
    mol = Chem.MolFromSmiles("C=NC(N)=CCC")
    with reading_as_yl(mol, [0, 1, 2, 3, 4], 4):
        assert name_substituent_fragment(mol, [0], 0, [1]) == "methylidene"


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [
    ("CC(=[W])C=C(N)N=C", "[4-amino-4-(methylideneamino)but-3-en-2-ylidene]tungsten"),
    ("CC(=[W])/C=C(/N)\\N=C", "[(3Z)-4-amino-4-(methylideneamino)but-3-en-2-ylidene]tungsten"),    # PubChem 57875863
])
def test_a_carbene_ligand_with_a_methylideneamino_group(smiles, name):
    assert _tiered_namer("pin", "best-effort").name_tiered(smiles)["name"] == name


@pytest.mark.opsin_gate
def test_a_hydrazine_unit_in_a_located_branch_is_hydrazinyl():
    """An N-N unit is '2-R-hydrazin-1-yl', not '(R-amino)amino'. With the scoped mark the located
    branch namer names this group first, and a guanidine in the unit keeps the hydrazinyl producer out."""
    name = _tiered_namer("pin", "best-effort").name_tiered(
        "C1CCC(CC1)NC(=NCCNCCCNNC(=NC2CCCCC2)NC3CCCCC3)NC4CCCCC4")["name"]
    assert "propyl}hydrazin-1-yl)(cyclohexylamino)methylidene" in name
    assert "amino)amino" not in name
