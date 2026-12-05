"""Added indicated hydrogen of a ring ketone takes the lowest locant valid in the mancude parent, before hydro prefixes.

'Added indicated hydrogen' (the Blue Book): "When there is a choice, 'added indicated hydrogen' positions are
assigned to periferal ring atoms, with the lowest locants consistent with the arrangement of double bonds in the
compound as required. Low locants are assigned to 'added indicated hydrogen' atoms in the presence of hydro prefixes";
'5,6,7,8-tetrahydronaphthalen-2(4aH)-one (PIN)' and '1,3,4,5-tetrahydronaphthalene-4a(2H)-carboxylic acid (PIN)'
: the hydro prefixes take the other saturated positions, neighbours or not. The ring ketone producer used to
pair neighbouring saturated atoms as hydro first and gave the leftover atom the added hydrogen
('1,2-dihydroisoquinolin-3(4H)-one').
"""
import pytest
from rdkit import Chem

from orthonym.cli import _tiered_namer
from orthonym.rules import partial_saturation


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [
    ("O=C1NCc2ccccc2C1", "1,4-dihydroisoquinolin-3(2H)-one"),
    ("O=C1CCc2c(N1)ccc1ccccc21", "1,4-dihydrobenzo[f]quinolin-3(2H)-one"),
    ("C1C=CCNC1=O", "3,6-dihydropyridin-2(1H)-one"),
    ("O=C1CC=CC2=C1CC=CC2", "5,8-dihydronaphthalen-1(2H)-one"),
    # unchanged: the lowest valid added hydrogen is the one the old pairing left
    ("O=C1C=C2CCCCC2C=C1", "5,6,7,8-tetrahydronaphthalen-2(4aH)-one"),
    ("O=C1CCc2ccccc2N1", "3,4-dihydroquinolin-2(1H)-one"),
    ("O=C1NCCc2cccnc21", "6,7-dihydro-1,7-naphthyridin-8(5H)-one"),
    ("O=C1CCCc2ccccc21", "3,4-dihydronaphthalen-1(2H)-one"),
    ("O=C1CCC2CCCCC2=C1", "4,4a,5,6,7,8-hexahydronaphthalen-2(3H)-one"),
    ("CC(=O)c1ccc2c(c1)ccc1NC(=O)CCc12", "8-acetyl-1,4-dihydrobenzo[f]quinolin-3(2H)-one"),
])
def test_added_hydrogen_takes_the_lowest_valid_locant(opsin_gate, smiles, name):
    for tier in ("pin", "best-effort"):
        row = _tiered_namer("pin", tier).name_tiered(smiles)
        assert (row["name"], row["tier"], row["is_pin"]) == (name, "pin_verified", True), (tier, row["name"])


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [
    # a pair of suffixes that removes a double bond cites no added hydrogen: 'Added indicated hydrogen'
    # (the Blue Book), "'Added indicated hydrogen' atoms are not cited when the accommodation of a pair of
    # principal characteristic groups or free valences simply removes a double bond (directly or after rearrangement
    # of double bonds) from the parent ring structure"; '2,3-dihydronaphthalene-1,4-dione (PIN)'
    ("O=c1[nH]c2ccccc2[nH]c1=O", "1,4-dihydroquinoxaline-2,3-dione"),
    ("O=C1NC=CC(=S)C1=O", "4-sulfanylidene-1,4-dihydropyridine-2,3-dione"),
    ("O=C1C=CC2=C(C1)C(=O)C1C=CC=CC1=C2", "1,8a-dihydroanthracene-2,9-dione"),
    ("O=C1C=CC2=C(C1)C(=O)c1ccccc1C2", "1,10-dihydroanthracene-2,9-dione"),
])
def test_a_suffix_pair_that_removes_a_double_bond_cites_no_added_hydrogen(opsin_gate, smiles, name):
    for tier in ("pin", "best-effort"):
        row = _tiered_namer("pin", tier).name_tiered(smiles)
        assert (row["name"], row["tier"], row["is_pin"]) == (name, "pin_verified", True), (tier, row["name"])


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [
    ("N=C1CC=CC2=C1CC=CC2", "5,8-dihydronaphthalen-1(2H)-imine"),
    # the hydro prefixes stand "immediately at the front of the name of the parent hydride, after alphabetized
    # prefixes" (the Blue Book)
    ("CN=C1CC=CC2=C1CC=CC2", "N-methyl-5,8-dihydronaphthalen-1(2H)-imine"),
    ("CN=C1CCCc2ccccc21", "N-methyl-3,4-dihydronaphthalen-1(2H)-imine"),
    ("CCN=C1CCc2ccccc21", "N-ethyl-2,3-dihydro-1H-inden-1-imine"),
    ("CN=C1C=CCc2ccccc21", "N-methylnaphthalen-1(4H)-imine"),
])
def test_ring_imines_take_added_hydrogen_the_same_way(opsin_gate, smiles, name):
    for tier in ("pin", "best-effort"):
        row = _tiered_namer("pin", tier).name_tiered(smiles)
        assert (row["name"], row["tier"], row["is_pin"]) == (name, "pin_verified", True), (tier, row["name"])


def test_no_added_hydrogen_search_without_a_suffix_word(monkeypatch):
    # five ring ketones have no suffix word ('-one' to '-tetrone'): the producer stops before the search, which grows
    # with the number of saturated positions
    calls = []
    monkeypatch.setattr(partial_saturation, "_added_h_first", lambda *a, **k: calls.append(a) or None)
    mol = Chem.MolFromSmiles("O=C1C=CC(=O)C2=C1C(=O)C1=C(C2=O)C(=O)C=CC1")
    assert partial_saturation.name_cyclic_oxo_compound(mol) is None
    assert calls == []
