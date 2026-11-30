"""A branched polyspiro numbering is chosen among the walks in both directions of every ring
(``rules/spiro_walk_flips.py``).

 (the Blue Book): "If there is still a choice of numbering, the numbers of the von Baeyer descriptor
are considered in their order of citation. The correct name has the lower numbers at first point of difference";
'pentaspiro[2.0.2^4.1.1.2^10.0.2^13.1^8.2^3]octadecane (PIN) correct', '...0.2^13.2^8.1^3]octadecane incorrect'
(:10065-:10067). The walk used to go round every ring entered through a spiro atom in one direction only (the input's
atom order) and missed the PIN numbering.
"""
import pytest

from orthonym.cli import _tiered_namer

pytestmark = pytest.mark.opsin_gate


@pytest.mark.parametrize("smiles,name", [
    ("C1CC2(CC2)C2(CC2)CC12CC1(CC1)C1(CC1)C2", "pentaspiro[2.0.2^4.1.1.2^10.0.2^13.1^8.2^3]octadecane"),
    # the other examples of the same rules keep their names (:10037,:10044)
    ("C1CC2(C1)CC1(CCC1)C1(CCC1)C2", "trispiro[3.0.3^5.1.3^10.1^4]tetradecane"),
    ("C1CC12CCC1(CC2)CCC2(CC2)CCC2(CC2)CC1", "tetraspiro[2.2.2.2^9.2.2^14.2^6.2^3]icosane"),
    ("C1CC12CCC1(CC1)CCC1(CC1)CC2", "trispiro[2.2.2^6.2.2^11.2^3]pentadecane"),
])
def test_polyspiro_numbering_from_all_walk_directions(smiles, name):
    row = _tiered_namer("pin", "pin").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (name, "pin_verified"), row


@pytest.mark.parametrize("smiles,name", [
    # the numberings that tie on the descriptor go to the lowest-locant criteria, heteroatoms first ("low locants must
    # be attributed to heteroatoms if there is a choice",, then suffixes and prefixes, as for dispiro
    ("C1OC2(C1)CC1(CCC1)C1(CCC1)C2", "11-oxatrispiro[3.0.3^5.1.3^10.1^4]tetradecane"),
    ("C1CC12CCC1(CC1)CCC1(CC1)CO2", "4-oxatrispiro[2.2.2^6.2.2^11.2^3]pentadecane"),
    ("CC1CC12CCC1(CC1)CCC1(CC1)CC2", "1-methyltrispiro[2.2.2^6.2.2^11.2^3]pentadecane"),
    ("O=C1CC12CCC1(CC1)CCC1(CC1)CC2", "trispiro[2.2.2^6.2.2^11.2^3]pentadecan-1-one"),
    # the book's 'correct' tetraspiro from an atom order that starts the walk next to a spiro atom
    ("C1C2(C1)CCC1(CCC3(CC3)CCC3(CC1)CC3)CC2", "tetraspiro[2.2.2.2^9.2.2^14.2^6.2^3]icosane"),
])
def test_polyspiro_ties_take_the_lowest_locants(smiles, name):
    row = _tiered_namer("pin", "pin").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (name, "pin_verified"), row


def test_the_atom_order_does_not_change_the_descriptor():
    import random
    from rdkit import Chem
    from orthonym.rules.spiro import _build_branched_polyspiro
    mol = Chem.MolFromSmiles("C1CC2(CC2)C2(CC2)CC12CC1(CC1)C1(CC1)C2")
    for seed in range(5):
        order = list(range(mol.GetNumAtoms()))
        random.Random(seed).shuffle(order)
        m = Chem.MolFromSmiles(Chem.MolToSmiles(Chem.RenumberAtoms(mol, order), canonical=False))
        spiro = {a.GetIdx() for a in m.GetAtoms() if a.GetDegree() == 4}
        assert _build_branched_polyspiro(m, spiro)[0] == "pentaspiro[2.0.2^4.1.1.2^10.0.2^13.1^8.2^3]"


def test_flippable_rings_and_walks():
    from rdkit import Chem
    from orthonym.rules.spiro_walk_flips import MAX_FLIPPED_RINGS, descriptor_key, flippable_rings, walk_starts
    mol = Chem.MolFromSmiles("C1OC2(C1)CC1(CCC1)C1(CCC1)C2")
    rings = [list(r) for r in mol.GetRingInfo().AtomRings()]
    spiro = {a.GetIdx() for a in mol.GetAtoms() if a.GetDegree() == 4}
    plain = [i for i, r in enumerate(rings) if len(set(r) & spiro) == 1 and all(
        mol.GetAtomWithIdx(a).GetSymbol() == "C" for a in r)]
    # a plain all-CH2 terminal ring is never flipped; the oxygen ring and the middle ring are
    for start in range(len(rings)):
        assert not set(plain) - {start} & set(flippable_rings(mol, rings, spiro, start))
    assert len(list(walk_starts([7, 9], [1, 2, 3]))) == 2 * 2 ** 3
    assert list(walk_starts([7], [])) == [(7, frozenset())]
    assert descriptor_key("2^10.1") > descriptor_key("2^9.1") and MAX_FLIPPED_RINGS == 10
