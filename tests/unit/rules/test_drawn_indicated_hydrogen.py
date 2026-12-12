"""The ring-yl writers keep a catalogued ring's indicated hydrogen on the atom the structure draws it on.

The ring graph of 1H-benzimidazole has a symmetry that swaps its two nitrogens; the drawing does not. A writer that took
the lowest free-valence locant over every mapping of the catalogue ring named a ring drawn with its N-H beside
position 6 as '1H-1,3-benzimidazol-5-yl', the other tautomer. Both tautomers share one standard InChIKey, so the key
check passed it, and a mixture name, which must reproduce the drawing, failed (PubChem 160225203, 144183892).

The numbering criteria put indicated hydrogen before free valences (the Blue Book, "(b) indicated hydrogen", before
"(c) principal characteristic groups and free valences"; '2H-pyran-6-carboxylic acid (PIN)'): the
hydrogen's atom is fixed by the structure, and the free valence takes the locant that numbering gives it.
"""
import pytest
from rdkit import Chem

from orthonym.rules import ring_substituents as rs
from orthonym.rules.drawn_indicated_hydrogen import misplaced_indicated_hydrogen

pytestmark = pytest.mark.unit

_BENZIMIDAZOLE = Chem.MolFromSmarts("[#6]1:[#7]:[#6]2:[#6]:[#6]:[#6]:[#6]:[#6]:2:[#7]:1")


def _benzimidazole(smiles):
    """(mol, ring atoms, the ring carbon that carries the acyl or the parent bond, the N-H atom, the other N)."""
    mol = Chem.MolFromSmiles(smiles)
    ring = mol.GetSubstructMatch(_BENZIMIDAZOLE)
    nh = next(i for i in ring if mol.GetAtomWithIdx(i).GetSymbol() == "N" and mol.GetAtomWithIdx(i).GetTotalNumHs())
    n = next(i for i in ring if mol.GetAtomWithIdx(i).GetSymbol() == "N" and i != nh)
    return mol, tuple(ring), nh, n


def _benzo_attachment(mol, ring):
    """The benzo ring carbon with a heavy neighbour outside the ring system."""
    return next(i for i in ring if mol.GetAtomWithIdx(i).GetSymbol() == "C"
                and mol.GetAtomWithIdx(i).GetDegree() == 3
                and any(nb.GetIdx() not in ring for nb in mol.GetAtomWithIdx(i).GetNeighbors())
                and sum(1 for nb in mol.GetAtomWithIdx(i).GetNeighbors() if nb.GetSymbol() == "N") == 0)


# -- the count ---------------------------------------------------------------------------------------------------------

def test_count_is_zero_when_the_indicated_hydrogen_is_on_the_drawn_nh():
    mol, ring, nh, n = _benzimidazole("CC(=O)c1ccc2nc[nH]c2c1")
    assert misplaced_indicated_hydrogen(mol, "1H-1,3-benzimidazole", {nh: 1, n: 3}) == 0
    assert misplaced_indicated_hydrogen(mol, "1H-1,3-benzimidazole", {nh: 3, n: 1}) == 1


def test_a_substituted_ring_nitrogen_is_a_hydrogen_position():
    # '1-methyl-1H-benzimidazole': the methyl replaces the indicated hydrogen, which the name still cites
    mol = Chem.MolFromSmiles("Cn1cnc2ccccc21")
    nme = next(a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == "N" and a.GetDegree() == 3)
    assert misplaced_indicated_hydrogen(mol, "1H-1,3-benzimidazole", {nme: 1}) == 0


def test_a_name_without_indicated_hydrogen_counts_nothing():
    mol = Chem.MolFromSmiles("c1ccc2ncccc2c1")
    assert misplaced_indicated_hydrogen(mol, "quinoline", {0: 1}) == 0


# -- the writers -------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("smiles,locant", [
    ("CC(=O)c1ccc2nc[nH]c2c1", 6),    # N-H meta to the acyl carbon's ring fusion side: 1H-...-6-yl
    ("CC(=O)c1ccc2[nH]cnc2c1", 5),    # the other tautomer: 1H-...-5-yl
])
def test_attachment_locant_follows_the_drawn_tautomer(smiles, locant):
    mol, ring, _nh, _n = _benzimidazole(smiles)
    attach = _benzo_attachment(mol, ring)
    assert rs._get_polycyclic_attachment_locant(mol, ring, attach, ring_name="1H-1,3-benzimidazole") == locant


def test_core_numbering_puts_locant_one_on_the_drawn_nh():
    # the benzimidazole of PubChem 142236568 ('...-1H-1,3-benzimidazol-6-yl}ethan-1-one'), decorated at C-2
    mol, ring, nh, n = _benzimidazole("CC1=CC=CC=C1C(=NC)C2=NC3=C(N2)C=C(C=C3)C(=O)C")
    attach = _benzo_attachment(mol, ring)
    c2 = next(i for i in ring if sum(1 for nb in mol.GetAtomWithIdx(i).GetNeighbors()
                                     if nb.GetIdx() in (nh, n)) == 2)
    pos, tail = rs._fused_heterocycle_core_numbering(mol, ring, attach, [c2])
    assert pos[nh] == 1 and pos[n] == 3
    assert tail == "1H-1,3-benzimidazol-6-yl"


@pytest.mark.parametrize("smiles,expected", [
    # PubChem 160225203's ring: the methyl sits at 6 when counted from the drawn N-H
    ("Cc1ccc2nc(C)[nH]c2c1", "6-methyl-1H-1,3-benzimidazol-2-yl"),
    ("Cc1ccc2[nH]c(C)nc2c1", "5-methyl-1H-1,3-benzimidazol-2-yl"),
])
def test_decorated_fused_prefix_follows_the_drawn_tautomer(smiles, expected):
    mol, ring, nh, n = _benzimidazole(smiles)
    c2 = next(i for i in ring if sum(1 for nb in mol.GetAtomWithIdx(i).GetNeighbors()
                                     if nb.GetIdx() in (nh, n)) == 2)
    parent = next(nb.GetIdx() for nb in mol.GetAtomWithIdx(c2).GetNeighbors() if nb.GetIdx() not in ring)
    frag = set(range(mol.GetNumAtoms())) - {parent}
    assert rs._decorated_fused_substituent_name(mol, frag, ring, c2) == expected
