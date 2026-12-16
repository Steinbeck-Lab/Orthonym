"""A whole-molecule name with fewer amide words than amide carbonyls is kept when the read-back proves it whole.

``decomposition.engine._name_quality_is_acceptable`` counts amide words in a name to spot a partial one. An amide on a
ring nitrogen is cited as an oxo prefix on a ring-1-yl group ('2-oxo-2-(pyrrolidin-1-yl)ethyl'), with no amide word, so
the right name of CC(=O)NCC(=O)N1CCCC1 was judged partial and a decomposition put 'N-acetamidoacetylpyrrolidine' in its
place, and the PIN was lost. The read-back (``_name_is_proven_complete``) now rescues such a name when the amide carbonyls the name cites with no
amide word (hidden amides, a carbamate ester's own carbonyl) make up the shortfall, for the pipeline's own top-level
name only: a decomposition candidate is never rescued, and inside a decomposition a long peptide would slow down."""
import pytest

from orthonym.cli import _tiered_namer


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [
    ("CC(=O)NCC(=O)N1CCCC1", "N-[2-oxo-2-(pyrrolidin-1-yl)ethyl]acetamide"),
    ("CC(=O)NCC(=O)N1CCOCC1", "N-[2-(morpholin-4-yl)-2-oxoethyl]acetamide"),
    ("CC(C)OC1=CC=C(C=C1)NC(=O)C(C)(C)C(=O)N2CCCCCC2",
     "3-(azepan-1-yl)-2,2-dimethyl-3-oxo-N-{4-[(propan-2-yl)oxy]phenyl}propanamide"),
    # esters (class 9) rank above amides (class 11), (the Blue Book)
    ("CN(C)C(=O)SC1=CC=C(C=C1)NC(=O)COC2=CC=C(C=C2)OCC3=CC=CC=C3",
     "S-(4-{2-[4-(benzyloxy)phenoxy]acetamido}phenyl) dimethylcarbamothioate"),
])
def test_a_ring_amide_beside_another_amide_keeps_its_pin(smiles, name):
    row = _tiered_namer("pin", "pin").name_tiered(smiles)
    assert row["name"] == name and row["tier"] == "pin_verified", row


@pytest.mark.parametrize("smiles, count", [
    ("CC(=O)NCC(=O)N1CCCC1", 1),                                      # an acyl on a ring N: a hidden amide
    ("CN(C)C(=O)Sc1ccc(NC(C)=O)cc1", 1),                              # the S-ester's own carbamothioate carbonyl
    ("CC(=O)NC1CC2CCCC(C1)N2C(=O)NC1CCCCC1", 0),                      # a urea on a ring N is neither
    ("CC(=O)NCC(=O)NC", 0),                                           # two plain amides
])
def test_the_amide_carbonyls_a_name_cites_without_an_amide_word(smiles, count):
    from rdkit import Chem
    from orthonym.decomposition.bond_cleavage import find_cleavable_bonds
    from orthonym.decomposition.engine import _wordless_amide_carbonyls
    mol = Chem.MolFromSmiles(smiles)
    amides = [b for b in find_cleavable_bonds(mol) if b.get("type") == "amide"]
    assert _wordless_amide_carbonyls(mol, amides) == count
