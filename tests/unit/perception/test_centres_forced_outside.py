"""A ring atom whose double bond goes outside its centres part in every Kekulé structure is held out of the mean.

'Mancude rings and ring systems' (the Blue Book): a duplicate atom of a mancude ring gets the mean of
"what it would have if the double bonds were located at each of the possible positions". A double bond that no Kekulé
structure moves into the ring has one position, so its duplicate is the atom at the other end. centres 1.2.1 averaged it
over the atom's neighbours in the part, and the bridge missed two cases: the bond to N of 2,1,3-benzothiadiazole is
aromatic in RDKit (not an explicit double bond), and an indenone's ring C=O passes the part's matching test. Both labels
below are those of the literal rule worked by hand, of rdCIPLabeler and of OPSIN's reading of the 1.1.0 names."""
import pytest
from rdkit import Chem

from orthonym.perception.stereo import assign_stereochemistry


@pytest.mark.parametrize("smiles, atom, label", [
    ("C1[C@H](C2=C(C=CC3=NSN=C32)NC1=O)C4=CN=CC=C4", 1, "S"),                 # PubChem 136811442 (benzothiadiazole)
    ("CC1=C([C@@H](C2=C(N1)C3=CC=CC=C3C2=O)C4=CN=CC=C4)C(=O)C", 3, "S"),    # PubChem 139085495 (indenone)
])
def test_the_centre_beside_a_forced_double_bond(smiles, atom, label):
    mol = Chem.MolFromSmiles(smiles)
    assign_stereochemistry(mol)
    assert mol.GetAtomWithIdx(atom).GetProp("_CIPCode") == label
