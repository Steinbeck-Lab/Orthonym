"""A free valence inside the principal chain of a substituent, beside a one-carbon functional branch.

"THE PRINCIPAL SUBSTITUENT CHAIN" (b), "the greater number of skeletal atoms, i.e., the longest chain"
(the Blue Book). ``rules.terminal_fragment`` and the decorated-chain composer count the chain from the free
valence and cite a one-carbon functional branch as an acyl-type prefix ('benzoyl', 'carbamoyl', 'iminomethyl'); where
the chain through that carbon is the longer one, their name is not the PIN, and the default tier shipped it as
pin_verified (PubChem 56590449, 166853046, 23803183). An amide carbon at the end of a chain is named by 'amino' and
'oxo', 'carbamoyl' on a nonterminal atom of the chain (the Blue Book, "Substituents of the types -CO-NH2
and -CO-CO-NH2": "method (1) is preferred for chains ... method (2) ... on nonterminal atoms of carbon chains").
"""
import pytest
from rdkit import Chem

from orthonym.assembly.free_valence_chain import free_valence_inside_chain

pytestmark = pytest.mark.unit


def _branch(smiles, attach_map=1):
    """(mol, fragment atoms, attach atom) of the branch drawn from the atom mapped ``attach_map``; the atom mapped 9 is
    the rest of the molecule (left out of the fragment)."""
    mol = Chem.MolFromSmiles(smiles)
    attach = next(a.GetIdx() for a in mol.GetAtoms() if a.GetAtomMapNum() == attach_map)
    rest = next(a.GetIdx() for a in mol.GetAtoms() if a.GetAtomMapNum() == 9)
    frag = [a.GetIdx() for a in mol.GetAtoms() if a.GetIdx() != rest]
    return mol, frag, attach


@pytest.mark.parametrize("smiles,inside", [
    ("CCN/C(c1ccccc1)=[CH:1]/C(=O)c1ccccc1Cl.[O:9]", True),      # aroyl branch: the chain runs through the C=O
    ("CC[CH:1](C(=O)NC)[O:9]", True),                             # amide carbon at the end of the longer chain
    ("CC[CH:1](C=N)[O:9]", True),                                 # imine carbon
    ("CC[C:1](CC)(C(N)=O)[O:9]", False),                          # 'carbamoyl' on a nonterminal atom (5 against 4)
    ("C[C:1](C)(C)[O:9]", False),                                 # tert-butyl: no functional branch
    ("CCC(=O)[CH:1](C)[O:9]", False),                             # the ketone carbon has a chain beyond it
    ("C[CH:1](C#N)C[O:9]", False),                                # nitrile carbon: 'cyano'
])
def test_free_valence_inside_chain(smiles, inside):
    mol, frag, attach = _branch(smiles)
    assert free_valence_inside_chain(mol, frag, attach) is inside


@pytest.mark.opsin_gate
def test_the_default_tier_names_the_longest_chain_or_declines():
    from orthonym import Orthonym
    from tests.support.rt_assert import name_best_effort
    amide = "CCC(C(=O)NC1=NC(=CS1)C2=CC(=C(C=C2)OC)OC)OC(=O)C3=C4CN(CCC4=NC5=CC=CC=C53)CC"
    row = Orthonym().name_tiered(amide)
    assert (row["tier"], row["name"]) == ("pin_verified", "1-{[4-(3,4-dimethoxyphenyl)-1,3-thiazol-2-yl]amino}-1-oxo"
                                          "butan-2-yl 2-ethyl-1,2,3,4-tetrahydrobenzo[b][1,6]naphthyridine-10-carboxylate")
    ketone = "CCN/C(=C(\\C(=O)C1=CC=CC=C1Cl)/OC(=O)C)/C2=CC=CC=C2"
    assert Orthonym().name_tiered(ketone)["tier"] != "pin_verified"      # the shorter chain is no PIN any more
    assert name_best_effort(ketone)["name"] == ("(1E)-3-(2-chlorophenyl)-1-(ethylamino)-3-oxo-1-phenylprop-1-en-2-yl "
                                                "acetate")
