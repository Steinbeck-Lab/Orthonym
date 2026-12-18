"""A walk name that starts at a branched attachment carbon is not the PIN.

The terminal-fragment writer names a group by its principal chain (method (1) of) and, where that deriver
declines, by the deepest chain that starts at the attachment (method (2)). (the Blue Book): "Method (1)
generates preferred IUPAC names" ('propan-2-yl (PIN) 1-methylethyl'). THE PRINCIPAL SUBSTITUENT CHAIN
, "the greater number of skeletal atoms, i.e., the longest chain", applies to both methods:
an attachment carbon with two acyclic carbon branches lies inside the longest chain ('butan-2-yl (preferred prefix)
1-methylpropyl'). The walk's name for such a group ('3-(dimethylamino)-1-[(2-hydroxyphenyl)methyl]-2-methyl-1-
phenylpropyl') shipped as a PIN; it is now recorded as a non-PIN part. A carboxy or cyano carbon is cited as a prefix
and is no chain atom ('(1S)-1-carboxyethyl' in a PIN).
"""
import pytest
from rdkit import Chem

from orthonym.cli import _tiered_namer
from orthonym.rules.terminal_fragment import _method_two_only

pytestmark = pytest.mark.unit


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, below_pin", [
    ("CCC(=O)OC(Cc1ccccc1O)(c1ccccc1)C(C)CN(C)C",
     "4-(dimethylamino)-1-(2-hydroxyphenyl)-3-methyl-2-phenylbutan-2-yl propanoate"),
    ("CCC(=O)OC(Cc1ccccc1)(c1ccccc1)C(C)(O)CN(C)C",
     "4-(dimethylamino)-3-hydroxy-3-methyl-1,2-diphenylbutan-2-yl propanoate"),
    ("CCC(=O)O[C@@](Cc1ccccc1O)(c1ccccc1)[C@@H](C)CN(C)C",
     "(2R,3S)-4-(dimethylamino)-1-(2-hydroxyphenyl)-3-methyl-2-phenylbutan-2-yl propanoate"),
])
def test_a_method_two_walk_name_is_no_pin(opsin_gate, smiles, below_pin):
    assert _tiered_namer("pin", "pin").name_tiered(smiles)["tier"] != "pin_verified"
    row = _tiered_namer("pin", "best-effort").name_tiered(smiles)
    assert row["name"] == below_pin and row["tier"] != "pin_verified", row


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [
    ("CCC(=O)O[C@@](Cc1ccccc1)(c1ccccc1)[C@@H](C)CN(C)C",
     "(2R,3S)-4-(dimethylamino)-3-methyl-1,2-diphenylbutan-2-yl propanoate"),
    ("CC(C)(C)OC(=O)c1ccccc1", "tert-butyl benzoate"),                        # a retained prefix, not a walk name
    ("C[C@H](C(=O)O)c1ccc(cc1)C(C)C", "(2S)-2-[4-(propan-2-yl)phenyl]propanoic acid"),
])
def test_the_pin_stays(opsin_gate, smiles, name):
    row = _tiered_namer("pin", "pin").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (name, "pin_verified")


def _group(smiles, attach):
    """``attach`` and every atom past it, cut from atom 0 (the parent)."""
    mol = Chem.MolFromSmiles(smiles)
    seen, stack = {0}, [attach]
    while stack:
        cur = stack.pop()
        if cur not in seen:
            seen.add(cur)
            stack.extend(nb.GetIdx() for nb in mol.GetAtomWithIdx(cur).GetNeighbors())
    return mol, seen - {0}


@pytest.mark.parametrize("smiles, attach, expected", [
    ("OC(C)CC", 1, True),            # butan-2-yl: two carbon branches
    ("OC(C)(C)C", 1, True),          # the walk's '1,1-dimethylethyl' (the retained 'tert-butyl' is another step)
    ("OCCC", 1, False),              # propyl: one branch, the chain ends at the attachment
    ("OC(C)C(=O)O", 1, False),       # 1-carboxyethyl: the carboxy carbon is no chain atom
    ("OC(C)C#N", 1, False),          # 1-cyanoethyl
    ("OC(C)C(=O)OC", 1, True),       # an ester carbon is a chain atom ('1-methoxy-1-oxopropan-2-yl')
    ("OC(c1ccccc1)C", 1, False),     # the phenyl ring is no chain branch
])
def test_method_two_only(smiles, attach, expected):
    mol, frag = _group(smiles, attach)
    assert _method_two_only(mol, frag, attach) is expected
