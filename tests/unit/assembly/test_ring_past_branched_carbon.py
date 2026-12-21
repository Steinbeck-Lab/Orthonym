"""A ring farther along the carbon group of a branched attachment carbon is named at the PIN tier.

The strict steps of the substituent namer give no name for a group whose attachment carbon (saturated, outside every
ring) holds two carbon branches and whose ring is not bonded to that carbon ('1-phenylpropan-2-yl',
'4-phenylbutan-2-yl'): a ring-bearing group they decline is refused. So the PIN tier gave no name for
'4-(1-phenylpropan-2-yl)phenol' or 'N-(4-phenylbutan-2-yl)acetamide', and the PINs of larger molecules with such a
group were lost (the default tier kept the name, labelled below the PIN).

The located namer that spells these groups at best-effort now also runs at the PIN tier for this shape
(``acyl_prefix.is_ring_past_branched_carbon``), after the strict steps declined the group. Book: "The principal
substituent chain" (the Blue Book), criteria (b) "the greater number of skeletal atoms, i.e., the longest chain",
(d) "the greater number of multiple bonds", (k) "the greatest number of substituents of any kind" and (l) "the lowest
locants for substituents"; the alkanyl form cites the free valence at a position other than 1.
OPSIN 2.9.0 reads each name back to the input's full InChIKey. With the shape left out of ``is_pin_fg_branch`` the PIN
rows abstain again.
"""
import pytest
from rdkit import Chem

from orthonym import Orthonym
from orthonym.assembly.acyl_prefix import is_ring_past_branched_carbon
from tests.support.rt_assert import assert_full_rt

pytestmark = pytest.mark.opsin_gate

PINS = [
    ("CC(Cc1ccccc1)c1ccc(O)cc1", "4-(1-phenylpropan-2-yl)phenol"),
    ("CC(CCc1ccccc1)NC(C)=O", "N-(4-phenylbutan-2-yl)acetamide"),
    ("CC(C(C)c1ccccc1)c1ccc(O)cc1", "4-(3-phenylbutan-2-yl)phenol"),
    ("CC(C)(Cc1ccccc1)c1ccc(O)cc1", "4-(2-methyl-1-phenylpropan-2-yl)phenol"),
    ("CC(CC(C)c1ccccc1)c1ccc(O)cc1", "4-(4-phenylpentan-2-yl)phenol"),
    ("CCC(CC(C)C1CCCCC1)C1CCC(O)CC1", "4-(5-cyclohexylhexan-3-yl)cyclohexan-1-ol"),
    ("CC(=O)OC1CCC(CC1)C(CC)CC(C)C1CCCCC1", "4-(5-cyclohexylhexan-3-yl)cyclohexyl acetate"),
    ("CC(Cc1ccccc1)Nc1ccccc1", "N-(1-phenylpropan-2-yl)aniline"),
    # the rest of the group: links through N and S (preferred prefixes 'anilino', 'benzenesulfonyl')
    ("CC(CNc1ccccc1)c1ccc(O)cc1", "4-(1-anilinopropan-2-yl)phenol"),
    ("CC(CS(=O)(=O)c1ccccc1)c1ccc(O)cc1", "4-[1-(benzenesulfonyl)propan-2-yl]phenol"),
    # three chains of seven atoms: (d) the double bond, then (k) two substituents over one
    ("C=CCC(CCC)(CCCc1ccccc1)c1ccc(O)cc1", "4-(7-phenyl-4-propylhept-1-en-4-yl)phenol"),
    # two chains of five atoms with two substituents each: (l) locants {3,4} before {3,5}
    ("CC(C(C(C)C)CCc1ccccc1)c1ccc(O)cc1", "4-[4-methyl-3-(2-phenylethyl)pentan-2-yl]phenol"),
    ("CC(C(C)(C)Cc1ccccc1)c1ccc(O)cc1", "4-(3,3-dimethyl-4-phenylbutan-2-yl)phenol"),
]

# names main already gave: the amine-name route of the decomposition engine (the hexan-2-yl row) and the strict
# steps (the rest); the same names as before
CONTROLS = [
    ("CC(CCC(C)c1ccccc1)NC(C)=O", "N-(5-phenylhexan-2-yl)acetamide"),
    ("CC(COc1ccccc1)c1ccc(O)cc1", "4-(1-phenoxypropan-2-yl)phenol"),
    ("CC(C=Cc1ccccc1)c1ccc(O)cc1", "4-(4-phenylbut-3-en-2-yl)phenol"),
    ("CC(CCc1ccc(O)cc1)c1ccccc1", "4-(3-phenylbutyl)phenol"),
]


@pytest.mark.unit
@pytest.mark.parametrize("smiles,expected", PINS + CONTROLS)
def test_the_group_gets_the_pin(smiles, expected):
    row = Orthonym(style="pin").name_tiered(smiles)
    assert (row["name"], row["tier"], row["is_pin"]) == (expected, "pin_verified", True), row
    assert_full_rt(expected, smiles)


def _group(smiles, attach, joint):
    """The group past the bond from atom ``joint`` to atom ``attach``."""
    mol = Chem.MolFromSmiles(smiles)
    seen, stack = {joint}, [attach]
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        stack.extend(nb.GetIdx() for nb in mol.GetAtomWithIdx(cur).GetNeighbors())
    return mol, sorted(seen - {joint})


@pytest.mark.unit
@pytest.mark.parametrize("smiles,attach,joint,expected", [
    ("CC(=O)NC(C)Cc1ccccc1", 4, 3, True),        # the ring one carbon past the branched carbon
    ("CC(=O)NC(C)CCC1CCCCC1", 4, 3, True),       # the ring at the end of the longer branch
    ("CC(=O)NC(C)(C)Cc1ccccc1", 4, 3, True),     # three carbon branches
    ("CC(=O)NC(C1CC1)c1ccccc1", 4, 3, False),    # the ring on the branched carbon: is_ring_on_branched_carbon
    ("CC(=O)NCCc1ccccc1", 4, 3, False),          # one carbon branch only
    ("CC(=O)NC(C)CC", 4, 3, False),              # no ring
    ("CC(=O)NC(O)Cc1ccccc1", 4, 3, False),       # a heteroatom on the attachment carbon
    ("CC(=O)NC1CC1Cc1ccccc1", 4, 3, False),      # the attachment carbon is a ring atom
    ("CC(=O)NC(=C)Cc1ccccc1", 4, 3, False),      # a double bond on the attachment carbon
    # three amide nitrogens in the group: no chain of four heterounits, the located namer names it
    ("CC(=O)NC(C)C(=O)NCC(=O)NCC(=O)NCc1ccccc1", 4, 3, True),
    # four: the chain may need a skeletal replacement ('a') name (the Blue Book; the
    # N-substituent group of), which the located namer does not build
    ("CC(=O)NC(C)C(=O)NCC(=O)NCC(=O)NCC(=O)NCc1ccccc1", 4, 3, False),
])
def test_the_shape(smiles, attach, joint, expected):
    mol, group = _group(smiles, attach, joint)
    assert is_ring_past_branched_carbon(mol, group, attach) is expected
