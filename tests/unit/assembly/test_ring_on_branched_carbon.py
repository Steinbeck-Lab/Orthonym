"""A ring on a branched acyclic attachment carbon is named at the PIN tier.

The strict steps of the substituent namer gave no name for an N-group such as 'cyclopropyl(phenyl)methyl' (an acyclic
carbon that holds a ring and a second carbon branch), so the amide namer dropped the group and the PIN tier gave no
name: 'N-[cyclopropyl(4-methylphenyl)methyl]-4-(2,2-dimethylpropanamido)butanamide' was a lost PIN. When the molecule
was large enough for the decomposition engine, that engine built the group from a name string instead and shipped
'N-(dicyclopropylphenylmethyl)acetamide' as a PIN, without the enclosing marks the Blue Book requires.

The located namer that spells these groups at best-effort now also runs at the PIN tier for this shape
(``acyl_prefix.is_ring_on_branched_carbon``), after the strict steps declined the group. Book:
(the Blue Book) "For mononuclear parent hydrides with two or more substituents ... The second and further
substituents are each enclosed with parentheses even for simple substituents"; 'cyclopropyl(phenyl)methanol (PIN)'
; '(4-methylphenyl)di(phenyl)methyl (preferred prefix)'. OPSIN 2.9.0 reads each name back to the
input's full InChIKey (fresh java run outside the engine). With the shape left out of ``is_pin_fg_branch`` the PIN rows
abstain again and the dicyclopropyl row is the unenclosed name.
"""
import pytest
from rdkit import Chem

from orthonym import Orthonym
from orthonym.assembly.acyl_prefix import is_ring_on_branched_carbon
from tests.support.rt_assert import assert_full_rt

pytestmark = pytest.mark.opsin_gate

PINS = [
    ("CC(=O)NC(C1CC1)c1ccccc1", "N-[cyclopropyl(phenyl)methyl]acetamide"),
    ("CC(=O)NC(C1CCC1)c1ccccc1", "N-[cyclobutyl(phenyl)methyl]acetamide"),
    ("CC(=O)NC(C1CC1)C1CCCCC1", "N-[cyclohexyl(cyclopropyl)methyl]acetamide"),
    ("CC(=O)NC(C1CC1)C1CC1", "N-(dicyclopropylmethyl)acetamide"),
    ("CC1=CC=C(C=C1)C(C2CC2)NC(=O)CCCNC(=O)C(C)(C)C",
     "N-[cyclopropyl(4-methylphenyl)methyl]-4-(2,2-dimethylpropanamido)butanamide"),
    ("CC(=O)NC(C(C)C)c1ccccc1", "N-(2-methyl-1-phenylpropyl)acetamide"),
    ("CC(=O)NC(C1CC1)(C1CC1)c1ccccc1", "N-[dicyclopropyl(phenyl)methyl]acetamide"),
    ("CC(=O)NC(C1CC1)(C1CC1)C1CCC1", "N-[cyclobutyldi(cyclopropyl)methyl]acetamide"),
    ("CC(=O)N(C)C(C1CC1)c1ccccc1", "N-[cyclopropyl(phenyl)methyl]-N-methylacetamide"),
]

# groups the strict steps already name: the same names as before
CONTROLS = [
    ("CC(=O)NC(c1ccccc1)c1ccccc1", "N-(diphenylmethyl)acetamide"),
    ("CC(=O)NC(C)c1ccc(C)cc1", "N-[1-(4-methylphenyl)ethyl]acetamide"),
    ("CC(=O)NC(C1CCCCC1)c1ccccc1", "N-[cyclohexyl(phenyl)methyl]acetamide"),
]


@pytest.mark.unit
@pytest.mark.parametrize("smiles,expected", PINS + CONTROLS)
def test_the_group_on_the_branched_carbon_gets_the_pin(smiles, expected):
    row = Orthonym(style="pin").name_tiered(smiles)
    assert (row["name"], row["tier"], row["is_pin"]) == (expected, "pin_verified", True), row
    assert_full_rt(expected, smiles)


def _group(smiles, attach):
    mol = Chem.MolFromSmiles(smiles)
    n = next(nb.GetIdx() for nb in mol.GetAtomWithIdx(attach).GetNeighbors() if nb.GetSymbol() == "N")
    seen, stack = {n}, [attach]
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        stack.extend(nb.GetIdx() for nb in mol.GetAtomWithIdx(cur).GetNeighbors())
    return mol, sorted(seen - {n})


@pytest.mark.unit
@pytest.mark.parametrize("smiles,attach,expected", [
    ("CC(=O)NC(C1CC1)c1ccccc1", 4, True),        # a ring and a second carbon branch
    ("CC(=O)NC(C(C)C)c1ccccc1", 4, True),        # a ring and a branched chain
    ("CC(=O)NCC1CC1", 4, False),                 # one carbon branch only
    ("CC(=O)NC(O)c1ccccc1", 4, False),           # a heteroatom on the attachment carbon
    ("CC(=O)NC(C)CC", 4, False),                 # no ring
    ("CC(=O)NC1CC1C", 4, False),                 # the attachment carbon is a ring atom
])
def test_the_shape(smiles, attach, expected):
    mol, group = _group(smiles, attach)
    assert is_ring_on_branched_carbon(mol, group, attach) is expected


# The located namer breaks a chain tie by naming each branch, and an amino branch reached the text converter
# (hetero_chain_prefix.fragment_parent_to_prefix -> substituent_naming.parent_to_prefix) with its capped name only:
# 'N-methylmethanamine' -> 'amino-N-methylmethyl', 'methanamine' -> 'aminomethyl' (a carbon joint assumed). The gate
# refused the names and the propoxyphene esters lost their PIN. Joined at the nitrogen the converter declines, and
# substituent_enumerator._name_amino_branch names the group from the structure ('bis(dimethylamino) (preferred
# prefix)', the Blue Book). The two 1-phenylpropyl rows of the same census family keep main's shorter-chain name
# (lead L-CHAINLEN) and are not asserted here.
@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [
    ("CCC(=O)O[C@@](Cc1ccccc1)(c1ccccc1)[C@@H](C)CN(C)C",
     "(2R,3S)-4-(dimethylamino)-3-methyl-1,2-diphenylbutan-2-yl propanoate"),
    ("CCC(=O)O[C@](Cc1ccccc1)(c1ccccc1)[C@H](C)CN(C)C",
     "(2S,3R)-4-(dimethylamino)-3-methyl-1,2-diphenylbutan-2-yl propanoate"),
    ("CCC(=O)OC(Cc1ccccc1)(c1ccccc1)C(C)CNC", "3-methyl-4-(methylamino)-1,2-diphenylbutan-2-yl propanoate"),
])
def test_an_amino_branch_keeps_the_pin(opsin_gate, smiles, name):
    from orthonym.cli import _tiered_namer
    for tier in ("pin", "best-effort"):
        row = _tiered_namer("pin", tier).name_tiered(smiles)
        assert (row["name"], row["tier"]) == (name, "pin_verified"), (tier, row)


@pytest.mark.unit
@pytest.mark.parametrize("smiles, attach, parent_name, declined", [
    ("CCN(C)C", 2, "N-methylmethanamine", True),     # dimethylamino joined at the N
    ("CCNC", 2, "methanamine", True),                # methylamino joined at the N
    ("CCNc1ccccc1", 2, "aniline", False),            # 'anilino' (the converter's own retained prefix)
    ("CCN(C)c1ccccc1", 2, "N-methylaniline", False),
    ("CCCN", 1, "methanamine", False),               # joined at the carbon: 'aminomethyl' is right
])
def test_an_amine_joined_at_its_nitrogen(smiles, attach, parent_name, declined):
    from orthonym.assembly.hetero_chain_prefix import amine_joined_at_nitrogen, fragment_parent_to_prefix
    mol = Chem.MolFromSmiles(smiles)          # the group is everything past the bond from atom 1 to ``attach``
    seen, stack = {1}, [attach]
    while stack:
        cur = stack.pop()
        if cur not in seen:
            seen.add(cur)
            stack.extend(nb.GetIdx() for nb in mol.GetAtomWithIdx(cur).GetNeighbors())
    group = sorted(seen - {1})
    assert amine_joined_at_nitrogen(parent_name, mol, group, attach) is declined
    if declined:
        assert fragment_parent_to_prefix(mol, group, attach, parent_name, 1) is None
