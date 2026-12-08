"""A chiral monosubstituted ring of one kind of substitutable hydrogen cites its descriptor without a locant.

The symmetric-parent rule omits the locant of the one substitution ('phenyloxirane (PIN)', the Blue Book; the rule
at), and a stereodescriptor takes a locant only "when such locants are present" (user decision
2026-12-07): '(R)-phenyloxirane', not '(2R)-2-phenyloxirane'. A ring with two kinds of position, or with a second
substitution, keeps every locant.
"""
import pytest

from orthonym.cli import _tiered_namer

pytestmark = pytest.mark.unit

BARE = {
    "c1ccccc1[C@@H]1CO1": "(R)-phenyloxirane",
    "C[C@@H]1CS1": "(R)-methylthiirane",
    "ClC[C@@H]1CO1": "(S)-(chloromethyl)oxirane",
    "OC(=O)[C@H]1CO1": "(R)-oxiranecarboxylic acid",
    "CCOC(=O)[C@H]1CO1": "ethyl (R)-oxiranecarboxylate",
    # an acyl prefix built from the acid keeps the bare descriptor, and the 'a' chain reads it
    "CC(C)C[C@H](NC(=O)[C@@H](NC(=O)[C@@H](NC(=O)C(C)C(=O)N[C@@H](Cc1ccccc1)C(=O)O)[C@@H](C)O)[C@H](C)O)C(=O)[C@H]1CO1":
        "(2S,8S,11S,14S)-2-benzyl-8-[(1R)-1-hydroxyethyl]-11-[(1S)-1-hydroxyethyl]-5,16-dimethyl-14-[(R)-"
        "oxiranecarbonyl]-4,6,9,12-tetraoxo-3,7,10,13-tetraazaheptadecan-1-oic acid",
    # the same reader takes any side chain whose name opens with a bare descriptor ('[(R)-hydroxy(phenyl)methyl]')
    "N=C(N)NCCC[C@@H](NC(=O)C[C@H](O)[C@@H](Cc1c[nH]c2ccccc12)NC(=O)CCNC(=O)[C@H](O)Cc1ccccc1)C(=O)N[C@@H](C(=O)O)"
    "[C@H](O)c1ccccc1":
        "(2R,5R,9S,10R,17R)-5-[3-(carbamimidoylamino)propyl]-9,17-dihydroxy-2-[(R)-hydroxy(phenyl)methyl]-10-"
        "[(1H-indol-3-yl)methyl]-4,7,12,16-tetraoxo-18-phenyl-3,6,11,15-tetraazaoctadecan-1-oic acid",
}
LOCANTED = {
    "C[C@H]1CCCO1": "(2S)-2-methyloxolane",
    "C[C@@H]1CO[C@H](C)O1": "(2S,4R)-2,4-dimethyl-1,3-dioxolane",
    "C[C@@H]1C[C@H]1C": "(1R,2R)-1,2-dimethylcyclopropane",
    "C[C@@]1(CC)CO1": "(2R)-2-ethyl-2-methyloxirane",
    "C[C@@H]1O[C@H]1C": "(2S,3S)-2,3-dimethyloxirane",
}


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", {**BARE, **LOCANTED}.items())
def test_the_pin_of_a_chiral_ring(opsin_gate, smiles, name):
    row = _tiered_namer("pin", "pin").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (name, "pin_verified")


@pytest.mark.parametrize("descriptors, locants, ok", [
    ([], [2], True),
    ([(2, "R")], [2], True),
    ([(2, "R")], [3], False),
    ([(2, "R"), (3, "S")], [2], False),
    ([(2, "E")], [2], False),
])
def test_the_descriptor_leaves_the_licence_free(descriptors, locants, ok):
    from orthonym.rules.bare_descriptor import bare_ring_descriptor_ok
    assert bare_ring_descriptor_ok(descriptors, locants) is ok
