"""A lactam with an acyl group on its ring nitrogen is named on the lactam ring, the acyl group a prefix.

Heading "'Hidden' amides" (the Blue Book),: "An N-acyl group attached to a nitrogen atom of a
heterocyclic system is now preferably named as a pseudoketone";: "Cyclic anhydrides, esters and amides are
named as pseudoketones; the resulting names are preferred IUPAC names";: "There is no seniority order difference
between ketones and pseudoketones. When necessary, the maximum number of carbonyl groups ..., the seniority order
between chains and rings ... are considered";: "N > P > ... > C. This criterion is applied ... to choose between
rings and chains". The acyl prefix is named from its
acid: 'benzoyl (preferred prefix)', 'cyclohexanecarbonyl (preferred prefix)', '(chloroacetyl)oxyl
(PIN)'. "In cyclic pseudoketones, the prefix 'oxo' and/or acyl group prefixes are used to denote a carbonyl group"
, and "the traditional way of using acyl groups derived from acyclic carboxylic acids to name ketones,
pseudoketones, and heterones is maintained"; a hidden-amide C=O stands as an acyl prefix in a printed PIN
('1-[4-(3,4-dihydroisoquinoline-2(1H)-carbonyl)piperidin-1-yl]-...octan-1-one (PIN)'). The sentence that keeps
acyl prefixes for hidden amides to general nomenclature is about an acyl C=O that is the one suffix candidate
('1-(piperidin-1-yl)ethan-1-one (PIN)'); here the lactam C=O is the suffix. A lactam with a C-acyl group on its
nitrogen and no other C=O or heterone is named however large it is.
"""
import pytest
from rdkit import Chem

from orthonym.assembly.handlers.lactam import _holds_the_only_carbonyls
from orthonym.cli import _tiered_namer
from orthonym.rules.lactams import is_heterone_atom, is_monocyclic_lactam, ring_n_acyl_prefix

PIN = {
    "O=C1CCCN1C(=O)c1ccccc1": "1-benzoylpyrrolidin-2-one",
    "O=C1CCCCN1C(=O)C1CCCCC1": "1-(cyclohexanecarbonyl)piperidin-2-one",
    "CC(C)(C)C(=O)N1C(=O)CC1(C)C": "1-(2,2-dimethylpropanoyl)-4,4-dimethylazetidin-2-one",
    "O=C1CCCN1C(=O)CCl": "1-(chloroacetyl)pyrrolidin-2-one",
    "C1CCC(=O)N(CC1)C(=O)CC1=CC=CC=C1": "1-(phenylacetyl)azepan-2-one",
    "C1CCC(=O)N(CC1)C(=O)C1=CC=C(C=C1)N": "1-(4-aminobenzoyl)azepan-2-one",
    "O=C1CCCN1C(=O)c1ccc(Cl)cc1": "1-(4-chlorobenzoyl)pyrrolidin-2-one",
    "O=C1CCCN1C(=O)c1ccc(cc1)[N+](=O)[O-]": "1-(4-nitrobenzoyl)pyrrolidin-2-one",
    # four heterounits in the acyl chain: a skeletal replacement ('a') prefix (the Blue Book)
    "O=C1CCCN1C(=O)CCOCCOCCOCCOC": "1-(2,5,8,11-tetraoxatetradecan-14-oyl)pyrrolidin-2-one",
    "O=C1CCCN1C(=O)CCSCCSCCSCCSC": "1-(2,5,8,11-tetrathiatetradecan-14-oyl)pyrrolidin-2-one",
}

UNCHANGED = {
    "CCCCCC(=O)N1CCCCC1=O": "1-hexanoylpiperidin-2-one",
    # a second ketone: a tie that the lactam ring wins over a chain ('3-(2-oxopropyl)piperidin-2-one (PIN)',
    # the Blue Book) and, as a heterocycle, over a carbocycle
    "O=C1CCCN1CC(C)=O": "1-(2-oxopropyl)pyrrolidin-2-one",
    "O=C1CCCN1C1CCC(=O)CC1": "1-(4-oxocyclohexyl)pyrrolidin-2-one",
    # an alkoxycarbonyl group is no C-acyl group
    "COC(=O)N1CCCC1=O": "methyl 2-oxopyrrolidine-1-carboxylate",
}

# the acyl chain holds a second C=O: as many C=O as the ring, or more ('1-(2-oxopyrrolidin-1-yl)butane-1,3-dione');
# not decided by the lactam namer
NOT_THE_LACTAM = [
    "O=C1CCCN1C(=O)CC(C)=O",
    # a ring sulfone holds two doubly bonded oxygen atoms ("the maximum number of carbonyl groups or doubly bonded
    # oxygen atoms", the Blue Book)
    "O=C(C1CS(=O)(=O)C1)N1CCC1=O",
    "O=C(C1CCS(=O)(=O)C1)N1CCCC1=O",
    "O=C(c1ccc(cc1)C1CCS(=O)(=O)C1)N1CCCC1=O",
    # the same sulfone drawn charge-separated
    "[O-][S+2]1([O-])CCC(C1)C(=O)N1CCCC1=O",
    "O=C(c1ccc(cc1)C1CC[S+2]([O-])([O-])C1)N1CCCC1=O",
    "O=C1CCCN1C(=O)C(C)=O",
    "O=C1CCCN1C(=O)c1ccc(C(C)=O)cc1",
    "O=C1CCCN1C(=O)CCCc1ccc(C(C)=O)cc1",
]


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", PIN.items())
def test_the_lactam_ring_is_the_parent_and_the_acyl_group_its_prefix(opsin_gate, smiles, name):
    for tier in ("pin", "best-effort"):
        row = _tiered_namer("pin", tier).name_tiered(smiles)
        assert (row["name"], row["tier"]) == (name, "pin_verified"), (tier, row["name"], row["tier"])


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", UNCHANGED.items())
def test_names_that_were_right_are_unchanged(opsin_gate, smiles, name):
    for tier in ("pin", "best-effort"):
        row = _tiered_namer("pin", tier).name_tiered(smiles)
        assert (row["name"], row["tier"]) == (name, "pin_verified"), (tier, row["name"], row["tier"])


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles", NOT_THE_LACTAM)
def test_an_acyl_group_with_a_second_carbonyl_is_not_the_lactam_namer_s(opsin_gate, smiles):
    row = _tiered_namer("pin", "pin").name_tiered(smiles)
    assert not (row["tier"] == "pin_verified" and row["name"].endswith("-2-one")), row["name"]

# a -CHO group on a ring nitrogen is an aldehyde, senior to the lactam ("The suffix 'carbaldehyde' is used when the
# -CHO group is attached to ... a heteroatom", the Blue Book; "aldehydes are senior to ketones"): the
# PIN is '2-oxopyrrolidine-1-carbaldehyde', so '1-formylpyrrolidin-2-one' is no PIN
RING_N_FORMYL = ["C1CC(=O)N(C1)C=O", "CC1CCCC(=O)N1C=O", "C1CCC(=O)N(CC1)C=O", "CN(C)C=C1CCN(C=O)C1=O",
                 "S=CN1CCCC1=O"]


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles", RING_N_FORMYL)
def test_a_formyl_group_on_the_ring_nitrogen_is_no_pin_of_the_lactam(opsin_gate, smiles):
    for tier in ("pin", "best-effort"):
        row = _tiered_namer("pin", tier).name_tiered(smiles)
        assert row["tier"] != "pin_verified", (tier, row["name"], row["tier"])


# the acid of the acyl group has four NH units in its chain and is named without the 'a' block its PIN needs
# ('3-({2-[...]}amino)propanoic acid', not '4,7,10,13-tetraazatetradecanoic acid'): the acyl prefix built from that
# name is no PIN prefix, so the lactam name is no PIN
NESTED_ACID = ["O=C1CCCN1C(=O)CCNCCNCCNCCNC", "O=C1CCCN1C(=O)CNCCNCCNCCNC"]


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles", NESTED_ACID)
def test_an_acyl_prefix_from_an_acid_without_its_a_name_is_no_pin_prefix(opsin_gate, smiles):
    for tier in ("pin", "best-effort"):
        row = _tiered_namer("pin", tier).name_tiered(smiles)
        assert row["tier"] != "pin_verified", (tier, row["name"], row["tier"])


def _acyl(smiles):
    mol = Chem.MolFromSmiles(smiles)
    info = is_monocyclic_lactam(mol)
    n = info["nitrogen_idx"]
    ring = set(info["ring_atoms"])
    c = next(nb.GetIdx() for nb in mol.GetAtomWithIdx(n).GetNeighbors() if nb.GetIdx() not in ring)
    side, stack = set(), [c]
    while stack:
        i = stack.pop()
        if i in side or i in ring:
            continue
        side.add(i)
        stack.extend(nb.GetIdx() for nb in mol.GetAtomWithIdx(i).GetNeighbors())
    return ring_n_acyl_prefix(mol, side, c, n)


def test_the_acyl_prefix():
    assert _acyl("O=C1CCCN1C(=O)c1ccccc1") == "benzoyl"
    assert _acyl("O=C1CCCN1C(=O)CCl") == "chloroacetyl"
    assert _acyl("CC(C)(C)C(=O)N1C(=O)CC1(C)C") == "(2,2-dimethylpropanoyl)"
    # a second C=X in the group: the parent is in question (the namer's refusal word)
    assert _acyl("O=C1CCCN1C(=O)CC(C)=O") == "substituent"
    assert _acyl("O=C(C1CCS(=O)(=O)C1)N1CCCC1=O") == "substituent"
    # no C-acyl group: formyl, carbamoyl, alkoxycarbonyl, an alkyl group
    for smiles in ("O=CN1CCCC1=O", "NC(=O)N1CCCC1=O", "COC(=O)N1CCCC1=O", "CN1CCCC1=O"):
        assert _acyl(smiles) is None, smiles


def test_the_lactam_ring_holds_the_only_carbonyls():
    def holds(smiles):
        mol = Chem.MolFromSmiles(smiles)
        return _holds_the_only_carbonyls(mol, is_monocyclic_lactam(mol))
    assert holds("O=C1CCCN1C(=O)c1ccccc1") and holds("O=C1CCCN1C(=O)c1ccc(cc1)[N+](=O)[O-]")
    # no C-acyl group on the nitrogen: the size guard stays
    assert not holds("O=C1CC(c2ccccc2)CN1Cc1ccccc1") and not holds("COC(=O)N1CCCC1=O")
    # a second C=O or a heterone
    assert not holds("O=C1CCCN1C(=O)CCCc1ccc(C(C)=O)cc1")
    assert not holds("O=C1CCCN1C(=O)c1ccc(cc1)C1CCS(=O)(=O)C1")
    assert not holds("O=C1CC(C2CCS(=O)(=O)C2)CN1C(=O)c1ccccc1")


def test_a_heterone_atom_in_either_drawing():
    def heterones(smiles):
        return sorted(a.GetSymbol() for a in Chem.MolFromSmiles(smiles).GetAtoms() if is_heterone_atom(a))
    assert heterones("O=S1(=O)CCCC1") == heterones("[O-][S+2]1([O-])CCCC1") == ["S"]
    assert heterones("O=[S]1CCCC1") == heterones("[O-][S+]1CCCC1") == ["S"]
    # a C=O, a nitro group and an N-oxide are no heterone
    assert heterones("CC(=O)C") == heterones("C[N+](=O)[O-]") == heterones("[O-][n+]1ccccc1") == []
