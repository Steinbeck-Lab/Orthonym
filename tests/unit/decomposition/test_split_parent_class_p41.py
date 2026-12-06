"""A bond split never names a parent whose principal characteristic group is junior to a
class present elsewhere in the molecule.

(the Blue Book '7 Acids', '9 Esters', '11 Amides'): an
acid is senior to an ester and to an amide. Splitting the amide C-N bond of a molecule that
also carries a carboxylic acid and naming '...carboxamide' with a 'carboxymethyl' prefix
gives a name that reads back to the molecule but is not its PIN (the acid is the parent,
the amide a carbamoyl prefix). The split declines; the best-effort tier keeps the acid
parent name it gives today (RT-exact)."""
import pytest

from orthonym import Orthonym
from orthonym.cli import _emit_tier_flags
from orthonym.jvm_budget import jvm_slots
from tests.support.rt_assert import name_is_rt_exact

pytestmark = pytest.mark.opsin_gate

ACID_AND_AMIDE = [
    # an amide split of a molecule with a carboxylic acid elsewhere
    "C1CCC(C1)SC2=C(C=CC(=N2)N3CCC[C@H](C3)CC(=O)O)C(=O)NC4CCCCC4",
    "C1CCC(C1)SC2=C(C=CC(=N2)N3CCC[C@H](C3)CC(=O)O)C(=O)NC4C5CCC6C4C[C@](C5)(CC6)OC(F)F",
]


def _row(smiles, tier):
    with jvm_slots(1, purpose="split-p41"):
        if tier == "pin":
            return Orthonym().name_tiered(smiles)
        return Orthonym(style="pin", **_emit_tier_flags(tier)).name_tiered(smiles)


@pytest.mark.parametrize("smiles", ACID_AND_AMIDE)
def test_the_amide_is_not_the_parent_when_an_acid_is_present(smiles):
    row = _row(smiles, "pin")
    name = row.get("name") or ""
    assert not name.endswith("carboxamide"), (name, row["tier"])
    assert row["tier"] == "abstain", row      # the acid-parent name is not certified a PIN
    be = _row(smiles, "best-effort")
    assert be["tier"] != "abstain" and name_is_rt_exact(be["name"], smiles), be
    assert be["name"].endswith("acetic acid"), be["name"]


def test_an_acyl_on_a_senior_amine_fragment_is_kept():
    # The amide assembler cuts the acyl from an amine fragment that is not a simple amine;
    # the parent is then that fragment (a sulfonic acid, class 7), so the split
    # is not junior and stays. Its nitrogen is not a suffix nitrogen of that parent, and is
    # cited as the method-(1) acylamino prefix, not as a float of the acyl in front of the
    # whole name ('N-(3α-hydroxy-7-oxo-5β-cholan-24-oyl)-2-aminoethane-1-sulfonic acid'):
    # 'Substituents of the types -NH-CO-R and -NH-SO2-R' (the Blue Book):
    # "(1) substitutively, by using a prefix formed by changing the final letter 'e' in the
    # complete name of the amide to 'o', thus changing the suffixes 'amide' and
    # 'carboxamide' into 'amido' and 'carboxamido'" ... "Method (1) generates preferred
    # IUPAC names.". Leads program item 43a (change-asserted-value): the old
    # expectation ended in '-2-aminoethane-1-sulfonic acid'; the new name is OPSIN 2.9.0
    # full-InChIKey exact (fresh java run, an InChIKey) and stays on the
    # sulfonic acid parent. Mutation check: ``engine.nacyl_float_as_acylamino`` returning
    # None brings the float back and fails this test.
    smiles = ("C[C@H](CCC(=O)NCCS(=O)(=O)O)[C@H]1CC[C@H]2[C@@H]3C(=O)C[C@@H]4C[C@H](O)"
              "CC[C@]4(C)[C@H]3CC[C@]12C")
    be = _row(smiles, "best-effort")
    assert be["name"] == "2-(3α-hydroxy-7-oxo-5β-cholan-24-amido)ethane-1-sulfonic acid", be["name"]
    assert name_is_rt_exact(be["name"], smiles)


@pytest.mark.parametrize("smiles,senior", [
    ("NCC1CCOC1=O", "primary_amine"),     # a lactone is a heterocycle (class 9)
    ("NCC1CCNC1=O", "primary_amine"),     # a lactam likewise (class 11)
    ("CCOC(=O)CCN", "ester"),             # an acyclic ester
])
def test_cyclic_esters_and_amides_are_not_the_senior_class(smiles, senior):
    from rdkit import Chem
    from orthonym.decomposition.engine import _molecule_principal_group
    assert _molecule_principal_group(Chem.MolFromSmiles(smiles)) == senior


@pytest.mark.parametrize("smiles,ending", [
    # an anion is senior to every suffix class (classes 4-6): the
    # acetate (glycinate) parent stays; spelled as the systematic '(...amido)acetate' since E-AA / DT4 F2
    ("C[C@H](CCC(=O)NCC(=O)[O-])[C@H]1CC[C@H]2[C@@H]3C(=O)C[C@@H]4C[C@H](O)CC[C@]4(C)"
     "[C@H]3CC[C@]12C", "-24-amido)acetate"),
    # primary and secondary alcohols are one class: the lactam parent stays (named by the lactam namer since lane
    # nal, '3-hydroxy-1-[...]piperidin-2-one', the acyl group a prefix)
    ("CC[C@H](C)C[C@H](C)C[C@H](CO)C[C@@H](C)/C=C(C)/C=C(C)/C=C/C=C/C(=O)N1CCCC(O)C1=O",
     "]piperidin-2-one"),
])
def test_ions_and_one_class_subtypes_do_not_rule_out_a_split(smiles, ending):
    be = _row(smiles, "best-effort")
    assert be["name"].endswith(ending), be["name"]
    assert name_is_rt_exact(be["name"], smiles)


def test_the_cut_group_is_not_a_class_elsewhere():
    # the amide a split cuts is the split's own group; only the other groups can rule
    # the split out (the heptanoyl pyrrolizinone keeps its acyl-on-amine split)
    from rdkit import Chem
    from orthonym.decomposition.engine import _molecule_principal_group
    mol = Chem.MolFromSmiles("CCCCCCC(=O)NC1=CC(=O)[C@@H]2CCCN12")
    carbonyl = 6
    assert mol.GetAtomWithIdx(carbonyl).GetSymbol() == "C"
    assert _molecule_principal_group(mol) == "secondary_amide"
    assert _molecule_principal_group(mol, {carbonyl}) != "secondary_amide"


# --- The three paths the class check did not judge (quick-wins Q6) -------------------
# Each produced only names that a read-back stopped; they no longer produce them.

def test_a_roles_swapped_ester_split_does_not_glue_the_acyloxy_prefix():
    # '(acetyloxy)(2R,3R)-2-(3,4-dihydroxyphenyl)-3,5,7-trihydroxy-...' : the glued
    # acyloxy prefix had no locant and the esterified O stayed a hydroxy (a different
    # molecule). The glue is gone; the split still names the bond with the original
    # atom roles (the assembly the glue used to fall through to), so the names the
    # read-back accepted from that assembly are kept (a vinca dimer bromide of the
    # class sample keeps its RT-exact best-effort name).
    from rdkit import Chem
    from orthonym.decomposition import engine as E
    from orthonym.decomposition.bond_cleavage import find_cleavable_bonds
    m = Chem.MolFromSmiles("CC(=O)O[C@H]1C(=O)c2c(O)cc(O)cc2O[C@@H]1c1ccc(O)c(O)c1")
    swapped = [b for b in find_cleavable_bonds(m) if b.get("roles_swapped")]
    assert swapped, "witness lost its roles-swapped ester bond"
    for b in swapped:
        name = E._try_single_bond_decompose(m, b)
        assert name is None or "(acetyloxy)" not in name, name


def test_the_polyamide_assembler_cites_only_what_it_can_place():
    from orthonym.decomposition.fragment_assembly import _assemble_multi_amide
    acid = ({"smiles": "CC(=O)O", "side": "acid"}, "acetic acid")
    # a diamine core needs N/N' locants: decline
    assert _assemble_multi_amide(
        [({"smiles": "NCCN", "side": "middle"}, "ethane-1,2-diamine"), acid, acid]) is None
    # a fragment that is not an acyl group would be dropped: decline
    assert _assemble_multi_amide(
        [({"smiles": "NC1CCCCC1", "side": "middle"}, "cyclohexanamine"), acid,
         ({"smiles": "NCC", "side": "amine"}, "ethanamine")]) is None
    # one N, acyl groups only: built
    assert _assemble_multi_amide(
        [({"smiles": "NC1CCCCC1", "side": "middle"}, "cyclohexanamine"), acid, acid]) \
        == "N,N-diacetylcyclohexanamine"
