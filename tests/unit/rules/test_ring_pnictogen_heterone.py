"""Ring P, As and Sb heterones take the suffix on the Hantzsch-Widman ring (rules/ring_pnictogen_heterone.py).

"Phosphine oxides and chalcogen analogues" (the Blue Book): "Method (3) leads to preferred IUPAC
names", the heterone suffix on λ5-phosphane; the ring forms are named on the heterocycle: '1,3,2λ5-dioxaphosphepan-2-one
(PIN)', '2,4,6-triethoxy-1,3,5,2λ5,4λ5,6λ5-triazatriphosphinane-2,4,6-trione (PIN)'
("Substitutive nomenclature, suffix mode"). Every expected name below reads back through OPSIN
2.9.0 to the input (internal notes). A ring heterone atom that also carries
a nitrogen, halogen, hydroxy, sulfanyl or S-carbon ligand, or an ester ligand on a ring with no ring O or N, is named
the same way below the PIN: the book prints no such ring.
"""
import pytest
from rdkit import Chem

from orthonym.rules.ring_pnictogen_heterone import name_ring_pnictogen_heterone

pytestmark = pytest.mark.unit


def _named(smiles):
    """``(name, labelled below the PIN)`` of the producer."""
    from orthonym.metrics import provenance as pv
    pv.clear_provenance()
    name = name_ring_pnictogen_heterone(Chem.MolFromSmiles(smiles))
    return name, name is not None and name in pv.get_provenance().get("non_pin_labels", ())


@pytest.mark.parametrize("smiles, expected", [
    ("C1CCOP(=O)(OC1)", "1,3,2λ5-dioxaphosphepan-2-one"),                                   # the book's ring (P-H)
    ("CCOP1(=O)NP(=O)(OCC)NP(=O)(OCC)N1",
     "2,4,6-triethoxy-1,3,5,2λ5,4λ5,6λ5-triazatriphosphinane-2,4,6-trione"),                 # the book's three sites
    ("CP1(=O)CCCCC1", "1-methyl-1λ5-phosphinan-1-one"),
    ("CP1(=S)CCCCC1", "1-methyl-1λ5-phosphinane-1-thione"),
    ("C1CCOP(=O)(OC1)C(Cl)Cl", "2-(dichloromethyl)-1,3,2λ5-dioxaphosphepan-2-one"),
    ("C1CNP(=S)(N1)OC2=CC=CC=C2", "2-phenoxy-1,3,2λ5-diazaphospholidine-2-thione"),
    ("C1N(CP(=[Se])(CN1C2=CC=C(C=C2)Br)C3=CC=CC=C3)C4=CC=C(C=C4)Br",
     "1,3-bis(4-bromophenyl)-5-phenyl-1,3,5λ5-diazaphosphinane-5-selone"),
    ("c1ccccc1[As]1(=O)OCCO1", "2-phenyl-1,3,2λ5-dioxarsolan-2-one"),
    ("CP1(=O)CCC(O)CC1", "4-hydroxy-1-methyl-1λ5-phosphinan-1-one"),                       # alcohols are junior
    ("CC1CCOP(=O)(C)O1", "2,4-dimethyl-1,3,2λ5-dioxaphosphinan-2-one"),                      # prefixes decide
    ("CP1(=O)CC(CC)CC(C)C1", "3-ethyl-1,5-dimethyl-1λ5-phosphinan-1-one"),
    # four sites: the 'a' of 'tetra' is elided before 'one' (the Blue Book)
    ("CP1(=O)CP(C)(=O)CP(C)(=O)CP(C)(=O)C1",
     "1,3,5,7-tetramethyl-1λ5,3λ5,5λ5,7λ5-tetraphosphocane-1,3,5,7-tetrone"),
])
def test_the_heterone_takes_the_suffix_with_the_pin_label(smiles, expected):
    assert _named(smiles) == (expected, False)


@pytest.mark.parametrize("smiles, expected", [
    ("C1CCC(CC1)NP2(=O)OCCCO2", "2-(cyclohexylamino)-1,3,2λ5-dioxaphosphinan-2-one"),        # an N ligand
    ("C1C(COP(=S)(O1)Cl)(CBr)CBr", "5,5-bis(bromomethyl)-2-chloro-1,3,2λ5-dioxaphosphinane-2-thione"),  # a halogen
    ("CC1(C)COP(=O)(O)OC1", "2-hydroxy-5,5-dimethyl-1,3,2λ5-dioxaphosphinan-2-one"),          # an acid OH
    ("C1CCN(CC1)P1(=S)SCCS1", "2-(piperidin-1-yl)-1,3,2λ5-dithiaphospholane-2-thione"),
    ("C1CCP(=O)(OC)CC1", "1-methoxy-1λ5-phosphinan-1-one"),                                   # ester, no ring O/N
])
def test_the_unprinted_ligand_classes_are_named_below_the_pin(smiles, expected):
    assert _named(smiles) == (expected, True)


@pytest.mark.parametrize("smiles", [
    "CC(=O)OC1CCP(C)(=O)CC1",            # an ester: the senior class takes the suffix, the heterone is 'oxo'
    "CC1(C)CC(=O)CCP1(=O)c1ccccc1",      # a ring ketone competes ('...-1λ5-phosphinane-1,4-dione', another producer)
    "CC(=O)OP1(=O)OC(C)(C)C(C)(C)O1",    # an acyl on the P oxygen: a mixed anhydride
    "COP1(=O)OCCO1.Cl",                  # two fragments
    "CP1(=O)CCP(=S)(C)CC1",              # an =O site and an =S site
    "C1CCOP(=O)(OC1)OP(=O)(O)O",         # a P-O-P link
    "COP(=O)(OC)CC1CCP(=O)(C)CC1",       # an acyclic P atom beside the ring
    "CP1(=O)CCC=CC1",                    # an unsaturated ring (hydro prefixes, not built here)
    "CP1(=O)CCCCCCCCCC1",                # eleven ring atoms: no Hantzsch-Widman name
    "CP1(=O)CC[S](=O)CC1",               # an S=O elsewhere
    "C[S]1(C)CCP(C)(=O)CC1",             # another λ ring atom (a λ4 S): its λ would be lost
    "CP1(=O)CCC(CC1)B(O)O",              # a boronic acid: a class senior to the heterone
    "OP1(=O)OP(=O)(OP(=O)(O1)O)O",       # no carbon: a preselected name at most, from the inorganic namers
])
def test_the_producer_declines(smiles):
    assert _named(smiles)[0] is None


def test_a_ring_p_heterone_cited_as_a_substituent_keeps_the_ring_name():
    """The ester's alcohol part is named by the full namer (its heterone takes the suffix), so the ester's group word
    is built from the structure: the Hantzsch-Widman ring with λ5 ('1-methyl-1-oxo-1λ5-phosphinan-4-yl'), never the
    replacement form 'phosphacyclohexan-4-yl' (a ring of at most ten members has a Hantzsch-Widman PIN)."""
    from orthonym.assembly.substituent_enumerator import name_substituent
    mol = Chem.MolFromSmiles("CP1(=O)CCC(O)CC1")
    o = next(a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == "O" and a.GetTotalNumHs() == 1)
    c = mol.GetAtomWithIdx(o).GetNeighbors()[0].GetIdx()
    frag = [a.GetIdx() for a in mol.GetAtoms() if a.GetIdx() != o]
    assert name_substituent(mol, frag, c, allow_mancude=True) == "1-methyl-1-oxo-1λ5-phosphinan-4-yl"


def test_has_ring_heterone_reads_the_p_sites():
    """The amide assembler refuses the N-acyl float on an amine part whose name cites a ring heterone suffix
    (decomposition/amine_suffix.py); the P, As and Sb sites count as such a heterone."""
    from orthonym.rules.ring_chalcogen_oxide import has_ring_heterone
    assert has_ring_heterone(Chem.MolFromSmiles("CP1(=O)CCC(N)CC1"))
    assert has_ring_heterone(Chem.MolFromSmiles("NC1CCS(=O)(=O)C1"))
    assert not has_ring_heterone(Chem.MolFromSmiles("CP1CCC(N)CC1"))


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, expected, tier", [
    ("CP1(=O)CCCCC1", "1-methyl-1λ5-phosphinan-1-one", "pin_verified"),
    ("CC(=O)OC1CCP(C)(=O)CC1", "1-methyl-1-oxo-1λ5-phosphinan-4-yl acetate", "pin_verified"),
    # an amide or sulfonamide is senior to the heterone (the Blue Book above): the ring is the
    # N-substituent with its heterone as 'oxo', its group built from the amine part's structure
    ("O=C(NC1CCP(C)(=O)CC1)c1ccccc1", "N-(1-methyl-1-oxo-1λ5-phosphinan-4-yl)benzamide", "pin_verified"),
    ("O=C(NC1CCP(C)(=O)CC1)C1CCCCC1", "N-(1-methyl-1-oxo-1λ5-phosphinan-4-yl)cyclohexanecarboxamide", "pin_verified"),
    ("CS(=O)(=O)NC1CCP(C)(=O)CC1", "N-(1-methyl-1-oxo-1λ5-phosphinan-4-yl)methanesulfonamide", "pin_verified"),
])
def test_the_pin_tier(smiles, expected, tier):
    from orthonym.cli import _tiered_namer
    row = _tiered_namer("pin", "pin").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (expected, tier), row


@pytest.mark.opsin_gate
def test_an_unprinted_ligand_class_is_below_the_pin_at_best_effort():
    from orthonym.cli import _tiered_namer
    row = _tiered_namer("pin", "best-effort").name_tiered("ClCCN(CCCl)P1(=O)NCCCO1")
    assert (row["name"], row["tier"]) == ("2-[bis(2-chloroethyl)amino]-1,3,2λ5-oxazaphosphinan-2-one",
                                          "systematic_verified"), row


def test_a_ring_heterone_amine_fragment_carries_its_group_word():
    from orthonym.decomposition.amine_suffix import with_ring_heterone_group
    from orthonym.decomposition.fragment_assembly import _amine_to_prefix
    name = with_ring_heterone_group("4-amino-1-methyl-1λ5-phosphinan-1-one", "CP1(=O)CCC(N)CC1")
    assert name == "4-amino-1-methyl-1λ5-phosphinan-1-one"
    assert _amine_to_prefix(name) == "1-methyl-1-oxo-1λ5-phosphinan-4-yl"
    plain = with_ring_heterone_group("cyclohexanamine", "NC1CCCCC1")         # no ring heterone: unchanged
    assert getattr(plain, "group_word", None) is None and _amine_to_prefix(plain) == "cyclohexyl"


def test_a_sulfonamide_whose_amine_gives_no_prefix_names_nothing():
    """The bare parent would drop the amine part ('methanesulfonamide' for a whole N-substituted molecule)."""
    from orthonym.decomposition.fragment_assembly import _assemble_sulfonamide
    assert _assemble_sulfonamide({"acid": "methanesulfonic acid",
                                  "amine": "4-amino-1-methyl-1λ5-phosphinan-1-one"}, "pin") is None
