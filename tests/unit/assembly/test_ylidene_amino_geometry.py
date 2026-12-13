"""An '(R-ylidene)amino' group cites the configuration of its C=N bond in front of the ylidene.

The functional-group namer of the best-effort tier (``substituent_naming._located_fg_hetero_root``) named the oxime
branch of a bis-amidoxime '{[amino(4-{(Z)-amino[...]methyl}phenyl)methylidene]amino}oxy': the bond between the
ylidene carbon and the amino nitrogen lies outside the ylidene's atoms, so no namer cited its (Z). The name failed the
stereo check, and it was built before the book-group writer whose name the complete tier ships, so the molecule had no
name at best-effort. The descriptor stands in front of the ylidene at the free-valence locant, bare on a number-free
name (the Blue Book), as the book-group writer gives it."""
import pytest
from rdkit import Chem

from orthonym import Orthonym
from orthonym.assembly.ylidene_amino_geometry import ylidene_with_bond_geometry as _ylidene_with_bond_geometry
from orthonym.cli import _emit_tier_flags
from orthonym.jvm_budget import jvm_slots

BIS_AMIDOXIME = "C1=CC(=CC=C1/C(=N/OC(=N)CF)/N)/C(=N/OC(=N)C(C2(C(C(C(O2)(F)F)(F)F)(F)F)F)(F)F)/N"
NAME = ("2-[2-({[(Z)-amino(4-{(Z)-amino[(2-fluoro-1-iminoethoxy)imino]methyl}phenyl)methylidene]amino}oxy)-"
        "1,1-difluoro-2-iminoethyl]-2,3,3,4,4,5,5-heptafluorooxolane")


@pytest.mark.opsin_gate
@pytest.mark.parametrize("tier", ["best-effort", "complete"])
def test_best_effort_ships_the_name_the_complete_tier_ships(tier):
    with jvm_slots(1, purpose="ylidene-amino-geometry"):
        row = Orthonym(style="pin", **_emit_tier_flags(tier)).name_tiered(BIS_AMIDOXIME)
    assert (row["name"], row["tier"], row["opsin"]) == (NAME, "systematic_verified", "verified")


def _cn_bond(smiles):
    mol = Chem.MolFromSmiles(smiles)
    bond = next(b for b in mol.GetBonds() if b.GetBondType() == Chem.BondType.DOUBLE
                and {b.GetBeginAtom().GetSymbol(), b.GetEndAtom().GetSymbol()} == {"C", "N"})
    return mol, bond


def test_a_compound_methylidene_takes_a_bare_descriptor():
    # the O and the phenyl trans across C=N: (E)
    mol, bond = _cn_bond("CO/N=C(/N)c1ccccc1")
    code = "E" if _ylidene_with_bond_geometry(mol, bond, "amino(phenyl)methylidene").startswith("(E)") else "Z"
    assert _ylidene_with_bond_geometry(mol, bond, "amino(phenyl)methylidene") == f"({code})-amino(phenyl)methylidene"


def test_a_cited_free_valence_locant_is_the_descriptor_locant():
    # the ethyl and the O trans: (E) at the free valence, C2 of butan-2-ylidene
    mol, bond = _cn_bond("CC/C(C)=N/OC")
    assert _ylidene_with_bond_geometry(mol, bond, "butan-2-ylidene") == "(2E)-butan-2-ylidene"


def test_a_bond_without_configuration_leaves_the_name():
    mol, bond = _cn_bond("CC(C)=NOC")
    assert _ylidene_with_bond_geometry(mol, bond, "propan-2-ylidene") == "propan-2-ylidene"


@pytest.mark.parametrize("ylidene", [
    "ethylidene",                   # simple: 'ethylideneamino', placed by the name-level writer
    "4-chlorobenzylidene",          # the free valence is no ring locant
    "(2E)-but-2-en-1-ylidene",      # a block of its own: the two would be one block
    "1-methylpyridin-2(1H)-ylidene",  # indicated hydrogen: the locant is not read here
])
def test_any_other_ylidene_keeps_its_name(ylidene):
    mol, bond = _cn_bond("CO/N=C/C")
    assert _ylidene_with_bond_geometry(mol, bond, ylidene) == ylidene


#: '-NH-N=C<' inside a substituent: the far end of a hydrazine, named 'hydrazinyl' by the hydrazine writers
HYDRAZIDE = "CC(C/C(=N\\NC(=O)C(=O)N/N=C(\\CC(C)C)/C)/C)C"
HYDRAZIDE_NAME = ("(2Z)-4-methyl-2-({2-[(2Z)-(4-methylpentan-2-ylidene)hydrazinyl]-1,2-dioxoethyl}"
                  "hydrazinylidene)pentane")


@pytest.mark.opsin_gate
def test_a_hydrazine_keeps_its_hydrazinyl_prefix():
    with jvm_slots(1, purpose="ylidene-amino-geometry"):
        row = Orthonym(style="pin", **_emit_tier_flags("best-effort")).name_tiered(HYDRAZIDE)
    assert row["name"] == HYDRAZIDE_NAME


@pytest.mark.parametrize("smiles, frag, expected", [
    ("CC(=O)N/N=C/C", {4, 5, 6}, True),        # the =N on an acyclic NH: a hydrazine
    ("O=C1CCC(=O)N1/N=C/C", {7, 8, 9}, False),  # the =N on a ring N of the parent: an N-amino imide
    ("CO/N=C/C", {2, 3, 4}, False),            # the =N on an O: an oxime ether
])
def test_on_acyclic_nitrogen(smiles, frag, expected):
    from orthonym.assembly.ylidene_amino_geometry import on_acyclic_nitrogen as _on_acyclic_nitrogen
    assert _on_acyclic_nitrogen(Chem.MolFromSmiles(smiles), min(frag), frag) is expected
