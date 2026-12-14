"""A group cut out for a substituent prefix keeps its hydrogen where RDKit cannot mark the cut bond.

The prefix of a group is made from its parent hydride, the group with a hydrogen atom in place of the bond to the rest
of the molecule ('H2Tl– thallanyl (preselected prefix)', the Blue Book). Thallium has no default valence in
RDKit, so the plain fragment '[Br][Tl]' of C6F5-Tl-Br read back as TlBr ('bromo-λ1-thallane') and gave a wrong prefix,
and the molecule went without a name. 'gallanyl', 'indiganyl' and 'thallanyl' are preselected prefixes
(the Blue Book), so a substituted one is a compound prefix in enclosing marks."""
import pytest
from rdkit import Chem

from orthonym.assembly.fragment_cap import capped_fragment_smiles
from orthonym.assembly.naming_utils import get_multiplier_prefix, needs_brackets
from orthonym.assembly.substituent_naming import _fg_enclose
from orthonym.cli import _tiered_namer


def _group(smiles, symbol):
    mol = Chem.MolFromSmiles(smiles)
    hub = next(a for a in mol.GetAtoms() if a.GetSymbol() == symbol)
    group = [hub.GetIdx()] + [n.GetIdx() for n in hub.GetNeighbors() if n.GetSymbol() in ("Br", "I")]
    return mol, group


def test_the_cut_bond_on_thallium_becomes_hydrogen():
    mol, group = _group("C1(=C(C(=C(C(=C1F)F)[Tl]Br)F)F)F", "Tl")
    assert Chem.CanonSmiles(capped_fragment_smiles(mol, group)) == Chem.CanonSmiles("Br[TlH]")
    mol, group = _group("C1[C@H](N1[TlH]I)C(=O)O", "Tl")
    assert Chem.CanonSmiles(capped_fragment_smiles(mol, group)) == Chem.CanonSmiles("I[TlH2]")


def test_an_atom_rdkit_marks_keeps_the_plain_fragment():
    mol = Chem.MolFromSmiles("C[Si](C)(C)c1ccccc1")
    assert capped_fragment_smiles(mol, [0, 1, 2, 3]) is None        # silicon: read back as a radical
    mol = Chem.MolFromSmiles("CCc1ccccc1")
    assert capped_fragment_smiles(mol, [0, 1]) is None              # carbon: hydrogen back on reading


def test_a_metal_without_a_parent_hydride_keeps_the_plain_fragment():
    mol = Chem.MolFromSmiles("c1ccccc1[Hg]Cl")                      # mercury is named by additive nomenclature
    assert capped_fragment_smiles(mol, [6, 7]) is None


@pytest.mark.parametrize("prefix", ["boranyl", "boranylidene", "alumanylidene", "gallanyl", "gallanylidene",
                                    "indiganyl", "indiganylidene", "thallanyl", "thallanylidene", "plumbylidene"])
def test_group_13_hydride_prefixes(prefix):
    """Preselected prefixes (the Blue Book): simple alone, compound substituted."""
    assert not needs_brackets(prefix)
    assert needs_brackets("methyl" + prefix)


@pytest.mark.parametrize("prefix", ["boranyl", "alumanyl", "gallanyl", "indiganyl", "thallanyl"])
def test_two_group_13_hydride_groups_take_bis(prefix):
    """ 'dialumanyl' is the group of dialumane, as 'disulfanyl' is -SSH, so two groups are 'bis'."""
    assert get_multiplier_prefix(2, prefix) == "bis"


@pytest.mark.parametrize("inner", ["trimethylsilyl", "trimethylstannyl", "dimethylthallanyl", "hydroxymethyl"])
def test_a_compound_inner_prefix_is_enclosed(inner):
    """(the Blue Book): 'Parentheses are used around compound ... and complex ... prefixes'."""
    assert _fg_enclose(inner) == f"({inner})"
    assert _fg_enclose("methyl") == "methyl"


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [
    ("C1(=C(C(=C(C(=C1F)F)[Tl]Br)F)F)F", "1-(bromo-λ2-thallanyl)-2,3,4,5,6-pentafluorobenzene"),   # PubChem 135046489
    ("C1[C@H](N1[TlH]I)C(=O)O", "(2S)-1-(iodothallanyl)aziridine-2-carboxylic acid"),               # PubChem 164131395
])
def test_thallium_groups_are_named(smiles, name):
    assert _tiered_namer("pin", "best-effort").name_tiered(smiles)["name"] == name


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, part", [
    ("OC(=O)CC=[Tl]C", "3-(methylthallanylidene)propanoic acid"),
    ("OC(=O)c1ccc(cc1)S[Tl](C)C", "[(dimethylthallanyl)sulfanyl]"),
    ("OC(=O)c1ccc(cc1)S[Sn](C)(C)C", "[(trimethylstannyl)sulfanyl]"),
])
def test_a_substituted_hydride_group_is_enclosed(smiles, part):
    assert part in _tiered_namer("pin", "best-effort").name_tiered(smiles)["name"]
