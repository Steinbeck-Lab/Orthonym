"""A ring heterone in a fused system: its own indicated hydrogen, the merged lambda token, and hydrazone class names.

The heterone's parent hydride is the λ hydride: "After the maximum number of noncumulative double bonds has been assigned,
any ring atom with a bonding number of three or higher connected to adjacent ring atoms by single bonds only and carrying
one or more hydrogen atoms, is designated by the indicated hydrogen symbol H" (the Blue Book;
'2H-5λ4-dibenzo[b,d]thiophene (PIN)'), and the suffix '-one' replaces the hydrogen atoms of the λ atom ('1H-1λ4-
thiophen-1-one (PIN)', '5H-λ6-thianthrene-5,5-dione (PIN)'). The λ token joins the benzo heteroatom locants
('1λ4,5-benzodithiepine (PIN)'; a benzo name standing alone has no brackets, '2H-1,3,2-benzodioxabismole').
A hydrazone's preferred name is substitutive, not 'propanal hydrazone' ('Hydrazones').
"""
import pytest
from rdkit import Chem

from orthonym.rules.fused_rings import _mancude_indicated_h_count


def _count(smiles):
    mol = Chem.MolFromSmiles(smiles)
    ring = {a for r in mol.GetRingInfo().AtomRings() for a in r}
    return _mancude_indicated_h_count(mol, ring)


@pytest.mark.parametrize("smiles, count", [
    ("c1cc[nH]c1", 1),                       # pyrrole
    ("c1ccoc1", 0),                          # furan
    ("c1ccc2[nH]ccc2c1", 1),                 # indole
    ("O=S1(=O)C=Cc2ccccc21", 1),             # 1-benzothiophene 1,1-dioxide: the λ site takes its indicated hydrogen
    ("O=S1C=Cc2ccccc21", 1),                 # the 1-oxide
    ("O=S1(=O)c2ccccc2Cc2ccccc21", 0),       # thioxanthene dioxide: the λ parent is fully mancude, 9H is a CH2
    ("O=S1(=O)Oc2cccc3cccc1c23", 1),         # the sultone '2H-2λ6-naphtho[1,8-cd][1,2]oxathiole-2,2-dione (PIN)'
    ("O=S1(=O)Nc2cccc3cccc1c23", 0),         # the sultam '1λ6-naphtho[1,8-cd][1,2]thiazole-1,1(2H)-dione (PIN)'
    ("CN=S1(=O)C=Cc2ccccc21", 0),            # an exocyclic =N on the sulfur: no heterone site, not eligible
])
def test_the_mancude_indicated_hydrogen_count(smiles, count):
    assert _count(smiles) == count


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [
    ("BrC1=CS(=O)(=O)C2=CC=CC=C12", "3-bromo-1H-1λ6-benzothiophene-1,1-dione"),
    ("C1C2=C(C=CC(=C2)Cl)S(=O)(=O)N1", "5-chloro-2,3-dihydro-1H-1λ6,2-benzothiazole-1,1-dione"),
    ("C1C2=CC=CC=C2CS1(=O)=O", "1,3-dihydro-2H-2λ6-benzothiophene-2,2-dione"),
    ("O=C1NS(=O)(=O)c2ccccc12", "1H-1λ6,2-benzothiazole-1,1,3(2H)-trione"),
    ("CS1(=O)=NCc2ccccc21", "1-methyl-3H-1λ6,2-benzothiazol-1-one"),
])
def test_the_fused_heterone_takes_the_pin(opsin_gate, smiles, name):
    from orthonym import Orthonym
    row = Orthonym(style="pin").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (name, "pin_verified")


@pytest.mark.opsin_gate
def test_thioxanthene_dioxide_takes_added_hydrogen_on_its_carbon():
    """Thioxanthene dioxide: the λ parent takes no indicated hydrogen (count 0 above), so the suffix takes added hydrogen
    at C9: '10λ6-thioxanthene-10,10(9H)-dione' ('Added indicated hydrogen', the Blue Book, "preferred over the use
    of nondetachable hydro prefixes"; 'naphthalen-1(2H)-one (PIN)'). Moved on 2026-12-04 from the catalogue's
    '9H-10λ6-thioxanthene-10,10-dione' below the PIN: an independent count of the λ parent (no orthonym code) predicts
    added hydrogen for this skeleton, and the indicated-hydrogen spelling reads as 'indicated elsewhere' against it. The
    excess-hydrogen record itself is pinned by test_fused_hydro_indicated_hydrogen.py."""
    from orthonym import Orthonym
    row = Orthonym(style="pin").name_tiered("O=S1(=O)c2ccccc2Cc2ccccc21")
    assert (row["name"], row["tier"]) == ("10λ6-thioxanthene-10,10(9H)-dione", "pin_verified")


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [
    ("C1=CC=C2C(=C1)C=NS(=O)(=O)O2", "2H-1,2λ6,3-benzoxathiazine-2,2-dione"),
    ("C1=CC=C2C(=C1)NS(=O)(=O)O2", "1,2λ6,3-benzoxathiazole-2,2(3H)-dione"),
    ("O=S1(=O)C=CC=Cc2ccccc21", "1H-1λ6-benzothiepine-1,1-dione"),
    ("O=S1(=O)Oc2ccccc2O1", "2H-1,3,2λ6-benzodioxathiole-2,2-dione"),     # the catalogue's bracketed locants
    ("C1=CC=C2C(=C1)C3=C(S2(=O)=O)C=CC=N3", "5H-5λ6-[1]benzothieno[3,2-b]pyridine-5,5-dione"),   # a fusion prefix
])
def test_the_lambda_token_joins_the_benzo_locants(opsin_gate, smiles, name):
    from orthonym import Orthonym
    row = Orthonym(style="pin").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (name, "pin_verified")


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles", [
    "C/C(=N\\N)/C(/C)=N/N",                  # the stereo step rewrites the descriptor block after the handler
    "CC(=NN)C(C)=NN",
    "NN=C1CCCCC1=NN",
    "NN=C1CCS(=O)(=O)C1",                    # beside a ring heterone the hydrazone is the prefix 'hydrazinylidene'
])
def test_a_functional_class_hydrazone_name_is_not_the_pin(opsin_gate, smiles):
    from orthonym import Orthonym
    assert Orthonym(style="pin").name_tiered(smiles)["tier"] != "pin_verified"


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [
    ("CC=NN", "ethylidenehydrazine"),
    ("O=C1CCC(=NN)CC1", "4-hydrazinylidenecyclohexan-1-one"),
])
def test_a_substitutive_hydrazone_name_keeps_the_pin(opsin_gate, smiles, name):
    from orthonym import Orthonym
    row = Orthonym(style="pin").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (name, "pin_verified")


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles", [
    "O=[Se]1C=Cc2ccccc21",
    "O=[Se]1(=O)C=Cc2ccccc21",
    "C1C2=CC=CC=C2C[Se]1=O",
    "O=[Te]1C=Cc2ccccc21",                   # the catalogue path
])
def test_a_selenium_or_tellurium_fused_heterone_stays_below_the_pin(opsin_gate, smiles):
    """Thioketone oxides word the ring heterone for a ring -SO- or -SO2-; Se and Te are named by analogy."""
    from orthonym import Orthonym
    assert Orthonym(style="pin").name_tiered(smiles)["tier"] != "pin_verified"


@pytest.mark.opsin_gate
def test_an_ion_with_a_heterone_suffix_and_an_ionic_prefix_stays_below_the_pin_form():
    """Anions and cations rank above the ketone class: the sulfonate is the parent, so the name
    with the heterone suffix and a 'sulfonato' prefix keeps the base tier, not the preferred-name form."""
    from orthonym import Orthonym
    from orthonym.tiers import emit_tier_flags
    row = Orthonym(style="pin", **emit_tier_flags("best-effort")).name_tiered(
        "[Na+].[O-]S(=O)(=O)CCCN1C(=O)c2ccccc2S1(=O)=O")
    assert row["tier"] == "systematic_verified", row


@pytest.mark.opsin_gate
def test_a_hydrazone_class_name_in_a_mixture_is_not_the_pin(opsin_gate):
    from orthonym import Orthonym
    assert Orthonym(style="pin").name_tiered("CC(=NN)C(C)=NN.c1ccccc1")["tier"] != "pin_verified"


def test_a_bracketed_benzo_prefix_of_a_larger_fusion_name_keeps_its_lambda_token():
    """The locants of a bracketed benzo PREFIX ('[1,2]benzothiazolo[...]') belong to the component, not to the fused system:
    no merge there (the token stays at the front of the name)."""
    from orthonym.rules.lambda_convention import merge_lambda_into_benzo_locants
    mol = Chem.MolFromSmiles("O=C1NS(=O)(=O)c2ccccc12")
    s = next(a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == "S")
    n = next(a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == "N")
    ring = {i for r in mol.GetRingInfo().AtomRings() for i in r}
    locs = {i: 9 for i in ring}
    locs.update({s: 1, n: 2})
    assert merge_lambda_into_benzo_locants("[1,2]benzothiazole", mol, ring, locs) == "1λ6,2-benzothiazole"
    assert merge_lambda_into_benzo_locants("[1,2]benzothiazolo[2,3-a]pyridine", mol, ring, locs) is None
