"""An acyl group on a ring nitrogen is a pseudoketone (``perception.hidden_amides``, ``rules.pseudoketones``).

"'Hidden' amides" (the Blue Book): "An N-acyl group attached to a nitrogen atom of a heterocyclic system
is now preferably named as a pseudoketone"; names it substitutively, every group on the acyl chain a
prefix: '3-methyl-4-(morpholin-4-yl)-2,2-diphenyl-1-(pyrrolidin-1-yl)butan-1-one', '1-(piperidin-1-yl)ethan-1-
one (PIN)', '1-(3,4-dihydroquinolin-1(2H)-yl)propan-1-one (PIN)'. Read as an amide, a substituted acyl
chain had no producer, and the clean-chain producer spelled a phenylacetyl or acryloyl chain as a plain alkanone.
"""
from __future__ import annotations

import pytest

from tests.support.pin_tiers import tier_row

PINS = [
    ("O=C(N1CCCC1)C(c1ccccc1)(c1ccccc1)C(C)CN1CCOCC1",
     "3-methyl-4-(morpholin-4-yl)-2,2-diphenyl-1-(pyrrolidin-1-yl)butan-1-one"),
    ("OCC(=O)N1CCCCC1", "2-hydroxy-1-(piperidin-1-yl)ethan-1-one"),
    ("ClCC(=O)N1CCCCC1", "2-chloro-1-(piperidin-1-yl)ethan-1-one"),
    ("NCC(=O)N1CCCCC1", "2-amino-1-(piperidin-1-yl)ethan-1-one"),
    ("C[C@H](Cl)C(=O)N1CCC[C@@H]1C", "(2S)-2-chloro-1-[(2S)-2-methylpyrrolidin-1-yl]propan-1-one"),
    ("CC(=O)CC(=O)N1CCCCC1", "1-(piperidin-1-yl)butane-1,3-dione"),
    # a senior group on the chain takes the suffix
    ("N#CCC(=O)N1CCCCC1", "3-oxo-3-(piperidin-1-yl)propanenitrile"),
    ("CC(=O)OCC(=O)N1CCCCC1", "2-oxo-2-(piperidin-1-yl)ethyl acetate"),
    # the clean class stays with the pseudoketone producer
    ("CCC(=O)N1CCCc2ccccc21", "1-(3,4-dihydroquinolin-1(2H)-yl)propan-1-one"),
    ("CC(=O)N1CCCCC1", "1-(piperidin-1-yl)ethan-1-one"),
]


@pytest.mark.opsin_gate
@pytest.mark.parametrize("tier", ["pin", "best-effort"])
@pytest.mark.parametrize("smiles,pin", PINS)
def test_the_acyl_chain_on_a_ring_nitrogen_is_the_ketone_parent(smiles, pin, tier):
    row = tier_row(smiles, tier)
    assert (row["name"], row["tier"]) == (pin, "pin_verified")


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles,wrong", [
    ("O=C(Cc1ccccc1)N1CCCCC1", "octan-1-one"),       # a ring in the acyl chain
    ("C=CC(=O)N1CCCCC1", "propan-1-one"),            # a double bond in the acyl chain
    ("O=C(CCC1CCCCC1)N1CCCCC1", "nonan-1-one"),
])
def test_the_clean_chain_producer_does_not_flatten_the_chain(smiles, wrong):
    for tier in ("pin", "best-effort"):
        assert wrong not in (tier_row(smiles, tier).get("name") or "")


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles,name", [
    # a heterone on an aromatic ring keeps the amide reading (its added hydrogen is kept)
    ("CCOc1ccccc1-n1c(C(C)N2CCN(C(=O)COc3ccc(Cl)cc3)CC2)nc2ccccc2c1=O",
     "2-(1-{4-[2-(4-chlorophenoxy)-1-oxoethyl]piperazin-1-yl}ethyl)-3-(2-ethoxyphenyl)quinazolin-4(3H)-one"),
])
def test_a_ring_heterone_keeps_its_added_hydrogen(smiles, name):
    assert tier_row(smiles, "best-effort")["name"] == name


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles,name", [
    ("CN1CCCC1C(=O)O", None),                                  # control: no acyl on the ring N
    ("CNC(=O)N1CCCCC1", "N-methylpiperidine-1-carboxamide"),   # a carbonyl between two nitrogens: no hidden amide
    ("COC(=O)N1CCCCC1", "methyl piperidine-1-carboxylate"),
    ("O=CN1CCCC1", "pyrrolidine-1-carbaldehyde"),              # a formyl group: the carbaldehyde
    ("CC(=O)N1CCCC1=O", "1-acetylpyrrolidin-2-one"),           # an N-acyl lactam
])
def test_other_carbonyls_on_a_ring_nitrogen_are_unchanged(smiles, name):
    row = tier_row(smiles, "pin")
    if name is not None:
        assert row["name"] == name


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles", [
    "CC(=S)N1CCCC1=S",              # an N-thioacyl thiolactam: the ring C=S is no acyl (ring parent)
    "ClCC(=S)N1CCCC1=S",
    "CC(=S)N1CCN(C(C)=O)CC1",       # a thioacyl prefix would be spelled '1-sulfanylideneethyl', not 'ethanethioyl'
])
def test_thioacyl_rows_keep_the_amide_reading(smiles):
    assert tier_row(smiles, "pin")["tier"] != "pin_verified"


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles,name", [
    # a spiro ring nitrogen keeps the amide reading: the ketone reading falls to an 'N-(acyl)' form there
    ("ClCC(=O)N1CCC2(CC1)CCN(CC2)C(C)=O", "3-acetyl-9-(2-chloro-1-oxoethyl)-3,9-diazaspiro[5.5]undecane"),
    ("CC(=O)N1CCC2(CC1)CCN(CC2)C(C)=O", "3,9-diacetyl-3,9-diazaspiro[5.5]undecane"),
])
def test_a_spiro_ring_nitrogen_keeps_its_name(smiles, name):
    assert tier_row(smiles, "best-effort")["name"] == name


@pytest.mark.unit
def test_a_ring_thione_beside_the_acyl_is_not_converted():
    # 'CC(=O)N1CCCC1=S': the ring C=S match names the same nitrogen as the acyl; only the match's own carbonyl moves
    from rdkit import Chem
    from orthonym.perception.functional_groups import detect_functional_groups
    mol = Chem.MolFromSmiles("CC(=O)N1CCCC1=S")
    found = detect_functional_groups(mol)
    assert len(found.get("ketone") or ()) == 1
    assert any(mol.GetAtomWithIdx(m[0]).IsInRing() for m in found.get("thioamide") or ())
