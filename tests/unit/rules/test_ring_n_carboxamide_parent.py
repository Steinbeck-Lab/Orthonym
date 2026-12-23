"""A carboxamide on a ring nitrogen is a ring carboxamide (``rules.amide_parent.ring_n_carboxamide_ring_atom``).

(the Blue Book): "The suffix 'carboxamide' is always used to name amides with the –CO-NH2 group
attached to a ring, ring system, or to a heteroacyclic parent", 'piperidine-1-carboxamide (PIN)'; its acid is a
carboxylic acid ('pyrrolidine-1-carboxylic acid (PIN)'), senior to the carbonic acid reading. Ranked as a
one-carbon chain amide, it lost to a formamide group it carries, and the method (1) prefix 'N-...formamido' (
, "Method (1) generates preferred IUPAC names") was refused; the chain-amide namer wrote 'N-methyl-1-[...
piperidin-1-yl]formamide'. As a parent it must still be strictly senior to every carboxamide of the molecule, those in a
cited group included. The reading is used at the PIN tier only; a wider tier asks the PIN tier.
"""
from __future__ import annotations

import pytest

from tests.support.pin_tiers import tier_row

#: PubChem CID 176987764, a PIN of 1.1.0
CID_176987764 = "CCC1=CC(=CC=C1)NC(=O)N2CCC(CC2)C3=CC=C(C4=C(C=CC=C34)C)N(C=O)C(CCC=O)C(=O)N(C)F"


@pytest.mark.opsin_gate
@pytest.mark.parametrize("tier", ["pin", "best-effort"])
@pytest.mark.parametrize("smiles,pin", [
    (CID_176987764, "N-(3-ethylphenyl)-4-[4-(N-{1-[fluoro(methyl)amino]-1,5-dioxopentan-2-yl}formamido)-5-methyl"
                    "naphthalen-1-yl]piperidine-1-carboxamide"),
    # method (1): the amide named in full, 'e' to 'o' (an acyl on the anilino N makes it an amide)
    ("CCCNC(=O)N1CCC(CC1)N(C(C)=O)c1ccccc1", "4-(N-phenylacetamido)-N-propylpiperidine-1-carboxamide"),
    ("CNC(=O)N1CCCCC1", "N-methylpiperidine-1-carboxamide"),
    ("CNC(=O)n1ccnc1", "N-methyl-1H-imidazole-1-carboxamide"),
    ("CNC(=O)N1CCC(NC(C)=O)CC1", "4-acetamido-N-methylpiperidine-1-carboxamide"),
])
def test_the_ring_n_carboxamide_is_the_parent(smiles, pin, tier):
    row = tier_row(smiles, tier)
    assert (row["name"], row["tier"]) == (pin, "pin_verified")


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles", [
    # a senior carboxamide inside the cited group: quinoline (more rings), pyridine against piperidine, two groups
    "CNC(=O)N1CCC(CC1)CN(C=O)Cc1ccc2ncc(cc2c1)C(=O)N(C)C",
    "CNC(=O)N1CCC(CC1)c1ccc(cc1)N(C=O)Cc1ccc2ncc(cc2c1)C(=O)N(C)C",
    "CNC(=O)N1CCC(CC1)CN(C(C)=O)Cc1ccncc1C(=O)N(C)C",
    "CNC(=O)N1CCC(CC1)CN(C(C)=O)CC1CC(CC(C1)C(=O)N(C)C)C(=O)N(C)C",
])
def test_a_senior_amide_in_the_cited_group_keeps_the_name_below_the_pin(smiles):
    assert tier_row(smiles, "pin")["tier"] != "pin_verified"
    assert tier_row(smiles, "best-effort")["tier"] == "systematic_verified"


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles", [
    # the same ring type with the rival at a lower suffix locant: no amido prefix
    "NC(=O)N1CCOCC1CNC(=O)C1CNCCO1",
    "NC(=O)N1COC(C)C1(C)CN(C)C(=O)C1NCCO1",
    # quinoline senior to piperidine: the old PIN is withdrawn
    "CNC(=O)N1CCC(CC1)c1cc(N(C)C=O)c2nc(ccc2c1)C(=O)N(C)C",
])
def test_an_equal_or_junior_ring_n_parent_is_no_pin(smiles):
    assert tier_row(smiles, "pin")["tier"] != "pin_verified"


#: best-effort names of producers this lane does not move (the gate opens at the PIN tier only; a wider tier asks the
#: PIN tier for its row)
UNMOVED = [
    ("CNC(=O)N1CCC(CC1)N(C=O)C", "4-[formyl(methyl)amino]-N-methylpiperidine-1-carboxamide"),
    ("CNC(=O)N1CC(C)CC(C1)N(C)C(C)=O", "3-[acetyl(methyl)amino]-N,5-dimethylpiperidine-1-carboxamide"),
    ("O=C(NC1CCCCC1)N1C2CC3CC1CC(Br)(C2)C3", "5-bromo-N-cyclohexyl-2-azatricyclo[3.3.1.1^3,7]decane-2-carboxamide"),
]


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles,name", UNMOVED)
def test_best_effort_producers_are_not_moved(smiles, name):
    assert tier_row(smiles, "best-effort")["name"] == name


@pytest.mark.opsin_gate
def test_one_process_names_the_tiers_apart():
    # the PIN-tier reading must not leak into a wider tier through a memo, nor the other way
    smiles, name = UNMOVED[1]
    assert tier_row(smiles, "pin")["tier"] == "abstain"
    assert tier_row(smiles, "best-effort")["name"] == name
    assert tier_row(CID_176987764, "best-effort")["tier"] == "pin_verified"
    assert tier_row(smiles, "best-effort")["name"] == name


@pytest.mark.unit
@pytest.mark.parametrize("smiles,ring_n", [
    ("CNC(=O)N1CCCCC1", True),
    ("CNC(=O)n1ccnc1", True),
    ("CC(=O)NC(=O)N1CCCCC1", False),     # an imide nitrogen
    ("NNC(=O)N1CCCCC1", False),          # a semicarbazide
    ("ONC(=O)N1CCCCC1", False),          # a hydroxamic acid
    ("COC(=O)N1CCCCC1", False),          # a carbamate
    ("CNC(=O)NC", False),                # an acyclic urea
    ("O=C(N1CCCC1)N1CCCCC1", False),     # two ring nitrogens
    ("CC(=O)N1CCCCC1", False),           # a carbon neighbour: an acyl ring nitrogen
])
def test_the_ring_n_carboxamide_shape(smiles, ring_n):
    from rdkit import Chem
    from orthonym.rules.amide_parent import ring_n_carboxamide_ring_atom
    mol = Chem.MolFromSmiles(smiles)
    carbonyls = [a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == "C" and any(
        b.GetBondTypeAsDouble() == 2.0 and b.GetOtherAtom(a).GetSymbol() == "O" for b in a.GetBonds())]
    assert any(ring_n_carboxamide_ring_atom(mol, c) is not None for c in carbonyls) is ring_n
