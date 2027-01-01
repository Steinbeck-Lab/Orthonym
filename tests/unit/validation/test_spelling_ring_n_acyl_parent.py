"""A name built on urea, thiourea, a carbamate or a thiocyanate is no PIN while an acyl group on a ring nitrogen outranks
that class.

(the Blue Book): 7a acids before the 7b carbonic acids; esters (9), acid halides and
pseudohalides (10), amides (11), hydrazides (12). "amides from carboxylic acids, including formamide, are senior to urea"
; 'piperidine-1-carboxamide (PIN)', 'piperidine-1-carbodithioic acid (PIN)';
"acyl cyanides are senior to nitriles"; amidines take the properties of amides (
); a carbonyl between two ring nitrogens is a ketone ('di(1H-imidazol-1-yl)methanethione (PIN)').
"""
import pytest
from rdkit import Chem

from orthonym.validation.spelling.checks_ring_n_acyl_parent import ring_n_acyl_parent_check
from orthonym.validation.spelling.ring_n_acyl import ring_n_acyl_outranks

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("smiles, name", [
    ("N#CC(=O)N1CCC(CC1)NC(=O)NC1CCC(=O)CC1", "N-(1-carbonocyanidoylpiperidin-4-yl)-N'-(4-oxocyclohexyl)urea"),
    ("CNC(=S)N1CCC(CC1)NC(=O)NCC", "N-ethyl-N'-[1-(methylcarbamothioyl)piperidin-4-yl]urea"),
    ("CNC(=O)N1CCC(CC1)NC(=S)NCC", "N-ethyl-N'-[1-(methylcarbamoyl)piperidin-4-yl]thiourea"),
    ("CNC(=N)N1CCC(CC1)NC(=O)NCC", "N-ethyl-N'-[1-(N-methylcarbamimidoyl)piperidin-4-yl]urea"),
    ("COC(=O)N1CCC(CC1)OC(=O)NC", "1-(methoxycarbonyl)piperidin-4-yl methylcarbamate"),
    ("ClC(=O)N1CCC(CC1)NC(=O)NC", "N-[1-(carbonochloridoyl)piperidin-4-yl]-N'-methylurea"),
])
def test_a_ring_n_acyl_group_outranks_the_parent(smiles, name):
    failure = ring_n_acyl_parent_check(Chem.MolFromSmiles(smiles), name)
    assert failure is not None and failure.rule == "P-41"


@pytest.mark.parametrize("smiles, name", [
    # a carbamate or thiocyanate (esters, class 9) outranks a ring carboxamide or carbothioamide (amides, class 11)
    ("S=C(NC)N1CCC(CC1)OC(=O)NC1=CC(=O)N(C)C(=O)N1C",
     "1-(methylcarbamothioyl)piperidin-4-yl (1,3-dimethyl-2,6-dioxo-1,2,3,6-tetrahydropyrimidin-4-yl)carbamate"),
    # a hydrazide (class 12) ranks after urea
    ("NNC(=O)N1CCC(CC1)NC(=O)NC", "N-[1-(hydrazinecarbonyl)piperidin-4-yl]-N'-methylurea"),
    # an acyl group with no second heteroatom on the ring nitrogen is a ketone (class 16)
    ("CC(=O)N1CCC(CC1)NC(=O)NC", "N-(1-acetylpiperidin-4-yl)-N'-methylurea"),
    # a carbonyl between two ring nitrogens is a ketone
    ("O=C(n1ccnc1)n1ccnc1", "di(1H-imidazol-1-yl)methanone"),
    # another parent is not judged
    ("CNC(=O)N1CCC(CC1)C(=O)O", "1-(methylcarbamoyl)piperidine-4-carboxylic acid"),
    # a carbamate salt names the anion (class 4), which a ring ester does not outrank
    ("COC(=O)N1CCC(CC1)NC(=O)[O-].[Na+]", "sodium [1-(methoxycarbonyl)piperidin-4-yl]carbamate"),
    ("CC(C)(C)OC(=O)N1CCC(CC1)N(C)C(=O)O[Li]", "lithium [1-(tert-butoxycarbonyl)piperidin-4-yl](methyl)carbamate"),
    ("COC(=O)n1ccc(NC(=O)[O-])c1.[Na+]", "sodium [1-(methoxycarbonyl)-1H-pyrrol-3-yl]carbamate"),
    # an alkynoyl group on a ring nitrogen is a ketone (class 16), not an acyl cyanide
    ("CC#CC(=O)N1CCC(CC1)NC(=O)NCC", "N-[1-(but-2-ynoyl)piperidin-4-yl]-N'-ethylurea"),
])
def test_no_failure(smiles, name):
    assert ring_n_acyl_parent_check(Chem.MolFromSmiles(smiles), name) is None


@pytest.mark.parametrize("smiles, cls, expected", [
    ("CNC(=S)n1ccc(c1)CNC(=O)NC", "urea", True),          # an aromatic ring nitrogen
    ("COC(=S)N1CCCC1", "carbamate", True),                 # an O-thiocarboxylate outranks the esters too
    ("CNC(=S)N1CCCC1", "carbamate", False),                # a ring carbothioamide does not outrank a carbamate
    ("N#CC(=O)N1CCCC1", "thiocyanate", False),             # nor does an acyl cyanide (class 10 after 9)
    ("N#CC(=O)N1CCCC1", "urea", True),
    ("N=[N+]=[N-]", "urea", False),
    ("CC#CC(=O)N1CCCC1", "urea", False),                  # an alkynoyl group is a ketone
    ("[O-]C(=O)N1CCCC1", "carbamate_anion", True),        # the anion of a ring acid outranks a carbamate anion
    ("COC(=O)N1CCCC1", "carbamate_anion", False),         # a ring ester does not
])
def test_the_structural_reading(smiles, cls, expected):
    assert ring_n_acyl_outranks(Chem.MolFromSmiles(smiles), cls) is expected
