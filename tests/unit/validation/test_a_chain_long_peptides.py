"""The skeletal replacement ('a') reading of long peptides.

"Skeletal replacement ('a') nomenclature in acyclic chains", (the Blue Book): "...must be used to
generate preferred IUPAC names for acyclic structures when four or more heterounits are present in a unbranched chain
...", and with a group senior to amides an amide nitrogen is a skeletal atom. The substitutive name
of such a peptide is therefore no PIN (user ruling 2026-11-22). The reading stopped at 120 heavy atoms, so these names
kept the PIN label; and it held every group senior to amides at the chain ends, so tert-butyl ester side chains beside the
acid hid the chain. puts only the principal class on the parent.
"""
import time

import pytest
from rdkit import Chem

from orthonym.validation.spelling import checks_skeletal_chain as sk

pytestmark = pytest.mark.unit

LONG_PEPTIDES = [
    # 131 heavy atoms: Fmoc/tBu/S-trityl peptide acid, over the old 120-atom cap
    ('CC[C@H](C)[C@@H](C(=O)N[C@@H](CSC(C1=CC=CC=C1)(C2=CC=CC=C2)C3=CC=CC=C3)C(=O)N[C@@H]([C@@H](C)OC(C)(C)C)C(=O)N[C@@H](C)C(=O)N[C@@H](COC(C)(C)C)C(=O)O)NC(=O)CNC(=O)[C@H](COC(C)(C)C)NC(=O)[C@H]([C@@H](C)OC(C)(C)C)NC(=O)[C@H](CC4=CC=CC=C4)NC(=O)[C@H](C(C)C)NC(=O)[C@H]([C@@H](C)OC(C)(C)C)NC(=O)OCC5C6=CC=CC=C6C7=CC=CC=C57',
     '(2S)-3-tert-butoxy-2-{(2S)-2-[(2S,3R)-3-tert-butoxy-2-{(2R)-2-[(2S,3S)-2-{2-[(2S)-3-tert-butoxy-2-{(2S,3R)-3-tert-butoxy-2-[(2S)-2-{(2S)-2-[(2S,3R)-3-tert-butoxy-2-({[(9H-fluoren-9-yl)methoxy]carbonyl}amino)butanamido]-3-methylbutanamido}-3-phenylpropanamido]butanamido}propanamido]acetamido}-3-methylpentanamido]-3-[(triphenylmethyl)sulfanyl]propanamido}butanamido]propanamido}propanoic acid'),
    # 134 heavy atoms: free peptide acid, over the old cap
    ('CC[C@H](C)[C@@H](C(=O)N[C@@H](CCCCN)C(=O)N[C@@H](CCC(=O)N)C(=O)N[C@@H](CC(C)C)C(=O)N[C@@H](CCC(=O)N)C(=O)N[C@@H](C)C(=O)N[C@@H](CCCN=C(N)N)C(=O)N[C@@H]([C@@H](C)CC)C(=O)O)NC(=O)CNC(=O)[C@H](CC1=CNC2=CC=CC=C21)NC(=O)[C@H](C(C)C)NC(=O)[C@H]([C@@H](C)O)NC(=O)[C@H](CC(C)C)NC(=O)[C@H](CCC(=O)N)NC(=O)C3(CC(CC(C3)(C)C(=O)NC)(C)C=O)C',
     '(2S,3S)-2-[(2S)-2-{(2S)-2-[(2S)-5-amino-2-{(2S)-2-[(2S)-5-amino-2-{(2S)-6-amino-2-[(2S,3S)-2-(2-{(2S)-2-[(2S)-2-{(2S,3R)-2-[(2S)-2-{(2S)-5-amino-2-[3-formyl-1,3,5-trimethyl-5-(methylcarbamoyl)cyclohexane-1-carboxamido]-5-oxopentanamido}-4-methylpentanamido]-3-hydroxybutanamido}-3-methylbutanamido]-3-(1H-indol-3-yl)propanamido}acetamido)-3-methylpentanamido]hexanamido}-5-oxopentanamido]-4-methylpentanamido}-5-oxopentanamido]propanamido}-5-[(diaminomethylidene)amino]pentanamido]-3-methylpentanoic acid'),
    # 137 heavy atoms: peptide acid with tert-butyl ester side chains: only the acid is held at a chain end
    ('CC[C@H](C)[C@@H](C(=O)O)NC(=O)[C@H](CC1=CC=CC=C1)NC(=O)[C@H](CCC(=O)OC(C)(C)C)NC(=O)[C@H](CCCCNC(=O)OC(C)(C)C)NC(=O)[C@H](C)NC(=O)[C@H](C)NC(=O)[C@H](CCC(=O)NC(C2=CC=CC=C2)(C3=CC=CC=C3)C4=CC=CC=C4)NC(=O)[C@H](CCC(=O)OC(C)(C)C)NC(=O)[C@H](CCC(=O)OC(C)(C)C)NC(=O)[C@H](CC(C)C)NC(=O)[C@H](CC5=CC=C(C=C5)OC(C)(C)C)N',
     '(2S,3S)-2-{(2S)-2-[(2S)-2-{(2S)-2-[(2S)-2-{(2S)-2-[(2S)-2-{(2S)-2-[(2S)-2-{(2S)-2-[(2S)-2-amino-3-(4-tert-butoxyphenyl)propanamido]-4-methylpentanamido}-5-tert-butoxy-5-oxopentanamido]-5-tert-butoxy-5-oxopentanamido}-5-oxo-5-[(triphenylmethyl)amino]pentanamido]propanamido}propanamido]-6-[(tert-butoxycarbonyl)amino]hexanamido}-5-tert-butoxy-5-oxopentanamido]-3-phenylpropanamido}-3-methylpentanoic acid'),
    # 143 heavy atoms: free peptide acid with a cyclic part, over the old cap
    ('CC(C)C[C@@H](C(=O)N[C@@H](CC1=CC=C(C=C1)O)C(=O)N[C@@H](CC2=CNC3=CC=CC=C32)C(=O)N[C@@H](CO)C(=O)N[C@@H](CC4=CC=C(C=C4)O)C(=O)N[C@@H](CC(C)C)C(=O)N[C@@H](CC5=CC=C(C=C5)O)C(=O)N[C@@H](CC(=O)N)C(=O)N[C@@H](CCCCN)C(=O)N[C@@H](CCCNC(=N)N)C(=O)N[C@@H](CCCNC(=N)N)C(=O)N[C@@H](CCCCN)C(=O)N[C@@H](CCCNC(=N)N)C(=O)O)NC(=O)[C@H](CC6=CN=CC=C6)N',
     '(2S)-2-{(2S)-6-amino-2-[(2S)-2-{(2S,5S,8S,11S,14S,17S,20S,23S,26S,29S,32S)-32-amino-5-(4-aminobutyl)-8-(2-amino-2-oxoethyl)-2-[3-(carbamimidoylamino)propyl]-20-(hydroxymethyl)-11,17,26-tris[(4-hydroxyphenyl)methyl]-23-[(1H-indol-3-yl)methyl]-14,29-bis(2-methylpropyl)-4,7,10,13,16,19,22,25,28,31-decaoxo-33-(pyridin-3-yl)-3,6,9,12,15,18,21,24,27,30-decaazatritriacontan-1-amido}-5-(carbamimidoylamino)pentanamido]hexanamido}-5-(carbamimidoylamino)pentanoic acid'),
    # 166 heavy atoms: peptide with two side-chain acids that end the chain (two principal carbons)
    ('CCCCCCCCCCCCCCCC(=O)NC(CCCNCC)C(=O)NC(CCC(=O)O)C(=O)NC(C(C)O)C(=O)NC(CC(=O)N)C(=O)NC(C)C(=O)NCC(=O)NC(CCCNC(N)N)C(=O)NC(CO)C(=O)NC(CC(=O)O)C(=O)NC(C(C)O)C(=O)NC(CCCNC(=N)N)C(=O)NC(CCC(=O)N)C(=O)NC(CCC(=O)N)C(=O)NC(CC1=CC=C(C=C1)O)CNC(CCCNCN)CNC(CCCCN)CNC(CC(C)C)C(=O)NC(CC(C)C)C(=O)N',
     '5-[(1-{[4-amino-1-({1-[(2-{[1-({1-[(1-{[1-({1-[(5-amino-1-{[5-amino-1-({1-[(1-{[6-amino-1-({1-[(1-amino-4-methyl-1-oxopentan-2-yl)amino]-4-methyl-1-oxopentan-2-yl}amino)hexan-2-yl]amino}-5-[(aminomethyl)amino]pentan-2-yl)amino]-3-(4-hydroxyphenyl)propan-2-yl}amino)-1,5-dioxopentan-2-yl]amino}-1,5-dioxopentan-2-yl)amino]-5-(carbamimidoylamino)-1-oxopentan-2-yl}amino)-3-hydroxy-1-oxobutan-2-yl]amino}-4-hydroxy-1,4-dioxobutan-2-yl)amino]-3-hydroxy-1-oxopropan-2-yl}amino)-5-[(diaminomethyl)amino]-1-oxopentan-2-yl]amino}-2-oxoethyl)amino]-1-oxopropan-2-yl}amino)-1,4-dioxobutan-2-yl]amino}-3-hydroxy-1-oxobutan-2-yl)amino]-4-[5-(ethylamino)-2-hexadecanamidopentanamido]-5-oxopentanoic acid'),
]


@pytest.mark.parametrize("smiles, name", LONG_PEPTIDES)
def test_a_long_peptide_has_an_a_chain_and_its_substitutive_name_is_no_pin(smiles, name):
    mol = Chem.MolFromSmiles(smiles)
    assert sk.a_chain_applies(mol)
    assert sk.a_chain_name_check(mol, name) is not None


@pytest.mark.parametrize("smiles", [
    "OC(=O)COCCOCCOCCOCC(=O)O",                         # 3,6,9,12-tetraoxatetradecanedioic acid: two acids
    "OC(=O)CNC(=O)CNC(=O)CNC(=O)CNC(=O)CCC(=O)O",        # a diacid peptide: the acids end the chain
    "CC(=O)NCC(=O)NCC(=O)NCC(=O)NCC(=O)OC",             # the ester of the book's example shape
    "CC(C)(C)OC(=O)CCC(NC(=O)C)C(=O)NCC(=O)NCC(=O)NCC(=O)O",   # an ester side chain beside the acid
])
def test_short_chains_are_read(smiles):
    assert sk.a_chain_applies(Chem.MolFromSmiles(smiles))


@pytest.mark.parametrize("smiles", [
    "N" + "C(CC(C)C)C(=O)N" * 40 + "1CCCC1C(=O)O",                          # a C-terminal proline: no 'a' chain
    "CC(=O)" + "NC(CCCCN)C(=O)NC(CC(C)C)C(=O)" * 30 + "Nc1ccc(C(=O)O)cc1",  # the acid on a ring
    "CC(=O)" + "NC(CC(C)C)C(=O)" * 160 + "O",                              # 1,284 heavy atoms, read
])
def test_the_reading_of_a_long_peptide_is_quick(smiles):
    # only a chain end that holds the acid starts a path: some hundred paths, not every pair of carbons
    mol = Chem.MolFromSmiles(smiles)
    start = time.process_time()
    sk.a_chain_applies(mol)
    assert time.process_time() - start < 0.5


def test_the_acid_is_found_whatever_the_atom_order():
    # a recursive SMARTS bounds its inner matches: on 800 atoms the acid was found or not by the order of the atoms
    first = Chem.MolFromSmiles("OC(=O)C(CC(C)C)" + "NC(=O)C(CC(C)C)" * 99 + "NC(C)=O")
    last = Chem.MolFromSmiles("CC(=O)" + "NC(CC(C)C)C(=O)" * 100 + "O")
    assert Chem.MolToSmiles(first) == Chem.MolToSmiles(last)
    assert sk.a_chain_applies(first) and sk.a_chain_applies(last)


@pytest.mark.parametrize("smiles, principal", [
    ("CC(C)(C)OC(=O)CCC(N)C(=O)O", "acid"),             # the ester is a prefix beside the acid
    ("CC(C)(C)OC(=O)CCC(N)C(=O)OC", "ester"),           # two esters, both principal
    ("CC(=O)OC(=O)CCC(=O)O", "acid"),                   # an anhydride below the acid
    ("ClC(=O)CCC(=O)OC", "ester"),                      # an acyl chloride below the ester
])
def test_the_principal_class(smiles, principal):
    mol = Chem.MolFromSmiles(smiles)
    found = sk._principal_carbons(mol, sk._senior_carbons(mol))
    classes = {sk._senior_class(mol, c) for c in found}
    assert classes == {{"acid": 0, "ester": 2}[principal]}


@pytest.mark.opsin_gate
def test_the_pin_tier_declines_the_substitutive_name_of_a_long_peptide(opsin_gate):
    from orthonym.cli import _tiered_namer
    smiles = LONG_PEPTIDES[3][0]        # 143 heavy atoms, pin_verified while the reading stopped at 120 atoms
    assert _tiered_namer("pin", "pin").name_tiered(smiles)["tier"] != "pin_verified"


# An ion or a radical is senior to the acid class (the Blue Book, classes 1 to 6), so beside one the acid
# is no principal class: every group senior to amides must stand at the chain ends, as before the principal-class
# reading. A charge-separated neutral group (nitro, N-oxide, sulfoxide, azide) is no ion.
@pytest.mark.parametrize("smiles, ionic", [
    ("C[N+](C)(C)CCCC(=O)O", True),                     # a quaternary nitrogen
    ("CC(=O)[O-]", True),                               # a carboxylate
    ("C[N+](=O)[O-]", False),                           # nitro
    ("C[N+]1([O-])CCCCC1", False),                      # an N-oxide
    ("CC[S+](C)[O-]", False),                           # a sulfoxide drawn with charges
    ("CN=[N+]=[N-]", False),                            # an azide
    ("C[N+](C)(C)[N-]C(C)=O", True),                    # an aminimide: named '-ium-ide'
    ("C[CH2]", True),                                   # a radical
])
def test_an_ion_or_a_radical(smiles, ionic):
    assert sk._ion_or_radical(Chem.MolFromSmiles(smiles)) is ionic


def test_beside_an_ion_every_senior_group_stands_at_an_end():
    aminium = "C[N+](C)(C)CCCCC(NC(=O)CNC(=O)CNC(=O)C)C(=O)NC(CCC(=O)OC)C(=O)NCC(O)=O"
    assert not sk.a_chain_applies(Chem.MolFromSmiles(aminium))                    # the ester is not at an end
    assert sk.a_chain_applies(Chem.MolFromSmiles(aminium.replace("[N+](C)(C)", "N(C)")))   # the neutral amine


def test_many_principal_groups_stop_the_reading_at_once():
    # one principal group at most per chain end, and three to twelve are read for a pair: H-Glu150-OH has 151 acids
    glu = Chem.MolFromSmiles("N" + "C(CCC(=O)O)C(=O)N" * 149 + "C(CCC(=O)O)C(=O)O")
    start = time.process_time()
    assert not sk.a_chain_applies(glu)
    assert time.process_time() - start < 0.5


@pytest.mark.parametrize("smiles", [
    "OC(=O)" + "C" * 60 + "C([N+](=O)[O-])" + "OCC" * 100 + "OC",     # no amide nitrogen: the bound stays
    "OC(=O)" + "C" * 16 + "C(=O)N" + "CCO" * 36 + "C",                # one amide nitrogen, 131 atoms
])
def test_over_120_atoms_only_a_long_peptide_is_read(smiles):
    mol = Chem.MolFromSmiles(smiles)
    assert mol.GetNumHeavyAtoms() > sk._MAX_HEAVY_ATOMS
    start = time.process_time()
    assert not sk.a_chain_applies(mol)
    assert time.process_time() - start < 0.5
