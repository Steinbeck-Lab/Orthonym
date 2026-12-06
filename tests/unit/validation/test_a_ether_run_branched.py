"""A chain of four or more ether units whose carbons carry branches takes a skeletal replacement ('a') name wherever it
stands: beside a ring, in a substituent, in the alcohol part of an ester, on a cation.

Heading "Skeletal replacement ('a') nomenclature in acyclic chains" (the Blue Book),: "Skeletal replacement
('a') nomenclature rather than substitutive or multiplicative names must be used to generate preferred IUPAC names for
acyclic structures when four or more heterounits are present in a unbranched chain containing at least one carbon atom
and when none of the heteroatoms constitute all or part of the principal characteristic group of the compound"
"since four heteroatoms are also present in the N-substituent group, it must also be named by skeletal replacement ('a')
nomenclature"; the alkyl word of an ester. A branch on the chain is a prefix: '7,7-bis[(2-butoxyethoxy)methyl]-
3,6,10,13-tetrathiapentadecane-1,15-dioic acid (PIN)'. A name without an 'a' block is no PIN. The chain of a
substituent holds its free valence ('10-(1,3,5,7-tetrasilanonan-1-yl)-2,5,7,9-tetrasilaundecan-11-yl (preferred
prefix)', under the heading "THE PRINCIPAL SUBSTITUENT CHAIN"; the N-substituent group of three
heteroatoms "must be named substitutively"): a chain of four units that does not hold it leaves the
substitutive name its PIN.
"""
import time

import pytest
from rdkit import Chem

from orthonym.cli import _tiered_namer
from orthonym.validation.spelling.checks_skeletal_chain import a_ether_run_name_check, branched_ether_run

pytestmark = pytest.mark.unit

# SMILES -> the substitutive name the engine gave it with the PIN label
SUBSTITUTIVE = {
    "CC(COCCOCCOCCOc1ccccc1)OC(C)(C)C(C)(C)O":
        "2,3-dimethyl-3-[(1-{2-[2-(2-phenoxyethoxy)ethoxy]ethoxy}propan-2-yl)oxy]butan-2-ol",
    "Cc1ccccc1OCCOCCOCCOCC(C)OC(C)(C)C(C)(C)O":
        "2,3-dimethyl-3-{[1-(2-{2-[2-(2-methylphenoxy)ethoxy]ethoxy}ethoxy)propan-2-yl]oxy}butan-2-ol",
    "CCCCCCCCCCCCCCCCCCOCC(COCCOCCOCCO)OCCCCCCCCCc1ccc2ccc3cccc4ccc1c2c34":
        "2-{2-[2-(3-(octadecyloxy)-2-{[9-(pyren-1-yl)nonyl]oxy}propoxy)ethoxy]ethoxy}ethan-1-ol",
    "CCCOC(C)OCCOCCOCC1CO1": "({2-[2-(1-propoxyethoxy)ethoxy]ethoxy}methyl)oxirane",
    "CCOCCOCCOC(C)OC(C)Cc1ccc2c(c1)OCO2": "5-(2-{1-[2-(2-ethoxyethoxy)ethoxy]ethoxy}propyl)-2H-1,3-benzodioxole",
    "OCCOCCOCC(COCc1ccccc1)OCCOCCO":
        "2-[2-({1-(benzyloxy)-3-[2-(2-hydroxyethoxy)ethoxy]propan-2-yl}oxy)ethoxy]ethan-1-ol",
    "CC(CO)OCC(C)OCC(C)OCC(C)OCC(C)OC(=O)C(C)OCC(C)OCC(C)OCC(C)O":
        "1-[(1-{[1-({1-[(1-hydroxypropan-2-yl)oxy]propan-2-yl}oxy)propan-2-yl]oxy}propan-2-yl)oxy]propan-2-yl "
        "2-{2-[2-(2-hydroxypropoxy)propoxy]propoxy}propanoate",
    "CC(O)COC(C)COC(C)COC(C)COC(C)COC(C)COC(C)COC(C)C[N+]1(Cc2ccccc2)CCOCC1.[Cl-]":
        "4-benzyl-4-[2-(2-{2-[2-(2-{2-[2-(2-hydroxypropoxy)propoxy]propoxy}propoxy)propoxy]propoxy}propoxy)propyl]"
        "morpholin-4-ium chloride",
    # two rings, each bonded to the chain
    "CC(COCCOCC1CO1)OCCOC(C)(C)C1CO1": "{[2-(2-{2-[(2-oxiranylpropan-2-yl)oxy]ethoxy}propoxy)ethoxy]methyl}oxirane",
}

# 'a' names of the same molecules (read back by OPSIN 2.9.0 to the input's InChIKey)
A_NAMES = {
    "CC(COCCOCCOCCOc1ccccc1)OC(C)(C)C(C)(C)O": "2,3,3,5-tetramethyl-15-phenoxy-4,7,10,13-tetraoxapentadecan-2-ol",
    "CCCOC(C)OCCOCCOCC1CO1": "2-(9-methyl-2,5,8,10-tetraoxatridecan-1-yl)oxirane",
    "CCCCCCCCCCCCCCCCCCOCC(COCCOCCOCCO)OCCCCCCCCCc1ccc2ccc3cccc4ccc1c2c34":
        "11-{[9-(pyren-1-yl)nonyl]oxy}-3,6,9,13-tetraoxahentriacontan-1-ol",
    "CCOCCOCCOC(C)OC(C)Cc1ccc2c(c1)OCO2": "5-(2,4-dimethyl-3,5,8,11-tetraoxatridecan-1-yl)-2H-1,3-benzodioxole",
}

# right names: the principal group sits on a carbon off every chain of four units (the same number of suffix groups
# in the 'a' name)
RIGHT = {
    "CCCCCCCOCCCCCCCCCCOCC(CO)OCCOC": "3-{[10-(heptyloxy)decyl]oxy}-2-(2-methoxyethoxy)propan-1-ol",
    "CC(=O)C(C)(OCCOC)OCCOC": "3,3-bis(2-methoxyethoxy)butan-2-one",
    "CCCCC[C@H](OCOC)[C@@H](C=C[C@H](CCCCCCCC=O)OCOC)OCOC":
        "(9S,12R,13S)-9,12,13-tris(methoxymethoxy)octadec-10-enal",
    "OCC(CO)OCCOCCOCCOC": "2-{2-[2-(2-methoxyethoxy)ethoxy]ethoxy}propane-1,3-diol",
    "OC(=O)C(OCCOCCOCCOC)C(=O)O": "{2-[2-(2-methoxyethoxy)ethoxy]ethoxy}propanedioic acid",
}

# the chain of four units does not hold the free valence of its substituent: the group hangs from the chain through a
# carbon of its own (imidazole, silyl ether, amide N, the alcohol part of an ester)
FREE_VALENCE_ELSEWHERE = {
    "COCOCC(Cn1ccnc1)OCOC": "1-[2,3-bis(methoxymethoxy)propyl]-1H-imidazole",
    "C[C@@H](COCC1=CC=CC=C1)[C@@H](CO[Si](C)(C)C(C)(C)C)OCOCCOC":
        "{(2S,3S)-4-(benzyloxy)-2-[(2-methoxyethoxy)methoxy]-3-methylbutoxy}(tert-butyl)di(methyl)silane",
    "COCCOCC(COCCCNC(=O)CCN1C(=O)CC(C1=O)SC[C@@H](C(=O)O)N)OCCOC":
        "(2R)-2-amino-3-({1-[3-({3-[2,3-bis(2-methoxyethoxy)propoxy]propyl}amino)-3-oxopropyl]-2,5-dioxopyrrolidin-3-"
        "yl}sulfanyl)propanoic acid",
    "CCCCCCCCCCCCCCCCCCOCCOCCOC(CCOCCOc1ccc2ccccc2c1)COC(=O)CCCCCCCCC(=O)[O-]":
        "10-(4-{2-[(naphthalen-2-yl)oxy]ethoxy}-2-{2-[2-(octadecyloxy)ethoxy]ethoxy}butoxy)-10-oxodecanoate",
    # the sulfonamide is senior to the alcohol the chain holds
    "NS(=O)(=O)c1ccc(CC(OCOC)COCOCCO)cc1":
        "4-{3-[(2-hydroxyethoxy)methoxy]-2-(methoxymethoxy)propyl}benzene-1-sulfonamide",
}

# a principal group on a carbon branch off every chain of four units: an acid other than a carboxylic acid, a
# cationic centre, an alcohol
GROUP_OFF_THE_CHAIN = {
    "COCOCC(CS(=O)(=O)O)OCOC": "2,3-bis(methoxymethoxy)propane-1-sulfonic acid",
    "COCOCC(C[N+](C)(C)C)OCOC.[Cl-]": "2,3-bis(methoxymethoxy)-N,N,N-trimethylpropan-1-aminium chloride",
    "COCOCC(C[NH3+])OCOC.[Cl-]": "2,3-bis(methoxymethoxy)propan-1-aminium chloride",
    "COCOCC(CO)OCOC": "2,3-bis(methoxymethoxy)propan-1-ol",
}

# right, no flag: an acid derivative (a sulfonamide, a sulfonate or phosphonate ester, a sulfonyl chloride) on a carbon
# branch off the chain, senior to the alcohol the chain holds; a phenol whose substituent chain holds three units
# through its free valence
RIGHT_TOO = [
    "COCOCC(CS(N)(=O)=O)OCOCCO",
    "COCOCC(CS(=O)(=O)OC)OCOCCO",
    "COCOCC(CS(Cl)(=O)=O)OCOCCO",
    "COCOCC(CP(=O)(OC)OC)OCOCCO",
    "COCOCC(CS(=O)(=O)NC)OCOCCN(C)C",
    "COCC(C)OCC(C)OCC(Cc1ccc(O)cc1)OCC",
]

# read: an acid at the end of the chain counts as one group with its OH, as its salt does; a chain that holds both OH
# groups counts every unit of it; the alkyl word of a sulfonate ester
READ_TOO = [
    "COCC(C)OCC(C)OCC(Cc1ccccc1)OCCS(=O)(=O)O",
    "COCC(C)OCC(C)OCC(Cc1ccccc1)OCCS(=O)(=O)[O-].[Na+]",
    "COCC(C)OCC(C)OCC(Cc1ccccc1)OCCP(=O)(O)O",
    "OCC(O)OCC(C)OCC(C)OCC(C)OC",
    "CS(=O)(=O)OCC(C)OCC(C)OCC(C)OCC(C)OC",
]

# not read: an ortho carbon, a ketene acetal carbon, a nitrogen unit, a ring atom or a labelled carbon in the chain;
# an enol ether or ortho carbon in a branch; a principal group on a carbon branch
NOT_READ = [
    "CCOC(OCC)(OCC)C(C)OCCOCCOC",
    "CC(COCCOC)OC(=C)OCCOC",
    "COCCOCC(C)NCCOCCOC",
    "COCCOC1CC(OCCOC)C1",
    "COCCOC[13CH](C)OCCOC",
    # in a branch: an enol ether carbon, an ortho carbon
    "COCCOCC(CC(=C)OC)OCCOC",
    "COCCOCC(CC(OC)(OC)OC)OCCOC",
    # a cationic centre on a carbon branch, senior to the alcohol the chain holds
    "OCCOCCOCC(C[N+](C)(C)C)OCCOC.[Cl-]",
    # at the end of the chain: a styryl branch (the substituent chain would hold a double bond), an ortho carbon
    "COCCOCCOCCOCC(C)/C=C/c1ccccc1",
    "COCCOCCOCCOCC(C)C(OC)(OC)OC",
]


@pytest.mark.parametrize("smiles, name", SUBSTITUTIVE.items())
def test_the_substitutive_name_fails(smiles, name):
    mol = Chem.MolFromSmiles(smiles)
    assert branched_ether_run(mol)
    assert a_ether_run_name_check(mol, name) is not None


@pytest.mark.parametrize("smiles, name", A_NAMES.items())
def test_the_a_name_passes(smiles, name):
    assert a_ether_run_name_check(Chem.MolFromSmiles(smiles), name) is None


@pytest.mark.parametrize("smiles, name", RIGHT.items())
def test_a_principal_group_off_the_chain_keeps_the_name(smiles, name):
    mol = Chem.MolFromSmiles(smiles)
    assert not branched_ether_run(mol)
    assert a_ether_run_name_check(mol, name) is None


@pytest.mark.parametrize("smiles, name", {**FREE_VALENCE_ELSEWHERE, **GROUP_OFF_THE_CHAIN}.items())
def test_a_chain_that_is_neither_parent_nor_substituent_chain_keeps_the_name(smiles, name):
    mol = Chem.MolFromSmiles(smiles)
    assert not branched_ether_run(mol)
    assert a_ether_run_name_check(mol, name) is None


@pytest.mark.parametrize("smiles", RIGHT_TOO + NOT_READ)
def test_shapes_the_reader_leaves_alone(smiles):
    assert not branched_ether_run(Chem.MolFromSmiles(smiles))


@pytest.mark.parametrize("smiles", READ_TOO)
def test_more_chains_that_are_read(smiles):
    assert branched_ether_run(Chem.MolFromSmiles(smiles))


def test_fewer_than_four_units_or_no_carbon_end():
    assert not branched_ether_run(Chem.MolFromSmiles("CCOCC(C)OCCOC"))           # three units
    assert not branched_ether_run(Chem.MolFromSmiles("C[Si](C)(OCC(C)OCCOCCOC)C"))   # one end on silicon


def test_a_long_chain_is_read_in_time():
    # each walk step costs a fixed amount: a 500-atom polyglycerol and a 270-atom polypropylene glycol ester (shapes the
    # reader leaves alone: an OH on a carbon branch, an ester carbon at the chain end) and a 400-atom polypropylene
    # glycol ether, read
    for smiles in ("CO" + "CC(CO)O" * 100 + "C", "CCCCCCCCCCCCOCCOC" + "CC(C)OC" * 50 + "C(=O)OC",
                   "CO" + "CC(C)O" * 100 + "C"):
        mol = Chem.MolFromSmiles(smiles)
        began = time.perf_counter()
        branched_ether_run(mol)
        assert time.perf_counter() - began < 10
    assert branched_ether_run(mol)


# the substitutive names the engine gives, kept at best-effort below the PIN
BELOW_THE_PIN = ["CC(COCCOCCOCCOc1ccccc1)OC(C)(C)C(C)(C)O", "CCCOC(C)OCCOCCOCC1CO1",
                 "CC(O)COC(C)COC(C)COC(C)COC(C)COC(C)COC(C)COC(C)C[N+]1(Cc2ccccc2)CCOCC1.[Cl-]",
                 "CCOCCOCCOC(C)OC(C)Cc1ccc2c(c1)OCO2"]


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles", BELOW_THE_PIN)
def test_no_pin_label_for_the_substitutive_name(opsin_gate, smiles):
    row = _tiered_namer("pin", "pin").name_tiered(smiles)
    assert row["tier"] != "pin_verified", (row["name"], row["tier"])
    row = _tiered_namer("pin", "best-effort").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (SUBSTITUTIVE[smiles], "systematic_verified")


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles", ["COCOCC(Cn1ccnc1)OCOC", "COCOCC(CS(=O)(=O)O)OCOC", "COCOCC(C[NH3+])OCOC.[Cl-]",
                                    "NS(=O)(=O)c1ccc(CC(OCOC)COCOCCO)cc1"])
def test_the_substitutive_pin_stays(opsin_gate, smiles):
    names = {**FREE_VALENCE_ELSEWHERE, **GROUP_OFF_THE_CHAIN}
    row = _tiered_namer("pin", "pin").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (names[smiles], "pin_verified")
