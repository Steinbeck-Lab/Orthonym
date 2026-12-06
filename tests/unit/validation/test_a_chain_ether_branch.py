"""An 'a' chain that runs through a branch point whose branch holds an ether still needs its 'a' name.

Heading "Skeletal replacement ('a') nomenclature in acyclic chains" (the Blue Book),: "Skeletal replacement
('a') nomenclature rather than substitutive or multiplicative names must be used to generate preferred IUPAC names for
acyclic structures when four or more heterounits are present in a unbranched chain containing at least one carbon atom
and when none of the heteroatoms constitute all or part of the principal characteristic group of the compound." A
branch that holds an ether is a prefix of the 'a' chain: '7,7-bis[(2-butoxyethoxy)methyl]-3,6,10,13-
tetrathiapentadecane-1,15-dioic acid (PIN)'. A substitutive name of such a molecule is no PIN.
"""
import pytest
from rdkit import Chem

from orthonym.cli import _tiered_namer
from orthonym.validation.spelling.checks_skeletal_chain import a_chain_applies, a_chain_name_check

# SMILES -> the substitutive name the engine gave it with the PIN label
SUBSTITUTIVE = {
    "CC(COCCOC)(COCCOC)COCCOC": "1,3-bis(2-methoxyethoxy)-2-[(2-methoxyethoxy)methyl]-2-methylpropane",
    "COCCOCCOCC(COCCOCCOC)OCCOC": "2-(2-methoxyethoxy)-1,3-bis[2-(2-methoxyethoxy)ethoxy]propane",
    "COCCOCCOCC(COCCOCCOC)OCCOCCOC": "1,2,3-tris[2-(2-methoxyethoxy)ethoxy]propane",
    "COCCOCC(COCCOC)(COCCOC)COCCOC": "1,3-bis(2-methoxyethoxy)-2,2-bis[(2-methoxyethoxy)methyl]propane",
    "COCCOCC(OCCOC)OCCOC": "1,1,2-tris(2-methoxyethoxy)ethane",
    "CCOC(C)OCC(COC(C)OCC)OC(C)OCC": "1,2,3-tris(1-ethoxyethoxy)propane",
    "COC(COCCOCCOCC(OC)OC)OC": "2-{2-[2-(2,2-dimethoxyethoxy)ethoxy]ethoxy}-1,1-dimethoxyethane",
    "COCC(COC)OCC(COC(COC)COC)O": "1,3-bis[(1,3-dimethoxypropan-2-yl)oxy]propan-2-ol",
    "CCOC(CCCOCCOCCOCCOCCO)OCC": "2-(2-{2-[2-(4,4-diethoxybutoxy)ethoxy]ethoxy}ethoxy)ethan-1-ol",
    "CCCCCCCCCCCCCCCCCCSCCSCC(CSCCCCCCCCCCCCCCCCCC)SCCSCCCCCCCCCCCCCCCCCC":
        "1-[(2,3-bis{[2-(octadecylsulfanyl)ethyl]sulfanyl}propyl)sulfanyl]octadecane",
}

# 'a' names of the same molecules (read back by OPSIN 2.9.0 to the input's InChIKey)
A_NAMES = {
    "CC(COCCOC)(COCCOC)COCCOC": "7-[(2-methoxyethoxy)methyl]-7-methyl-2,5,9,12-tetraoxatridecane",
    "COCCOCCOCC(COCCOCCOC)OCCOC": "10-(2-methoxyethoxy)-2,5,8,12,15,18-hexaoxanonadecane",
}

# the book's own example is read, and so are an ester, an acid, an amide and a selenium chain
BOOK = "OC(=O)CSCCSCC(COCCOCCCC)(COCCOCCCC)CSCCSCC(=O)O"
READ_TOO = ["COCC(COC)OCCOCCOCC(=O)OC", "OC(=O)COCC(COC)OCCOCCOC", "COCC(COC)OCCOCCOCC(N)=O",
            "C[Se]CC[Se]CC(C[Se]C)[Se]CC[Se]C"]

# not read: the principal group off every four-unit chain (an OH on a branch, a ketone beside the branch point), an
# ortho ester or ketene acetal carbon on the chain or in the branch (no book example), a branch with nitrogen (an
# alkoxy group on silicon is read: test_a_chain_silicon_alkoxy.py)
NOT_READ = [
    "COCCOCCOCCOCC(C(OC)(OC)OC)C",
    "CCOC(O[Si](C)(C)C)=C(OCC)O[Si](C)(C)C",
    "CCCCCCCOCCCCCCCCCCOCC(CO)OCCOC",
    "CC(=O)C(C)(OCCOC)OCCOC",
    "CCCCC[C@H](OCOC)[C@@H](C=C[C@H](CCCCCCCC=O)OCOC)OCOC",
    "COCCOC(OCCOC)(OCCOC)OCCOC",
    "CCOC(OCC)OCCOCCOCCOC(OCC)OCC",
    "COCCOCC(CNCCOC)OCCOC",
]


@pytest.mark.parametrize("smiles", list(SUBSTITUTIVE) + [BOOK] + READ_TOO)
def test_a_chain_through_an_ether_branch_is_read(smiles):
    assert a_chain_applies(Chem.MolFromSmiles(smiles))


@pytest.mark.parametrize("smiles, name", SUBSTITUTIVE.items())
def test_the_substitutive_name_fails(smiles, name):
    assert a_chain_name_check(Chem.MolFromSmiles(smiles), name) is not None


@pytest.mark.parametrize("smiles, name", A_NAMES.items())
def test_the_a_name_passes(smiles, name):
    assert a_chain_name_check(Chem.MolFromSmiles(smiles), name) is None


@pytest.mark.parametrize("smiles", NOT_READ)
def test_shapes_the_reader_leaves_alone(smiles):
    assert not a_chain_applies(Chem.MolFromSmiles(smiles))


# the substitutive names the engine gives, kept at best-effort below the PIN; the acyl prefix of the lactam is spelt
# from an acid that needs its 'a' name (the acid route of the acyl prefix)
BELOW_THE_PIN = {
    "CC(COCCOC)(COCCOC)COCCOC": SUBSTITUTIVE["CC(COCCOC)(COCCOC)COCCOC"],
    "COCCOCC(OCCOC)OCCOC": SUBSTITUTIVE["COCCOCC(OCCOC)OCCOC"],
    "COCC(COC)OCC(COC(COC)COC)O": SUBSTITUTIVE["COCC(COC)OCC(COC(COC)COC)O"],
    "COCC(COC)OCCOCCOCC(=O)OC": "methyl (2-{2-[(1,3-dimethoxypropan-2-yl)oxy]ethoxy}ethoxy)acetate",
    "O=C1CCCN1C(=O)COCC(COC)OCCOCCOC": "1-({3-methoxy-2-[2-(2-methoxyethoxy)ethoxy]propoxy}acetyl)pyrrolidin-2-one",
}


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", BELOW_THE_PIN.items())
def test_no_pin_label_for_the_substitutive_name(opsin_gate, smiles, name):
    row = _tiered_namer("pin", "pin").name_tiered(smiles)
    assert row["tier"] != "pin_verified", (row["name"], row["tier"])
    row = _tiered_namer("pin", "best-effort").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (name, "systematic_verified")
