"""A chain of four or more heterounits through a silicon atom that carries alkoxy groups takes a skeletal replacement
('a') name.

Heading "Skeletal replacement ('a') nomenclature in acyclic chains" (the Blue Book),: "Skeletal replacement
('a') nomenclature rather than substitutive or multiplicative names must be used to generate preferred IUPAC names for
acyclic structures when four or more heterounits are present in a unbranched chain containing at least one carbon atom
and when none of the heteroatoms constitute all or part of the principal characteristic group of the compound"
counts -O-SiH2-O- as "three consecutive units 'oxysilanediyloxy'". An O next to an Si is a unit of its own: '2-oxa-7-
thia-3,6-disilaoctane (PIN)' (under the entry "Heterogeneous parent hydrides formed by skeletal replacement
('a') nomenclature"). An alkoxysilane is a substituted silane, no ester: silicon compounds other than silicic
acid are named substitutively; an ester of silicic acid itself is the principal characteristic group
('O-ethyl S,S,S-trimethyl trithiosilicate (PIN)').
"""
import pytest
from rdkit import Chem

from orthonym.cli import _tiered_namer
from orthonym.validation.spelling.checks_skeletal_chain import a_chain_applies, a_chain_name_check

pytestmark = pytest.mark.unit

# SMILES -> the substitutive name the engine gives it with a PIN label (pin_verified, or pin_unverified at best-effort)
SUBSTITUTIVE = {
    'CCCCCCCCCCCC[Si](OCCOC)(OCCOC)OCCOC':
        'dodecyltris(2-methoxyethoxy)silane',
    'CC[Si](OCCOC)(OCCOC)OCCOC':
        'ethyltris(2-methoxyethoxy)silane',
    'CO[Si](CCCNCCNC[C@H](COCCC[Si](OC)(OC)OC)O)(OC)OC':
        '(2R)-1-[3-(trimethoxysilyl)propoxy]-3-[(2-{[3-(trimethoxysilyl)propyl]amino}ethyl)amino]propan-2-ol',
    'CO[Si](CSCCSC=C)(OC)OC':
        '({[2-(ethenylsulfanyl)ethyl]sulfanyl}methyl)tri(methoxy)silane',
    'CCCCCCCCCCCCCCCCCC[Si](OCCOC)(OCCOC)OCCOC':
        'tris(2-methoxyethoxy)(octadecyl)silane',
    'CC(C)(C)[Si](C)(C)SCCC[Si](C)(OC)OC':
        '1-{[tert-butyldi(methyl)silyl]sulfanyl}-3-[dimethoxy(methyl)silyl]propane',
    'CCOCCO[Si](CC)(OCCOCC)OCCOCC':
        'tris(2-ethoxyethoxy)(ethyl)silane',
    'CCO[Si](CCOCCCCOC=C)(OCC)OCC':
        '{2-[4-(ethenyloxy)butoxy]ethyl}tri(ethoxy)silane',
    'COCCOCCC[Si](OC)(OC)OC':
        'trimethoxy[3-(2-methoxyethoxy)propyl]silane',
    'COCCOCCO[Si](CCCS)(OCCOCCOC)OCCOCCOC':
        '3-{tris[2-(2-methoxyethoxy)ethoxy]silyl}propane-1-thiol',
    'COCCO[Si](C=C)(OCCOC)OCCOC':
        'ethenyltris(2-methoxyethoxy)silane',
    'CO[Si](CCCNCCNCCC#N)(OC)OC':
        '3-[(2-{[3-(trimethoxysilyl)propyl]amino}ethyl)amino]propanenitrile',
    'CO[Si](CCCSCCSCC=C)(OC)OC':
        'trimethoxy[3-({2-[(prop-2-en-1-yl)sulfanyl]ethyl}sulfanyl)propyl]silane',
    'CO[Si](CCCS[Si](C)(C)C)(OC)OC':
        '1-(trimethoxysilyl)-3-[(trimethylsilyl)sulfanyl]propane',
    'CCCCCCCCCCCCCCCCOCCOCCOCCC[Si](OC)(OC)OC':
        '(3-{2-[2-(hexadecyloxy)ethoxy]ethoxy}propyl)tri(methoxy)silane',
    'CCCCCCCC[Si](OCCOC)(OCCOC)OCCOC':
        'tris(2-methoxyethoxy)(octyl)silane',
    'CC(C)(C)[Si](C)(C)SCCC[Si](OC)(OC)OC':
        '1-{[tert-butyldi(methyl)silyl]sulfanyl}-3-(trimethoxysilyl)propane',
    'CCC[Si](OCCOC)(OCCOC)OCCOC':
        'tris(2-methoxyethoxy)(propyl)silane',
    'C=C[Si](OC(C)COC)(OC(C)COC)OC(C)COC':
        'ethenyltris[(1-methoxypropan-2-yl)oxy]silane',
    'COCCO[Si](CCCl)(OCCOC)OCCOC':
        '(2-chloroethyl)tris(2-methoxyethoxy)silane',
    'CO[Si](CCCSCCSC=C)(OC)OC':
        '(3-{[2-(ethenylsulfanyl)ethyl]sulfanyl}propyl)tri(methoxy)silane',
    'CCOCO[Si](C=C)(OCOCC)OCOCC':
        'ethenyltris(ethoxymethoxy)silane',
    'CC[Si](CC)(CC)SCC[Si](OC)(OC)OC':
        '1-[(triethylsilyl)sulfanyl]-2-(trimethoxysilyl)ethane',
    'C=C[Si](OC(CC)OC)(OC(CC)OC)OC(CC)OC':
        'ethenyltris(1-methoxypropoxy)silane',
    'COCCOCCOCCO[Si](CCCOCC(C(C(C(C(C(C(F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(OCCOCCOCCOC)OCCOCCOCCOC':
        'tris{2-[2-(2-methoxyethoxy)ethoxy]ethoxy}{3-[(2,2,3,3,4,4,5,5,6,6,7,7,8,8,8-pentadecafluorooctyl)oxy]'
        'propyl}silane',
    'COCCO[Si](CCBr)(OC)OC':
        '(2-bromoethyl)di(methoxy)(2-methoxyethoxy)silane',
    'COCCO[Si](CCCCl)(OCCOC)OCCOC':
        '(3-chloropropyl)tris(2-methoxyethoxy)silane',
    'COCCO[Si](C)(OCCOC)OCCOC':
        'tris(2-methoxyethoxy)(methyl)silane',
    'CO[Si](CCCNCCNCC(O)COCCC[Si](OC)(OC)OC)(OC)OC':
        '1-[3-(trimethoxysilyl)propoxy]-3-[(2-{[3-(trimethoxysilyl)propyl]amino}ethyl)amino]propan-2-ol',
    'CO[Si](CCSCCSC=C)(OC)OC':
        '(2-{[2-(ethenylsulfanyl)ethyl]sulfanyl}ethyl)tri(methoxy)silane',
    'CO[Si](CCS[Si](C)(C)C)(OC)OC':
        '1-(trimethoxysilyl)-2-[(trimethylsilyl)sulfanyl]ethane',
}

# 'a' names of the same molecules (read back by OPSIN 2.9.0 to the input's InChIKey)
A_NAMES = {
    'CCCCCCCCCCCC[Si](OCCOC)(OCCOC)OCCOC':
        '6-dodecyl-6-(2-methoxyethoxy)-2,5,7,10-tetraoxa-6-silaundecane',
    'CC[Si](OCCOC)(OCCOC)OCCOC':
        '6-ethyl-6-(2-methoxyethoxy)-2,5,7,10-tetraoxa-6-silaundecane',
    'CO[Si](CSCCSC=C)(OC)OC':
        '3,3-dimethoxy-2-oxa-5,8-dithia-3-siladec-9-ene',
    'CCCCCCCCCCCCCCCCCC[Si](OCCOC)(OCCOC)OCCOC':
        '6-(2-methoxyethoxy)-6-octadecyl-2,5,7,10-tetraoxa-6-silaundecane',
    'CCOCCO[Si](CC)(OCCOCC)OCCOCC':
        '7-(2-ethoxyethoxy)-7-ethyl-3,6,8,11-tetraoxa-7-silatridecane',
    'CCO[Si](CCOCCCCOC=C)(OCC)OCC':
        '4,4-diethoxy-3,7,12-trioxa-4-silatetradec-13-ene',
    'COCCOCCC[Si](OC)(OC)OC':
        '3,3-dimethoxy-2,7,10-trioxa-3-silaundecane',
    'COCCO[Si](C=C)(OCCOC)OCCOC':
        '6-ethenyl-6-(2-methoxyethoxy)-2,5,7,10-tetraoxa-6-silaundecane',
    'CO[Si](CCCSCCSCC=C)(OC)OC':
        '3,3-dimethoxy-2-oxa-7,10-dithia-3-silatridec-12-ene',
    'CCCCCCCCCCCCCCCCOCCOCCOCCC[Si](OC)(OC)OC':
        '3,3-dimethoxy-2,7,10,13-tetraoxa-3-silanonacosane',
    'CCCCCCCC[Si](OCCOC)(OCCOC)OCCOC':
        '6-(2-methoxyethoxy)-6-octyl-2,5,7,10-tetraoxa-6-silaundecane',
    'CCC[Si](OCCOC)(OCCOC)OCCOC':
        '6-(2-methoxyethoxy)-6-propyl-2,5,7,10-tetraoxa-6-silaundecane',
    'C=C[Si](OC(C)COC)(OC(C)COC)OC(C)COC':
        '6-ethenyl-6-[(1-methoxypropan-2-yl)oxy]-4,8-dimethyl-2,5,7,10-tetraoxa-6-silaundecane',
    'COCCO[Si](CCCl)(OCCOC)OCCOC':
        '6-(2-chloroethyl)-6-(2-methoxyethoxy)-2,5,7,10-tetraoxa-6-silaundecane',
    'CO[Si](CCCSCCSC=C)(OC)OC':
        '3,3-dimethoxy-2-oxa-7,10-dithia-3-siladodec-11-ene',
    'CCOCO[Si](C=C)(OCOCC)OCOCC':
        '6-ethenyl-6-(ethoxymethoxy)-3,5,7,9-tetraoxa-6-silaundecane',
    'C=C[Si](OC(CC)OC)(OC(CC)OC)OC(CC)OC':
        '5-ethenyl-3,7-diethyl-5-(1-methoxypropoxy)-2,4,6,8-tetraoxa-5-silanonane',
    'COCCO[Si](CCBr)(OC)OC':
        '3-(2-bromoethyl)-3-methoxy-2,4,7-trioxa-3-silaoctane',
    'COCCO[Si](CCCCl)(OCCOC)OCCOC':
        '6-(3-chloropropyl)-6-(2-methoxyethoxy)-2,5,7,10-tetraoxa-6-silaundecane',
    'COCCO[Si](C)(OCCOC)OCCOC':
        '6-(2-methoxyethoxy)-6-methyl-2,5,7,10-tetraoxa-6-silaundecane',
    'CO[Si](CCSCCSC=C)(OC)OC':
        '3,3-dimethoxy-2-oxa-6,9-dithia-3-silaundec-10-ene',
}

# right, no flag: esters of silicic acid (the O-Si-O is the principal group), a book PIN with three units
# ('3-(trimethoxysilyl)propane-1-thiol (PIN)'), a silanol, a silyl ester, polysilanes
RIGHT = {
    "COCCO[Si](OCCOC)(OCCOC)OCCOC": "tetrakis(2-methoxyethyl) silicate",
    "CCO[Si](OCC)(OCCOC)OCCOC": "diethyl bis(2-methoxyethyl) silicate",
    "CO[Si](CCCS)(OC)OC": "3-(trimethoxysilyl)propane-1-thiol",
}
NOT_READ = [
    "COCCO[Si](O)(CCOCCOC)OCCOC",
    "COCCO[Si](OC(C)=O)(C)OCCOC",
    "C[Si](C)(C)[Si](C)(C)[Si](C)(C)[Si](C)(C)[Si](C)(C)[Si](C)(C)[Si](C)(C)C",
    "COCCO[Si](C1CC1)(OC1CC1)OCCOC",
    # esters of thiosilicic acids (four chalcogens on the Si)
    "CO[Si](OC)(OC)SCCSCCSC",
    "CSCCS[Si](SCCSC)(SCCSC)SCCSC",
    "COCCO[Si](OCCOC)(SC)SC",
    # silanamines, a disiloxane whose chains hold three units each
    "N[Si](OCCOC)(OCCOC)OCCOC",
    "CO[Si](C)(OC)NCCOCCO",
    "COCC[Si](C)(OC)O[Si](C)(OC)CCOC",
    # an alternating chain with a name of its own is one unit (heading "Heterogeneous parent hydrides composed of
    # alternating heteroatoms"; 'disilathiane'; 'digermoxane'): three units here
    "CO[Si](OC)(C)C[Si](C)(C)S[Si](C)(C)C",
    "CO[Ge](C)(C)C[Ge](C)(C)O[Ge](C)(C)C",
    "COC[Si](C)(OC)S[Si](C)(C)C",
    "COC[Si](C)(OC)[Se][Si](C)(C)C",
    # a ring in an alkoxy branch on the Si, beside a chain the ring gate lets through (an acylamino branch, an acid)
    "CO[Si](C)(OC1CCCCC1)CCOCC(NC(C)=O)COCCC(=O)O",
]

# read: a hydrosilane, a chlorosilane (substituted silanes, 'trichloro(methyl)silane (PIN)'), a peroxy branch
READ_TOO = ["COCCO[SiH](OCCOC)OCCOC", "COCCO[Si](Cl)(OCCOC)OCCOC", "COCCO[Si](C)(OOC(C)(C)C)OCCOC",
            # an ether chain bonded to the Si by a carbon
            "COCC[Si](C)(CCOC)CCOCCOC"]


@pytest.mark.parametrize("smiles, name", SUBSTITUTIVE.items())
def test_the_substitutive_name_fails(smiles, name):
    mol = Chem.MolFromSmiles(smiles)
    assert a_chain_applies(mol)
    assert a_chain_name_check(mol, name) is not None


@pytest.mark.parametrize("smiles, name", A_NAMES.items())
def test_the_a_name_passes(smiles, name):
    assert a_chain_name_check(Chem.MolFromSmiles(smiles), name) is None


@pytest.mark.parametrize("smiles, name", RIGHT.items())
def test_a_silicic_ester_or_a_short_chain_keeps_its_name(smiles, name):
    mol = Chem.MolFromSmiles(smiles)
    assert not a_chain_applies(mol)
    assert a_chain_name_check(mol, name) is None


@pytest.mark.parametrize("smiles", NOT_READ)
def test_shapes_the_reader_leaves_alone(smiles):
    assert not a_chain_applies(Chem.MolFromSmiles(smiles))


@pytest.mark.parametrize("smiles", READ_TOO)
def test_more_substituted_silanes_are_read(smiles):
    assert a_chain_applies(Chem.MolFromSmiles(smiles))


# a thioether chain through an ethoxysilane, left unread before this reading; the 'a' names read back to the input's
# InChIKey on OPSIN 2.9.0
SILANE_IN_A_THIA_CHAIN = {
    "CCO[Si](CCCSCCOCCOCCOC)(OCC)OCC": "15,15-diethoxy-2,5,8,16-tetraoxa-11-thia-15-silaoctadecane",
    "CCO[Si](C)(OCC)CCCSCCOCCOCCOC": "15-ethoxy-15-methyl-2,5,8,16-tetraoxa-11-thia-15-silaoctadecane",
}


@pytest.mark.parametrize("smiles, name", SILANE_IN_A_THIA_CHAIN.items())
def test_a_thia_chain_through_an_ethoxysilane_is_read(smiles, name):
    mol = Chem.MolFromSmiles(smiles)
    assert a_chain_applies(mol)
    assert a_chain_name_check(mol, name) is None


def test_germanium_reads_as_silicon():
    # a substituted germane like a substituted silane ('methyl 3-(triethoxygermyl)propanoate (PIN)'); the book
    # names no germanium acid, so Ge(OR)4 is a germane too
    assert a_chain_applies(Chem.MolFromSmiles("COCCO[Ge](C)(OCCOC)OCCOC"))
    assert a_chain_applies(Chem.MolFromSmiles("COCCO[Ge](OCCOC)(OCCOC)OCCOC"))


# the substitutive names the engine gives, kept at best-effort below the PIN
BELOW_THE_PIN = ["COCCO[Si](C)(OCCOC)OCCOC", "COCCOCCC[Si](OC)(OC)OC", "CO[Si](CSCCSC=C)(OC)OC",
                 "COCCOCCO[Si](CCCS)(OCCOCCOC)OCCOCCOC"]


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles", BELOW_THE_PIN)
def test_no_pin_label_for_the_substitutive_name(opsin_gate, smiles):
    row = _tiered_namer("pin", "pin").name_tiered(smiles)
    assert row["tier"] != "pin_verified", (row["name"], row["tier"])
    row = _tiered_namer("pin", "best-effort").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (SUBSTITUTIVE[smiles], "systematic_verified")


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles", ["COCCO[Si](OCCOC)(OCCOC)OCCOC", "CO[Si](CCCS)(OC)OC"])
def test_the_substitutive_pin_stays(opsin_gate, smiles):
    row = _tiered_namer("pin", "pin").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (RIGHT[smiles], "pin_verified")
