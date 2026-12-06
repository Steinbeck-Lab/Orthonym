"""An ester of a boron acid or of a phosphorus(III) acid takes its functional class ester name as PIN; a name on a
borane or phosphane parent with no ester word is no PIN.

Heading "Esters of mononuclear noncarbon oxoacids" (the Blue Book): "Esters of mononuclear noncarbon acids are
named in the same way as esters of organic acids ... followed by the name of the appropriate anion"; 'methyl
diphenylphosphinite (PIN)', 'phenyl dimethylborinate (PIN)', 'methyl bis(1-hydroxybutan-2-yl)borinate
(PIN)'. "All preferred IUPAC names for esters are named by functional class nomenclature".
"""
import pytest
from rdkit import Chem

from orthonym.cli import _tiered_namer
from orthonym.validation.spelling.checks_boron_phosphorus_ester import boron_phosphorus_ester_name_check as check

pytestmark = pytest.mark.unit

# SMILES -> the name the engine gives it with the PIN label (pin_verified at the PIN tier on the sia tip)
SUBSTITUTIVE = {
    'B(OCCN)(OCCN)OCCN':
        "2,2',2''-[boranetriyltris(oxy)]tri(ethan-1-amine)",
    'B(OCCS)(OCCS)OCCS':
        "2,2',2''-[boranetriyltris(oxy)]tri(ethane-1-thiol)",
    'CC(CN)OB(OC(C)CN)OC(C)CN':
        "2,2',2''-[boranetriyltris(oxy)]tri(propan-1-amine)",
    'B(C1=CC(=CC=C1)B(OCCCC)OCCCC)(OCCCC)OCCCC':
        '(1,3-phenylene)bis(dibutoxyborane)',
    'B(C1=CC=C(C=C1)B(OCCCC)OCCCC)(OCCCC)OCCCC':
        '(1,4-phenylene)bis(dibutoxyborane)',
    'CCB(CC)OCc1ccccc1':
        '{[(diethylboranyl)oxy]methyl}benzene',
    'CCB(CC)OCC1CCOB(CC)O1':
        '4-{[(diethylboranyl)oxy]methyl}-2-ethyl-1,3,2-dioxaborinane',
    'CCB(CC)OCC1COB(CC)O1':
        '4-{[(diethylboranyl)oxy]methyl}-2-ethyl-1,3,2-dioxaborolane',
    'CCB(CC)OC=C(CC)CC':
        '3-{[(diethylboranyl)oxy]methylidene}pentane',
    'C1=CC=C(C=C1)P(C2=CC=CC=C2)OC3=CC(=CC=C3)OP(C4=CC=CC=C4)C5=CC=CC=C5':
        '[1,3-phenylenebis(oxy)]bis(diphenylphosphane)',
    'C1=CC=C(C=C1)P(C2=CC=CC=C2)OCC3=CN=CC=C3':
        '3-{[(diphenylphosphanyl)oxy]methyl}pyridine',
    'CCCCP(CCCC)OCCCCOP(CCCC)CCCC':
        '5,12-dibutyl-6,11-dioxa-5,12-diphosphahexadecane',
    'CC(COP(c1ccccc1)c1ccccc1)Nc1ccccc1':
        'N-{1-[(diphenylphosphanyl)oxy]propan-2-yl}aniline',
    'CN(CCOP(C1=CC=CC=C1)C2=CC=CC=C2)C3=CC=CC=C3':
        'N-{2-[(diphenylphosphanyl)oxy]ethyl}-N-methylaniline',
    'C1=NC(=C2C(=N1)N(C=N2)[C@H]3[C@@H]([C@@H]([C@H](O3)COP)O)O)N':
        '(2R,3R,4S,5R)-2-(6-amino-9H-purin-9-yl)-5-[(phosphanyloxy)methyl]oxolane-3,4-diol',
}

# the ester names of the same molecules (read back by OPSIN 2.9.0 to the input's InChIKey)
ESTER_NAMES = {
    'B(OCCN)(OCCN)OCCN':
        'tris(2-aminoethyl) borate',
    'B(OCCS)(OCCS)OCCS':
        'tris(2-sulfanylethyl) borate',
    'CC(CN)OB(OC(C)CN)OC(C)CN':
        'tris(1-aminopropan-2-yl) borate',
    'B(C1=CC(=CC=C1)B(OCCCC)OCCCC)(OCCCC)OCCCC':
        'tetrabutyl (1,3-phenylene)bis(boronate)',
    'B(C1=CC=C(C=C1)B(OCCCC)OCCCC)(OCCCC)OCCCC':
        'tetrabutyl (1,4-phenylene)bis(boronate)',
    'CCB(CC)OCc1ccccc1':
        'benzyl diethylborinate',
    'CCB(CC)OCC1CCOB(CC)O1':
        '(2-ethyl-1,3,2-dioxaborinan-4-yl)methyl diethylborinate',
    'CCB(CC)OCC1COB(CC)O1':
        '(2-ethyl-1,3,2-dioxaborolan-4-yl)methyl diethylborinate',
    'CCB(CC)OC=C(CC)CC':
        '2-ethylbut-1-en-1-yl diethylborinate',
    'C1=CC=C(C=C1)P(C2=CC=CC=C2)OC3=CC(=CC=C3)OP(C4=CC=CC=C4)C5=CC=CC=C5':
        '1,3-phenylene bis(diphenylphosphinite)',
    'C1=CC=C(C=C1)P(C2=CC=CC=C2)OCC3=CN=CC=C3':
        '(pyridin-3-yl)methyl diphenylphosphinite',
    'CCCCP(CCCC)OCCCCOP(CCCC)CCCC':
        'butane-1,4-diyl bis(dibutylphosphinite)',
    'CC(COP(c1ccccc1)c1ccccc1)Nc1ccccc1':
        '2-anilinopropyl diphenylphosphinite',
    'CN(CCOP(C1=CC=CC=C1)C2=CC=CC=C2)C3=CC=CC=C3':
        '2-[methyl(phenyl)amino]ethyl diphenylphosphinite',
}

# not flagged: a senior group (a carboxylic ester, a borinic anhydride), a cyclic ester named as a heterocycle, a
# phosphite with its ester word, an acid, an ion; and two shapes left unread whose names are not all PINs (a halide or
# amide of the acid, which has an infix ester name too), and a cyanic anhydride ('boric cyanic trianhydride (PIN)')
NOT_FLAGGED = {
    "COC(=O)c1ccccc1OP(c1ccccc1)Oc1ccccc1C(=O)OC": "dimethyl 2,2'-[(phenylphosphanediyl)bis(oxy)]dibenzoate",
    "CCB(CC)OB(CC)CC": "diethylborinic anhydride",
    "CCB1OCCO1": "2-ethyl-1,3,2-dioxaborolane",
    "COP(OC)OC": "trimethyl phosphite",
    "CCOP(Cl)N1CCOCC1": "4-[chloro(ethoxy)phosphanyl]morpholine",
    "Cc1ccc(OB(F)F)c(C(C)=O)c1": "1-{2-[(difluoroboranyl)oxy]-5-methylphenyl}ethan-1-one",
    "OB(O)c1ccccc1": "phenylboronic acid",
    "CCB(CC)OCC[N+](C)(C)C.[Cl-]": "2-[(diethylboranyl)oxy]-N,N,N-trimethylethan-1-aminium chloride",
    # a carboxylic acid and a cation are senior to the ester
    "OC(=O)CCOB(CC)CC": "3-[(diethylboranyl)oxy]propanoic acid",
    "CCB(CC)OCC[N+](C)(C)C": "2-[(diethylboranyl)oxy]-N,N,N-trimethylethan-1-aminium",
    # a mixture of two neutral parts is left to the mixture checks
    "CCB(CC)OCc1ccccc1.CCO": "{[(diethylboranyl)oxy]methyl}benzene--ethanol (1/1)",
    "CB(C)SC#N": "dimethyl(thiocyanato)borane",
}


@pytest.mark.parametrize("smiles, name", SUBSTITUTIVE.items())
def test_the_borane_or_phosphane_name_fails(smiles, name):
    assert check(Chem.MolFromSmiles(smiles), name) is not None


@pytest.mark.parametrize("smiles, name", ESTER_NAMES.items())
def test_the_ester_name_passes(smiles, name):
    assert check(Chem.MolFromSmiles(smiles), name) is None


@pytest.mark.parametrize("smiles, name", NOT_FLAGGED.items())
def test_a_name_outside_the_class_passes(smiles, name):
    assert check(Chem.MolFromSmiles(smiles), name) is None


BELOW_THE_PIN = ["B(OCCN)(OCCN)OCCN", "CCB(CC)OCc1ccccc1", "C1=CC=C(C=C1)P(C2=CC=CC=C2)OCC3=CN=CC=C3"]


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles", BELOW_THE_PIN)
def test_no_pin_label_for_the_borane_or_phosphane_name(opsin_gate, smiles):
    row = _tiered_namer("pin", "pin").name_tiered(smiles)
    assert row["tier"] != "pin_verified", (row["name"], row["tier"])
