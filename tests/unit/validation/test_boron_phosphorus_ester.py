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


# Changed asserted value (lane bpe2, 2026-12-09): these rows used to assert only that no PIN label ships, because no
# producer wrote the ester name and the borane or phosphane name is no PIN. The ester producer now writes the name this
# file lists as correct, and that is the PIN: "Esters of mononuclear noncarbon acids are named in the same way as esters
# of organic acids" (the Blue Book), 'phenyl dimethylborinate (PIN)' (the Blue Book), 'methyl
# diphenylphosphinite (PIN)' (the Blue Book), the boron acid names being the basis of ester PINs
# (the Blue Book). Each name reads back to the full InChIKey with OPSIN; with the ester producer switched off
# these rows fail.
NOW_THE_ESTER_PIN = ["B(OCCN)(OCCN)OCCN", "CCB(CC)OCc1ccccc1", "C1=CC=C(C=C1)P(C2=CC=CC=C2)OCC3=CN=CC=C3"]


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles", NOW_THE_ESTER_PIN)
def test_the_ester_name_is_the_pin_not_the_borane_or_phosphane_name(opsin_gate, smiles):
    row = _tiered_namer("pin", "pin").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (ESTER_NAMES[smiles], "pin_verified"), (row["name"], row["tier"])


# A charge that cancels inside its group (nitro, azide, diazo, isocyanide) makes no ion, and an N-OH of an oxime, a
# hydroxylamine or a hydroxamic acid is no acid: the ester stays the senior class. SMILES -> the name the engine gave
# before the check read these molecules (pin_verified at the PIN tier for the two nitro rows; pin_unverified or below at
# best-effort for the rest)
CHARGE_PAIR_OR_N_OH = {
    "CCB(CC)OCc1ccc([N+](=O)[O-])cc1": "1-{[(diethylboranyl)oxy]methyl}-4-nitrobenzene",
    "CCP(CC)OCc1ccc([N+](=O)[O-])cc1": "1-{[(diethylphosphanyl)oxy]methyl}-4-nitrobenzene",
    "CCB(CC)OCCN=[N+]=[N-]": "1-azido-2-[(diethylboranyl)oxy]ethane",
    "CCB(CC)OCC=[N+]=[N-]": "1-diazo-2-[(diethylboranyl)oxy]ethane",
    "CCB(CC)OCC=NO": "2-[(diethylboranyl)oxy]-N-hydroxyethan-1-imine",
    "CCB(CC)OCC(C)=NO": "1-[(diethylboranyl)oxy]-N-hydroxypropan-2-imine",
    "CCB(CC)OCCC(=O)NO": "3-[(diethylboranyl)oxy]-N-hydroxypropanamide",
    "CCB(CC)OCCN(C)O": "N-{2-[(diethylboranyl)oxy]ethyl}-N-methylhydroxylamine",
    # the second drawing of an azide and of a diazo group (one compound, one verdict)
    "CCB(CC)OCC[N-][N+]#N": "1-azido-2-[(diethylboranyl)oxy]ethane",
    "CCB(CC)OC[CH-][N+]#N": "1-diazo-2-[(diethylboranyl)oxy]ethane",
    # an isocyanide is a prefix-only group (the Blue Book)
    "CCB(CC)OCC[N+]#[C-]": "1-[(diethylboranyl)oxy]-2-isocyanoethane",
}

# their ester names (each read back by OPSIN 2.9.0 to the input's InChIKey, tests/support/rt_assert.name_is_rt_exact)
CHARGE_PAIR_OR_N_OH_ESTERS = {
    "CCB(CC)OCc1ccc([N+](=O)[O-])cc1": "(4-nitrophenyl)methyl diethylborinate",
    "CCP(CC)OCc1ccc([N+](=O)[O-])cc1": "(4-nitrophenyl)methyl diethylphosphinite",
    "CCB(CC)OCCN=[N+]=[N-]": "2-azidoethyl diethylborinate",
    "CCB(CC)OCC=[N+]=[N-]": "2-diazoethyl diethylborinate",
    "CCB(CC)OCC=NO": "2-(hydroxyimino)ethyl diethylborinate",
    "CCB(CC)OCC(C)=NO": "2-(hydroxyimino)propyl diethylborinate",
    "CCB(CC)OCCC(=O)NO": "3-(hydroxyamino)-3-oxopropyl diethylborinate",
    "CCB(CC)OCCN(C)O": "2-[hydroxy(methyl)amino]ethyl diethylborinate",
    "CCB(CC)OCC[N+]#[C-]": "2-isocyanoethyl diethylborinate",
}

# Still outside the class: an amine or imine oxide, ring N-oxides included, is placed with the zwitterions in the order
# of compound classes (the Blue Book) and outranks the ester; a zwitterion with charges on separate groups; a
# nitronic acid (its N+-O- pair is read with the N-oxides)
SENIOR_OXIDE_OR_ION = {
    "CCB(CC)OCc1cccc[n+]1[O-]": "2-{[(diethylboranyl)oxy]methyl}pyridine 1-oxide",
    "CCP(CC)OCc1cccc[n+]1[O-]": "2-{[(diethylphosphanyl)oxy]methyl}pyridine 1-oxide",
    "CCB(CC)OCC[N+](C)(C)[O-]": "2-[(diethylboranyl)oxy]-N,N-dimethylethan-1-amine N-oxide",
    "CCB(CC)OCC[N+](C)(C)CC(=O)[O-]": "x",
    # an azonous acid (HO)2N- is senior to an ester (the Blue Book)
    "CCB(CC)OCCN(O)O": "2-[(diethylboranyl)oxy]-1-(dihydroxyamino)ethane",
    "CCB(CC)OCCC=[N+]([O-])O": "x",
    # a net charge is an ion whatever its groups: an oxoammonium cation, an N(+)(=O)OH cation, a nitronate anion
    "CCB(CC)OCC1CC(C)(C)[N+](=O)C(C)(C)C1": "4-{[(diethylboranyl)oxy]methyl}-2,2,6,6-tetramethyl-1-oxopiperidin-1-ium",
    "CCB(CC)OCc1ccc([N+](=O)O)cc1": "x",
    "CCB(CC)OCCC=[N+]([O-])[O-]": "x",
    # a charge pair the list does not hold stays a zwitterion: an ylide, a charge-separated sulfoxide, an isodiazene
    "CCB(CC)OCC[P+](C)(C)[CH2-]": "x",
    "CCB(CC)OCC[S+](C)[O-]": "x",
    "CCB(CC)OCCN(C)[N+](C)=[N-]": "x",
}


@pytest.mark.parametrize("smiles, name", CHARGE_PAIR_OR_N_OH.items())
def test_a_charge_pair_or_an_n_oh_does_not_hide_the_ester(smiles, name):
    assert check(Chem.MolFromSmiles(smiles), name) is not None


@pytest.mark.parametrize("smiles, name", CHARGE_PAIR_OR_N_OH_ESTERS.items())
def test_the_ester_name_of_a_charge_pair_or_n_oh_row_passes(smiles, name):
    assert check(Chem.MolFromSmiles(smiles), name) is None


@pytest.mark.parametrize("smiles, name", SENIOR_OXIDE_OR_ION.items())
def test_an_amine_oxide_or_an_ion_is_left_alone(smiles, name):
    assert check(Chem.MolFromSmiles(smiles), name) is None


@pytest.mark.parametrize("pair", [("CCB(CC)OCCN=[N+]=[N-]", "CCB(CC)OCC[N-][N+]#N"),
                                  ("CCB(CC)OCC=[N+]=[N-]", "CCB(CC)OC[CH-][N+]#N")])
def test_both_drawings_of_an_azide_or_diazo_group_get_one_verdict(pair):
    verdicts = {check(Chem.MolFromSmiles(smiles), "x") is None for smiles in pair}
    assert len(verdicts) == 1


# Changed asserted value (lane bpe2, 2026-12-09), the same evidence as NOW_THE_ESTER_PIN: a nitro group is no ion,
# so the ester stays the senior class and its name is the PIN.
@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles", ["CCB(CC)OCc1ccc([N+](=O)[O-])cc1", "CCP(CC)OCc1ccc([N+](=O)[O-])cc1"])
def test_the_nitro_rows_get_the_ester_pin(opsin_gate, smiles):
    row = _tiered_namer("pin", "pin").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (CHARGE_PAIR_OR_N_OH_ESTERS[smiles], "pin_verified"), (row["name"], row["tier"])
