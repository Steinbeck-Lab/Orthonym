"""The re-run certificate of the PIN tier (``assembly.pin_rerun.rerun_name_certified``): one-atom compound units
('(methylamino)', '(hexyloxy)', '[(...)sulfamoyl]') count as covered, and three readings no check decides abstain
so that such a re-run name stays uncertified (``validation.spelling.checks_certificate_reach``).

"Nondetachable hydro prefixes vs. indicated hydrogen" (the Blue Book): "Names formed by the 'added
indicated hydrogen' method are preferred to names using 'hydro' prefixes".: "The senior parent
structure has the maximum number of substituents corresponding to the principal characteristic group".
"Preferred IUPAC multiplicative names": "Multiplicative nomenclature is preferred to substitutive
nomenclature ... to express multiple occurrences of identical parent structures".
"""
import pytest
from rdkit import Chem

from orthonym.validation.pin_spelling import ABSTAIN
from orthonym.validation.spelling.checks_certificate_reach import (
    ester_with_oxycarbonyl_prefix_unread, hydro_prefixed_ring_ylidene_unread, n_centre_twin_halves_unread,
    principal_group_across_a_one_position_link_unread)
from orthonym.validation.spelling.coverage import name_coverage


@pytest.mark.parametrize("name", [
    "4-(5-oxo-1-phenyl-4,5-dihydro-1H-pyrazol-4-ylidene)butanenitrile",     # fully covered: the check decides it
    "propyl 2-chloro-5-{5-[(5-cyano-1,4-dimethyl-2,6-dioxo-1,2,3,6-tetrahydropyridin-3-ylidene)methyl]furan-2-yl}benzoate",
    "propan-2-yl 4-(5-{[3-methyl-1-(4-methylphenyl)-5-oxo-4,5-dihydro-1H-pyrazol-4-ylidene]methyl}furan-2-yl)benzoate",
])
def test_hydro_prefixes_on_the_ylidene_position_abstain(name):
    assert hydro_prefixed_ring_ylidene_unread(None, name) == ABSTAIN


@pytest.mark.parametrize("name", [
    "2-(3,4-dihydronaphthalen-1(2H)-ylidene)acetic acid",     # added hydrogen on the ylidene, hydro elsewhere
    "3-(naphthalen-3-yl-1(2H)-ylidene)propanal",
    "2-cyclohexylideneacetic acid",
])
def test_other_ylidenes_are_not_touched(name):
    assert hydro_prefixed_ring_ylidene_unread(None, name) is None


def test_ester_with_an_alkoxycarbonyl_prefix_abstains():
    assert ester_with_oxycarbonyl_prefix_unread(
        None, "methyl (3E)-4-(cyclohexylamino)-3-(methoxycarbonyl)pent-3-enoate") == ABSTAIN
    assert ester_with_oxycarbonyl_prefix_unread(None, "methyl 2-{[(benzyloxy)carbonyl]amino}propanoate") == ABSTAIN
    assert ester_with_oxycarbonyl_prefix_unread(None, "methyl 4-hydroxybenzoate") is None


def test_twin_halves_on_an_amine_n_abstain():
    mol = Chem.MolFromSmiles("C[C@H](CN(C[C@@H]1CCC=CC1)C[C@@H](C)O)O")
    name = "(2R)-1-({[(1R)-cyclohex-3-en-1-yl]methyl}[(2R)-2-hydroxypropyl]amino)propan-2-ol"
    assert n_centre_twin_halves_unread(mol, name) == ABSTAIN
    # halves of one constitution with unlike descriptors are twins too
    assert n_centre_twin_halves_unread(
        Chem.MolFromSmiles("C[C@@H](O)CN(CCC1CCCCC1)C[C@H](C)O"),
        "(2S)-1-{(2-cyclohexylethyl)[(2R)-2-hydroxypropyl]amino}propan-2-ol") == ABSTAIN
    assert n_centre_twin_halves_unread(Chem.MolFromSmiles("OCCN(C)CCO"),
                                       "2-[(2-hydroxyethyl)(methyl)amino]ethan-1-ol") == ABSTAIN
    # a multiplicative name is not judged; an amine whose halves differ is not touched
    assert n_centre_twin_halves_unread(mol, "1,1'-[(cyclohex-3-en-1-ylmethyl)azanediyl]di(propan-2-ol)") is None
    assert n_centre_twin_halves_unread(Chem.MolFromSmiles("NC(=O)CCNCCC1CCCCC1"),
                                       "3-[(2-cyclohexylethyl)amino]propanamide") is None


@pytest.mark.parametrize("name", [
    "2-[(3-hydroxypropyl)amino]ethan-1-ol",       # the PIN is '3-[(2-hydroxyethyl)amino]propan-1-ol'
    "(2R)-2-{[2-(cyclopropylamino)-2-oxoethyl](methyl)amino}-N-(3-methylphenyl)propanamide",
])
def test_principal_class_across_an_amino_link_abstains(name):
    assert principal_group_across_a_one_position_link_unread(None, name) == ABSTAIN


@pytest.mark.parametrize("name", [
    "4-(acetylamino)benzamide",                   # 'acetamido'
    "4-(phenylamino)benzoic acid",                # 'anilino'
    "4-(tert-butyloxy)benzonitrile",              # 'tert-butoxy'
    "2-[(2-hydroxyethyl)oxy]ethan-1-ol",          # '2-hydroxyethoxy'
    "4-[(N,N-dimethylsulfamoyl)]benzoic acid",    # 'dimethylsulfamoyl'
])
def test_non_preferred_one_position_spellings_stay_uncovered(name):
    assert not name_coverage(name).full


@pytest.mark.parametrize("name, full", [
    ("3-[(2-cyclohexylethyl)amino]propanamide", True),
    ("4-(hexyloxy)-N-[2-(4-methoxyphenyl)-2-(piperidin-1-yl)ethyl]benzamide", True),
    # a 'methyl' unit carrying a ring ylidene stays undecided
    ("propyl 2-chloro-5-{5-[(5-cyano-1,4-dimethyl-2,6-dioxo-1,2,3,6-tetrahydropyridin-3-ylidene)methyl]furan-2-yl}benzoate",
     False),
])
def test_one_atom_units_are_covered(name, full):
    assert name_coverage(name).full is full


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [
    ("C1CCC(CC1)CCNCCC(=O)N", "3-[(2-cyclohexylethyl)amino]propanamide"),
    ("CCCCCCOC1=CC=C(C=C1)C(=O)NCC(C2=CC=C(C=C2)OC)N3CCCCC3",
     "4-(hexyloxy)-N-[2-(4-methoxyphenyl)-2-(piperidin-1-yl)ethyl]benzamide"),
    # (lane lsox, from test_names_that_stay_uncertified) the strict linked writer builds the amino piece in the
    # re-run; the parent amide is the longer chain, "The principal chain has the greater number of skeletal
    # atoms" (the Blue Book), and an amide on a chain prefix is 'amino' + 'oxo', method (1) "preferred for
    # chains" ('N-methyl-3-{4-methyl-3-[3-oxo-3-(propylamino)propyl]phenyl}
    # propanamide (PIN)')
    ("CC1=CC(=CC=C1)NC(=O)[C@@H](C)N(C)CC(=O)NC2CC2",
     "(2R)-2-{[2-(cyclopropylamino)-2-oxoethyl](methyl)amino}-N-(3-methylphenyl)propanamide"),
])
def test_certified_re_run_names(smiles, name):
    from orthonym import Orthonym
    res = Orthonym(style="pin").name_tiered(smiles)
    assert res["tier"] == "pin_verified" and res["name"] == name


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles", [
    "C[C@H](CN(C[C@@H]1CCC=CC1)C[C@@H](C)O)O",           # multiplicative PIN on the N centre
    "C[C@@H](O)CN(CCC1CCCCC1)C[C@H](C)O",                # the same with unlike descriptors
    # (lane lsox) the ring-bearing amide is the senior one (the longer chain), so a prefix holding it would name
    # the junior amide as the parent: the linked writer must not certify it (the parent choice is rules.amide_parent's)
    "CN(CC(=O)NC1CC1)CC(=O)NCC",
    "NC(=O)CN(C)CCC(=O)NC1CC1",
    "C/C(=C(/CC(=O)OC)\\C(=O)OC)/NC1CCCCC1",            # the parent carries both ester groups
])
def test_names_that_stay_uncertified(smiles):
    from orthonym import Orthonym
    assert Orthonym(style="pin").name_tiered(smiles)["tier"] != "pin_verified"
