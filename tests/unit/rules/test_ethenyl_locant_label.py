"""A substituted ethenyl prefix cites its free-valence locant: '2-phenylethen-1-yl', the Blue Book),
'2-chloroethen-1-yl (preferred prefix)',:3003), '[(E)-2-{...}ethen-1-yl]' in a PIN (:50807). The aryl-vinyl
producer spells it so (assembly/substituent_naming._name_aryl_vinyl_substituent), and the label check
(validation/spelling/checks_ethenyl_locant.py) keeps a name with the bare form below the PIN label."""
import pytest

from orthonym.validation.spelling.checks_ethenyl_locant import ethenyl_free_valence_locant_check as check

pytestmark = pytest.mark.opsin_gate


@pytest.mark.parametrize("name", [
    "2-[(E)-2-phenylethenyl]quinoxaline",
    "diethyl [2-(4-chlorophenyl)ethenyl]phosphonate",
    "2-(1-phenylethenyl)-1,3,2-dioxaborinane",
    "4-(1,2,2-triphenylethenyl)pyridine",            # no isomer: no locant at all ('trichloroethenyl')
    "4-[(E)-2-phenyl(2H2)ethenyl]aniline",
])
def test_a_bare_substituted_ethenyl_is_flagged(name):
    assert check(None, name) is not None


@pytest.mark.parametrize("name", [
    "2-[(E)-2-phenylethen-1-yl]quinoxaline",
    "4-(triphenylethenyl)pyridine",
    "(trifluoroethenyl)benzene",
    "3-ethenylpyridine",                             # the locant of the parent
    "1-(4-ethenylphenyl)ethan-1-one",
    "[2-(ethenyloxy)ethyl]benzene",
    "4-(2-bromoethen-1-ylidene)heptane",
])
def test_a_preferred_prefix_is_not_flagged(name):
    assert check(None, name) is None


@pytest.mark.parametrize("smiles,name", [
    ("C1=CC=C(C=C1)/C=C/C2=NC3=CC=CC=C3N=C2", "2-[(1E)-2-phenylethen-1-yl]quinoxaline"),
    ("Oc1cccc(C=Cc2ccccc2)c1C=Cc1ccccc1", "2,3-bis(2-phenylethen-1-yl)phenol"),
    ("C=C(c1ccccc1)c1ccncc1", "4-(1-phenylethen-1-yl)pyridine"),
    ("CCOP(=O)(C=Cc1ccc(Cl)cc1)OCC", "diethyl [2-(4-chlorophenyl)ethen-1-yl]phosphonate"),
    # no isomer: no locant at all,:2953; 'trichloroethenyl')
    ("C1=CC=C(C=C1)C(=C(c1ccccc1)c1ccccc1)c1ccncc1", "4-(triphenylethenyl)pyridine"),
    ("OC(=O)c1ccc(C(=C(c2ccccc2)c2ccccc2)c2ccccc2)cc1", "4-(triphenylethenyl)benzoic acid"),
    # a ylidene keeps its locants: '4-(2-bromoethen-1-ylidene)heptane-3,5-dithiol (PIN)' (:45805)
    ("CCCC(=C=Cc1ccc(Br)cc1)C(=O)OCC", "ethyl 2-[2-(4-bromophenyl)ethen-1-ylidene]pentanoate"),
    ("C(=C=Cc1ccccc1)(CO)CO", "2-(2-phenylethen-1-ylidene)propane-1,3-diol"),
])
def test_the_producer_cites_the_free_valence_locant(smiles, name):
    from orthonym.cli import _tiered_namer
    row = _tiered_namer("pin", "best-effort").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (name, "pin_verified"), row


@pytest.mark.parametrize("name", [
    "3-(2-phenylethynyl)benzaldehyde",
    "diethyl [2-(pyridin-3-yl)ethynyl]phosphonate",
    "(1S,2S,5S,6R)-1-[(R)-oxiranylethynyl]-7-oxabicyclo[4.1.0]hept-3-ene-2,5-diol",   # a descriptor without its locant
])
def test_a_locanted_ethynyl_is_flagged(name):
    """An ethynyl group has no isomer, so it cites no locant: 'chlorodiazenyl (preferred prefix)', 'ethylidenehydrazinyl
    (preferred prefix) (not 2-ethylidenehydrazin-1-yl)', the Blue Book-2988)."""
    assert check(None, name) is not None


@pytest.mark.parametrize("smiles,name", [
    ("O=Cc1cccc(C#Cc2ccccc2)c1", "3-(phenylethynyl)benzaldehyde"),
    ("CCOP(=O)(C#Cc1cccnc1)OCC", "diethyl [(pyridin-3-yl)ethynyl]phosphonate"),
    ("C[Si](C)(C)C#Cc1ccccc1", "trimethyl(phenylethynyl)silane"),
    # a compound prefix is enclosed,:7232) also when no locant forces it
    ("O=Cc1cccc(C#CC2CO2)c1", "3-(oxiranylethynyl)benzaldehyde"),
])
def test_the_producer_writes_ethynyl_without_a_locant(smiles, name):
    from orthonym.cli import _tiered_namer
    row = _tiered_namer("pin", "best-effort").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (name, "pin_verified"), row
