"""A multiplied unit that is a retained name with indicated hydrogen takes 'di', not 'bis' ("3,3'-methylenedi(1H-indole)").

Heading "General methodology" (the Blue Book), (a): "Simple components are unsubstituted parent hydrides, such
as naphthalene ...; functionalized parent hydrides ...; or retained names ... All of these are multiplied by the
multiplicative prefixes 'di', 'tri', etc."; (c): "any component which is substituted automatically requires use of
the multiplicative forms 'bis', 'tris', etc.". An indicated hydrogen is no substituent: 'di(1H-imidazol-1-yl)methanethione
(PIN)', "1,1'-carbonothioyldi(pyridin-2(1H)-one) (PIN)". The book keeps 'bis' to avoid ambiguity (heading
at): before the 'a' prefixes of Hantzsch-Widman names (c), before attached fusion components (d)
('bis(cyclobuta[1,2-c]furan) (PIN)'), before names that begin with 'di' (e); a locant-led name after the
indicated hydrogen ('1H-1,2,4-triazole') and a substituted unit keep it too.
"""
import pytest

from orthonym.assembly import indicated_hydrogen_unit as ihu
from orthonym.cli import _tiered_namer
from orthonym.rules.multiplicative import _select_multiplier
from orthonym.validation.spelling import checks_marks
from orthonym.validation.spelling.checks_marks import bis_before_indicated_hydrogen_check

pytestmark = pytest.mark.unit

# SMILES -> the PIN with 'di' (each read back by OPSIN 2.9.0 to the input's InChIKey)
DI_NAMES = {
    "C(c1c[nH]c2ccccc12)c1c[nH]c2ccccc12": "3,3'-methylenedi(1H-indole)",
    "C(n1c2ccccc2c2ccccc21)n1c2ccccc2c2ccccc21": "9,9'-methylenedi(9H-carbazole)",
    "C(n1ccnc1)n1ccnc1": "1,1'-methylenedi(1H-imidazole)",
    "O=C1c2ccccc2C(=O)N1CN1C(=O)c2ccccc2C1=O": "2,2'-methylenedi(1H-isoindole-1,3(2H)-dione)",
    "C1=NC2=C(N1)C(=NC=N2)SSC3=NC=NC4=C3NC=N4": "6,6'-disulfanediyldi(7H-purine)",
    "C1=CC(=O)N(C1=O)CCN2C(=O)C=CC2=O": "1,1'-(ethane-1,2-diyl)di(1H-pyrrole-2,5-dione)",
    "C(C1c2ccccc2-c2ccccc21)C1c2ccccc2-c2ccccc21": "9,9'-methylenedi(9H-fluorene)",
    "C(n1cccc1)n1cccc1": "1,1'-methylenedi(1H-pyrrole)",
    "O(c1ccc2[nH]ccc2c1)c1ccc2[nH]ccc2c1": "5,5'-oxydi(1H-indole)",
    "c1n[nH]cc1Cc1cn[nH]c1": "4,4'-methylenedi(1H-pyrazole)",
    # beside phenothiazine and phenoxazine in the Pheno...ine components of the book
    "C(N1c2ccccc2[Se]c2ccccc21)N1c2ccccc2[Se]c2ccccc21": "10,10'-methylenedi(10H-phenoselenazine)",
    "C(N1c2ccccc2[Te]c2ccccc21)N1c2ccccc2[Te]c2ccccc21": "10,10'-methylenedi(10H-phenotellurazine)",
}

# SMILES -> the PIN that keeps 'bis' (or 'di' for an added hydrogen), unchanged
KEPT_NAMES = {
    "Brc1ccc(Oc2ccc(Br)cc2)cc1": "1,1'-oxybis(4-bromobenzene)",                          # substituted
    "C(c1cncs1)c1cncs1": "5,5'-methylenebis(1,3-thiazole)",                             # locant-led
    "C(n1ncnc1)n1ncnc1": "1,1'-methylenebis(1H-1,2,4-triazole)",                        # locant-led after 1H
    "C(n1cccccc1)n1cccccc1": "1,1'-methylenebis(1H-azepine)",                           # Hantzsch-Widman
    "C(c1c[nH]c2ncccc12)c1c[nH]c2ncccc12": "3,3'-methylenebis(1H-pyrrolo[2,3-b]pyridine)",  # fusion
    "C(c1nc2ccccc2[nH]1)c1nc2ccccc2[nH]1": "2,2'-methylenebis(1H-1,3-benzimidazole)",   # benzo name
    "C(c1ccc2ccoc2c1)c1ccc2ccoc2c1": "6,6'-methylenebis(1-benzofuran)",
    "C(N1CCc2ccccc21)N1CCc2ccccc21": "1,1'-methylenebis(2,3-dihydro-1H-indole)",        # hydro prefixes
    "O=c1ccccn1C(=S)n1ccccc1=O": "1,1'-carbonothioyldi(pyridin-2(1H)-one)",             #
    "C(C1OC=C1)C1OC=C1": "2,2'-methylenebis(2H-oxete)",                                 # Hantzsch-Widman
    "C(N1C=C(O)C=CC=C1)N1C=C(O)C=CC=C1": "1,1'-methylenebis(1H-azepin-3-ol)",           # with a suffix
}


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", DI_NAMES.items())
def test_a_retained_unit_with_indicated_hydrogen_takes_di(opsin_gate, smiles, name):
    row = _tiered_namer("pin", "pin").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (name, "pin_verified")


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", KEPT_NAMES.items())
def test_the_names_that_keep_bis_are_unchanged(opsin_gate, smiles, name):
    row = _tiered_namer("pin", "pin").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (name, "pin_verified")


# unit name -> the multiplier the producer chooses for two units
MULTIPLIERS = {
    "1H-indole": "di", "9H-carbazole": "di", "7H-purine": "di", "4aH-carbazole": "di", "2H-pyran": "di",
    "1H-isoindole-1,3(2H)-dione": "di", "(2S)-1H-indole": "di", "1H-indol-5-ol": "di",
    "1H-indole-3-carboxylic acid": "di", "1H-pyrrole-2,5-dione": "di",
    # locant-led, substituted or hydro names after the indicated hydrogen
    "1H-1,2,4-triazole": "bis", "2H-1,3-benzodioxole": "bis", "5-bromo-1H-indole": "bis", "2,3-dihydro-1H-indole": "bis",
    # Hantzsch-Widman names, with or without a suffix
    "1H-azepine": "bis", "2H-tetrazole": "bis", "1H-pentazole": "bis", "2H-oxete": "bis", "2H-thiete": "bis",
    "1H-azepin-3-ol": "bis", "1H-azepine-4-carboxylic acid": "bis", "2H-azirine-3-carboxylic acid": "bis",
    "1H-phosphol-1-ol": "bis", "1H-borol-1-ol": "bis",
    # fusion and benzo names
    "1H-pyrrolo[2,3-b]pyridine": "bis", "1H-benzimidazole": "bis",
    # outside the closed list, unchanged: an ion, a 'thio' replacement name, a name that begins with 'tri'
    "1H-imidazol-3-ium": "bis", "4H-thiopyran": "bis", "9H-thioxanthene": "bis", "1H-trindene": "bis",
    # no indicated hydrogen
    "naphthalene": "di", "pyridine": "di", "4-bromobenzene": "bis",
}


@pytest.mark.parametrize("unit, multiplier", MULTIPLIERS.items())
def test_the_multiplier_reads_the_name_after_the_indicated_hydrogen(unit, multiplier):
    assert _select_multiplier(unit, 2) == multiplier


FAILS = [
    "3,3'-methylenebis(1H-indole)", "2,2'-methylenebis(1H-isoindole-1,3(2H)-dione)",
    "1,1'-[oxybis(methylene)]bis(1H-pyrrole-2,5-dione)", "6,6'-disulfanediylbis(7H-purine)",
    "9,9'-methylenebis(9H-fluorene)", "1,2,2-tris(1H-indol-3-yl)ethan-1-one",
    "2,3-bis(9H-fluoren-9-ylidene)butanedioic acid", "4,4'-methylenebis(1H-indole-3-carboxylic acid)",
]
PASSES = [
    "3,3'-methylenedi(1H-indole)", "di(1H-imidazol-1-yl)methanethione", "N,N'-bis(2H-tetrazol-5-yl)urea",
    "1,1'-methylenebis(1H-1,2,4-triazole)", "3,3'-methylenebis(1H-pyrrolo[2,3-b]pyridine)",
    "2,2'-methylenebis(1H-1,3-benzimidazole)", "1,1'-methylenebis(2,3-dihydro-1H-indole)",
    "3,3'-methylenebis(5-bromo-1H-indole)", "bis(1H-indol-3-yloxy)methane", "1,1'-methylenebis(1H-azepine)",
    "bis[(1H-indol-3-yl)methyl] sulfate", "5,5'-methylenebis(2H-1,3-benzodioxole)",
    # outside the closed list: salts and ions, a 'thio' replacement name, a Hantzsch-Widman name with a suffix
    "calcium bis(1H-indol-3-olate)", "zinc bis(1H-imidazole-2-thiolate)", "barium bis(9H-fluoren-9-ide)",
    "1,1'-methylenebis(1H-imidazol-3-ium)", "1,1'-methylenebis(4H-thiopyran)", "1,1'-methylenebis(1H-azepin-3-ol)",
]


@pytest.mark.parametrize("name", FAILS)
def test_the_check_flags_bis_before_a_retained_name_with_indicated_hydrogen(name):
    assert bis_before_indicated_hydrogen_check(None, name) is not None


@pytest.mark.parametrize("name", PASSES)
def test_the_check_passes_di_and_the_names_that_keep_bis(name):
    assert bis_before_indicated_hydrogen_check(None, name) is None


@pytest.mark.parametrize("unit", ["1H-indole", "9H-carbazole", "7H-purine", "1H-isoindole-1,3(2H)-dione",
                                  "10H-phenoselenazine", "10H-phenotellurazine", "1H-indole-3-carboxylic acid"])
def test_the_check_passes_the_name_the_producer_writes(unit):
    """The producer's multiplier for two units, in a multiplicative name, passes the check; 'bis' fails it."""
    multiplier = _select_multiplier(unit, 2)
    assert multiplier == "di"
    assert bis_before_indicated_hydrogen_check(None, f"1,1'-methylene{multiplier}({unit})") is None
    assert bis_before_indicated_hydrogen_check(None, f"1,1'-methylenebis({unit})") is not None


def test_the_check_is_registered():
    from rdkit import Chem
    from orthonym.validation.pin_spelling import check_pin_spelling
    mol = Chem.MolFromSmiles("C(c1c[nH]c2ccccc12)c1c[nH]c2ccccc12")
    assert "P-16.3.2" in {f.rule for f in check_pin_spelling(mol, "3,3'-methylenebis(1H-indole)")}
    assert "P-16.3.2" not in {f.rule for f in check_pin_spelling(mol, "3,3'-methylenedi(1H-indole)")}


@pytest.mark.parametrize("unit", [u for u in MULTIPLIERS if u[0].isdigit() and "H-" in u.split("-")[0] + "-"])
def test_the_producer_writes_di_exactly_where_the_check_flags_bis(unit):
    """For a unit that opens with indicated hydrogen: the producer writes 'di' if and only if the check flags 'bis'."""
    flagged = bis_before_indicated_hydrogen_check(None, f"1,1'-methylenebis({unit})") is not None
    assert flagged == (_select_multiplier(unit, 2) == "di")


def test_the_two_readers_hold_the_same_closed_list():
    assert ihu.RETAINED_STEMS == checks_marks._IH_RETAINED_STEMS
    assert ihu.SIMPLE_SUFFIXES == checks_marks._IH_SIMPLE_SUFFIXES
    for unit in MULTIPLIERS:
        assert ihu.retained_indicated_hydrogen_unit(unit) == bool(checks_marks._IH_SIMPLE_COMPONENT.fullmatch(unit))

