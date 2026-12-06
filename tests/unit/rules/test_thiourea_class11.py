"""Thiourea ranks as an amide (class 11), senior to hydrazides through imines (after a contribution by chenyangsu).

Heading "SENIORITY ORDER FOR CLASSES" (the Blue Book), Table 4.1: "11 Amides [in the order of the corresponding
acids; cyclic amides are named as heterocycles (see class 16 below)]", above nitriles (14), aldehydes (15), ketones (16),
hydroxy compounds (17), amines (19) and imines (20). Thiourea is 'carbonothioic diamide'; heading "Chalcogen
analogues of urea and isourea": "Preferred IUPAC names use the letter locants N, and N′". Anions, zwitterions and
cations rank above amides, so a charged species keeps its charged group as the parent and the thiourea stays a prefix. A
cyclic thiourea is a heterocycle and does not take the parent class.
"""
import pytest
from rdkit import Chem

from orthonym.validation.spelling.checks_parent import principal_class_check
from tests.support.pin_tiers import assert_not_pin_labelled, assert_pin_at_both_tiers

PIN_ROWS = [
    ("O=Cc1ccc(NC(=S)N)cc1", "N-(4-formylphenyl)thiourea"),
    ("CNC(=S)NCCS", "N-methyl-N'-(2-sulfanylethyl)thiourea"),
    ("OCCNC(=S)N", "N-(2-hydroxyethyl)thiourea"),
    ("NCCNC(=S)N", "N-(2-aminoethyl)thiourea"),
    ("N#CCCNC(=S)N", "N-(2-cyanoethyl)thiourea"),
    ("CC(=O)CCNC(=S)N", "N-(3-oxobutyl)thiourea"),
    ("O=CCCNC(=S)N", "N-(3-oxopropyl)thiourea"),
    ("Oc1ccc(NC(=S)N)cc1", "N-(4-hydroxyphenyl)thiourea"),
    ("Nc1ccc(NC(=S)N)cc1", "N-(4-aminophenyl)thiourea"),
    ("N#Cc1ccc(NC(=S)N)cc1", "N-(4-cyanophenyl)thiourea"),
    ("CC(=O)c1ccc(NC(=S)N)cc1", "N-(4-acetylphenyl)thiourea"),
    ("S=C(NCCO)NCCC#N", "N-(2-cyanoethyl)-N'-(2-hydroxyethyl)thiourea"),
    ("OCCNC(=[Se])N", "N-(2-hydroxyethyl)selenourea"),
    ("CC(=N)c1ccc(NC(=S)N)cc1", "N-(4-ethanimidoylphenyl)thiourea"),                # an imine
]

# the prefix names of the same molecules are correct but not the PIN
NOT_PIN_ROWS = [
    ("O=Cc1ccc(NC(=S)N)cc1", "4-(carbamothioylamino)benzaldehyde"),
    ("CNC(=S)NCCS", "2-[(methylcarbamothioyl)amino]ethane-1-thiol"),
    ("OCCNC(=S)N", "2-(carbamothioylamino)ethan-1-ol"),
    ("N#CCCNC(=S)N", "3-(carbamothioylamino)propanenitrile"),
    # the thiourea builder declines and the principal-class check does not read the diazo name: the inner dispatch
    # labels it below the PIN
    ("[N-]=[N+]=CC(=O)c1ccc(NC(=S)N)cc1", "1-[4-(carbamothioylamino)phenyl]-2-diazoethan-1-one"),
]

# unchanged: a senior group, a charged species, a cyclic thiourea
CONTROL_ROWS = [
    ("OC(=O)CCNC(=S)N", "3-(carbamothioylamino)propanoic acid"),
    ("NC(=O)CCNC(=S)N", "3-(carbamothioylamino)propanamide"),
    ("NC(=S)NCC[O-].[Na+]", "sodium 2-(carbamothioylamino)ethoxide"),
    ("NC(=S)NCC[NH3+].[Cl-]", "2-(carbamothioylamino)ethan-1-aminium chloride"),
    ("NC(=S)NCC[S-].[K+]", "potassium 2-(carbamothioylamino)ethane-1-thiolate"),
    ("NC(=S)NCC(=O)[O-].[Na+]", "sodium (carbamothioylamino)acetate"),
    ("O=Cc1ccc(N2CCNC2=S)cc1", "4-(2-sulfanylideneimidazolidin-1-yl)benzaldehyde"),
    # esters and partial esters of phosphoric, phosphorous and sulfuric acid rank above the amides (classes 7 and 9)
    ("NC(=S)Nc1ccc(OP(=O)(OCC)OCC)cc1", "4-(carbamothioylamino)phenyl diethyl phosphate"),
    ("NC(=S)Nc1ccc(OP(=O)(O)OC)cc1", "4-(carbamothioylamino)phenyl methyl hydrogen phosphate"),
    ("NC(=S)Nc1ccc(OS(=O)(=O)OC)cc1", "4-(carbamothioylamino)phenyl methyl sulfate"),
    ("NC(=S)Nc1ccc(OS(=O)(=O)O)cc1", "4-(carbamothioylamino)phenyl hydrogen sulfate"),
    ("NC(=S)Nc1ccc(OP(OC)OC)cc1", "4-(carbamothioylamino)phenyl dimethyl phosphite"),
    ("CC(=O)c1ccc(NC(=S)N)cc1OS(=O)(=O)O", "2-acetyl-5-(carbamothioylamino)phenyl hydrogen sulfate"),
]


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles,pin", PIN_ROWS + CONTROL_ROWS)
def test_thiourea_class11_pin(smiles, pin):
    assert_pin_at_both_tiers(smiles, pin)


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles,non_pin", NOT_PIN_ROWS)
def test_thiourea_prefix_name_is_not_pin(smiles, non_pin):
    assert_not_pin_labelled(smiles, non_pin)


@pytest.mark.unit
@pytest.mark.parametrize("smiles,name", [
    ("O=Cc1ccc(NC(=S)N)cc1", "4-(carbamothioylamino)benzaldehyde"),
    ("O=Cc1ccc(C#N)cc1", "4-cyanobenzaldehyde"),
    ("O=Cc1ccc(C(=O)O)cc1", "4-carboxybenzaldehyde"),
])
def test_a_retained_aldehyde_parent_is_read_as_an_aldehyde(smiles, name):
    failure = principal_class_check(Chem.MolFromSmiles(smiles), name)
    assert failure is not None and failure.rule == "P-41", name


@pytest.mark.unit
def test_a_cyclic_or_charged_thiourea_is_not_the_parent_class():
    from orthonym.assembly.handlers.thiourea import thiourea_parent_expected
    from orthonym.perception.functional_groups import detect_functional_groups

    class F:
        def __init__(self, smiles, principal, species="neutral"):
            self.mol = Chem.MolFromSmiles(smiles)
            self.functional_groups = detect_functional_groups(self.mol)
            self.principal_group = principal
            self.species_type = species

    assert thiourea_parent_expected(F("O=Cc1ccc(NC(=S)N)cc1", "aldehyde"))
    assert not thiourea_parent_expected(F("O=Cc1ccc(N2CCNC2=S)cc1", "aldehyde"))      # ring thiourea
    assert not thiourea_parent_expected(F("OCCNC(=S)N", "alcohol", species="salt"))    # charged species
    assert not thiourea_parent_expected(F("NC(=O)NCCNC(=S)NCCO", "alcohol"))           # urea present
    assert not thiourea_parent_expected(F("OCCNC(=S)NCCOP(=O)(OC)OC", "alcohol"))      # a phosphate ester present
    assert not thiourea_parent_expected(F("CCOP(=O)(OCC)NC(=S)NCCO", "alcohol"))       # N-phosphoryl: class 9
    assert not thiourea_parent_expected(F("O/N=C/c1ccc(NC(=S)N)cc1", "oxime"))         # named on the aldehyde


@pytest.mark.opsin_gate
def test_another_handlers_name_is_below_the_pin_when_the_thiourea_builder_declines(monkeypatch):
    """Any other handler's name ('3-[(methylcarbamothioyl)amino]propan-1-ol') stays below the PIN when the thiourea
    builder declines: the principal-class spelling check reads the thiourea as the senior class."""
    from orthonym.assembly import composer
    from orthonym.cli import _tiered_namer
    monkeypatch.setattr(composer, "_try_name_thiourea", lambda features: None)
    smiles = "OCCCNC(=S)NC"                      # used by no other test here: no memo from an earlier call
    pin = _tiered_namer("pin", "pin").name_tiered(smiles)
    assert pin["tier"] != "pin_verified", pin
    best = _tiered_namer("pin", "best-effort").name_tiered(smiles)
    assert best["name"] and not best["name"].endswith("thiourea") and best["tier"] != "pin_verified", best
