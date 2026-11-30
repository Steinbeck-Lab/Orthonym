"""An adduct name is a PIN only when each organic component is named by its PIN: 'ethanol—pyridine (1/1) (PIN)'
, the Blue Book). A component whose name the PIN spelling checks reject keeps the adduct below the
PIN label (rules/adduct_component_pin.py); the names do not change."""
import pytest

pytestmark = pytest.mark.opsin_gate


@pytest.mark.parametrize("smiles,name", [
    ("CCC(=O)O.Oc1c(F)c(F)c(F)c(F)c1F", "propanoic acid—2,3,4,5,6-pentafluorophenol (1/1)"),
    ("CC(=O)O.Cc1cc(C)n(C(=N)N)n1", "acetic acid—1-carbamimidoyl-3,5-dimethyl-1H-pyrazole (1/1)"),
])
def test_an_adduct_with_a_non_pin_component_is_no_pin(smiles, name):
    from orthonym.cli import _tiered_namer
    row = _tiered_namer("pin", "best-effort").name_tiered(smiles)
    assert row["name"] == name and not row["is_pin"] and row["tier"] == "systematic_verified", row


@pytest.mark.parametrize("smiles,name", [
    ("CCO.c1ccncc1", "ethanol—pyridine (1/1)"),
    ("CC(=O)O.C1CCNCC1", "acetic acid—piperidine (1/1)"),
    # an isotope-labelled part keeps its locant ('(2-13C)ethan-1-ol [not (2-13C)ethanol]', the Blue Book); the
    # unlabelled parent the isotope route names ('ethan-1-ol') is not judged as a PIN spelling
    ("[13CH3]CO.c1ccncc1", "(2-13C)ethan-1-ol—pyridine (1/1)"),
])
def test_an_adduct_of_pin_components_keeps_its_label(smiles, name):
    from orthonym.cli import _tiered_namer
    row = _tiered_namer("pin", "pin").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (name, "pin_verified"), row
