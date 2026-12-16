"""A name OPSIN reads with the configuration on another bond is no verified name.

The self-consistency gate compares OPSIN's reading of a name with the input. After the full standard InChIKeys differ, a
reading with another exact constitution but the same skeleton block used to be accepted when the RegistrationHash
tautomer stereo layers agreed. That layer is blind to E/Z in conjugated systems, so two kinds of wrong reading passed:
- an eight-membered mancude ring drawn in another Kekule form than OPSIN's: 'methyl (6Z)-azocine-4-carboxylate' for
  COC(=O)C1=C/C=C\\C=NC=C1 (double bonds N1=C8, C2=C3, C4=C5, C6=C7, the Z on C6=C7) is read by OPSIN in its own form
  (N1=C2, C3=C4, C5=C6, C7=C8) with the Z on C5=C6; the full keys differ, and the name was labelled pin_verified;
- a tautomer read with a flipped E/Z.
A tautomer that keeps its configuration has the input's full key and is accepted before this point, so the other
readings now fail. A name ships only when it is validated to describe the input structure.
"""
import pytest

import orthonym.namer as nm
from orthonym.cli import _tiered_namer


@pytest.mark.unit
@pytest.mark.parametrize("given, read", [
    ("COC(=O)C1=C/C=C\\C=NC=C1", "N1=CC=C(\\C=C/C=C1)C(=O)OC"),        # another Kekule form, Z on another bond
    ("C/C=C/c1cc[nH]n1", "C/C=C\\c1ccn[nH]1"),                         # a tautomer with a flipped E/Z
    ("C/C=C/C=C/C(=O)N", "C/C=C\\C=C/C(O)=N"),
])
def test_another_configuration_in_another_form_is_a_mismatch(given, read):
    assert nm._self_consistency_verdict(given, read) == "mismatch"


@pytest.mark.unit
def test_a_tautomer_that_keeps_its_configuration_is_still_accepted():
    assert nm._self_consistency_verdict("C/C=C/c1cc[nH]n1", "C/C=C/c1ccn[nH]1") == "ok"


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, old_name", [
    ("COC(=O)C1=C/C=C\\C=NC=C1", "methyl (6Z)-azocine-4-carboxylate"),
    ("N#CC1=C/C=C\\C=NC=C1", "(6Z)-azocine-4-carbonitrile"),
    ("OC1=C/C=C\\C=NC=C1", "(6Z)-azocin-4-ol"),
    ("CC1=C/C=C/C=C/2\\C=CC=CC2=C1", "(8E,10E)-6-methylbenzo[8]annulene"),
])
def test_the_pin_tier_no_longer_labels_a_name_read_in_another_form(smiles, old_name):
    pin = _tiered_namer("pin", "pin").name_tiered(smiles)
    assert pin["tier"] != "pin_verified" and pin["name"] != old_name, pin
    wider = _tiered_namer("pin", "best-effort").name_tiered(smiles)
    assert wider["tier"] == "systematic_verified" and wider["name"] != old_name, wider
