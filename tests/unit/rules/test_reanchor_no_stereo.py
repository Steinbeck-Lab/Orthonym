"""The stereo re-anchor of a flat name does nothing for a molecule without stereo.

``rules.stereochemistry.inject_stereo_reanchored_rt_gated`` re-anchors the input's stereo to OPSIN's numbering of a flat
name (``validation.opsin_roundtrip.opsin_atom_locant_map``). A molecule without a stereo element has nothing to
re-anchor, and the map's match search over a mixture with a long symmetric siloxane chain never returned in native code
(PubChem 161693683, a NATIVE_HANG of the 12-10 run; the name of 1.1.0 is built again).
"""
import pytest
from rdkit import Chem

pytestmark = pytest.mark.unit


def test_no_stereo_no_reanchor(monkeypatch):
    from orthonym.rules import stereochemistry as st
    from orthonym.validation import opsin_roundtrip as rt

    calls = []
    monkeypatch.setattr(rt, "opsin_atom_locant_map", lambda *a, **k: calls.append(a))
    monkeypatch.setattr(rt, "opsin_roundtrip_check", lambda smiles, name, *a, **k: {"passed": False})
    mol = Chem.MolFromSmiles("CC.C=COC(=O)OC")
    assert st.inject_stereo_reanchored_rt_gated("ethane—ethenyl methyl carbonate", mol, None) is not None
    assert not calls, "the locant map was asked for a molecule without stereo"
