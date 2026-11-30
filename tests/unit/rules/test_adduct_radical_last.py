"""A mixture whose adduct name OPSIN reads only with its radical component cited last is named in that order
(``rules/adduct_radical_last.py``), where the adduct naming used to refuse it.

 "Organic adducts" (the Blue Book): "Names are formed by citing the names of individual compounds"; the
order of the components carries no structure. OPSIN reads a radical component ('boranuidyl', '-ylidene') only as the
last component; with seven components '...—methanol—boranuidyl—magnesium(2+)' is not read, '...—magnesium(2+)—
boranuidyl' is. An adduct name with a radical component is no PIN,:37556). Only where the OPSIN in use
reads adducts with a radical component (``opsin_capabilities.radical_adduct_enabled``; OPSIN 2.9.0 reads none).
"""
import pytest

from orthonym import opsin_capabilities as caps
from orthonym.cli import _tiered_namer
from tests.support.rt_assert import name_best_effort, name_is_rt_exact

pytestmark = pytest.mark.opsin_gate

_FIVE = "CO.CCO.CCCO.CCCCO.CCCCCO.[Mg+2].[BH3-].[BH3-]"
_FOUR = "CO.CCO.CCCO.CCCCO.[Mg+2].[BH3-].[BH3-]"


def _reads_radical_adducts() -> bool:
    try:
        return caps.radical_adduct_enabled()
    except Exception:
        return False


@pytest.mark.skipif(not _reads_radical_adducts(), reason="the OPSIN in use reads no adduct with a radical component")
@pytest.mark.parametrize("smiles,expected", [
    (_FIVE, "pentan-1-ol—butan-1-ol—propan-1-ol—ethanol—methanol—magnesium(2+)—boranuidyl (1/1/1/1/1/1/2)"),
    # named today through the reorder of the shipped name: unchanged
    (_FOUR, "butan-1-ol—propan-1-ol—ethanol—methanol—magnesium(2+)—boranuidyl (1/1/1/1/1/2)"),
    # the component-word producer (``adducts._component_adduct_words_and_name``); the bare tin atom is not moved
    ("CO.CCO.CCCO.CCCCO.CCCCCO.[Sn].[SnH2]",
     "pentan-1-ol—butan-1-ol—propan-1-ol—ethanol—methanol—tin—stannylidene (1/1/1/1/1/1/1)"),
])
def test_radical_component_cited_last(smiles, expected):
    res = name_best_effort(smiles)
    assert (res["name"], res["tier"]) == (expected, "systematic_verified"), res
    assert not res["is_pin"] and name_is_rt_exact(res["name"], smiles)
    assert _tiered_namer("pin", "pin").name_tiered(smiles)["tier"] == "abstain"   # no PIN for an adduct name


def test_a_bare_metal_atom_is_not_moved():
    from rdkit import Chem
    from orthonym.rules.adduct_radical_last import _radical_indices
    ordered = [("CO", 1), ("[K]", 1), ("[Ir]", 1), ("[SnH2]", 1), ("[HH]", 1)]
    assert _radical_indices(ordered, {s: Chem.MolFromSmiles(s) for s, _c in ordered}) == [3, 4]


def test_no_move_without_the_capability(monkeypatch):
    monkeypatch.setattr(caps, "radical_adduct_enabled", lambda: False)
    from orthonym.rules.adduct_radical_last import radical_last_drawn_name
    assert radical_last_drawn_name([("CO", 1), ("[BH3-]", 2), ("[Mg+2]", 1)],
                                   [[("methanol", 1), ("boranuidyl", 2), ("magnesium(2+)", 1)]], None, None) is None
