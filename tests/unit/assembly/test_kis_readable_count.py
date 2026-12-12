"""A wider tier writes the count word OPSIN reads for a catenation prefix multiplied more than 30 times.

The book multiplies 'sulfanylidene' with the derived multiplier ('5,7-bis(sulfanylidene)-...-dione (PIN)',
the Blue Book), and the PIN tier keeps that form. No OPSIN (2.9.0, main) reads a derived multiplier above 30
('hentriacontakis'), so since #205 the polysulfur chains of PubChem (158106941: 37 sulfanylidene groups) were declined;
1.1.0 named them with the simple count word, which OPSIN reads as the groups it counts. The wider tiers write it again
(user decision 2026-10-22, "Best-effort ships readable"), below the PIN.
"""
import pytest

pytestmark = pytest.mark.unit


def test_the_pin_tier_keeps_the_derived_multiplier():
    from orthonym.assembly.naming_utils import get_multiplier_prefix
    assert get_multiplier_prefix(37, "sulfanylidene") == "heptatriacontakis"
    assert get_multiplier_prefix(2, "sulfanylidene") == "bis"


def test_a_wider_tier_writes_the_count_word_above_30():
    from orthonym.assembly.naming_utils import get_multiplier_prefix
    from orthonym.metrics.provenance import wider_tier_ctx
    token = wider_tier_ctx.set(True)
    try:
        assert get_multiplier_prefix(37, "sulfanylidene") == "heptatriaconta"
        assert get_multiplier_prefix(30, "sulfanylidene") == "triacontakis"   # read by OPSIN: the book form stays
        assert get_multiplier_prefix(2, "sulfanylidene") == "bis"
        assert get_multiplier_prefix(37, "methyl") == "heptatriaconta"       # not a catenation prefix: as before
    finally:
        wider_tier_ctx.reset(token)


@pytest.mark.opsin_gate
def test_the_polysulfur_chain_is_named():
    from orthonym import Orthonym
    smiles = "SSS(=S)(=S)S(=S)(=S)S(=S)(=S)S(=S)(=S)S(=S)(=S)S(=S)(=S)S(=S)(=S)S(=S)(=S)S(=S)(=S)S(=S)(=S)S(=S)(=S)S(=S)(=S)S(=S)(=S)S(=S)(=S)S(=S)(=S)S(=S)(=S)S(=S)(=S)S(=S)(=S)S(=S)(=S)I"   # noqa: E501 -- PubChem 158106941
    row = Orthonym(general_fallback=True, general_fallback_unverified=True,
                   allow_aromatic_general=True).name_tiered(smiles)
    assert row["tier"] == "systematic_verified" and "heptatriacontasulfanylidene" in row["name"], row
