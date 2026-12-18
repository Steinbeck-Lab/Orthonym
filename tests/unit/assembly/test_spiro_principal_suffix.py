""" PIN conformance: a suffixable principal characteristic group on a
SPIRO parent must be cited as the principal SUFFIX, not demoted to a prefix.

Root cause (measured 2026-08-10): the `complex_ring` assembly named the acid/ol/
one/amine as a detachable prefix on a spiro parent (`9-carboxyspiro[5.5]undecane`),
where the PIN is `spiro[5.5]undecane-3-carboxylic acid`. von-Baeyer parents already
suffix correctly; only spiro demoted. Fix: the spiro handler prefers the general
engine's suffix-form name when it OPSIN-round-trips to the input (0-wrong).
"""
import pytest
from rdkit import Chem
from orthonym import Orthonym
from tests.support.default_tier import (  # noqa: E402
    declined_pin_row,
    default_tier_rule_applies,
)

# Default tier: the paper, Methods, "Tiers" (L73): "The default configuration emits a
# name only when the pipeline can build the preferred IUPAC name (PIN); otherwise, it
# declines." User decision 2026-09-30 ("Ship it in 1.0.2"): a name the code records
# as not the PIN is declined at the default tier with NO_VERIFIED_PIN; for the
# molecules below the test asserts that decline, the strict path's name and label,
# and the same name at the best-effort tier (tests/support/default_tier.py).
DEFAULT_TIER_DECLINES = frozenset()


def _dt_name(smiles):
    from orthonym import Orthonym
    if smiles in DEFAULT_TIER_DECLINES and default_tier_rule_applies():
        return declined_pin_row(smiles)["name"]
    return Orthonym(style="pin").name(smiles, on_failure="label")


@pytest.mark.parametrize("smiles,expected", [
    ("O=C(O)C1CCC2(CCCCC2)CC1", "spiro[5.5]undecane-3-carboxylic acid"),
    ("OC1CCC2(CCCCC2)CC1",      "spiro[5.5]undecan-3-ol"),
    ("O=C1CCC2(CCCCC2)CC1",     "spiro[5.5]undecan-3-one"),
    ("NC1CCC2(CCCCC2)CC1",      "spiro[5.5]undecan-3-amine"),
])
def test_spiro_principal_group_is_suffix_not_prefix(opsin_gate, smiles, expected):
    out = Orthonym(style="pin").name(Chem.CanonSmiles(smiles))
    assert out == expected, f"expected suffix PIN {expected!r}, got {out!r}"


@pytest.mark.parametrize("smiles,expected", [
    # PG-free spiro and von-Baeyer parents must be byte-identical (fix is scoped).
    ("C1CCC2(CCCCC2)CC1",              "spiro[5.5]undecane"),
    # lane lamd (2026-12-17, change-asserted-value): "RETAINED NAMES FOR VON BAEYER PARENT HYDRIDES"
    # (the Blue Book) "The retained names adamantane and cubane are used in general nomenclature and as preferred
    # IUPAC names"; Table 2.6 'adamantane (PIN) tricyclo[3.3.1.1^3,7]decane', the same numbering, so every locant
    # stays; the Blue Book's own '(1S,3R,5R,7R)-3-amino-5-bromoadamantan-1-ol (PIN)'. OPSIN 2.9.0 reads each new
    # name back to the input's full InChIKey (fresh java run outside the engine); making polycyclic.retained_cage_parent
    # return None restores the old von Baeyer name.
    ("OC(=O)C12CC3CC(CC(C3)C1)C2",     "adamantane-1-carboxylic acid"),
    ("OC(=O)C1CC2CCC1C2",              "bicyclo[2.2.1]heptane-2-carboxylic acid"),
])
def test_scope_unchanged(opsin_gate, smiles, expected):
    out = _dt_name(Chem.CanonSmiles(smiles))
    assert out == expected, f"scope regression: expected {expected!r}, got {out!r}"
