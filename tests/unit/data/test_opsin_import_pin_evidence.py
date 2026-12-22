"""An OPSIN-import trivial name is a PIN candidate only with Blue Book evidence (fix
a performance pass, wp7; whole-branch verification panel NIT on 'lepidine', TODO 'Open from T12
fix a performance pass (wp6)' item 2).

The promotion gate cannot tell a retained PIN from a trivial name, and the import's
is_pin flag is a uniform default; 'lepidine' (4-methylquinoline, 0 Blue Book hits)
shipped at pin_verified. Measured 2026-09-26: 488 promoted OPSIN-import names had no
PIN evidence. They left the whole-molecule PIN lookup: the systematic pipeline names
the molecule (316 of them, e.g. '4-methylquinoline'), and only when it derives nothing
does the trivial name ship, labelled non-PIN (breadth kept). A producer that builds a
larger name around such a component ('xanthosine 5'-(...)') still may, and the shipped
name is labelled non-PIN.
"""
import pytest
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
DEFAULT_TIER_DECLINES = frozenset({
    "Clc1ccc(C(c2ccc(Cl)cc2)C(Cl)(Cl)Cl)cc1",
    "O=c1[nH]c(=O)c2ncn([C@@H]3O[C@H](COP(=O)(O)OP(=O)(O)O)[C@@H](O)[C@H]3O)c2[nH]1",
})
# ... whose best-effort name is another one (it reads back exactly)
BEST_EFFORT_NAMES_IT_OTHERWISE = frozenset({
    "Clc1ccc(C(c2ccc(Cl)cc2)C(Cl)(Cl)Cl)cc1",
})


def _declined_pin_row(smiles):
    return declined_pin_row(
        smiles, best_effort_same=smiles not in BEST_EFFORT_NAMES_IT_OTHERWISE)


pytestmark = pytest.mark.unit


def _tiered(smiles):
    if smiles in DEFAULT_TIER_DECLINES and default_tier_rule_applies():
        return _declined_pin_row(smiles)
    from orthonym import Orthonym
    return Orthonym(style="pin").name_tiered(smiles)


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles,pin", [
    ("Cc1ccnc2ccccc12", "4-methylquinoline"),                         # was 'lepidine'
    ("CN1CCCC1c1cccnc1", "3-(1-methylpyrrolidin-2-yl)pyridine"),      # was 'nicotine'
    ("Cc1ncc(CO)c(CO)c1O", "4,5-bis(hydroxymethyl)-2-methylpyridin-3-ol"),  # 'pyridoxine'
    ("CC(C)CCCC(C)CCCC(C)CCCC(C)C", "2,6,10,14-tetramethylpentadecane"),     # 'pristane'
    # was 'bisphenol a', the trivial last resort, until the multiplicative names of
    # PIN class program batch 2 (Task 10): two identical phenol parents on identical
    # locants, linked by one group, take the multiplicative PIN (
    # the Blue Book), as '4,4′-methylenediphenol (PIN)'
    ("CC(C)(c1ccc(O)cc1)c1ccc(O)cc1", "4,4'-(propane-2,2-diyl)diphenol"),
    # was 'diethylstilbestrol', the trivial last resort, until the central group of a multiplicative
    # name could carry the configuration of its double bond (
    # the Blue Book '1,1'-[(1E)-1-(4-chlorophenyl)ethene-1,2-diyl]dibenzene (PIN)'):
    # two identical phenol parents on 'hex-3-ene-3,4-diyl'
    ("CC/C(=C(/CC)c1ccc(O)cc1)c1ccc(O)cc1", "4,4'-[(3E)-hex-3-ene-3,4-diyl]diphenol"),
    # was 'rhapontigenin', the trivial last resort, until the ring with the most principal groups became the
    # parent. SENIORITY ORDER FOR PARENT STRUCTURES, (the Blue Book): "The
    # senior parent structure has the maximum number of substituents corresponding to the principal
    # characteristic group (suffix)": the ring with two OH is the parent, the ring with one is in the prefix;
    # the double bond has no configuration in the input, so the name cites none
    ("COc1ccc(C=Cc2cc(O)cc(O)c2)cc1O", "5-[2-(3-hydroxy-4-methoxyphenyl)ethen-1-yl]benzene-1,3-diol"),
])
def test_systematic_pin_replaces_the_trivial_name(smiles, pin):
    from tests.support.rt_assert import name_is_rt_exact
    r = _tiered(smiles)
    assert r["name"] == pin and r["tier"] == "pin_verified", r
    assert name_is_rt_exact(pin, smiles)


@pytest.mark.opsin_gate
def test_a_systematic_name_replaces_the_last_resort_below_the_pin():
    # 'dichlorodiphenyltrichloroethane', the trivial last resort ('bisphenol a', 'diethylstilbestrol' and
    # 'rhapontigenin' were this row before, until a systematic name was built), left it in lane lbt: the benzene
    # collector names the '[2,2,2-trichloro-1-(4-chlorophenyl)ethyl]' group now. Not the PIN: two identical
    # 4-chlorophenyl units on one linker take the multiplicative name, which is not built here
    r = _tiered("Clc1ccc(C(c2ccc(Cl)cc2)C(Cl)(Cl)Cl)cc1")
    assert r["name"] == "1-chloro-4-[2,2,2-trichloro-1-(4-chlorophenyl)ethyl]benzene", r
    assert r["tier"] != "pin_verified" and not r["is_pin"], r


@pytest.mark.opsin_gate
def test_component_trivial_name_is_labelled_non_pin():
    smiles = ("O=c1[nH]c(=O)c2ncn([C@@H]3O[C@H](COP(=O)(O)OP(=O)(O)O)[C@@H](O)[C@H]3O)"
              "c2[nH]1")
    r = _tiered(smiles)
    assert r["name"] == "xanthosine 5'-(trihydrogen diphosphate)", r
    assert r["tier"] != "pin_verified" and not r["is_pin"], r


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles,name", [
    ("C[O-]", "methoxide"),          #
    ("CC[O-]", "ethoxide"),
    ("c1ccc2nc3ccccc3nc2c1", "phenazine"),   # printed '(PIN)'
])
def test_blue_book_evidence_keeps_the_retained_pin(smiles, name):
    r = _tiered(smiles)
    assert r["name"] == name and r["tier"] == "pin_verified", r


def test_the_lookup_split_is_disjoint():
    from orthonym.data import (
        ALL_RETAINED_NAMES,
        OPSIN_UNVERIFIED_RETAINED_NAMES,
        _OPSIN_IMPORT_PIN_EVIDENCE,
    )
    from orthonym.data.retained_names import RETAINED_NAMES as hand_curated
    for smi, name in OPSIN_UNVERIFIED_RETAINED_NAMES.items():
        assert name.lower() not in _OPSIN_IMPORT_PIN_EVIDENCE
        if smi not in hand_curated:
            assert smi not in ALL_RETAINED_NAMES, (smi, name)
