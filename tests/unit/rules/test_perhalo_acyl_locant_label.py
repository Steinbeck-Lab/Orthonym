"""A completely and uniformly halogenated alkanoyl unit omits all its locants: 'heptafluorobutanoic acid (PIN)'
, the Blue Book). An ester, salt, anion, acyl halide or acyl prefix that cites them keeps its
name below the PIN label (validation/spelling/checks_perhalo_acyl_locant.py); an amide keeps its locants (N-H)."""
import pytest

from orthonym.validation.spelling.checks_perhalo_acyl_locant import perhalo_acyl_locant_check as check

pytestmark = pytest.mark.opsin_gate


@pytest.mark.parametrize("name", [
    "methyl 2,2,3,3,4,4,4-heptafluorobutanoate",
    "sodium 2,2,3,3,3-pentafluoropropanoate",
    "2,2,3,3,4,4,4-heptafluorobutanoyl chloride",
    "2-(2,2,3,3,4,4,4-heptafluorobutanoyl)cyclohexan-1-one",
    "[(2,2,3,3,4,4,4-heptafluorobutanoyl)oxy]benzene",
    "icosyl 2,2,3,3,3-pentafluoropropanoate",                     # 'osyl' of the sugar guard must not skip it
    "bis(2,2,3,3,4,4,4-heptafluorobutanoic) anhydride",
    "S-methyl 2,2,3,3,4,4,4-heptafluorobutanethioate",
    "methyl 2,2,3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13,14,14,14-heptacosafluorotetradecanoate",
])
def test_a_locanted_perhalo_alkanoyl_unit_is_flagged(name):
    assert check(None, name) is not None


@pytest.mark.parametrize("name", [
    "methyl heptafluorobutanoate",
    "heptafluorobutanoic acid",
    "2,2,3,3,3-pentafluoropropanamide",          # the amide N-H is substitutable
    "2,2,3,3,3-pentafluoropropan-1-ol",          # the CH2 is not substituted ('(PIN)':3021)
    "2,2-dichloro-3,3,3-trifluoropropanoate",    # not in the same way
    "methyl 2,2,3,3-tetrafluoropropanoate",      # partial
    "2,2,3,3,4,4,4-heptafluorobutane-1-sulfonate",
])
def test_other_units_are_not_flagged(name):
    assert check(None, name) is None


def test_an_acyl_prefix_with_locants_is_kept_below_the_pin_label():
    from orthonym.cli import _tiered_namer
    row = _tiered_namer("pin", "best-effort").name_tiered("O=C1CCCCC1C(=O)C(F)(F)C(F)(F)C(F)(F)F")
    assert row["name"] and not row["is_pin"] and row["tier"] != "pin_verified", row


@pytest.mark.parametrize("smiles,name", [
    ("COC(=O)C(F)(F)C(F)(F)C(F)(F)F", "methyl heptafluorobutanoate"),
    ("c1ccccc1OC(=O)C(F)(F)C(F)(F)C(F)(F)F", "phenyl heptafluorobutanoate"),
    ("ClC(=O)C(F)(F)C(F)(F)C(F)(F)F", "heptafluorobutanoyl chloride"),
    ("BrC(=O)C(F)(F)C(F)(F)F", "pentafluoropropanoyl bromide"),
    ("COC(=O)C(F)(F)C(F)(F)C(F)F", "methyl 2,2,3,3,4,4-hexafluorobutanoate"),      # partial: locants stay
    ("FC(F)=C(F)C(=O)Cl", "2,3,3-trifluoroprop-2-enoyl chloride"),                # alkenoyl: locants stay
    ("COC(=O)C(F)(F)C(F)(Cl)F", "methyl 3-chloro-2,2,3,3-tetrafluoropropanoate"),  # mixed halogens
])
def test_the_ester_and_acyl_halide_writers_omit_the_locants(smiles, name):
    """The ester and acyl halide writers omit the locants of a completely halogenated chain
    (assembly/perhalo_acyl.unlocanted_perhalo_prefix; 'heptafluorobutanoic acid (PIN)',:3017)."""
    from orthonym.cli import _tiered_namer
    row = _tiered_namer("pin", "pin").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (name, "pin_verified"), row
