"""A completely and uniformly halogenated ring parent omits all its locants (the Blue Book; the engine
writes 'hexafluorobenzene', 'pentachlorophenyl'; '1-chloro-2-(pentafluoroethyl)benzene (PIN)'). A name that cites
them keeps it below the PIN label (validation/spelling/checks_perhalo_ring_locant.py)."""
import pytest

from orthonym.validation.spelling.checks_perhalo_ring_locant import perhalo_ring_locant_check as check

pytestmark = pytest.mark.opsin_gate


@pytest.mark.parametrize("name", [
    "2,3,4,5,6-pentafluorobenzoic acid",
    "ethyl 2,3,4,5,6-pentafluorobenzoate",
    "2,3,4,5,6-pentachlorophenol",
    "2,3,4,5-tetrabromothiophene",
    "2,3,5,6-tetrachloropyrazine",
    "1,2,3,4,5,6,7,8-octafluoronaphthalene",
    "1-(2,3,4,5,6-pentafluorophenyl)ethan-1-one",
    "1,1'-sulfanediylbis(2,3,4,5,6-pentafluorobenzene)",
    "bis(2,3,4,5,6-pentafluorobenzoic) anhydride",
    "2,3,4,5,6-pentafluorobenzene-1-sulfonic acid",
])
def test_a_locanted_perhalo_ring_parent_is_flagged(name):
    assert check(None, name) is not None


@pytest.mark.parametrize("name", [
    "pentafluorobenzoic acid",
    "hexafluorobenzene",
    "2,3,5,6-tetrafluoropyridine",                # partial
    "2,3,4,5,6-pentafluoropyridine 1-oxide",      # another locant is cited
    "2,3,5,6-tetrachlorobenzene-1,4-diol",        # suffix locants
    "2,3,4,5-tetrachloro-6-methylphenol",         # not in the same way
    "2,3,4,5,6-pentafluoroaniline",               # the N-H atoms are substitutable
    "[(2,3,4,5,6-pentafluorobenzoyl)oxy]benzene", # acyl prefixes are not read
    "2,2,3,3-tetrafluorofuran",                   # repeated locants: not a ring position set
    "pentafluorophenyl 2-methylpropanoate",
    "2,3,5,6-tetrafluorobenzene-1,4-dicarboxylic acid",
    "1,1'-sulfanediylbis(2,3,4,5-tetrafluorobenzene)",   # partial
])
def test_other_names_are_not_flagged(name):
    assert check(None, name) is None


def test_the_name_is_kept_below_the_pin_label(monkeypatch):
    # the top-level exit ships the locant-free form ('pentafluorobenzoic acid',
    # tests/unit/rules/test_uniform_halogen_locant_omission.py); when it is not built, the cited form is no PIN
    from orthonym import namer
    from orthonym.cli import _tiered_namer
    monkeypatch.setattr(namer, "uniform_halogen_name", lambda name, smiles: name)
    row = _tiered_namer("pin", "best-effort").name_tiered("OC(=O)c1c(F)c(F)c(F)c(F)c1F")
    assert row["name"] == "2,3,4,5,6-pentafluorobenzoic acid", row
    assert not row["is_pin"] and row["tier"] != "pin_verified", row
