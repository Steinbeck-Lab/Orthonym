"""A diamide of oxalic acid takes the retained parent 'oxamide' in the PIN: 'oxamide (PIN) (substitution allowed; see
' (the Blue Book), 'N1,N2-bis(cyanomethyl)oxamide (PIN)' (:33087). A name on 'ethanediamide' is
kept below the PIN label (validation/spelling/checks_oxamide_parent.py); OPSIN 2.9.0 does not read 'N1,N2-...oxamide',
so the name itself does not change."""
import pytest

from orthonym.validation.spelling.checks_oxamide_parent import oxamide_parent_check as check

pytestmark = pytest.mark.opsin_gate


@pytest.mark.parametrize("name", [
    "N1,N2-dimethylethanediamide",
    "N1-methylethanediamide",
    "N1-benzyl-N2-(1,3-thiazol-2-yl)ethanediamide",
    "N1,N2-dimethylethanediamide—hydrogen chloride (1/1)",
])
def test_an_ethanediamide_parent_is_flagged(name):
    assert check(None, name) is not None


@pytest.mark.parametrize("name", ["oxamide", "N1,N2-bis(cyanomethyl)oxamide", "ethanedithioamide", "ethanediamidine",
                                  "phenylmethanediamide", "N1,N3-dimethylpropanediamide"])
def test_other_parents_are_not_flagged(name):
    assert check(None, name) is None


@pytest.mark.parametrize("smiles,name", [
    ("CNC(=O)C(=O)NC", "N1,N2-dimethylethanediamide"),
    ("N#CCNC(=O)C(=O)NCC#N", "N1,N2-bis(cyanomethyl)ethanediamide"),
])
def test_the_name_is_kept_below_the_pin_label(smiles, name):
    from orthonym.cli import _tiered_namer
    row = _tiered_namer("pin", "best-effort").name_tiered(smiles)
    assert row["name"] == name and row["tier"] != "pin_verified" and not row["is_pin"], row


def test_bare_oxamide_keeps_its_pin():
    from orthonym.cli import _tiered_namer
    row = _tiered_namer("pin", "best-effort").name_tiered("NC(=O)C(=O)N")
    assert (row["name"], row["tier"]) == ("oxamide", "pin_verified"), row


def test_a_salt_part_on_ethanediamide_is_kept_below_the_pin_label():
    assert check(None, "N1,N2-bis(2-aminoethyl)ethanediamide\u2014hydrogen chloride (1/2)") is not None
