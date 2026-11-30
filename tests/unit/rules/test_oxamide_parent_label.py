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


@pytest.mark.parametrize("smiles,pin,general", [
    ("CNC(=O)C(=O)NC", "N1,N2-dimethyloxamide", "N1,N2-dimethylethanediamide"),
    ("N#CCNC(=O)C(=O)NCC#N", "N1,N2-bis(cyanomethyl)oxamide", "N1,N2-bis(cyanomethyl)ethanediamide"),
    ("O=C(Nc1ccccc1)C(=O)Nc1ccccc1", "N1,N2-diphenyloxamide", "N1,N2-diphenylethanediamide"),
])
def test_the_pin_tier_spells_oxamide_and_a_wider_tier_the_form_opsin_reads(smiles, pin, general):
    """The PIN tier writes the book's 'oxamide' name and reads it back through its twin ('N,N'-...oxamide',
    validation/twin_spellings.oxamide_n_locants); a wider tier writes 'ethanediamide', kept below the PIN label."""
    from orthonym.cli import _tiered_namer
    row = _tiered_namer("pin", "pin").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (pin, "pin_verified"), row
    wide = _tiered_namer("pin", "best-effort").name_tiered(smiles)
    assert wide["name"] == general and not wide["is_pin"], wide


def test_bare_oxamide_keeps_its_pin():
    from orthonym.cli import _tiered_namer
    row = _tiered_namer("pin", "best-effort").name_tiered("NC(=O)C(=O)N")
    assert (row["name"], row["tier"]) == ("oxamide", "pin_verified"), row


def test_a_salt_part_on_ethanediamide_is_kept_below_the_pin_label():
    assert check(None, "N1,N2-bis(2-aminoethyl)ethanediamide\u2014hydrogen chloride (1/2)") is not None


def test_one_group_on_oxamide_cites_no_locant():
    """Every N-H of oxamide is equivalent, so one group takes no locant ('methylurea (PIN)',,
    the Blue Book); OPSIN reads the name as written."""
    from orthonym.cli import _tiered_namer
    row = _tiered_namer("pin", "pin").name_tiered("CC1=C(C=C(C=C1)NC(=O)C(=O)N)C")
    assert (row["name"], row["tier"]) == ("(3,4-dimethylphenyl)oxamide", "pin_verified"), row


@pytest.mark.parametrize("name,twin", [
    ("N1,N2-dimethyloxamide", "N,N'-dimethyloxamide"),
    ("N1-[2-(N1-methylhydrazinyl)ethyl]-N2-methyloxamide", "N-[2-(N1-methylhydrazinyl)ethyl]-N'-methyloxamide"),
    ("N1,N2-dimethyloxamide\u2014hydrogen chloride (1/1)", "N,N'-dimethyloxamide\u2014hydrogen chloride (1/1)"),
    ("N1-methylbenzene-1,2-diamine\u2014oxamide (1/1)", "N1-methylbenzene-1,2-diamine\u2014oxamide (1/1)"),
    ("N,N-dimethylpyridine-3-carboxamide", "N,N-dimethylpyridine-3-carboxamide"),
    ("N1,N2-dimethylthiooxamide", "N1,N2-dimethylthiooxamide"),
    ("oxamic acid", "oxamic acid"),
])
def test_the_twin_rewrites_only_the_locants_of_the_oxamide_parent(name, twin):
    from orthonym.validation.twin_spellings import _oxamide_n_locants
    assert _oxamide_n_locants(name) == twin
