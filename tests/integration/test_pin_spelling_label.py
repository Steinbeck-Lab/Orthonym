"""A name in PIN form that breaks a spelling rule of the PIN is not labelled pin_verified.

The label site is ``Orthonym._tier_row_and_pin_form`` (the one function that derives the
``pin_verified`` label, at every tier and on every public entry point). There the spelling checks
of ``validation/pin_spelling.py`` run on a name about to be labelled pin_verified; a failure lowers
the label and never the molecule: the row records ``spelling_failures``, the label is
``systematic_verified`` (a correct name that is not the PIN), the default tier declines the name
with NO_VERIFIED_PIN and keeps the failures as the reason, and the wider tiers keep the name.
Each name is read back by a fresh OPSIN call to the input's full InChIKey: the round trip proves
the molecule, and passes for every name below although none is the PIN.

* the roadmap N8 (b) rows: (f) (the Blue Book), (
  ).
* '1,3-di(2-methylundecane-2-sulfinyl)propan-2-ol' (druglike2000): a substituted prefix
  after 'di' takes 'bis' and enclosing marks.
* '2-(pentyloxycarbonyl)benzoic acid' (a dev split) was lowered here by with
  ; the producer now builds the PIN '2-[(pentyloxy)carbonyl]benzoic acid'
  (``test_the_check_still_fails_the_unenclosed_alkoxy_the_producer_no_longer_builds``).
"""
import pytest
from tests.support.default_tier import strict_path_row
from rdkit import Chem

from orthonym import Orthonym
from orthonym.namer import _default_tier_emits
from orthonym.validation.pin_spelling import check_pin_spelling
from tests.support.default_tier import (
    assert_best_effort_gives,
    assert_default_tier_declines,
    default_tier_row,
)

pytestmark = [pytest.mark.integration, pytest.mark.opsin_gate]

# Leads program L3 (N8a): the ring-nitrile row, 'CCc1ccc(OC2CCCCC2C#N)cc1' ->
# '6-(4-ethylphenoxy)cyclohexane-1-carbonitrile', is gone from this list. The producer numbered the
# ring in perception order and the check lowered the label; the ring is now numbered from the
# carbonitrile suffix (the Blue Book) and the engine gives the PIN
# '2-(4-ethylphenoxy)cyclohexane-1-carbonitrile', so no name of this row is lowered. The row is
# asserted as a PIN at both tiers, from every atom order, in
# tests/unit/assembly/test_leads_l3_n8a_ring_nitrile_orientation.py, and the check still failing the
# old spelling in tests/unit/validation/test_leads_l3_n8a_numbering_check.py.
LOWERED = [
    ("OC(COC1CCCc2ccccc21)CN1CCN(c2ccccc2)CC1",
     "1-(1-phenylpiperazin-4-yl)-3-[(1,2,3,4-tetrahydronaphthalen-1-yl)oxy]propan-2-ol", "P-14.4"),
    ("COC(=O)C(C)Cc1c(C)nn(-c2ccccc2Cl)c1C",
     "methyl 2-{[1-(2-chlorophenyl)-3,5-dimethyl-1H-pyrazol-4-yl]methyl}propanoate", "P-45.2.1"),
    ("CCCCCCCCCC(C)(C)S(=O)CC(CS(=O)C(C)(C)CCCCCCCCC)O",
     "1,3-di(2-methylundecane-2-sulfinyl)propan-2-ol", "P-16.3.5"),
]

#: the straight-chain alkoxycarbonyl prefix of five carbons or more was written without the
#: enclosing marks of a compound prefix; ``get_alkoxycarbonyl_prefix`` now encloses it
ALKOXY_ROW = ("CCCCCOC(=O)c1ccccc1C(=O)O", "2-(pentyloxycarbonyl)benzoic acid", "P-16.5.1.1")


#: the row is lowered before the spelling checks run: the chain-parent check of the
#: candidate pool (``perception.chains.chain_parent_prefix_seniority``; with
#: the ring prefix counted as in example (4)) records the name as not the PIN, so no
#: pin_verified label reaches ``check_pin_spelling`` and the decline row carries no spelling
#: failure; both checks fail the name (``test_the_p45_2_1_row_is_lowered_by_both_checks``)
P4521_ROW = LOWERED[1]
#: the piperazine row named '1-(1-phenylpiperazin-4-yl)-...': the producer numbered the ring from two
#: independent numberings (leads L2, item N8a name part); it now builds the PIN
#: '1-(4-phenylpiperazin-1-yl)-3-[(1,2,3,4-tetrahydronaphthalen-1-yl)oxy]propan-2-ol'
#: (test_leads_l2_mixed_ring_prefix.py), so the engine no longer builds the name this row asserts.
#: The check still fails that name, which ``test_the_check_still_fails_the_numbering_the_producer_
#: no_longer_builds`` keeps under test.
FIXED_ROW = LOWERED[0]
LOWERED_BY_SPELLING = [row for row in LOWERED if row is not P4521_ROW and row is not FIXED_ROW]


def _rules(row):
    return [f["rule"] for f in row.get("spelling_failures") or []]


def test_the_check_still_fails_the_p45_2_1_chain_the_producer_no_longer_builds():
    """(the Blue Book): the senior parent has the maximum number of substituents cited
    as prefixes, counting the ring branch (example (4)), so the PIN is 'methyl
    3-[1-(2-chlorophenyl)-3,5-dimethyl-1H-pyrazol-4-yl]-2-methylpropanoate' (two prefixes on its
    chain). Since the leads program (N8b, ester half) the producer picks that chain; the lexical
    check still fails the old one-prefix name, and the new name is pin_verified with no failure."""
    smiles, old_name, rule = P4521_ROW
    assert rule in [f.rule for f in check_pin_spelling(Chem.MolFromSmiles(smiles), old_name)]
    new_name = "methyl 3-[1-(2-chlorophenyl)-3,5-dimethyl-1H-pyrazol-4-yl]-2-methylpropanoate"
    assert check_pin_spelling(Chem.MolFromSmiles(smiles), new_name, strict=True) == []
    for row in (default_tier_row(smiles), strict_path_row(smiles)):
        assert (row["name"], row["tier"]) == (new_name, "pin_verified"), row
        assert not row.get("spelling_failures"), row
    assert_best_effort_gives(smiles, new_name)


@pytest.mark.parametrize("smiles,name,rule", LOWERED_BY_SPELLING)
def test_a_spelling_failure_lowers_the_label_never_the_name(smiles, name, rule):
    declined = assert_default_tier_declines(smiles)
    assert rule in _rules(declined), declined                  # the decline carries its reason
    strict = strict_path_row(smiles)
    assert (strict["name"], strict["tier"], strict["is_pin"]) == (name, "systematic_verified", False), strict
    assert rule in _rules(strict), strict
    best = assert_best_effort_gives(smiles, name)              # the same name, full-key round trip
    assert (best["tier"], best["is_pin"]) == ("systematic_verified", False), best
    assert rule in _rules(best), best


def test_the_check_still_fails_the_numbering_the_producer_no_longer_builds():
    """(f) (the Blue Book): free valences take the lowest locants before the
    detachable prefixes, so '1-(1-phenylpiperazin-4-yl)-...' (free valence 4, phenyl 1) is not the PIN;
    the producer now names the ring once ('4-phenylpiperazin-1-yl') and the corrected name is
    pin_verified with no failure at the default tier and at best-effort."""
    smiles, old_name, rule = FIXED_ROW
    assert rule in [f.rule for f in check_pin_spelling(Chem.MolFromSmiles(smiles), old_name)]
    new_name = ("1-(4-phenylpiperazin-1-yl)-3-[(1,2,3,4-tetrahydronaphthalen-1-yl)oxy]propan-2-ol")
    assert check_pin_spelling(Chem.MolFromSmiles(smiles), new_name, strict=True) == []
    for row in (default_tier_row(smiles), strict_path_row(smiles)):
        assert (row["name"], row["tier"]) == (new_name, "pin_verified"), row
        assert not row.get("spelling_failures"), row
    assert_best_effort_gives(smiles, new_name)


def test_the_check_still_fails_the_unenclosed_alkoxy_the_producer_no_longer_builds():
    """ "Parentheses" (the Blue Book): "Parentheses are used around compound ...
    prefixes", and 'pentyloxy' is one (only 'methoxy' ... 'butoxy' are contracted
    ), so '2-(pentyloxycarbonyl)benzoic acid' is not the PIN; the producer now encloses it and
    the name is pin_verified with no failure at the default tier and at best-effort."""
    smiles, old_name, rule = ALKOXY_ROW
    assert rule in [f.rule for f in check_pin_spelling(Chem.MolFromSmiles(smiles), old_name)]
    new_name = "2-[(pentyloxy)carbonyl]benzoic acid"
    assert check_pin_spelling(Chem.MolFromSmiles(smiles), new_name, strict=True) == []
    for row in (default_tier_row(smiles), strict_path_row(smiles)):
        assert (row["name"], row["tier"]) == (new_name, "pin_verified"), row
        assert not row.get("spelling_failures"), row
    assert_best_effort_gives(smiles, new_name)


def test_name_with_confidence_declines_with_the_failures():
    """``name_with_confidence`` applies the default tier's rule to the name it returns: the
    lowered name is declined with NO_VERIFIED_PIN, and the record keeps the spelling failures as
    the reason, as the ``name_tiered`` decline row does. A decline for another reason (an organometallic
    compound of a Group 12 metal, for which notes no PIN) records none."""
    smiles, _name, rule = LOWERED[2]
    md = Orthonym().name_with_confidence(smiles)
    assert md["limit"]["code"] == "NO_VERIFIED_PIN", md
    assert rule in [f["rule"] for f in md["spelling_failures"]], md
    assert md["spelling_failures"] == default_tier_row(smiles)["spelling_failures"]
    other = Orthonym().name_with_confidence("c1ccc(cc1)[Hg]c1ccc(cc1)[Sb](c1ccccc1)c1ccccc1")
    assert other["limit"]["code"] == "NO_VERIFIED_PIN" and other["spelling_failures"] == [], other


Q1_SMILES = "O=c1ccn2ncccc2c1"


def test_the_q1_name_is_pin_verified_only_with_its_indicated_hydrogen():
    """Item Q1. The PIN is '6H-pyrido[1,2-b]pyridazin-6-one' (the Blue Book;
    ); before the indicated-hydrogen producer fix (lane L1a) the strict path
    writes 'pyrido[1,2-b]pyridazin-6-one', which OPSIN reads back to the same full InChIKey. In
    either state of the producer no pin_verified name omits the indicated hydrogen: the omission
    is lowered with declined at the default tier, and keeps its best-effort name."""
    row = default_tier_row(Q1_SMILES)
    if row["tier"] == "pin_verified":
        assert row["name"] == "6H-pyrido[1,2-b]pyridazin-6-one", row
        assert not row.get("spelling_failures"), row
        return
    declined = assert_default_tier_declines(Q1_SMILES)
    assert "P-14.7.1" in _rules(declined), declined             # declined with its reason
    strict = strict_path_row(Q1_SMILES)
    assert (strict["name"], strict["tier"], strict["is_pin"]) == (
        "pyrido[1,2-b]pyridazin-6-one", "systematic_verified", False), strict
    best = assert_best_effort_gives(Q1_SMILES, "pyrido[1,2-b]pyridazin-6-one")
    assert (best["tier"], best["is_pin"]) == ("systematic_verified", False), best


#: 'hopane' (gate gold P14C-) is a name of the exact-match natural-product list; it is below the
#: PIN already, so the checks do not read it (the indicated-hydrogen count misreads a saturated
#: stereoparent name). Since 2026-11-02 (user decision R1-NP) the PIN tier declines a list name, so the
#: rows below are the strict path's (the emission rule switched off)
HOPANE = ("CC(C)[C@H]1CC[C@]2(C)[C@H]3CC[C@@H]4[C@@]5(C)CCCC(C)(C)[C@@H]5CC[C@@]4(C)[C@]3(C)"
          "CC[C@@H]12")


# NPL 2026-11-01: the route offers the systematic name of Chapters to before a list name (INTRODUCTION,
# the Blue Book), so 'hopane' is named with the producer-only fixture: the subject is the label path of
# the list name, which is the fallback.
@pytest.mark.usefixtures("np_producer_only")
def test_a_name_of_the_exact_match_list_is_not_read():
    assert check_pin_spelling(Chem.MolFromSmiles(HOPANE), "hopane", strict=True)   # it would fail
    row = strict_path_row(HOPANE)
    # INTRODUCTION (the Blue Book, sentence): "Preferred IUPAC names (PINs) are not identified fo
    # r the compounds in this Chapter." Lead decision 2026-10-17 (the user delegated it to the Blue Book) replaced the 2026-09-30 (c) label for the exact-match list: systematic_verified, verified 'identity'.
    assert (row["name"], row["tier"]) == ("hopane", "systematic_verified"), row
    assert not row.get("spelling_failures"), row


@pytest.mark.usefixtures("np_producer_only")
def test_a_name_of_the_exact_match_list_is_not_read_on_a_route_outside_p10(monkeypatch):
    """ 'hopane' reaches the label site through the NATURAL_PRODUCT route, so the class
    skip alone keeps its label; with that skip turned off, the list-name clause must still keep
    the checks from reading a name of the exact-match list."""
    from orthonym.validation.spelling import route_scope
    monkeypatch.setattr(route_scope, "_SPELLING_CHECK_SKIPPED_CLASSES", ())
    row = strict_path_row(HOPANE)
    # INTRODUCTION (the Blue Book, sentence): "Preferred IUPAC names (PINs) are not identified fo
    # r the compounds in this Chapter." Lead decision 2026-10-17 (the user delegated it to the Blue Book) replaced the 2026-09-30 (c) label for the exact-match list: systematic_verified, verified 'identity'.
    assert (row["name"], row["tier"]) == ("hopane", "systematic_verified"), row
    assert not row.get("spelling_failures"), row


def test_a_name_of_the_amino_acid_route_is_read():
    # 'aspart-4-ol' (the AMINO_ACID route, nomenclature): gives no PIN in Chapter
    # and since the relabel (2026-10-31, internal notes) the
    # carbohydrate and amino-acid route names are read like any other. Changed asserted value: the
    # default tier shipped it pin_verified and now declines it; mutation: with "AMINO_ACID" back in
    # validation/spelling/route_scope._SPELLING_CHECK_SKIPPED_CLASSES the default tier ships it again.
    smiles = "N[C@@H](CCO)C(=O)O"
    assert check_pin_spelling(Chem.MolFromSmiles(smiles), "aspart-4-ol", strict=True)
    declined = assert_default_tier_declines(smiles)
    assert _rules(declined), declined


def test_a_substitutive_name_of_the_peptide_route_is_read():
    # 'hydroxy' sorts before 'pyrrolidine-2-carboxamido'. The peptide handler's attempt used to
    # name the Pro-Thr piece with the peptide module's spliced name, prefixes unsorted, and the check declined the
    # whole name; the attempt now names the piece itself, and the sorted name is the PIN (three amide N)
    smiles = "CSCCC(NC(=O)C(C)NC(=O)C(NC(=O)C1CCCN1)C(C)O)C(=O)O"
    spliced = ("4-(methylsulfanyl)-2-{2-[2-(pyrrolidine-2-carboxamido)-3-hydroxybutanamido]propanamido}"
               "butanoic acid")
    rules = [f.rule for f in check_pin_spelling(Chem.MolFromSmiles(smiles), spliced)]
    assert "P-14.5" in rules, rules
    row = Orthonym(style="pin").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (
        "2-{2-[3-hydroxy-2-(pyrrolidine-2-carboxamido)butanamido]propanamido}-4-(methylsulfanyl)butanoic acid",
        "pin_verified"), row


def test_the_default_tier_reads_the_failures_before_its_grammar_carve_out():
    # a name of a format OPSIN has no grammar for ships on its construction ('carveout:<class>');
    # a spelling failure still declines it
    row = {"name": "x", "tier": "pin_unverified", "gate_outcome": "carveout:inositol",
           "source": "pin_path", "spelling_failures": []}
    assert _default_tier_emits(row, True, "C")
    row["spelling_failures"] = [{"rule": "P-14.5", "detail": "order"}]
    assert not _default_tier_emits(row, False, "C")
