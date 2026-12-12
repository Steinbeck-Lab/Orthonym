"""The locant of the lone E/Z descriptor of an aryl-vinyl prefix is a book form the wider tiers drop when it leaves no name.

Every lone E/Z descriptor of a chain prefix carries its locant at the default tier ('[(1E)-2-phenylethen-1-yl]', user
ruling 2026-12-01; the Blue Book). OPSIN cannot place such a descriptor inside a multiplied prefix
('bis{4-[(1E)-2-cyclohexylethen-1-yl]cyclohexyl}'), so a wider tier left without a name names the molecule again with the
bare '(E)-' (``assembly.book_prefixes``, the 'ez_locant' drop rung), the spelling OPSIN reads there.
"""
import pytest

from orthonym.assembly.book_prefixes import book_forms_minus, ez_descriptor_block, watch_book_forms

pytestmark = pytest.mark.unit


def test_a_lone_descriptor_keeps_its_locant_and_is_noted():
    with watch_book_forms() as fired:
        assert ez_descriptor_block([(1, "E")]) == "(1E)-"
    assert "ez_locant" in fired[1]


def test_the_drop_rung_writes_the_bare_descriptor():
    with book_forms_minus({"ez_locant"}):
        assert ez_descriptor_block([(1, "E")]) == "(E)-"


def test_two_descriptors_keep_their_locants_in_every_rung():
    with book_forms_minus({"ez_locant"}):
        assert ez_descriptor_block([(1, "E"), (3, "Z")]) == "(1E,3Z)-"


@pytest.mark.opsin_gate
def test_the_default_tier_keeps_the_locant_and_a_multiplied_prefix_is_named_at_best_effort():
    from orthonym import Orthonym
    from tests.support.rt_assert import name_best_effort
    row = Orthonym().name_tiered("OC(=O)c1ccc(/C=C/c2ccccc2)cc1")
    assert (row["name"], row["tier"]) == ("4-[(1E)-2-phenylethen-1-yl]benzoic acid", "pin_verified"), row
    # a PubChem row lost in the 1.2.0 run: the locanted descriptor inside 'bis{...}' left it without a name
    lost = ("C1CCC(CC1)/C=C/C2CCC(CC2)N(C3C4C(CC5C(C4)CC6C(C5)CC7C(CCCC7C6)N(C8CCC(CC8)/C=C/C9CCCCC9)"
            "C1CCC(CC1)/C=C/C1CCCCC1)CCC3)C1CCC(CC1)/C=C/C1CCCCC1")
    assert name_best_effort(lost)["tier"] == "systematic_verified"


def test_only_the_own_drop_rung_drops_the_locant():
    # the keep and mechanical rungs spell it as every naming did before it became a book form
    from orthonym.assembly.book_prefixes import mechanical_forms, retry_rungs
    with mechanical_forms():
        assert ez_descriptor_block([(1, "E")]) == "(1E)-"
    with mechanical_forms(keep_forms={"ring"}):
        assert ez_descriptor_block([(1, "E")]) == "(1E)-"
    # given alone, the kind still has its drop rung (the mechanical rung no longer drops it)
    assert ("drop", frozenset({"ez_locant"})) in retry_rungs({"ez_locant"})


@pytest.mark.opsin_gate
def test_the_strict_twin_spells_the_book_form_inside_the_drop_rung():
    # the twin decides the PIN label: a name in the dropped spelling is never certified as a PIN
    from orthonym import Orthonym
    smiles = "OC(=O)c1ccc(/C=C/c2ccccc2)cc1"
    engine = Orthonym(general_fallback=True, general_fallback_unverified=True, allow_aromatic_general=True)
    with book_forms_minus({"ez_locant"}):
        assert ez_descriptor_block([(1, "E")]) == "(E)-"
        assert engine._strict_pin_twin_name(smiles) == "4-[(1E)-2-phenylethen-1-yl]benzoic acid"


def test_the_ladder_ends_with_the_mechanical_rung_that_drops_the_kinds_given():
    from orthonym.assembly.book_prefixes import ladder_rungs, retry_spelling
    ez, ring = frozenset({"ez_locant"}), frozenset({"ring"})
    assert ladder_rungs({"ez_locant", "lambda", "ring"}) == [
        ("drop", frozenset({"ez_locant", "lambda"})), ("keep", ring), ("keep", frozenset()),
        ("mechanical_drop", frozenset({"ez_locant", "lambda"}))]
    # a run that gave none of these kinds keeps the ladder it had
    assert ladder_rungs({"ring", "other"}) == [("keep", ring), ("keep", frozenset())]
    with retry_spelling(("mechanical_drop", ez)):
        assert ez_descriptor_block([(1, "E")]) == "(E)-"
    with retry_spelling(("keep", frozenset())):
        assert ez_descriptor_block([(1, "E")]) == "(1E)-"
