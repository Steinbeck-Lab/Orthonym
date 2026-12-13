"""PIN-first counts only an ask from a naming of the molecule itself or of one of its parts (``pin_first``).

A producer that names the whole molecule in a lower class than the PIN tier may asks the PIN tier
(``note_pin_tier_asked``). The asks of nested namings of other structures (a substituent, a structure a producer
derives to probe a choice) are not the molecule's: on the lost-name panel such asks sent 12 molecules into the PIN
tier's naming, which ran out of time on a wider name that was ready. The census found no molecule whose PIN came from
such an ask; the PIN of a mixture's part ('CCO.O=CN/C=C\\c1ccc(O)cc1') and of a labelled molecule (whose unlabelled
skeleton the isotope path names) does."""
import pytest

from orthonym import Orthonym
from orthonym.assembly import fragment_naming, pin_first
from orthonym.cli import _emit_tier_flags
from orthonym.jvm_budget import jvm_slots


@pytest.mark.parametrize("outer,inner,counts", [
    ("CCO", "CCO", True),                                   # the molecule itself
    ("CCO.O=CN/C=C\\c1ccc(O)cc1", "O=CN/C=C\\c1ccc(O)cc1", True),   # one of its parts
    ("[2H]C([2H])([2H])OC(=O)c1ccccc1", "COC(=O)c1ccccc1", True),    # its unlabelled skeleton
    ("OCC(=O)NCc1ccccc1", "Cc1ccccc1", False),              # a substructure a producer probes
    ("CCO.O=CN/C=C\\c1ccc(O)cc1", "O=CNC=C", False),        # a piece of one part
    (None, "CCO", True),                                    # outside any name(): unknown, the ask stands
])
def test_names_the_molecule(monkeypatch, outer, inner, counts):
    monkeypatch.setattr(fragment_naming, "outermost_name_input", lambda: outer)
    monkeypatch.setattr(fragment_naming, "innermost_name_input", lambda: inner)
    assert pin_first._names_the_molecule() is counts


def test_an_ask_from_another_structure_sets_no_watch(monkeypatch):
    monkeypatch.setattr(fragment_naming, "outermost_name_input", lambda: "OCC(=O)NCc1ccccc1")
    monkeypatch.setattr(fragment_naming, "innermost_name_input", lambda: "Cc1ccccc1")
    watch = [False]
    token = pin_first._WATCH.set(watch)
    try:
        pin_first.note_pin_tier_asked()
    finally:
        pin_first._WATCH.reset(token)
    assert watch == [False]


@pytest.mark.opsin_gate
def test_the_part_of_a_mixture_still_gets_its_pin():
    """The amide is the principal group (amides are senior to alcohols); the part's ring producer names the
    phenol, its ask is the part's, and the PIN tier's name of the mixture ships."""
    with jvm_slots(1, purpose="pin-first-ask-scope"):
        row = Orthonym(style="pin", **_emit_tier_flags("best-effort")).name_tiered("CCO.O=CN/C=C\\c1ccc(O)cc1")
    assert (row["name"], row["tier"]) == ("N-[(1Z)-2-(4-hydroxyphenyl)ethen-1-yl]formamide—ethanol (1/1)",
                                          "pin_verified")


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles,row", [
    ("O=CN/C=C\\c1ccc(CC[S-])cc1.[Na+]",
     ("sodium N-formyl-2-{4-[(1Z)-2-aminoethen-1-yl]phenyl}ethane-1-thiolate", "systematic_verified")),
    ("O=CN/C=C\\c1ccc([O-])cc1.[K+]", ("potassium 4-[(1Z)-2-formamidoethen-1-yl]phenoxide", "pin_unverified")),
])
def test_an_ions_neutral_parent_does_not_ask(monkeypatch, smiles, row):
    """The ring producer asks while naming the ion's neutral parent (the thiol, the phenol): not the molecule's ask.
    The PIN tier is not asked, and the row is the one the wider tier ships (the PIN tier gives these salts no PIN)."""
    monkeypatch.setattr(pin_first, "_pin_tier_row", lambda namer, s: pytest.fail("the PIN tier was asked"))
    with jvm_slots(1, purpose="pin-first-ask-scope"):
        got = Orthonym(style="pin", **_emit_tier_flags("best-effort")).name_tiered(smiles)
    assert (got["name"], got["tier"]) == row


def test_a_part_rdkit_writes_differently_on_a_second_read_still_counts(monkeypatch):
    """The outer input is read once, the nested input is a string RDKit wrote: both are compared as fixed points."""
    calls = {"C1=NN=CO1": "c1nnco1", "c1nnco1": "c1nnco1", "CC": "CC"}
    monkeypatch.setattr(pin_first, "_canonical_text", lambda smiles, unlabelled: calls.get(smiles, smiles))
    monkeypatch.setattr(fragment_naming, "outermost_name_input", lambda: "CC.C1=NN=CO1")
    monkeypatch.setattr(fragment_naming, "innermost_name_input", lambda: "c1nnco1")
    assert pin_first._names_the_molecule() is True
