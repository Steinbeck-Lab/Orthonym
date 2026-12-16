"""The demotion path of the polyfunctional namer declines an ester whose acid side holds the parent.

An acyloxy prefix cites its acyl group inside the substituent, so an ester whose acid side holds the principal chain is
no acyloxy prefix of that chain, and the demotion path has no other form for it (no organyl word). It named one anyway,
for every ester of the molecule: the word went in with no locant and the loop flagged the esters as demoted, so the
ester name it then built was marked as no PIN although it cites no acyloxy prefix; once the acid namer capped the right
carbonyl, each such word was a nested naming of almost the whole molecule (a protected peptide: 89 s -> 450 s, the same
name). Only skipping the ester left the path to build '1-(ethenyloxy)butane-1,4-dioate' (the methyl group dropped),
which the gate refused, and the functional class producers that name the diester were never asked: the path declines.

'5-tert-butyl 1-methyl 2-acetamidopentanedioate' is the functional-class name of a diester of one acid, its organyl
groups in alphanumerical order with their locants: "Fully esterified acids derived from a single acid"
(the Blue Book), '1,1-diethyl 3-methyl butane-1,1,3-tricarboxylate (PIN)', 'ethyl methyl butanedioate
(PIN)'.

Once the organyl locants tell the two acid positions apart, the locant of a substituent of the acid is essential
("Citation of locants"), so '1-ethyl 4-methyl carbonochloridoylbutanedioate' is no PIN: the spelling
reader does not know the prefix 'carbonochloridoyl' and left it in the parent text, where the check of unlocanted
prefixes did not see it.
"""
import sys

import pytest

from orthonym.cli import _tiered_namer


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [
    ("CC(C)(C)OC(=O)CCC(NC(=O)C)C(=O)OC", "5-tert-butyl 1-methyl 2-acetamidopentanedioate"),
    ("C=COC(=O)CCC(=O)OC", "ethenyl methyl butanedioate"),
    ("CC=COC(=O)CCCC(=O)OC", "methyl prop-1-en-1-yl pentanedioate"),
    ("COC(=O)C(CCC(=O)Oc1ccccc1)OC", "1-methyl 5-phenyl 2-methoxypentanedioate"),
    ("COC(=O)C=COC(=O)c1ccccc1", "3-methoxy-3-oxoprop-1-en-1-yl benzoate"),
    ("CC=COC(=O)CCC(C(=O)Cl)C(=O)OC", "1-methyl 5-(prop-1-en-1-yl) 2-carbonochloridoylpentanedioate"),
])
def test_the_diesters_are_pins(smiles, name):
    row = _tiered_namer("pin", "pin").name_tiered(smiles)
    assert row["tier"] == "pin_verified" and row["name"] == name, row


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles", ["CCOC(=O)C(CC(=O)OC)C(=O)Cl", "CC=COC(=O)CC(C(=O)Cl)C(=O)OC"])
def test_an_unlocanted_prefix_beside_organyl_locants_is_no_pin(smiles):
    row = _tiered_namer("pin", "pin").name_tiered(smiles)
    assert row["tier"] != "pin_verified" or "2-carbonochloridoyl" in row["name"], row


@pytest.mark.unit
def test_an_unknown_prefix_needs_a_locant_before_it():
    from orthonym.rules.mixed_ester_locants import _has_unlocanted_prefix
    assert _has_unlocanted_prefix("carbonochloridoylbutanedioate", 4)
    assert not _has_unlocanted_prefix("2-carbonochloridoylpentanedioate", 5)
    assert not _has_unlocanted_prefix("2-methylbutanedioate", 4)


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles", [
    "CC(C)(C)OC(=O)CCC(NC(=O)C)C(=O)OC",
    "CC(=O)NC(CCC(=O)OCC=C)C(=O)NC(C)C(=O)OC(C)(C)C",
])
def test_no_acyloxy_word_for_an_ester_whose_acid_side_holds_the_parent(monkeypatch, smiles):
    import orthonym.rules.esters as esters
    original, holding = esters.name_ester_as_prefix, []

    def spy(mol, match):
        caller = sys._getframe(1)
        if caller.f_code.co_name == "name_polyfunctional":
            parent = set(caller.f_locals.get("principal_chain") or ())
            if parent & set(esters.parse_ester_fragments(mol, match)[0]):
                holding.append(match)
        return original(mol, match)

    monkeypatch.setattr(esters, "name_ester_as_prefix", spy)
    _tiered_namer("pin", "valid").name_tiered(smiles)
    assert holding == []
