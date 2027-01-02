"""A name below the PIN label ships in the enclosing marks of their nesting levels (``assembly/mark_levels.py``).

(the Blue Book) nesting order {[({[( )]})]}; the brackets of fusion, spiro, ring-assembly and von Baeyer
descriptors and the parentheses of added indicated hydrogen are not counted. Only the mark characters
change; the new name must pass the nesting check and read back (OPSIN) to the structure of the name it replaces.
"""
import pytest

from orthonym.assembly.mark_levels import renest_marks, renested_row


@pytest.mark.parametrize("name,expected", [
    ("(4-(benzylcarbamoyl)-3-fluorophenyl)boronic acid", "[4-(benzylcarbamoyl)-3-fluorophenyl]boronic acid"),
    # a spiro descriptor's brackets are not counted: the enclosure around it is '('
    ("tert-butyl [4-oxospiro[3,4-dihydro-2H-1-benzopyran-2,4'-piperidine]-6-yl]carbamate",
     "tert-butyl (4-oxospiro[3,4-dihydro-2H-1-benzopyran-2,4'-piperidine]-6-yl)carbamate"),
    ("ethyl {2-(3-(dimethylamino)propyl)-3-methyl-2-(naphthalen-1-yl)pentyl}carbamate",
     "ethyl {2-[3-(dimethylamino)propyl]-3-methyl-2-(naphthalen-1-yl)pentyl}carbamate"),
    # already right, or added hydrogen / fusion marks only: unchanged
    ("2-[(4-bromophenyl)methyl]pyridine", None),
    ("thieno[2,3-b]pyridin-4(7H)-one", None),
    # unpaired marks: no answer
    ("2-[(4-bromophenyl)methyl pyridine", None),
])
def test_renest_marks(name, expected):
    assert renest_marks(name) == expected


@pytest.mark.parametrize("tier", ["pin_verified", "abstain"])
def test_pin_and_abstain_rows_are_not_touched(tier):
    row = {"name": "(4-(benzylcarbamoyl)-3-fluorophenyl)boronic acid", "tier": tier}
    assert renested_row(row) is row


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles,name", [
    # (the symmetric diurea of this row before now takes its multiplicative PIN, its unsymmetric
    # sibling keeps a name below the PIN with three levels of marks)
    ("CCC(CC)(CNC(=O)N)CNC(=O)NC", "N-(2-ethyl-2-{[(methylcarbamoyl)amino]methyl}butyl)urea"),
    ("CCOC(=O)NCC(CCN(C)C)(c1cccc2ccccc12)C(C)C",
     "ethyl {2-[2-(dimethylamino)ethyl]-3-methyl-2-(naphthalen-1-yl)butyl}carbamate"),
    ("O=CN1CCc2c([nH]c3ccccc23)C1c1cccc2cccnc12",
     "[1-(quinolin-8-yl)-1,3,4,9-tetrahydro-2H-pyrido[3,4-b]indol-2-yl]methanone"),
])
def test_best_effort_names_ship_in_their_marks(smiles, name):
    from orthonym.cli import _tiered_namer
    row = _tiered_namer("pin", "best-effort").name_tiered(smiles)
    assert row["name"] == name and row["tier"] == "systematic_verified", row


def test_a_renested_row_drops_the_old_nesting_failure(monkeypatch):
    import orthonym.namer as namer
    monkeypatch.setattr(namer, "_validity_gate_name_to_smiles", lambda name: "C")
    row = {"name": "(4-(benzylcarbamoyl)-3-fluorophenyl)boronic acid", "tier": "pin_unverified",
           "spelling_failures": [{"rule": "P-16.5.4", "detail": "x"}, {"rule": "P-41", "detail": "y"}]}
    out = renested_row(row)
    assert out["name"] == "[4-(benzylcarbamoyl)-3-fluorophenyl]boronic acid" and out["tier"] == "pin_unverified"
    assert out["spelling_failures"] == [{"rule": "P-41", "detail": "y"}]


@pytest.mark.parametrize("reads", [{"old": None, "new": None}, {"old": "C", "new": "CC"}])
def test_no_renesting_without_the_same_read_back(monkeypatch, reads):
    import orthonym.namer as namer
    old = "(4-(benzylcarbamoyl)-3-fluorophenyl)boronic acid"
    monkeypatch.setattr(namer, "_validity_gate_name_to_smiles", lambda name: reads["old"] if name == old else reads["new"])
    row = {"name": old, "tier": "systematic_verified"}
    assert renested_row(row) is row


@pytest.mark.opsin_gate
def test_the_string_api_agrees_with_name_tiered():
    from orthonym import name_compound
    from orthonym.cli import _tiered_namer
    smiles = "CCC(CC)(CNC(=O)N)CNC(=O)N"
    tiered = _tiered_namer("pin", "best-effort").name_tiered(smiles)["name"]
    assert name_compound(smiles) == tiered == "N,N''-(2,2-diethylpropane-1,3-diyl)diurea"
