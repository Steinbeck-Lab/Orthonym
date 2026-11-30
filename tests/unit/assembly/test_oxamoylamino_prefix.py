"""The group H2N-CO-CO-NH- is 'oxamoylamino' (preferred prefix), the Blue Book), and H2N-CO-CO- is
'oxamoyl (preferred prefix)' (:17784): the acyl writers map the acid name 'amino(oxo)acetic acid' to them
(assembly/substituent_naming.acid_name_to_amido_prefix, acid_name_to_acyl_prefix). 'oxamoyl' numbers none of its
atoms, so a labelled molecule keeps the located form,:44251)."""
import pytest

from orthonym.assembly.substituent_naming import acid_name_to_acyl_prefix, acid_name_to_amido_prefix

pytestmark = pytest.mark.opsin_gate


def test_the_acid_name_maps_to_the_preferred_prefixes():
    assert acid_name_to_amido_prefix("amino(oxo)acetic acid") == "oxamoylamino"
    assert acid_name_to_acyl_prefix("amino(oxo)acetic acid") == "oxamoyl"


@pytest.mark.parametrize("smiles,name", [
    ("C1=CC=C(C=C1)C(C(=O)O)NC(=O)C(=O)N", "(oxamoylamino)(phenyl)acetic acid"),
    ("C1=COC(=C1)C(C(=O)O)NC(=O)C(=O)N", "(furan-2-yl)(oxamoylamino)acetic acid"),
    ("COC(=O)[C@H](Cc1ccccc1)NC(=O)C(N)=O", "methyl (2S)-2-(oxamoylamino)-3-phenylpropanoate"),
    # 'oxamoyl' counts as one amide in the decomposition quality check
    ("NC(=O)C(=O)NC(C(=O)OC(c1ccccc1)c1ccccc1)c1ccco1", "diphenylmethyl (furan-2-yl)(oxamoylamino)acetate"),
])
def test_oxamoylamino_is_the_pin_prefix(smiles, name):
    from orthonym.cli import _tiered_namer
    row = _tiered_namer("pin", "pin").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (name, "pin_verified"), row


def test_a_labelled_group_keeps_the_located_form():
    from orthonym.cli import _tiered_namer
    row = _tiered_namer("pin", "best-effort").name_tiered("NC(=O)[13C](=O)c1ccc(C(=O)O)cc1")
    assert row["name"] and "oxamoyl" not in row["name"], row


def test_oxamoyl_is_cited_bare():
    """'2-oxamoylpyridine-3-carboxylic acid (PIN)' (:32966): a simple prefix, no enclosing marks."""
    from orthonym.cli import _tiered_namer
    row = _tiered_namer("pin", "best-effort").name_tiered("NC(=O)C(=O)NNC(=S)Nc1cc(S(=O)(=O)N(C)C)ccc1C")
    assert "(oxamoyl)" not in (row["name"] or "") and "2-oxamoylhydrazin-1-yl" in (row["name"] or ""), row
