"""'=C=O' is cited as '(oxomethylidene)', and a compound prefix keeps its enclosing marks when its locant is omitted.

"Names of nonacyl substituent groups derived from carbonic acid" (the Blue Book): "=C=O
oxomethylidene (preferred prefix)"; the '-yl' name of the group is an acyl name ('formyl'), so its ending is not
swapped ('formylidene'). A C=C keeps the swap: 'ethenylidene' is the preferred prefix of =C=CH2. Compound prefixes
take enclosing marks with or without a locant: '(oxomethylidene)propanedinitrile'.
"""
import pytest

from orthonym.cli import _tiered_namer

pytestmark = pytest.mark.unit

PINS = {
    "C(=C(C#N)C#N)=O": "(oxomethylidene)propanedinitrile",
    "CC(C)(C)C(=C=O)C#N": "3,3-dimethyl-2-(oxomethylidene)butanenitrile",
    "C=CC(=C=O)C(=O)O": "2-(oxomethylidene)but-3-enoic acid",
    "C(=NN=C=O)=O": "bis(oxomethylidene)hydrazine",
    "ClC=C(C#N)C#N": "(chloromethylidene)propanedinitrile",
    "C=C=C1CC1": "ethenylidenecyclopropane",
    "C=C=C(C#N)C#N": "ethenylidenepropanedinitrile",
}


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", PINS.items())
def test_the_pin(opsin_gate, smiles, name):
    row = _tiered_namer("pin", "pin").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (name, "pin_verified")


@pytest.mark.parametrize("name, count, expected", [
    ("oxomethylidene", 1, "(oxomethylidene)"),
    ("cyanoamino", 1, "(cyanoamino)"),
    ("ethoxycarbonyl", 2, "bis(ethoxycarbonyl)"),
    ("benzylidene", 1, "benzylidene"),
    ("methoxy", 1, "methoxy"),
    ("acetamido", 1, "acetamido"),
])
def test_the_locant_free_spelling_keeps_the_marks(name, count, expected):
    from orthonym.assembly.composer import _render_prefix_without_locants
    assert _render_prefix_without_locants(name, count) == expected


@pytest.mark.opsin_gate
def test_a_charged_partner_keeps_the_old_swap(opsin_gate):
    """Only a neutral =O or =S makes the '-yl' name an acyl name; the iminide's ketenimine carbon is named as before."""
    row = _tiered_namer("pin", "valid").name_tiered("C(C(C#N)C#N)C(=C=[N-])C#N")
    assert row["name"] == "2-cyano-2-(2,2-dicyanoethyl)ethen-1-iminide"
