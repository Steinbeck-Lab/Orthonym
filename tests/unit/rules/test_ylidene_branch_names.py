"""A branch joined to its parent by a double bond is named as an ylidene, and its groups are not cited again.

The free valence of such a branch is double, so its prefix ends in '-ylidene' (the Blue Book); its '-yl'
name describes another molecule. Every group on the branch is part of that prefix, so a second prefix for the same
group ('ethoxy(ethoxymethylidene)propanedinitrile') names another molecule too. A symmetric parent with one
substitution cites no locant: '(ethoxymethylidene)propanedinitrile'.
"""
import pytest
from rdkit import Chem

from orthonym.cli import _tiered_namer

pytestmark = pytest.mark.unit

PINS = {
    "NC(N)=C(C#N)C#N": "(diaminomethylidene)propanedinitrile",
    "N#CC(=C(N)C)C#N": "(1-aminoethylidene)propanedinitrile",
    "N#CC(C#N)=COCC": "(ethoxymethylidene)propanedinitrile",
    "N#CC(C#N)=C(OCC)C": "(1-ethoxyethylidene)propanedinitrile",
    "N#CC(C#N)=C(O)C(C)C": "(1-hydroxy-2-methylpropylidene)propanedinitrile",
    "N#CC(C#N)=C(SC)SC": "[bis(methylsulfanyl)methylidene]propanedinitrile",
    "CCSC(=C(C#N)C#N)N": "[amino(ethylsulfanyl)methylidene]propanedinitrile",
    "N#CC(C#N)=CN(C)C": "[(dimethylamino)methylidene]propanedinitrile",
    # a prefix whose first letter files it after another ('[(triethylsilyl)oxy]' under 't')
    "O=C1CCCCC1=C(OC)O[Si](CC)(CC)CC": "2-{methoxy[(triethylsilyl)oxy]methylidene}cyclohexan-1-one",
    # ... and the ylidenes that already had a name keep it
    "N#CC(C#N)=Cc1ccccc1": "benzylidenepropanedinitrile",
    "N#CC(C#N)=C1CCCCC1": "cyclohexylidenepropanedinitrile",
}


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", PINS.items())
def test_the_ylidene_pin(opsin_gate, smiles, name):
    row = _tiered_namer("pin", "pin").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (name, "pin_verified")


@pytest.mark.opsin_gate
def test_a_malformed_one_carbon_token_never_ships(opsin_gate):
    """The decorated-methyl namer can spell 'amino-1-(cyanoamino)methyl'; its ylidene is declined, so the molecule
    gets no PIN-tier name rather than '[amino-1-(cyanoamino)methylidene]propanedinitrile'."""
    row = _tiered_namer("pin", "pin").name_tiered("N#CNC(N)=C(C#N)C#N")
    assert row["tier"] != "pin_verified" or "-1-" not in row["name"]


@pytest.mark.parametrize("token, ok", [
    ("amino-1-(cyanoamino)methylidene", False),
    ("hydroxy(cyanoamino)methylidene", False),
    ("methoxy[(triethylsilyl)oxy]methylidene", True),
    ("[(triethylsilyl)oxy]methoxymethylidene", False),
    ("di(adamantan-1-yl)methylidene", True),
    ("amino(cyanoamino)methylidene", True),
    ("bis(methylsulfanyl)methylidene", True),
    ("(ethylsulfanyl)(methylsulfanyl)methylidene", True),
    ("(1H-imidazol-5-yl)methylidene", True),
    ("1-hydroxy-2-methylpropylidene", True),
])
def test_the_one_carbon_token_check(token, ok):
    from orthonym.assembly.ylidene_branch import one_carbon_prefix_well_formed
    assert one_carbon_prefix_well_formed(token) is ok


def test_a_heteroatom_on_a_double_bond_is_left_to_its_own_prefix():
    from orthonym.assembly.ylidene_branch import SINGLE, double_bonded_branch_name
    mol = Chem.MolFromSmiles("CC(=O)C")
    assert double_bonded_branch_name(mol, [2], {0, 1, 3}, 2) is SINGLE


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles", ["[2H]C(=C(C#N)C#N)N", "[13CH](N)=C(C#N)C#N", "[2H]C(N)=C(C(=O)O)C(=O)O"])
def test_a_labelled_ylidene_is_left_to_the_old_paths(opsin_gate, smiles):
    """The isotope route keeps every parent locant ('2-[amino(2H)methylidene]...'), which the book does not ask for
    : no PIN-tier name for these until that route omits it."""
    assert _tiered_namer("pin", "pin").name_tiered(smiles)["tier"] == "abstain"
