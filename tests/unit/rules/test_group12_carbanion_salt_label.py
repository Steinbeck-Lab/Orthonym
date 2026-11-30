"""A salt of a carbanion with a Group 1 or 2 metal (the ionic drawing of an organolithium or Grignard compound) is
named by composition and has no PIN: (the Blue Book) "neither preferred IUPAC names or preselected names
... for organometallic compounds involving the transition elements (including the Group 3 elements) and Groups 1 and 2
elements, except for 'ocene' compounds, are noted"; 'lithium methanide (compositional name...)' (:40189), 'magnesium
iodide methanide (compositional name...)' (:40205). The name is kept below the PIN label; salts of acids keep theirs."""
import pytest

pytestmark = pytest.mark.opsin_gate


@pytest.mark.parametrize("smiles,name", [
    ("[CH2-]CCCC.[Na+]", "sodium pentan-1-ide"),
    ("[Li+].[c-]1ccccc1", "lithium benzenide"),
    ("[Br-].[Mg+2].[c-]1ccccc1", "magnesium benzenide bromide"),
])
def test_a_group_1_2_carbanion_salt_is_no_pin(smiles, name):
    from orthonym.cli import _tiered_namer
    row = _tiered_namer("pin", "best-effort").name_tiered(smiles)
    assert row["name"] == name and not row["is_pin"] and row["tier"] == "systematic_verified", row


@pytest.mark.parametrize("smiles,name", [
    ("CC(=O)[O-].[Na+]", "sodium acetate"),     # the salt of an acid keeps its label
    ("[Na+].[C-]#N", "sodium cyanide"),         # cyanide: the anion of an acid, no carbanion here
    # the drawing as written is the structure named: the O- drawing of an enolate is the salt of an enol (an
    # alcohol), which keeps its label, while its C- drawing is a carbanion salt (an organometallic compound,
    ("[Li+].C=C(C)[O-]", "lithium prop-1-en-2-olate"),
])
def test_salts_of_acids_keep_their_label(smiles, name):
    from orthonym.cli import _tiered_namer
    row = _tiered_namer("pin", "best-effort").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (name, "pin_verified"), row


@pytest.mark.parametrize("smiles", [
    "[Li+].[CH2-]C(C)=O",                        # the C- drawing of the same enolate
    "[Na+].[CH-](C#N)C#N",                       # sodium dicyanomethanide
])
def test_a_carbanion_drawing_with_a_group_1_2_metal_is_no_pin(smiles):
    from orthonym.cli import _tiered_namer
    row = _tiered_namer("pin", "best-effort").name_tiered(smiles)
    assert row["name"] and not row["is_pin"], row


@pytest.mark.parametrize("smiles", [
    "[Na+].C[O-]",                               # an alkoxide: the salt of an alcohol
    "[Na+].CC[S-]",                              # a thiolate: the salt of a thiol
    "C[N+](C)(C)C.[CH-](C#N)C#N",                # no metal cation: not an organometallic compound
])
def test_the_predicate_reads_no_alkoxide_thiolate_or_ammonium_salt(smiles):
    from orthonym.perception.metals import holds_carbanion_salt_of_group_3_12_metal
    from rdkit import Chem
    assert not holds_carbanion_salt_of_group_3_12_metal(Chem.MolFromSmiles(smiles))
