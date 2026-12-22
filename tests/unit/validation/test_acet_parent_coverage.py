"""The retained acet- parents in the reader of the PIN re-run certificate (``assembly.pin_rerun.rerun_name_certified``,
``validation.spelling.models.ACET_PARENTS``): 'acetic acid', its esters, 'acetamide' and 'acetonitrile' are read as the
ethane chain with the principal group at C1, a prefix written with no locant at C2. Two checks read what the model
opens: a ring on C2 or on N that carries a group of the parent's class makes the ring the parent ('4-acetamidobenzamide',
not 'N-(4-carbamoylphenyl)acetamide'), and acetamide cites the locant '2' (its N carries hydrogen too). A re-run name
whose acet- parent has a twin of its class in the structure is not certified."""
import pytest
from rdkit import Chem

from orthonym.assembly.pin_rerun import _twin_acet_parent, rerun_name_certified
from orthonym.cli import _tiered_namer
from orthonym.validation.pin_spelling import check_pin_spelling
from orthonym.validation.spelling.coverage import name_coverage


@pytest.mark.unit
@pytest.mark.parametrize("name", [
    "acetic acid",
    "phenylacetic acid",
    "methyl phenylacetate",
    "phenylacetonitrile",
    "2-phenylacetamide",
    "N-phenylacetamide",                      # 'N-phenylacetamide (PIN)', the Blue Book
    "2,2,2-trichloroacetamide",
])
def test_an_acet_parent_is_read(name):
    assert name_coverage(name).full, name_coverage(name)


@pytest.mark.unit
@pytest.mark.parametrize("name", [
    "peroxyacetic acid",          # the prefix replaces an oxygen atom of the acid group
    "thioacetic acid",
    "4-(2-phenylacetamido)benzoic acid",      # no book row cites a group on C2 of 'acetamido'
])
def test_these_acet_names_stay_unread(name):
    assert not name_coverage(name).full


@pytest.mark.unit
@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles,name,rule", [
    # for the same number of principal groups a ring is the parent
    ("NC(=O)Cc1ccc(C(N)=O)cc1", "2-(4-carbamoylphenyl)acetamide", "P-52.2.8"),
    ("N#CCc1ccc(C#N)cc1", "(4-cyanophenyl)acetonitrile", "P-52.2.8"),
    ("OC(=O)Cc1ccc(C(=O)O)cc1", "(4-carboxyphenyl)acetic acid", "P-52.2.8"),
    ("CC(=O)Nc1ccc(C(N)=O)cc1", "N-(4-carbamoylphenyl)acetamide", "P-52.2.8"),
    # acetamide cites '2': '2-(benzylidenehydrazinyl)-2-oxoacetamide (PIN)'
    ("NC(=O)Cc1ccccc1", "phenylacetamide", "P-14.3.3"),
    ("NC(=O)C(Cl)Cl", "dichloroacetamide", "P-14.3.3"),
    ("NC(=O)C(Cl)(Cl)Cl", "trichloroacetamide", "P-14.3.3"),
    # five positions substituted, but not 'in the same way': the locants stay
    ("CN(C)C(=O)C(Cl)(Cl)Cl", "trichloro-N,N-dimethylacetamide", "P-14.3.3"),
    # acetic acid cites none: 'All locants are omitted ... when all substitutable hydrogen atoms have the same locant'
    ("OC(=O)Cc1ccccc1", "2-phenylacetic acid", "P-14.3.4.6"),
])
def test_a_non_pin_acet_spelling_fails(smiles, name, rule):
    mol = Chem.MolFromSmiles(smiles)
    assert rule in [f.rule for f in check_pin_spelling(mol, name)]
    assert rerun_name_certified(mol, name) is False


@pytest.mark.unit
@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles,name", [
    ("NC(=O)Cc1ccccc1", "2-phenylacetamide"),
    ("NC(=O)[C@@H](Cl)c1ccccc1", "(2R)-2-chloro-2-phenylacetamide"),
    ("NC(=O)C(Cl)(Cl)Cl", "2,2,2-trichloroacetamide"),
    ("CN(C)C(=O)C(Cl)(Cl)Cl", "2,2,2-trichloro-N,N-dimethylacetamide"),
    ("OC(=O)Cc1ccccc1", "phenylacetic acid"),
    ("N#CCc1ccccc1", "phenylacetonitrile"),
    ("COC(=O)Cc1ccccc1", "methyl phenylacetate"),
    ("OC(=O)CC#N", "cyanoacetic acid"),                 # 'cyanoacetic acid (PIN)'
])
def test_a_pin_acet_spelling_is_certified(smiles, name):
    assert rerun_name_certified(Chem.MolFromSmiles(smiles), name) is True


@pytest.mark.unit
@pytest.mark.parametrize("smiles,name,twin", [
    ("CC(C)(C)OC(=O)C[C@H]1C(=O)N(CCN1)CC(=O)OC(C)(C)C",
     "tert-butyl [(3S)-3-(2-tert-butoxy-2-oxoethyl)-2-oxopiperazin-1-yl]acetate", True),
    ("C1=CC(=CC=C1OCC(=O)NC2=NC=C(C=C2)C(C(=O)N)OC3=CC=C(C=C3)Cl)Cl",
     "N-{5-[2-amino-1-(4-chlorophenoxy)-2-oxoethyl]pyridin-2-yl}-2-(4-chlorophenoxy)acetamide", True),
    # the ring lactam is no second acetamide unit
    ("CC1=CC=C(C=C1)S(=O)(=O)N2C=CNC(=O)[C@H]2CC(=O)N",
     "2-[(2R)-1-(4-methylbenzene-1-sulfonyl)-3-oxo-1,2,3,4-tetrahydropyrazin-2-yl]acetamide", False),
])
def test_a_twin_acet_parent_is_not_certified(smiles, name, twin):
    mol = Chem.MolFromSmiles(smiles)
    assert _twin_acet_parent(mol, name) is twin
    if twin:
        assert rerun_name_certified(mol, name) is False


@pytest.mark.unit
@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles,expected", [
    ("CC1=CC=C(C=C1)S(=O)(=O)N2C=CNC(=O)[C@H]2CC(=O)N",
     "2-[(2R)-1-(4-methylbenzene-1-sulfonyl)-3-oxo-1,2,3,4-tetrahydropyrazin-2-yl]acetamide"),
    ("CC(=O)NC1=C[C@@H]([C@H](O)CO)OC1=O",
     "N-{(5S)-5-[(1R)-1,2-dihydroxyethyl]-2-oxo-2,5-dihydrofuran-3-yl}acetamide"),
    ("CNCCNCCNCC(=O)O", "[(2-{[2-(methylamino)ethyl]amino}ethyl)amino]acetic acid"),
])
def test_a_kept_rerun_acet_name_is_the_pin(smiles, expected):
    row = _tiered_namer("pin", "pin").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (expected, "pin_verified"), row


@pytest.mark.unit
@pytest.mark.opsin_gate
def test_a_fully_and_alike_substituted_acetamide_omits_the_locants():
    # all locants are omitted when every substitutable position carries the same prefix
    mol = Chem.MolFromSmiles("ClN(Cl)C(=O)C(Cl)(Cl)Cl")
    assert "P-14.3.3" not in [f.rule for f in check_pin_spelling(mol, "pentachloroacetamide")]
