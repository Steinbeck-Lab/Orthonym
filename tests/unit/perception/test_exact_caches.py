"""The process-wide caches of the speed lane of 2026-12-08 give what a recomputation gives.

``perception.molcache.parse_smiles`` (a parsed molecule kept as bytes, a fresh molecule per call), ``canon_smiles``,
the InChIKey kept by content (``_inchikey_by_content``), the PIN spelling-check memo (``validation.spelling_memo``)
and the isotope skeleton memo key (``rules.isotope_memos.skeleton_naming_key``). Each verify mode raises on a stored
value that differs from a recomputation."""
import pytest
from rdkit import Chem

from orthonym.perception import molcache
from orthonym.validation import pin_spelling, spelling_memo

pytestmark = [pytest.mark.unit]

ALL = Chem.PropertyPickleOptions.AllProps
SMILES = ["CCO", "C[C@H](N)C(=O)O", "c1ccc2ccccc2c1", "[2H]C([2H])([2H])Oc1ccccc1", "C/C=C/C(=O)O", "[NH4+].[Cl-]"]


@pytest.mark.parametrize("smi", SMILES)
def test_parse_smiles_equals_a_fresh_parse_and_is_a_new_object(smi):
    first, second = molcache.parse_smiles(smi), molcache.parse_smiles(smi)
    assert first is not second
    assert first.ToBinary(ALL) == second.ToBinary(ALL) == Chem.MolFromSmiles(smi).ToBinary(ALL)


def test_parse_smiles_does_not_cache_a_smiles_rdkit_cannot_read():
    before = molcache._parsed_binary.cache_info().currsize
    assert molcache.parse_smiles("C1CC") is None
    assert molcache.parse_smiles("C1CC") is None
    assert molcache._parsed_binary.cache_info().currsize == before


@pytest.mark.parametrize("smi", SMILES)
def test_canon_smiles_equals_rdkit(smi):
    assert molcache.canon_smiles(smi) == Chem.CanonSmiles(smi)


def test_inchikey_by_content_serves_an_equal_molecule_and_tells_stereoisomers_apart():
    molcache.clear_inchikey_memo()
    a, b = Chem.MolFromSmiles("C[C@H](N)C(=O)O"), Chem.MolFromSmiles("C[C@H](N)C(=O)O")
    other = Chem.MolFromSmiles("C[C@@H](N)C(=O)O")
    key = Chem.MolToInchiKey(a)
    assert molcache._inchikey_by_content(a) == key
    assert molcache._inchikey_by_content(b) == key and len(molcache._inchikey_memo) == 1
    assert molcache._inchikey_by_content(other) == Chem.MolToInchiKey(other) != key


def test_inchikey_verify_mode_raises_on_a_wrong_stored_key(monkeypatch):
    molcache.clear_inchikey_memo()
    mol = Chem.MolFromSmiles("CCO")
    molcache._inchikey_by_content(mol)
    molcache._inchikey_memo[mol.ToBinary(Chem.PropertyPickleOptions.NoProps)] = "WRONG"
    monkeypatch.setattr(molcache, "_MODE", "verify")
    with pytest.raises(molcache.MolCacheMismatchError):
        molcache._inchikey_by_content(Chem.MolFromSmiles("CCO"))
    molcache.clear_inchikey_memo()


@pytest.mark.parametrize("smi,name", [("CC(=O)O", "acetic acid"), ("Cc1ccccc1", "methylbenzene"),
                                      ("OCC(O)CO", "propane-1,2,3-triol")])
def test_spelling_memo_hit_equals_a_run_and_leaves_the_same_output_order(smi, name):
    spelling_memo.clear()
    pin_spelling._ensure_loaded()
    fresh = Chem.MolFromSmiles(smi)
    expected = pin_spelling._run_checks(fresh, name, False)
    first, second = Chem.MolFromSmiles(smi), Chem.MolFromSmiles(smi)
    assert pin_spelling._run(first, name, False) == expected
    assert pin_spelling._run(second, name, False) == expected        # a hit
    assert spelling_memo._state(second) == spelling_memo._state(fresh)


def test_spelling_memo_key_holds_the_registry(monkeypatch):
    spelling_memo.clear()
    mol = Chem.MolFromSmiles("CC(=O)O")
    pin_spelling._run(mol, "acetic acid", False)
    assert len(spelling_memo._memo) == 1
    monkeypatch.setattr(pin_spelling, "_REGISTRY", {"P-test": [lambda m, n: pin_spelling.PASS]})
    assert pin_spelling._run(Chem.MolFromSmiles("CC(=O)O"), "acetic acid", False) == [
        ("P-test", "<lambda>", pin_spelling.PASS, None)]
    assert len(spelling_memo._memo) == 2
    spelling_memo.clear()


def test_spelling_memo_verify_mode_raises_on_a_wrong_stored_outcome(monkeypatch):
    spelling_memo.clear()
    mol = Chem.MolFromSmiles("CC(=O)O")
    pin_spelling._run(mol, "acetic acid", False)
    (key, (_out, props)), = spelling_memo._memo.items()
    spelling_memo._memo[key] = ((("P-x", "made_up", pin_spelling.FAIL, None),), props)
    monkeypatch.setattr(spelling_memo, "_MODE", "verify")
    with pytest.raises(spelling_memo.SpellingMemoMismatchError):
        pin_spelling._run(Chem.MolFromSmiles("CC(=O)O"), "acetic acid", False)
    spelling_memo.clear()


def test_isotope_skeleton_key_leaves_out_the_noted_names():
    from orthonym.rules.isotope_memos import skeleton_names_noted, skeleton_naming_key

    class Engine:
        style = "pin"

    with skeleton_names_noted() as noted:
        before = skeleton_naming_key(Engine(), "CCO")
        noted.append("ethanol")
        assert skeleton_naming_key(Engine(), "CCO") == before


def test_spelling_memo_does_not_store_a_run_that_changed_the_molecule():
    """A molecule whose ring info is not initialised: a check initialises it, which a hit could not replay."""
    spelling_memo.clear()
    pin_spelling._ensure_loaded()

    def uninitialised():
        rw = Chem.RWMol(Chem.MolFromSmiles("OCCc1ccccc1C"))
        rw.RemoveAtom(rw.GetNumAtoms() - 1)
        return rw.GetMol()

    first, second = uninitialised(), uninitialised()
    pin_spelling._run(first, "2-phenylethan-1-ol", False)
    pin_spelling._run(second, "2-phenylethan-1-ol", False)
    assert spelling_memo._state(second) == spelling_memo._state(first)
    spelling_memo.clear()


def test_spelling_memo_is_bypassed_for_rwmol_and_strict_runs():
    spelling_memo.clear()
    pin_spelling._run(Chem.RWMol(Chem.MolFromSmiles("CC(=O)O")), "acetic acid", False)
    pin_spelling._run(Chem.MolFromSmiles("CC(=O)O"), "acetic acid", True)
    assert len(spelling_memo._memo) == 0


def test_parse_smiles_hands_out_independent_molecules_and_passes_other_inputs_through():
    first = molcache.parse_smiles("CCO")
    first.GetAtomWithIdx(0).SetIsotope(13)
    assert molcache.parse_smiles("CCO").GetAtomWithIdx(0).GetIsotope() == 0
    before = molcache._parsed_binary.cache_info().currsize
    molcache.parse_smiles("CCO |(0.123456789012,0,;1,0,;2,0,)|")
    assert molcache._parsed_binary.cache_info().currsize == before
