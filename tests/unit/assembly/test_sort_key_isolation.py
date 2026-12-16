"""A chain tie-break sort key named in the PIN tier's promotion re-run leaves no piece record behind.

``perception.chains.find_principal_chain`` names the substituents of tied chains only to order them. In the promotion
re-run such a sort key named the cut fragment [CH2-C(=O)] of an acyl on a ring nitrogen with a breadth producer
('2-oxoethyl') and left that record behind; the label rule found the text in the final name and lowered a name built
only by strict producers to pin_unverified, so the PIN tier declined it. With the ring prefix cited first the text sits
in the name ('...-2-(2-methylpiperidin-1-yl)-2-oxoethyl]'), with it cited after 'oxo' it does not, so the 2-phenyl
analogue kept its PIN. ``assembly.sort_key_isolation.p45_sort_key_name`` now runs the sort key in the sort-key scope,
where the piece records are not written, and no store hands the naming outside it a value built from such a piece.
Prefixes are cited in alphanumerical order ("ALPHANUMERICAL ORDER", the Blue Book), and the name with the ring
prefix first is the one OPSIN reads back to the input; the 1.1.0 release gave the same PIN for the fluorophenyl row.
"""
import contextlib

import pytest
from rdkit import Chem

from orthonym.assembly import fragment_naming as fn
from orthonym.assembly import memo
from orthonym.assembly import substituent_naming as sn
from orthonym.cli import _tiered_namer
from orthonym.metrics import provenance as pv
from orthonym.rules import cage_analysis_memo as cam


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [
    ("CC(=O)NCC(=O)N1CCCCC1C", "N-[2-(2-methylpiperidin-1-yl)-2-oxoethyl]acetamide"),
    ("CC(=O)NCC(=O)N1CCNCC1C2=CC(=CC=C2)F", "N-{2-[2-(3-fluorophenyl)piperazin-1-yl]-2-oxoethyl}acetamide"),
    ("CC(=O)NCC(=O)N1CCNCC1C", "N-[2-(2-methylpiperazin-1-yl)-2-oxoethyl]acetamide"),
    ("CCC(CC)(NCC(=O)N1CCCCC1C)C(=O)O",
     "2-ethyl-2-{[2-(2-methylpiperidin-1-yl)-2-oxoethyl]amino}butanoic acid"),
    # the ring prefix cited after 'oxo': the PIN this order never lost
    ("CC(=O)NCC(=O)N1CCCCC1c1ccccc1", "N-[2-oxo-2-(2-phenylpiperidin-1-yl)ethyl]acetamide"),
])
def test_a_sort_key_does_not_lower_the_label_of_a_strict_name(smiles, name):
    row = _tiered_namer("pin", "pin").name_tiered(smiles)
    assert row["name"] == name and row["tier"] == "pin_verified", row


def test_outside_the_re_run_the_sort_key_is_the_plain_call(monkeypatch):
    import orthonym.assembly.substituent_enumerator as se
    from orthonym.assembly.sort_key_isolation import p45_sort_key_name
    calls = []
    monkeypatch.setattr(se, "name_substituent", lambda m, f, a: calls.append((f, a, pv.in_sort_key())) or "methyl")
    assert p45_sort_key_name(Chem.MolFromSmiles("CCC"), [0], 0) == "methyl" and calls == [([0], 0, False)]


@contextlib.contextmanager
def _sort_key():
    token = pv._SORT_KEY.set(True)
    try:
        yield
    finally:
        pv._SORT_KEY.reset(token)


def _records():
    got = pv.get_provenance()
    return got["breadth_promoted_names"], got["strict_promoted_names"]


def test_in_the_re_run_a_sort_key_writes_no_piece_record(monkeypatch):
    import orthonym.assembly.substituent_enumerator as se
    from orthonym.assembly.sort_key_isolation import p45_sort_key_name

    def naming(mol, frag, attach):
        pv.record_breadth_promotion("2-oxoethyl", "K")
        pv.record_strict_promotion("K", "acetyl")
        return "2-oxoethyl"
    monkeypatch.setattr(se, "name_substituent", naming)
    pv.clear_provenance()
    token = memo.pin_promotion_var.set(True)
    try:
        before = pv.sort_key_promotions()
        assert p45_sort_key_name(Chem.MolFromSmiles("CC=O"), [0, 1, 2], 0) == "2-oxoethyl"
        assert _records() == ((), ()) and pv.sort_key_promotions() == before + 2
        naming(None, None, None)                          # the naming outside the sort key writes them
        assert _records() == (("2-oxoethyl",), (("K", "acetyl"),))
    finally:
        memo.pin_promotion_var.reset(token)
        pv.clear_provenance()


@pytest.fixture
def scope(monkeypatch):
    monkeypatch.setattr(memo, "_MODE", "on")
    monkeypatch.setattr(fn, "_PERF_MEASURE", False)
    monkeypatch.setattr(fn._fragment_guard, "perf_budget", 10 ** 9, raising=False)
    monkeypatch.setattr(fn._fragment_guard, "analysis_budget", 10 ** 6, raising=False)
    pv.clear_provenance()
    token = memo.push_scope()
    yield
    memo.pop_scope(token)
    pv.clear_provenance()


def _counted(value, record=True):
    calls = []

    def compute():
        calls.append(1)
        if record:
            pv.record_breadth_promotion(value)
        return value
    return compute, calls


def test_a_memo_value_built_in_a_sort_key_is_computed_again_outside_it(scope):
    compute, calls = _counted("2-oxoethyl")
    with _sort_key():
        assert memo.cache_or_compute("t_ns", 1, compute) == "2-oxoethyl"
        assert memo.cache_or_compute("t_ns", 1, compute) == "2-oxoethyl"      # served inside a sort key
    assert len(calls) == 1 and _records() == ((), ())
    assert memo.cache_or_compute("t_ns", 1, compute) == "2-oxoethyl"
    assert len(calls) == 2 and _records()[0] == ("2-oxoethyl",)            # computed again: the record is written
    memo.cache_or_compute("t_ns", 1, compute)
    assert len(calls) == 2                                                   # and kept, unmarked


def test_a_value_built_from_a_marked_one_is_marked(scope):
    inner, inner_calls = _counted("2-oxoethyl")
    outer_calls = []

    def outer():
        outer_calls.append(1)
        return "N-(" + memo.cache_or_compute("t_inner", 1, inner) + ")"
    with _sort_key():
        memo.cache_or_compute("t_inner", 1, inner)
        memo.cache_or_compute("t_outer", 1, outer)                           # a hit on the marked inner value
    assert len(inner_calls) == 1 and len(outer_calls) == 1
    assert memo.cache_or_compute("t_outer", 1, outer) == "N-(2-oxoethyl)"
    assert len(outer_calls) == 2 and len(inner_calls) == 2 and _records()[0] == ("2-oxoethyl",)


def test_a_sort_key_value_with_no_piece_record_is_kept(scope):
    compute, calls = _counted("methyl", record=False)
    with _sort_key():
        memo.cache_or_compute("t_ns", 1, compute)
    memo.cache_or_compute("t_ns", 1, compute)
    assert len(calls) == 1                                                   # the sort key's work is reused


def test_a_marked_value_is_not_shared_with_another_naming(scope):
    with _sort_key():
        memo.cache_or_compute("name_compound_nested", ("m",), _counted("2-oxoethyl")[0])
    memo.cache_or_compute("name_compound_nested", ("n",), _counted("methyl", record=False)[0])
    shared = memo.shareable_entries([memo.current_scope()])
    assert memo._ck("name_compound_nested", ("n",)) in shared
    assert memo._ck("name_compound_nested", ("m",)) not in shared


def test_the_fragment_memo_keeps_no_sort_key_value(scope, monkeypatch):
    calls = []

    def uncached(mol, sub_atoms, attach_idx, parent_chain):
        calls.append(1)
        pv.record_breadth_promotion("propyl")
        return "propyl"
    monkeypatch.setattr(sn, "_name_substituent_fragment_uncached", uncached)
    mol = Chem.MolFromSmiles("CCCC")
    with _sort_key():
        sn.name_substituent_fragment(mol, [1, 2, 3], 1, [0])
    sn.name_substituent_fragment(mol, [1, 2, 3], 1, [0])
    assert len(calls) == 2 and _records()[0] == ("propyl",)


def test_the_polyfunctional_memo_keeps_no_sort_key_value(scope, monkeypatch):
    calls = []

    def impl(mol, sub_atoms, attach_idx, parent_set, pos_out=None):
        calls.append(1)
        pv.record_breadth_promotion("propyl")
        return "propyl"
    monkeypatch.setattr(sn, "_name_polyfunctional_acyclic_substituent_impl", impl)
    mol = Chem.MolFromSmiles("CCCC")
    with _sort_key():
        sn._name_polyfunctional_acyclic_substituent(mol, [1, 2, 3], 1, {0})
    sn._name_polyfunctional_acyclic_substituent(mol, [1, 2, 3], 1, {0})
    assert len(calls) == 2 and _records()[0] == ("propyl",)


def test_the_fragment_cache_keeps_no_sort_key_name(scope):
    cache = {}
    with _sort_key():
        mark = pv.sort_key_promotions()
        pv.record_breadth_promotion("propyl")
        fn._remember_fragment_name(cache, "CCC", "propane", frozenset(), promotions=mark)
        assert cache == {}
        mark = pv.sort_key_promotions()
        fn._remember_fragment_name(cache, "CCC", "propane", frozenset(), promotions=mark)
    assert cache == {"CCC": "propane"}


def test_the_cage_memo_keeps_no_sort_key_value(scope):
    calls = []

    def analyze(mol, cage_atoms=None, allow_mancude=False, spiro_atom=None, substituent_atoms=None):
        calls.append(1)
        pv.record_breadth_promotion("adamantyl")
        return {"descriptor": "x"}
    wrapped = cam.memoised_cage_analysis(analyze)
    mol = Chem.MolFromSmiles("C1C2CC3CC1CC(C2)C3")
    with _sort_key():
        wrapped(mol)
    wrapped(mol)
    assert len(calls) == 2 and _records()[0] == ("adamantyl",)


def test_the_process_cache_keeps_no_sort_key_value(scope, monkeypatch):
    monkeypatch.setattr(memo, "_PROCESS_MAX", 100)
    memo.clear_process_cache()
    try:
        with _sort_key():
            memo.pure_cache_or_compute("t_pure", 1, _counted("2-oxoethyl")[0])
            memo.pure_cache_or_compute("t_pure", 2, _counted("methyl", record=False)[0])
        assert memo._ck("t_pure", 2) in memo._process_cache
        assert memo._ck("t_pure", 1) not in memo._process_cache
    finally:
        memo.clear_process_cache()


def test_a_fragment_named_in_a_sort_key_is_named_again_outside_it(scope, monkeypatch):
    import orthonym.namer as namer
    calls = []

    def name_compound(smiles, style="pin"):
        calls.append(smiles)
        pv.record_breadth_promotion("propyl")
        return "propane"
    monkeypatch.setattr(namer, "name_compound", name_compound)
    monkeypatch.setattr(fn._fragment_guard, "cache", {}, raising=False)
    monkeypatch.setattr(fn._fragment_guard, "work_budget", None, raising=False)
    with _sort_key():
        assert fn.name_fragment_recursively("CC(Br)CC(Cl)CI") == "propane"
    assert fn.name_fragment_recursively("CC(Br)CC(Cl)CI") == "propane"
    assert len(calls) == 2 and _records()[0] == ("propyl",)


def test_the_ordering_namer_writes_no_piece_record_in_the_re_run(scope, monkeypatch):
    import orthonym.assembly.substituent_enumerator as se

    def naming(mol, frag, attach, allow_mancude=False):
        pv.record_breadth_promotion("2-oxoethyl")
        return "2-oxoethyl"
    monkeypatch.setattr(se, "name_substituent", naming)
    token = memo.pin_promotion_var.set(True)
    try:
        before = pv.sort_key_promotions()
        assert se.name_substituent_for_ordering(Chem.MolFromSmiles("CC=O"), [0, 1, 2], 0) == "2-oxoethyl"
        assert _records() == ((), ()) and pv.sort_key_promotions() == before + 1
    finally:
        memo.pin_promotion_var.reset(token)


def test_the_phane_memos_keep_no_sort_key_value(scope, monkeypatch):
    import orthonym.opsin_capabilities as caps
    from orthonym.rules import phane_pin
    from orthonym.rules.phane_pin import prefix as phane_prefix
    monkeypatch.setattr(caps, "phane_enabled", lambda: True)
    calls = []

    def built(*args):
        calls.append(1)
        pv.record_breadth_promotion("phane")
        return "phane"
    monkeypatch.setattr(phane_prefix, "_prefix", built)
    monkeypatch.setattr(phane_pin, "_build", built)
    monkeypatch.setattr(phane_pin, "_build_linear", built)
    mol = Chem.MolFromSmiles("C" * 24)
    for call in (lambda: phane_prefix.phane_prefix(mol, range(22), 0), lambda: phane_pin.general_phane_name(mol),
                 lambda: phane_pin.linear_phane_name(mol)):
        calls.clear()
        with _sort_key():
            call()
        call()
        assert len(calls) == 2


def test_the_linked_phosphonic_cache_keeps_no_sort_key_value(scope, monkeypatch):
    from orthonym.rules import multiplicative as mult
    calls = []

    def named(mol, matches):
        calls.append(1)
        pv.record_breadth_promotion("phosphono")
        return "x"
    monkeypatch.setattr(mult, "_linked_phosphonic_acids_name", named)
    monkeypatch.setattr(mult, "_LINKED_PHOSPHONIC_CACHE", {})
    mol = Chem.MolFromSmiles("OP(=O)(O)CCCP(=O)(O)O")
    with _sort_key():
        mult._try_linked_phosphonic_acids(mol)
    mult._try_linked_phosphonic_acids(mol)
    assert len(calls) == 2


def test_a_nested_memo_hit_in_a_sort_key_writes_no_piece_record(scope):
    from orthonym.assembly import nested_memo
    with _sort_key():
        before = pv.sort_key_promotions()
        nested_memo._apply({"breadth_promoted_names": ("propyl",), "breadth_piece_sources": ((None, "propyl"),)},
                           (0, 0, 0), replay_budgets=False)
        assert _records() == ((), ()) and pv.sort_key_promotions() > before


def test_a_marked_value_shares_no_abstention_record(scope):
    from orthonym.metrics.abstention import AbstentionCode, clear_abstention, record_abstention
    clear_abstention()

    def declined():
        pv.record_breadth_promotion("propyl")
        record_abstention(AbstentionCode.BRANCH_UNNAMEABLE, detail="t")
        return None
    with _sort_key():
        memo.cache_or_compute("name_compound_nested", ("m",), declined)
    ck = memo._ck("name_compound_nested", ("m",))
    assert (memo._ABSTENTION_KEY, ck) in memo.current_scope()
    assert (memo._ABSTENTION_KEY, ck) not in memo.shareable_entries([memo.current_scope()])
