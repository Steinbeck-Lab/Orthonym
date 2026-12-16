"""Replay-memo for NESTED naming calls (a performance pass, a lever).

A nested ``name_compound(...)`` inside an outer ``name()`` has three side effects the
outer molecule's tier and abstention decisions read: (1) the provenance ContextVars
(``clear_provenance`` runs only in ``name_tiered``, and ``general_ring_prefix`` /
``suffix_free_prefix_name`` / ``stereo_unexpressed`` are set-only), (2) the shared
perf/analysis/work budgets (``_budget_scope`` shares them across nested ``name()``),
(3) the return value. A plain memo hit would skip (1) and (2) and could flip the outer
tier or move a PerfBudgetExceeded trip.

This helper reproduces (1) EXACTLY via a provenance TOUCHED-log (a performance pass):
it records which vars the call WROTE — not merely which net-CHANGED — so a var written
to a value it already held, or written A->B->A, is still replayed to the value the fresh
call left (a before/after delta would record it as untouched and leave a stale value on a
later hit in a different ambient context). It records (2) the units each budget lost and
replays them. Scope-bound through ``assembly.memo`` (fail-open outside a scope; verify
mode recomputes).
"""
from typing import Any, Callable, Tuple

from . import fragment_naming as _fn
from .memo import cache_or_compute, has, side_get, side_put
from ..metrics import provenance as _pv

# The keys here MUST equal the keys ``_pv.get_provenance()`` returns (verified at
# metrics/provenance.py:299) — the delta loop does ``_VARS[k].set(v)`` for every
# key the fresh call changed, so a key ``get_provenance`` can return that is absent
# here would KeyError on replay.
_VARS = {
    "source": _pv._SOURCE, "opsin": _pv._OPSIN, "stereo_unexpressed": _pv._STEREO_UNEXPRESSED,
    "gate_outcome": _pv._GATE_OUTCOME, "gate_outcome_name": _pv._GATE_OUTCOME_NAME,
    "general_ring_prefix": _pv._GENERAL_RING_PREFIX, "suffix_free_prefix_name": _pv._SUFFIX_FREE_PREFIX_NAME,
    "non_pin_fragments": _pv._NON_PIN_FRAGMENTS,
    "pin_promotion_rerun": _pv._PIN_PROMOTION_RERUN,
    "non_pin_labels": _pv._NON_PIN_LABELS,
    "non_pin_label_rules": _pv._NON_PIN_LABEL_RULES,
    "uncertified_pin_names": _pv._UNCERTIFIED_PIN_NAMES,
    "split_verified_names": _pv._SPLIT_VERIFIED_NAMES,
    "breadth_promoted_names": _pv._BREADTH_PROMOTED_NAMES,
    "strict_promoted_names": _pv._STRICT_PROMOTED_NAMES,
    "breadth_piece_sources": _pv._BREADTH_PIECE_SOURCES,
}
# Accumulators: a hit MERGES the fresh call's recorded entries into the current
# value instead of overwriting it -- an overwrite would drop entries recorded
# after the fresh call (in this ambient context) that the snapshot never saw.
_ACCUMULATORS = frozenset({"non_pin_fragments", "non_pin_labels",
                           "non_pin_label_rules", "uncertified_pin_names",
                           "split_verified_names", "breadth_promoted_names",
                           "strict_promoted_names", "breadth_piece_sources"})
_BUDGETS = ("perf_budget", "analysis_budget", "work_budget")
#: the piece records a sort key does not write (``metrics.provenance._SORT_KEY``)
_PROMOTION_RECORDS = frozenset({"breadth_promoted_names", "strict_promoted_names", "breadth_piece_sources"})


def _budgets() -> Tuple[Any, ...]:
    return tuple(getattr(_fn._fragment_guard, b, None) for b in _BUDGETS)


def _replay_budgets(units: Tuple[int, int, int]) -> None:
    perf, analysis, work = units
    # perf/analysis raise PerfBudgetExceeded when the (possibly lower) outer budget
    # can no longer absorb the recorded charge — that correctly reproduces the fresh
    # call's abstention at the current budget state, and per the brief propagates
    # uncached.
    if perf:
        _fn.spend_perf_work(perf)
    if analysis:
        _fn.spend_analysis_call(analysis)
    # spend_fragment_work() takes no argument and decrements work_budget by 1 per call
    # (fragment_naming.py:507); it returns a bool and never raises, so replay the exact
    # count and ignore the return value — only the decrement trajectory must match.
    for _ in range(work):
        _fn.spend_fragment_work()


def _apply(replay: dict, units: tuple, replay_budgets: bool = True) -> None:
    """Reproduce a fresh call's provenance (+ budget, unless ``replay_budgets`` is
    False) side effects on a memo hit."""
    for k, v in replay.items():
        if k in _PROMOTION_RECORDS and _pv.in_sort_key():
            if v:
                _pv.note_sort_key_promotion()   # a sort key writes no piece record (``metrics.provenance._SORT_KEY``)
            continue
        if k in _ACCUMULATORS:
            cur = _VARS[k].get()
            _VARS[k].set(_pv.append_missing(cur, tuple(v or ())))
            # An enclosing memoised substituent-fragment naming logs the fragments
            # this hit merges, as it logs every record_non_pin_fragment call (the
            # label-only records are not logged: a call that makes them is never
            # stored by that memo, see ``_NSF_REPLAYABLE``).
            if k == "non_pin_fragments":
                for x in (v or ()):
                    _pv._log_non_pin(x)
        else:
            _VARS[k].set(v)
    # These direct .set() writes bypass the provenance setters, so an ENCLOSING
    # touched-log would miss them; note them explicitly so an outer memoised call
    # still records that this nested hit wrote these vars.
    _pv.note_touched(*replay.keys())
    if replay_budgets:
        _replay_budgets(units)


def ambient_naming_state() -> tuple:
    """The ambient state a re-entrant naming call branches on besides its SMILES: the fragments being
    named up the stack (the recursion guard of ``name_fragment_recursively``), the tier flags of the
    request, every context variable a naming path reads (the scopes of an N-acyl refusal, a peptide
    attempt, a split probe, the gate's re-entry, a forced locant, an isotopic naming, the book-forms
    switch) and whether an alternate-parent rescue is running. A memo of such a call keys on it, so a
    hit is served only for the state the stored call ran in. They are the ambient components of the key
    of ``substituent_naming.name_substituent_fragment`` (everything but the molecule, the fragment and
    its stereo labels) with two left out and one added. Left out: the identity of the fragment memo
    object (a best-effort clean fall-through opens a fresh one for every attempt) and the session depth
    (a counter of the ``name()`` frames; no naming path reads it to decide a name, the recursion guard
    is the visited set above). Added: whether an alternate-parent rescue is running, which that key
    lacks. ``ORTHONYM_MEMO=verify`` compares every hit with a fresh naming."""
    m = _ambient_modules()
    pv = m.provenance
    dt = m.dispatch_table
    guard = _fn._fragment_guard
    visited = getattr(guard, 'visited', None)
    return (frozenset(visited) if visited else frozenset(),
            pv.best_effort_ctx.get(), pv.general_fallback_ctx.get(),
            pv.allow_aromatic_general_ctx.get(), pv.full_coverage_ctx.get(),
            m.engine.nacyl_float_refusing(), dt._PEPTIDE_SUBST_ACTIVE, dt._PEPTIDE_NAME_STANDS,
            m.enumerator._gate_is_reentrant(), getattr(m.group_splitting._IN_SPLIT_PROBE, 'active', False),
            m.locant_omission.forced_locant_reason(), m.locant_omission._ISOTOPIC_NAMING_SCOPE.get(),
            m.locant_omission._ISOTOPE_PARENT_POSITIONAL.get(),
            m.memo.book_forms_var.get(), getattr(m.namer._ALT_PARENT_RESCUE, 'active', False))


_AMBIENT = None


def _ambient_modules():
    """The modules :func:`ambient_naming_state` reads, imported once (each is imported inside the call because it imports
    this module, and the call is made for every substituent naming: 15 import statements per call were most of its time).
    The names it reads are looked up on the module at every call, as the ``from`` imports it had looked them up."""
    global _AMBIENT
    if _AMBIENT is None:
        import types
        from .. import namer
        from ..decomposition import engine
        from ..metrics import provenance
        from ..routing import dispatch_table
        from . import group_splitting, locant_omission, memo, substituent_enumerator
        _AMBIENT = types.SimpleNamespace(
            namer=namer, engine=engine, provenance=provenance, dispatch_table=dispatch_table,
            group_splitting=group_splitting, locant_omission=locant_omission, memo=memo,
            enumerator=substituent_enumerator)
    return _AMBIENT


def renaming_state() -> tuple:
    """The state a memo of a whole naming started again inside a naming call (``namer.name_pipeline_only``,
    ``name_compound`` re-entered, the peptide handler's attempt, ...) and of ``name_substituent`` keys on: the four
    tier flags, decision A's N-acyl float scope, the peptide handler's attempt and its stand of a peptide name
    (``routing.dispatch_table._PEPTIDE_SUBST_ACTIVE`` / ``_PEPTIDE_NAME_STANDS``), and whether a fragment is being
    named up the stack (``fragment_naming.in_fragment_recursion``: a name made there is the source of a prefix, not a
    name offered).

    The keys carried the tier flags and the N-acyl scope only, and ``ORTHONYM_MEMO=verify`` found 26 of 360 panel
    rows served a value named in another state: inside and outside the peptide handler's attempt, and inside and
    outside a fragment recursion (2026-11-02). The rest of :func:`ambient_naming_state` is left out, as before: the
    same check found no value it changed, and with it (the visited set above all, which differs at every recursion
    point) one key asked from several places hit far less often (+40% CPU on the slowest panel rows). Measured, not
    proven: a verify run is the check."""
    state = ambient_naming_state()
    return (bool(state[0]),) + state[1:8]


def cached_nested_call(namespace: str, key: tuple, fn: Callable[[], Any], *,
                       replay_budgets: bool = True) -> Any:
    """Return ``fn()``'s result for ``(namespace, key)``; on a hit replay the EXACT
    provenance vars the call touched and its budget units. Exceptions propagate uncached.

    Only the RESULT is stored under ``namespace`` (so ``ORTHONYM_MEMO=verify`` compares
    names — an honest incomplete-key oracle); the context-relative replay metadata lives
    in the scope-bound side store, which verify never compares.

    ``replay_budgets=False``: a hit replays the provenance only and charges no budget
    unit. The recorded units are the fresh call's COLD cost; for a memo placed over a
    whole-pipeline sub-namer (the peptide substitutive attempts) the unmemoised repeat
    that a hit stands for runs WARM (the scope's fragment cache and plain memos already
    hold its sub-results) and costs almost nothing, so replaying the cold cost on every
    hit charges the budget for work that neither the memoised nor the unmemoised code
    does. Measured (ChEBI 12-residue peptides, fresh process): the whole-molecule attempt
    cost 145 analysis calls cold and 0, 0, 0 on its three unmemoised repeats; the replay
    charged 4 x 145 and more against the 500-call budget, which then aborted the naming
    (PerfBudgetExceeded -> abstain). A hit does no work, so it spends none; every fresh
    computation still charges its own work, so the hang budgets still bound the call."""
    state = {"hit": True, "meta": None}

    def _fresh():
        state["hit"] = False
        before_b = _budgets()
        _pv.push_touched_log()
        try:
            result = fn()
        finally:
            touched = _pv.pop_touched_log()
        after_prov = _pv.get_provenance(); after_b = _budgets()
        # EXACT replay: the value the fresh call LEFT for every var it wrote — not
        # a net-change delta (which drops an A->B->A round-trip or a same-value write).
        replay = {k: after_prov[k] for k in touched}
        units = tuple((b - a) if (b is not None and a is not None and b > a) else 0
                      for b, a in zip(before_b, after_b))
        state["meta"] = (replay, units)
        return result

    result = cache_or_compute(namespace, key, _fresh)
    if state["hit"]:
        # A true hit: fn did not run — replay the metadata recorded on the fresh miss.
        meta = side_get(namespace, key)
        if meta is not None:
            _apply(meta[0], meta[1], replay_budgets)
    else:
        # A fresh computation (miss, or a verify-mode recompute): fn's real side
        # effects already happened; persist the metadata for a future hit.
        side_put(namespace, key, state["meta"])
    return result


def cached_nested_naming(key: tuple, smiles: str, fresh: Callable[[], Any]) -> Any:
    """``fresh()`` (a nested ``name_compound`` of ``smiles``) through the ``name_compound_nested`` memo, keyed on ``key``
    and on whether ``smiles`` is on the visited set: a fragment named as a molecule is on that set during its own naming
    (``fragment_naming.name_fragment_recursively``), and a naming that asks for that fragment there is answered with no
    name, which the same SMILES named from outside that recursion is not. A naming that never asked for its own SMILES
    (``fragment_naming.fragment_request_count``) is the same in both states, and it is served to both. A naming that met
    another fragment on the visited set (a cycle, answered with no name) made a name that depends on that set: as in the
    fragment cache (``fragment_naming._cycle_hits_since``), it is served only where those SMILES are on the visited set
    again, and a hit logs them again for the fragment named around it. ``ORTHONYM_MEMO=verify`` found both: a nested name
    served across the two states differed from the name made afresh."""
    from ..perception.molcache import canon_smiles
    visited = _fn._get_visited()
    try:
        canonical = canon_smiles(smiles) or smiles
    except Exception:  # noqa: BLE001 - an unreadable SMILES keys as written
        canonical = smiles
    own_key = key + (canonical in visited,)
    if not has("name_compound_nested", own_key):
        other = key + (canonical not in visited,)
        if has("name_compound_nested", other) and side_get("name_compound_nested.own", other) is False:
            own_key = other     # that naming never asked for its own SMILES: the same name in this state
    met = side_get("name_compound_nested.met", own_key)
    if met and not met <= visited:
        return fresh()
    state = {"fresh": False}

    def _counted():
        state["fresh"] = True
        mark = _fn._cycle_hit_mark()
        asked = _fn.fragment_request_count(canonical)
        value = fresh()
        side_put("name_compound_nested.met", own_key, _fn._cycle_hits_since(mark, smiles))
        side_put("name_compound_nested.own", own_key, _fn.fragment_request_count(canonical) != asked)
        return value

    value = cached_nested_call("name_compound_nested", own_key, _counted)
    if not state["fresh"] and met:
        _fn._note_cycle_hit(met)
    return value
