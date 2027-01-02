"""a phase inner-dispatch substrate (DECOMP-01 + internal notes).

Mirrors a phase outer CFR ``routing/dispatch_table.py`` substrate at the
INNER (post-class-routing) dispatch layer. Per internal notes the inner
table is structurally identical to the outer CFR table:

* ``@dataclass(frozen=True) class InnerDispatchEntry`` with 7 fields
  (handler_id, priority, predicate, handler, iupac_section, description,
  side_effect_inventory).
* ``INNER_DISPATCH_TABLE: OrderedDict[str, InnerDispatchEntry]`` populated
  at module-import time by ``_register_inner(...)`` calls in the per-handler
  atomic commits 02-01..02-29 (Plan-02) + 03-01..03-09 (Plan-03).
* ``_register_inner(...)`` private helper; raises ``RuntimeError`` if called
  after ``_INNER_REGISTRATION_FROZEN`` is set, or if a handler_id /
  priority is already registered.
* ``dispatch_inner(features) -> Optional[InnerDispatchResult]`` first-match-
  wins iteration in priority order.

Plan-02 substrate commit (02-00) ships the table EMPTY; commits 02-01..02-29
each append ONE ``_register_inner(...)`` call (Tier-1 + Tier-1.5 handlers).
Plan-03 ships the catch-all ``general_acyclic`` at priority 99999 (commit
03-09) — per internal notes the catch-all closes the Plan-02 fallthrough gap.

Anti-pattern hygiene:
- -08 banned: silent fallthrough in inner-dispatch without explicit
  ``general_acyclic`` catch-all entry at priority 99999. Plan-02 fallthrough
  to inline composer.py mid-tier + root branches is the deliberate Plan-02
  bridge — Plan-03 closes the gap.
- -09 banned: opt-out flag for inner dispatch (no ``_disable_inner_dispatch``
  kwarg or env-var-controlled bypass).
- -13: module-global mutable state for inner-dispatch_stats — keep
  per-Orthonym-instance counter mirror of a phase; stats helpers
  are stateful but per-instance-isolated.
- -15 / hard invariant: ``side_effect_inventory == ()`` for every
  entry; ``_register_inner`` raises ``ValueError`` if a non-empty tuple is
  passed.
- -10 banned: invent-as-you-go INNER_DISPATCH_TABLE entries not in
  the audit Every ``_register_inner(...)`` call MUST cite the audit row
  it implements.

References:
- internal notes-DECOMP.md — inner-dispatch branch enumeration (39 rows;
  source-of-truth for the 29 Plan-02 commits + 10 Plan-03 commits).
- 160-internal notes — substrate shape matches a phase.
- internal notes — analog: routing/dispatch_table.py:130-211, 696-720.
"""
from __future__ import annotations

import contextvars
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple

from ..errors import (  # G0 fail-closed refusal (DD7 S1); a voided candidate (Task 3)
    OrthonymLimitError,
    UnnameableSubstituentError,
)

# Forward-reference NamingResult by string so we can keep the import
# lazy (avoid name_tree -> inner_dispatch cycle at import time).
NamingResultLike = Optional[Any]


@dataclass(frozen=True)
class InnerDispatchEntry:
    """a phase: frozen dataclass row of INNER_DISPATCH_TABLE.

    Mirrors a phase + (routing/dispatch_table.ClassDispatchEntry)
    at the INNER dispatch layer. The 7-field schema is locked per internal notes
    :

        handler_id            HANDLER_POLICIES key (lowercase snake_case)
        priority              spaced int; lower = earlier; first-match-wins
        predicate             Callable[..., bool]; MolecularFeatures → bool;
                              PURE per (no mutation of features / mol /
                              module-global state)
        handler               Callable[..., Optional[NamingResult]]; the
                              handler module's name_<handler_id> entry point
        iupac_section         Blue Book P-section cite (audit metadata)
        description           one-line summary for audit logging
        side_effect_inventory MUST be () per hard invariant; non-empty
                              tuples raise ValueError in _register_inner.

    Per internal notes + -15: ``side_effect_inventory == ()`` is the
    HARD invariant; tests assert it per entry
    (``test_organometallic_handler.py````test_nitrate_ester.py``). -26 explicitly bans any predicate that mutates
    ``MolecularFeatures``, ``mol``, module-global state, or thread-local
    state. Handler invocations MAY call ``pool.add()`` (the SOLE accepted
    shared-state interaction per a phase contract); recursive
    ``orthonym.name_compound(...)`` calls are PERMITTED in the N-oxide
    handler (audited per of internal notes-DECOMP.md).
    """
    handler_id: str
    priority: int
    predicate: Callable[..., bool]
    handler: Callable[..., NamingResultLike]
    iupac_section: str
    description: str
    side_effect_inventory: Tuple[str, ...] = ()


@dataclass(frozen=True)
class InnerDispatchResult:
    """a phase + a phase / -04: result of a successful
    ``dispatch_inner(features, mol, style)`` call.

    Pre-amendment (a phase): returned the matched-entry reference;
    the caller (composer.py:_assemble_name_impl) invoked ``result.handler(...)``
    separately and handled gate-fail (handler returning None) via inline
    fall-through to the legacy cascade.

    Post-amendment (a phase + -04 — first-match-AND-succeeds-wins):
    ``dispatch_inner`` invokes the handler INTERNALLY and retries the
    next-priority entry on gate-fail (handler returning ``None``). The new
    ``result: NamingResult`` field carries the non-None ``NamingResult``
    that the chosen handler returned. The caller collapses to a single
    ``return _inner_result.result.name``.

    Handler contract per -04:
      * Return non-None ``NamingResult`` ⇒ "I succeeded; use this result."
      * Return ``None`` ⇒ "I gate-failed; defer to next-priority handler."
      * Raise ``Exception`` ⇒ surfaced as ``RuntimeError`` chained via
        ``__cause__`` (no swallowing per internal notes honest-fail-on-data).

    Predicate purity (a phase) is preserved verbatim: predicates
    report whether a handler CAN POSSIBLY apply (cheap structural check);
    the handler's own gate decides whether it SHOULD apply (full IUPAC
    compliance check on coverage / orientation / locant feasibility / etc.).

    The ``audit_record`` field is a dict of audit metadata (handler_id,
    priority, iupac_section) for the Plan-04 ``--dump-tree`` CLI + the
    inner-dispatch stats counter (stats now count SUCCESSFUL handlers
    only, not predicate matches per).
    """
    handler_id: str
    handler: Callable[..., NamingResultLike]
    audit_record: Dict[str, str]
    matched_entry: InnerDispatchEntry
    result: NamingResultLike = None  # a phase / -04


# Plan-02 substrate ships INNER_DISPATCH_TABLE EMPTY. Per-handler atomic
# commits 02-01..02-29 (Plan-02) + 03-01..03-09 (Plan-03) each append ONE
# _register_inner(...) call. Total at Plan-03 end: 30 entries (29
# Tier-1/Tier-1.5 + 1 general_acyclic catch-all).
INNER_DISPATCH_TABLE: "OrderedDict[str, InnerDispatchEntry]" = OrderedDict()

# cache priority-sorted entries at module-load time so dispatch_inner
# does NOT re-sort on every call. Invalidated on every _register_inner; first
# dispatch after registration rebuilds and freezes the tuple. The registration
# order does NOT match priority order (priorities are not monotonically
# increasing across the _register_inner calls), so we cannot iterate
# INNER_DISPATCH_TABLE.values() directly without breaking dispatch.
_SORTED_ENTRIES_CACHE: "Optional[Tuple[InnerDispatchEntry, ...]]" = None

# Registration-freezing sentinel per internal notes. Plan-04 may toggle this
# to True after Plan-03 commit 03-10 (composer.py thinning) to lock the
# table against runtime modification. Plan-02/03 keeps it False so each
# atomic commit can append.
_INNER_REGISTRATION_FROZEN: bool = False

# Per-instance counter for the inner-dispatch stats helper (mirror of
# a phase routing/dispatcher.py:_dispatch_counter pattern, per internal notes
# + -13).
#
# a phase Plan-04-02 closure: wrapped in ``contextvars.ContextVar``
# so concurrent Orthonym instances + ``ContextVar``-isolated test contexts
# see their own counter dict (per-instance isolation per -13's
# documented contract). Mirrors the ``namer.py:30`` ``_name_with_tree_capture``
# precedent. The lazy-init ``_get_stats_dict()`` helper materialises the dict
# on first touch; ``get_inner_dispatch_stats()`` / ``reset_inner_dispatch_stats()``
# / the dispatch-success increment all route through it.
_INNER_DISPATCH_STATS: contextvars.ContextVar = contextvars.ContextVar(
    "inner_dispatch_stats", default=None
)


def _get_stats_dict() -> Dict[str, int]:
    """Lazy init of per-ContextVar-context stats dict. closure.

    Returns the dict stored in the current ``ContextVar`` context, creating
    + binding it on first call. Each call site that previously read or
    mutated the module-global dict now goes through this helper.
    """
    stats = _INNER_DISPATCH_STATS.get()
    if stats is None:
        stats = {}
        _INNER_DISPATCH_STATS.set(stats)
    return stats


def _register_inner(
    handler_id: str,
    priority: int,
    predicate: Callable[..., bool],
    handler: Callable[..., NamingResultLike],
    iupac_section: str,
    description: str,
    side_effect_inventory: Tuple[str, ...] = (),
) -> None:
    """a phase / DECOMP-01: register one inner-dispatch entry.

    Module-import-time-only helper; raises ``RuntimeError`` after the
    table is frozen via ``freeze_inner_table()``. Per internal notes +
    -15 + -26: every ``side_effect_inventory`` MUST be ``()``;
    non-empty tuples raise ``ValueError`` immediately.

    Raises:
        RuntimeError: if ``_INNER_REGISTRATION_FROZEN`` is True; or if
            the same ``handler_id`` is registered twice; or if the same
            ``priority`` is registered twice (priority uniqueness ensures
            deterministic first-match-wins iteration).
        ValueError: if ``side_effect_inventory != ()`` (hard invariant
            per -15).
    """
    global _INNER_REGISTRATION_FROZEN  # noqa: PLW0603 — module-import-time sentinel

    if _INNER_REGISTRATION_FROZEN:
        raise RuntimeError(
            f"INNER_DISPATCH_TABLE is frozen post-import; cannot register "
            f"{handler_id!r}. Per CONTEXT D-10 + AP-160-09: no runtime "
            f"table modification."
        )

    # hard invariant per -15: side_effect_inventory MUST be ().
    if side_effect_inventory != ():
        raise ValueError(
            f"Inner-dispatch registration for {handler_id!r} violates D-25 "
            f"hard invariant: side_effect_inventory={side_effect_inventory!r} "
            f"(must be ()). Per CONTEXT D-25 + AP-160-15: handler predicates "
            f"are PURE (read-only); the fix is upstream in the handler, not "
            f"relaxation of this assertion."
        )

    if handler_id in INNER_DISPATCH_TABLE:
        raise RuntimeError(
            f"Duplicate inner-dispatch registration for handler_id "
            f"{handler_id!r}. Per CONTEXT D-03 + AP-160-06: one file per "
            f"HANDLER_POLICIES handler_id."
        )

    if any(e.priority == priority for e in INNER_DISPATCH_TABLE.values()):
        existing = next(
            e.handler_id for e in INNER_DISPATCH_TABLE.values()
            if e.priority == priority
        )
        raise RuntimeError(
            f"Duplicate inner-dispatch priority {priority} for "
            f"{handler_id!r}; already assigned to {existing!r}. Per "
            f"CONTEXT D-10: priorities are spaced and unique."
        )

    INNER_DISPATCH_TABLE[handler_id] = InnerDispatchEntry(
        handler_id=handler_id,
        priority=priority,
        predicate=predicate,
        handler=handler,
        iupac_section=iupac_section,
        description=description,
        side_effect_inventory=side_effect_inventory,
    )
    # invalidate the priority-sorted cache. First dispatch_inner
    # call after registration rebuilds it once and reuses thereafter.
    global _SORTED_ENTRIES_CACHE  # noqa: PLW0603
    _SORTED_ENTRIES_CACHE = None


def freeze_inner_table() -> None:
    """a phase: lock INNER_DISPATCH_TABLE against further registration.

    Called by Plan-03 commit 03-10 (composer.py thinning) at the end of
    module import; after this call, ``_register_inner(...)`` raises
    ``RuntimeError`` per -09 (no opt-out / runtime modification).

    Plan-02 / Plan-03 atomic commits do NOT call this — the table stays
    open across the migration. Plan-04 is the FIRST plan that calls
    ``freeze_inner_table()`` after registering all 30 entries.
    """
    global _INNER_REGISTRATION_FROZEN  # noqa: PLW0603
    _INNER_REGISTRATION_FROZEN = True


def dispatch_inner(
    features: Any, mol: Any = None, style: str = "pin",
) -> Optional[InnerDispatchResult]:
    """a phase + a phase / -04: first-match-AND-
    succeeds-wins inner-cascade dispatch.

    Iterates ``INNER_DISPATCH_TABLE`` in priority order (lowest first;
    OrderedDict insertion order matches priority-sorted insertion via
    ``_register_inner``); for each entry whose predicate matches, INVOKES
    the handler internally. On non-None return, builds and returns
    ``InnerDispatchResult`` carrying the result. On None return (gate-fail
    per -04 contract), CONTINUES to the next-priority entry. Final
    no-match returns ``None``.

    -04 amends a phase internal notes from "first-match-wins" to
    "first-match-AND-succeeds-wins." Handler contract:
      * Return non-None ``NamingResult`` ⇒ "I succeeded; use this result."
      * Return ``None`` ⇒ "I gate-failed; defer to next-priority handler."
      * Raise ``Exception`` ⇒ surfaced as ``RuntimeError`` chained via
        ``__cause__`` (no silent swallowing).

    Predicate purity (a phase) preserved verbatim: predicates report
    whether a handler CAN POSSIBLY apply (cheap structural check);
    handlers may perform internal pool.add() side effects per their
    individual contracts.

    Args:
        features: ``MolecularFeatures`` instance (the upstream perception
            output that handlers consume).
        mol: RDKit ``Mol`` object. Defaults to ``features.mol`` when None
            (preserves the pre-amendment call-site signature).
        style: PIN / IUPAC name-style flag forwarded to handlers; default
            ``"pin"``.

    Returns:
        ``InnerDispatchResult`` carrying the SUCCESSFUL handler's
        ``NamingResult`` in ``.result``, or ``None`` if no handler
        succeeded. Once ``general_acyclic`` catch-all ships
        (Plan-03-03 per internal notes), the None branch is unreachable
        in production.

    Per internal notes honest-fail-on-data: defensive try/except around BOTH
    predicate AND handler invocations surface bugs (NoneType attribute
    access, etc.) as ``RuntimeError`` chained via ``__cause__``.
    """
    # use cached priority-sorted tuple instead of re-sorting per call.
    # The cache is invalidated by _register_inner; once frozen by
    # freeze_inner_table(), the cache is stable. Cost: O(n log n) once;
    # O(n) per dispatch thereafter (vs prior O(n log n) per dispatch).
    global _SORTED_ENTRIES_CACHE  # noqa: PLW0603
    if _SORTED_ENTRIES_CACHE is None:
        _SORTED_ENTRIES_CACHE = tuple(
            sorted(INNER_DISPATCH_TABLE.values(), key=lambda e: e.priority)
        )

    _mol = mol if mol is not None else getattr(features, "mol", None)

    for entry in _SORTED_ENTRIES_CACHE:
        try:
            matched = entry.predicate(features)
        except TypeError as exc:
            # Per internal notes honest-fail-on-data +: do NOT silently
            # re-execute or swallow. A TypeError from a predicate is almost
            # always a real bug (e.g., NoneType attribute access), not a
            # signature mismatch. Surface the bug at the PREDICATE source
            # line with context, chaining the original exception via __cause__.
            raise RuntimeError(
                f"dispatch_inner: predicate for handler_id "
                f"{entry.handler_id!r} raised TypeError: {exc}. "
                f"Fix the predicate (CONTEXT D-25: predicates are pure "
                f"read-only; AP-160-26)."
            ) from exc

        if not matched:
            continue

        # a phase / -04: invoke handler internally; retry on
        # gate-fail. Per internal notes +: handler exceptions are NOT
        # silently swallowed — they surface as RuntimeError chained via
        # __cause__, mirroring the predicate-TypeError pattern above.
        #
        # a phase exception: AttributeError / ValueError from a
        # handler are propagated UN-WRAPPED so namer.name_compound's broad
        # `except (TypeError, KeyError, IndexError, AttributeError)` at
        # namer.py:1888 catches them and falls through to
        # _descriptive_fallback. This preserves the pre-amendment behavior
        # path for wildcard-bearing molecules whose ester_family handler
        # raises AttributeError per the Plan-03-01 cascade-removal
        # preservation logic (handlers/ester_family.py guard).
        try:
            result = entry.handler(features, _mol, style=style)
        except OrthonymLimitError:
            # G0 fail-closed (DD7 S1): a deliberate ring-coverage refusal must
            # propagate UN-WRAPPED to Orthonym.name (which converts it to
            # 'unknown organic compound' / re-raises it under raise_on_limit),
            # NOT be wrapped in RuntimeError by the generic handler below.
            raise
        except (AttributeError, KeyError, IndexError, TypeError):
            # Re-raise un-wrapped per. namer.name_compound's broad
            # except clause handles these as descriptive-fallback signals.
            raise
        except UnnameableSubstituentError:
            # A prefix producer found a branch with no correct name and voided
            # this handler's CANDIDATE (errors.UnnameableSubstituentError).
            # That is a gate-fail under -04, exactly like `result is
            # None` below: move on to the next-priority entry.
            continue
        except Exception as exc:
            raise RuntimeError(
                f"dispatch_inner: handler {entry.handler_id!r} "
                f"raised {type(exc).__name__}: {exc}. "
                f"Fix the handler or its predicate (CONTEXT D-18 + "
                f"ADR-19-04: handlers return None on gate-fail, never "
                f"raise)."
            ) from exc

        if result is None:
            # Gate-fail per -04: this handler matched the predicate
            # but its internal gate (coverage / orientation / locant
            # feasibility / etc.) rejected. Continue to the next-priority
            # entry.
            continue

        # Handler succeeded. Increment per-handler stats (successful
        # handler only per, mirroring outcome semantics over
        # predicate-match semantics). a phase Plan-04-02:
        # route through _get_stats_dict() so each ContextVar context
        # mutates its own dict.
        _stats = _get_stats_dict()
        _stats[entry.handler_id] = _stats.get(entry.handler_id, 0) + 1
        # (the Blue Book) with: when urea is
        # senior to the perceived principal group, the PIN is a urea name. Any other
        # handler's name for such a molecule (the urea handler declined, or never
        # ran) is correct but not the PIN: it is labelled below the PIN, the name is
        # kept -- '3-[(methylcarbamoyl)amino]propanenitrile' for the urea
        # "N-(2-cyanoethyl)-N'-methylurea".
        # The same holds for guanidine, ranked at that class too (
        # "In the presence of a characteristic group having seniority over guanidine (see
        # item 11 in)"): '2-[(diaminomethylidene)amino]ethan-1-ol' for
        # N-(2-hydroxyethyl)guanidine.
        if (entry.handler_id not in ("urea", "thiourea", "guanidine")
                and getattr(features, "principal_group", None) is not None):
            from .handlers.guanidine import guanidine_parent_expected
            from .handlers.thiourea import thiourea_parent_expected
            from .handlers.urea import urea_parent_expected
            if urea_parent_expected(features) or thiourea_parent_expected(features) \
                    or guanidine_parent_expected(features):
                _junior = getattr(result, "name", None)
                if _junior:
                    from ..metrics.provenance import record_non_pin_label
                    record_non_pin_label(_junior)
        # (the Blue Book): the ester of an imidic or hydrazonic acid is class 9, senior to the
        # imine, so a name that cites its group as an imine is correct and is not the PIN (
        #); the handler that builds the ester name returns it as the PIN. A molecule whose ester it does
        # not build ('1-(methylsulfanyl)-1-(pyridin-4-yl)methanimine') is labelled below the PIN, the name is kept.
        if entry.handler_id not in ("imidic_ester", "imidate"):
            from .handlers.imidic_ester import imidic_ester_parent_expected
            _imine = getattr(result, "name", None)
            if _imine and isinstance(_imine, str) and imidic_ester_parent_expected(features):
                from ..metrics.provenance import record_non_pin_label
                record_non_pin_label(
                    _imine, rule="P-65.6.3.3.7.1",
                    detail="the PIN is the ester of the imidic or hydrazonic acid, not an imine")
        # "The senior parent structure, whether cyclic or acyclic, has the senior atom ..."
        # (the Blue Book, N > P > As > Sb > Bi > Si > Ge > Sn > Pb > B > Al > Ga > In > Tl > O > S >
        # Se > Te > C): with no principal characteristic group the PIN of a molecule with a P/As/Sb/Bi/Si/
        # Ge/Sn/Pb/B hub is named on the hub's parent hydride. A handler's name for it is built on a carbon
        # parent -- correct, not the PIN -- so it is labelled below the PIN and kept
        # ('1-(methylselanyl)-2-(trimethylsilyl)ethane' for trimethyl[2-(methylselanyl)ethyl]silane).
        _carbon_parent = getattr(result, "name", None)
        if _carbon_parent and isinstance(_carbon_parent, str):
            from ..rules.mononuclear_hydrides import senior_hub_parent_expected
            if senior_hub_parent_expected(_mol):
                from ..metrics.provenance import record_non_pin_label
                record_non_pin_label(
                    _carbon_parent, rule="P-44.1.2",
                    detail="the PIN is named on the parent hydride of the senior atom "
                           "(a mononuclear hub, not carbon)")
        from ..metrics.producer_trail import noted
        noted(f"inner:{entry.handler_id}", result, _mol)
        return InnerDispatchResult(
            handler_id=entry.handler_id,
            handler=entry.handler,
            audit_record={
                "handler_id": entry.handler_id,
                "priority": str(entry.priority),
                "iupac_section": entry.iupac_section,
                "description": entry.description,
            },
            matched_entry=entry,
            result=result,
        )

    # No handler succeeded. Once general_acyclic catch-all ships
    # (Plan-03-03 per internal notes), this branch is unreachable in
    # production. Plan-03-00a + 03-00b leave it reachable so the inline
    # cascade in composer.py:858-948 + 1006-1322 continues to handle the
    # cases not yet routed via dispatch_inner.
    return None


def get_inner_dispatch_stats() -> Dict[str, int]:
    """a phase + -13: read per-handler dispatch counters.

    Returns a COPY of the in-memory counter dict so callers cannot mutate
    the underlying state. Plan-04 wires this into the CLI (--audit-trace
    flag) to surface per-handler hit rates during benchmarking.

    a phase Plan-04-02: reads the per-``ContextVar`` context dict
    so concurrent Orthonym instances each see their own counter snapshot.
    """
    return dict(_get_stats_dict())


def reset_inner_dispatch_stats() -> None:
    """a phase: clear the per-handler dispatch counters.

    Called by tests + Plan-04 benchmarks to isolate counter state across
    runs.

    a phase Plan-04-02: clears the current ``ContextVar``
    context's dict only; other concurrent contexts keep their counters.
    """
    _get_stats_dict().clear()


# ============================================================================
# Per-handler _register_inner(...) calls (appended per Plan-02 / Plan-03
# atomic commit per internal notes-DECOMP.md topological ordering).
#
# Each call MUST cite the audit row it implements; the the audit
# enumeration is the LOCKED spec per internal notes + -10.
# ============================================================================

# --- Plan-02 commit 02-01: oxime (Tier-1 LIFT; composer.py:771-782 inline
# branch removed; composer.py:1906-2042 body stays per internal notes;
# the audit row 'oxime' + predicate purity proof).
from .handlers.oxime import _is_oxime, name_oxime  # noqa: E402

_register_inner(
    handler_id="oxime",
    priority=100,
    predicate=_is_oxime,
    handler=name_oxime,
    iupac_section="P-66.6",
    description="Oxime functional class naming; e.g. propan-2-one oxime",
    side_effect_inventory=(),
)

# --- Plan-02 commit 02-02: hydrazone (Tier-1 LIFT; composer.py:785-794
#     inline branch removed; shared body with oxime at composer.py:1906-2042;
# the audit row 'hydrazone' + predicate purity proof).
from .handlers.hydrazone import _is_hydrazone, name_hydrazone  # noqa: E402

_register_inner(
    handler_id="hydrazone",
    priority=200,
    predicate=_is_hydrazone,
    handler=name_hydrazone,
    iupac_section="P-66.6",
    description="Hydrazone functional class naming; e.g. propan-2-one hydrazone",
    side_effect_inventory=(),
)

# --- Plan-02 commit 02-03: n_oxide (Tier-1 LIFT; composer.py:813-820 inline
# branch removed; composer.py:2044-2174 body stays; the audit row 'n_oxide'
# + predicate purity proof (recursive name_compound permitted).
from .handlers.n_oxide import _is_n_oxide, name_n_oxide  # noqa: E402

_register_inner(
    handler_id="n_oxide",
    priority=300,
    predicate=_is_n_oxide,
    handler=name_n_oxide,
    iupac_section="P-62.5",
    description="N-oxide functional class naming; e.g. pyridine 1-oxide",
    side_effect_inventory=(),
)

# --- Plan-02 commit 02-04: isocyanate (Tier-1 LIFT; composer.py:828-836
# inline branch removed; the audit row 'isocyanate' + purity proof).
from .handlers.isocyanate import _is_isocyanate, name_isocyanate  # noqa: E402

_register_inner(
    handler_id="isocyanate",
    priority=400,
    predicate=_is_isocyanate,
    handler=name_isocyanate,
    iupac_section="P-66.5.4.3",
    description="Isocyanate functional class naming; e.g. methyl isocyanate",
    side_effect_inventory=(),
)

# --- Plan-02 commit 02-05: isothiocyanate (Tier-1 LIFT; composer.py:842-850
# inline branch removed; the audit row 'isothiocyanate' + purity).
from .handlers.isothiocyanate import _is_isothiocyanate, name_isothiocyanate  # noqa: E402

_register_inner(
    handler_id="isothiocyanate",
    priority=500,
    predicate=_is_isothiocyanate,
    handler=name_isothiocyanate,
    iupac_section="P-66.5.4.3",
    description="Isothiocyanate functional class naming; e.g. methyl isothiocyanate",
    side_effect_inventory=(),
)

# --- Plan-02 commit 02-06: carbamic_acid (Tier-1 LIFT; the audit row +).
from .handlers.carbamic_acid import _is_carbamic_acid, name_carbamic_acid  # noqa: E402

_register_inner(
    handler_id="carbamic_acid",
    priority=600,
    predicate=_is_carbamic_acid,
    handler=name_carbamic_acid,
    iupac_section="P-66.5.5",
    description="Carbamic acid retained name with N-substitution",
    side_effect_inventory=(),
)

# --- L-DICARBAMATE: the carbamate esters of one polyol take the functional class multiplicative name
# (the Blue Book); 690 sits before the carbamate handler (700), whose predicate needs one
#     carbamate, so a dicarbamate beside a junior class is reached as well. None defers to the handlers that follow.
from .handlers.polyol_dicarbamate import _is_polyol_dicarbamate, name_polyol_dicarbamate  # noqa: E402

_register_inner(
    handler_id="polyol_dicarbamate",
    priority=690,
    predicate=_is_polyol_dicarbamate,
    handler=name_polyol_dicarbamate,
    iupac_section="P-65.6.3.3.3.1",
    description="Carbamate esters of one polyol, functional class multiplicative name",
    side_effect_inventory=(),
)

# --- Plan-02 commit 02-07: carbamate (Tier-1 LIFT; the audit row +).
from .handlers.carbamate import _is_carbamate, name_carbamate  # noqa: E402

_register_inner(
    handler_id="carbamate",
    priority=700,
    predicate=_is_carbamate,
    handler=name_carbamate,
    iupac_section="P-66.5.5.1",
    description="Carbamate functional class naming",
    side_effect_inventory=(),
)

# --- Plan-02 commit 02-08: urea (Tier-1 LIFT; the audit row +).
from .handlers.urea import _is_urea, name_urea  # noqa: E402

_register_inner(
    handler_id="urea",
    priority=800,
    predicate=_is_urea,
    handler=name_urea,
    iupac_section="P-66.6",
    description="Urea retained name with N-substitution",
    side_effect_inventory=(),
)

# --- R3: chalcogen analogues of urea (retained parent
#     thiourea / selenourea / tellurourea with N,N' letter locants).
#     Priority 810 sits immediately after urea (800): the two predicates are
#     mutually exclusive (different FG keys, and the perception collision
#     resolver gives each unit to exactly one of them), so the order between
#     them is not load-bearing — it keeps the chalcogen-urea rows adjacent.
from .handlers.thiourea import _is_thiourea, name_thiourea  # noqa: E402

_register_inner(
    handler_id="thiourea",
    priority=810,
    predicate=_is_thiourea,
    handler=name_thiourea,
    iupac_section="P-66.1.6.1.3",
    description="Chalcogen-urea retained name with N,N' substitution",
    side_effect_inventory=(),
)

# --- Plan-02 commit 02-09: guanidine (Tier-1 LIFT; the audit row +).
from .handlers.guanidine import _is_guanidine, name_guanidine  # noqa: E402

_register_inner(
    handler_id="guanidine",
    priority=900,
    predicate=_is_guanidine,
    handler=name_guanidine,
    iupac_section="P-66.6",
    description="Guanidine retained name with N-substitution",
    side_effect_inventory=(),
)

# ---: cyanamide (retained parent with N-substitution).
#     Priority 950 sits between guanidine (900) and boronic_acid (1000);
#     predicate is mutex on principal_group is None (same as urea/guanidine).
from .handlers.cyanamide import _is_cyanamide, name_cyanamide  # noqa: E402

_register_inner(
    handler_id="cyanamide",
    priority=950,
    predicate=_is_cyanamide,
    handler=name_cyanamide,
    iupac_section="P-66.1.6.2",
    description="Cyanamide retained name with N-substitution",
    side_effect_inventory=(),
)

# --- W2F-p4: nitrile_oxide (neutral functional-class '... oxide'
#     suffix). Priority 975 places it in the specialty-intercept tier BEFORE the
# acid/ester handlers (acid_halide.. ester_family) so the senior
#     zwitterion-class nitrile oxide wins and a co-present ester/acid demotes to a
# prefix. Neutral-only predicate; the anion/salt prefix path
#     (benzene.py, GetFormalCharge<0) is disjoint. Mirrors nitrite_ester.
from .handlers.nitrile_oxide import _is_nitrile_oxide, name_nitrile_oxide  # noqa: E402

_register_inner(
    handler_id="nitrile_oxide",
    priority=975,
    predicate=_is_nitrile_oxide,
    handler=name_nitrile_oxide,
    iupac_section="P-66.5.4.1",
    description="Neutral nitrile-oxide functional-class suffix ('<nitrile> oxide')",
    side_effect_inventory=(),
)

# --- Plan-02 commit 02-10: boronic_acid (Tier-1 LIFT; the audit row +).
#     Note: source inline branch is at composer.py:1205-1214 (far below the
#     other Tier-1 leaves). Cross-predicate mutex via principal_group string
#     guarantees byte-identical preservation regardless of priority position.
from .handlers.boronic_acid import _is_boronic_acid, name_boronic_acid  # noqa: E402

_register_inner(
    handler_id="boronic_acid",
    priority=1000,
    predicate=_is_boronic_acid,
    handler=name_boronic_acid,
    iupac_section="P-66.6.4",
    description="Boronic acid retained name (Tier B; e.g. methylboronic acid)",
    side_effect_inventory=(),
)

# --- Plan-02 commit 02-11: acid_halide (Tier-1.5 SHIM; the audit +).
from .handlers.acid_halide import _is_acid_halide, name_acid_halide  # noqa: E402

_register_inner(
    handler_id="acid_halide",
    priority=1100,
    predicate=_is_acid_halide,
    handler=name_acid_halide,
    iupac_section="P-66.5",
    description="Acyl halide functional class naming (ethanoyl chloride etc.)",
    side_effect_inventory=(),
)

# --- W3-P11 (/ /): sulfonyl/sulfinyl halide.
#     Acid-halide tier, just after the carbon acyl halide (priority 1150), before
#     anhydride (1200). Distinct principal_group string -> predicate mutex with
#     acid_halide. Cap-and-rename functional-class name '{stem}sulfonyl {halide}'.
from .handlers.sulfonyl_halide import (  # noqa: E402
    _is_sulfonyl_halide,
    name_sulfonyl_halide,
)

_register_inner(
    handler_id="sulfonyl_halide",
    priority=1150,
    predicate=_is_sulfonyl_halide,
    handler=name_sulfonyl_halide,
    iupac_section="P-67.1.4.4.1",
    description="Sulfonyl/sulfinyl halide functional class naming (ethanesulfonyl chloride)",
    side_effect_inventory=(),
)

# --- a phase: imidoyl / carbothioyl / carboselenoyl halide.
#     Acid-halide tier (priority 1175, between the sulfonyl halide and anhydride).
#     Distinct principal_group strings -> predicate mutex with the other halide
#     handlers. Functional-class name '{parent}carbo{imidoyl|thioyl|selenoyl}
#     {halide}' / '{chain-stem}{imidoyl|thioyl|selenoyl} {halide}'.
from .handlers.imidoyl_thioyl_halide import (  # noqa: E402
    _is_imidoyl_thioyl_halide,
    name_imidoyl_thioyl_halide,
)

_register_inner(
    handler_id="imidoyl_thioyl_halide",
    priority=1175,
    predicate=_is_imidoyl_thioyl_halide,
    handler=name_imidoyl_thioyl_halide,
    iupac_section="P-65.5.1",
    description="Imidoyl/carbothioyl/carboselenoyl halide functional class naming "
                "(cyclohexanecarboximidoyl chloride)",
    side_effect_inventory=(),
)

# --- Plan-02 commit 02-12: anhydride (Tier-1.5 SHIM; the audit +).
from .handlers.anhydride import _is_anhydride, name_anhydride  # noqa: E402

_register_inner(
    handler_id="anhydride",
    priority=1200,
    predicate=_is_anhydride,
    handler=name_anhydride,
    iupac_section="P-66.6.3",
    description="Acid anhydride functional class naming (ethanoic anhydride)",
    side_effect_inventory=(),
)

# --- Plan-02 commit 02-13: lactone (Tier-1.5 SHIM with coverage gate; audit
# +). Coverage gate (ring_size > 8 OR total_heavy <= ring_size + 8)
#     preserved verbatim from composer.py:828-834.
from .handlers.lactone import _is_lactone, name_lactone  # noqa: E402

_register_inner(
    handler_id="lactone",
    priority=1300,
    predicate=_is_lactone,
    handler=name_lactone,
    iupac_section="P-66.6.3",
    description="Monocyclic lactone (cyclic ester) naming",
    side_effect_inventory=(),
)

# --- Plan-02 commit 02-14: lactam (Tier-1.5 SHIM with coverage gate;
# parallel to lactone; the audit +).
from .handlers.lactam import _is_lactam, name_lactam  # noqa: E402

_register_inner(
    handler_id="lactam",
    priority=1400,
    predicate=_is_lactam,
    handler=name_lactam,
    iupac_section="P-66.6.3",
    description="Monocyclic lactam (cyclic amide) naming",
    side_effect_inventory=(),
)

# --- Plan-02 commit 02-15 (renumbered; original plan's 02-15 was
#     polyfunctional, deferred to Plan-03 per deferred-items.md): sulfoxide
# (Tier-1.5 SHIM; the audit +; predicate mutex with ester via
#     principal_group string; safe to extract before ring_ester).
from .handlers.sulfoxide import _is_sulfoxide, name_sulfoxide  # noqa: E402

_register_inner(
    handler_id="sulfoxide",
    priority=1800,
    predicate=_is_sulfoxide,
    handler=name_sulfoxide,
    iupac_section="P-66.5.2.4",
    description="Sulfoxide functional class naming (Tier B; e.g. dimethyl sulfoxide)",
    side_effect_inventory=(),
)

# --- Plan-02 commit 02-16: sulfone (Tier-1.5 SHIM; the audit +;
#     parallel to sulfoxide via principal_group string mutex).
from .handlers.sulfone import _is_sulfone, name_sulfone  # noqa: E402

_register_inner(
    handler_id="sulfone",
    priority=1900,
    predicate=_is_sulfone,
    handler=name_sulfone,
    iupac_section="P-66.5.2.4",
    description="Sulfone functional class naming (Tier B; e.g. dimethyl sulfone)",
    side_effect_inventory=(),
)

# --- -6I: Se/Te oxide handlers (the Blue Book). Clones of the
#     sulfoxide/sulfone shims over the shared element-generic body; predicates
#     are FG-disjoint from S so priority spacing is cosmetic (right after S).
from .handlers.chalcogen_oxide import (  # noqa: E402
    _is_selenone, _is_selenoxide, _is_tellurone, _is_telluroxide,
    name_selenone, name_selenoxide, name_tellurone, name_telluroxide,
)

_register_inner(
    handler_id="selenoxide",
    priority=1801,
    predicate=_is_selenoxide,
    handler=name_selenoxide,
    iupac_section="P-63.6",
    description="Selenoxide substitutive/functional-class naming (Tier B)",
    side_effect_inventory=(),
)
_register_inner(
    handler_id="telluroxide",
    priority=1802,
    predicate=_is_telluroxide,
    handler=name_telluroxide,
    iupac_section="P-63.6",
    description="Telluroxide substitutive/functional-class naming (Tier B)",
    side_effect_inventory=(),
)
_register_inner(
    handler_id="selenone",
    priority=1901,
    predicate=_is_selenone,
    handler=name_selenone,
    iupac_section="P-63.6",
    description="Selenone substitutive/functional-class naming (Tier B)",
    side_effect_inventory=(),
)
_register_inner(
    handler_id="tellurone",
    priority=1902,
    predicate=_is_tellurone,
    handler=name_tellurone,
    iupac_section="P-63.6",
    description="Tellurone substitutive/functional-class naming (Tier B)",
    side_effect_inventory=(),
)

# --- Plan-02 commit 02-17: thioether (Tier-1.5 SHIM; the audit +;
#     cyclic + fused-heterocycle skip guards mirrored from inline branch).
from .handlers.thioether import _is_thioether, name_thioether  # noqa: E402

_register_inner(
    handler_id="thioether",
    priority=2000,
    predicate=_is_thioether,
    handler=name_thioether,
    iupac_section="P-66.5.2.4",
    description="Sulfide / thioether functional class naming (Tier B)",
    side_effect_inventory=(),
)

# --- Plan-02 commit 02-18: phosphine_oxide (Tier-1.5 SHIM; the audit +;
#     direct-return; pool.add() + _inject_stereo_if_missing).
from .handlers.phosphine_oxide import (  # noqa: E402
    _is_phosphine_oxide,
    name_phosphine_oxide,
)

_register_inner(
    handler_id="phosphine_oxide",
    priority=2100,
    predicate=_is_phosphine_oxide,
    handler=name_phosphine_oxide,
    iupac_section="P-68.3",
    description="Phosphine oxide functional class naming (direct-return)",
    side_effect_inventory=(),
)

# --- Plan-02 commit 02-19: phosphate_ester (Tier-1.5 SHIM; the audit +;
#     direct-return; principal_group in {phosphate_triester/diester/monoester}).
from .handlers.phosphate_ester import (  # noqa: E402
    _is_phosphate_ester,
    name_phosphate_ester,
)

_register_inner(
    handler_id="phosphate_ester",
    priority=2200,
    predicate=_is_phosphate_ester,
    handler=name_phosphate_ester,
    iupac_section="P-68.3.1",
    description="Phosphate ester (mono / di / triester) naming",
    side_effect_inventory=(),
)

# --- v50 B2: sulfate ester (esters of sulfuric acid).
#     principal_group in {sulfate_diester, sulfate_monoester}. The sulfur analogue
#     of phosphate_ester; abstained before v50 B2.
from .handlers.sulfate_ester import (  # noqa: E402
    _is_sulfate_ester,
    name_sulfate_ester,
)

_register_inner(
    handler_id="sulfate_ester",
    priority=2205,
    predicate=_is_sulfate_ester,
    handler=name_sulfate_ester,
    iupac_section="P-67.1.3.2",
    description="Sulfate ester (di / monoester of sulfuric acid) naming",
    side_effect_inventory=(),
)

# --- a review: pnictogen -inate ester (P/As/Sb) R2E(=O)(OR').
#     principal_group in {phosphinate_ester, arsinate_ester, stibinate_ester}.
from .handlers.pnictogen_inate_ester import (  # noqa: E402
    _is_pnictogen_inate_ester,
    name_pnictogen_inate_ester,
)

_register_inner(
    handler_id="pnictogen_inate_ester",
    priority=2210,
    predicate=_is_pnictogen_inate_ester,
    handler=name_pnictogen_inate_ester,
    iupac_section="P-65.6.3.2",
    description="Phosphinic/arsinic/stibinic acid ester (-inate) functional naming",
    side_effect_inventory=(),
)

# --- Plan-02 commit 02-20: phosphine (Tier-1.5 SHIM; the audit +;
#     covers tertiary/secondary/primary phosphine variants with benzene-parent
#     skip guard).
from .handlers.phosphine import _is_phosphine, name_phosphine  # noqa: E402

_register_inner(
    handler_id="phosphine",
    priority=2300,
    predicate=_is_phosphine,
    handler=name_phosphine,
    iupac_section="P-68.3.1.2",
    description="Phosphine (tertiary / secondary / primary) functional naming",
    side_effect_inventory=(),
)

# --- a phase: phosphonic_acid (substituent-prefix PIN). Parallel
# to phosphinic_acid; so it intercepts an organyl phosphonic acid
#     (principal_group == 'phosphonic_acid') BEFORE the generic suffix assembler
#     emits the rejected 'ethanephosphonic' parent-hydride-stem form. Fail-closed
#     (None -> cascade-continuation) for a complex organyl.
from .handlers.phosphonic_acid import (  # noqa: E402
    _is_phosphonic_acid,
    name_phosphonic_acid,
)

_register_inner(
    handler_id="phosphonic_acid",
    priority=2350,
    predicate=_is_phosphonic_acid,
    handler=name_phosphonic_acid,
    iupac_section="P-67.1.1.2",
    description="Phosphonic acid functional class naming (substituent-prefix PIN, direct-return)",
    side_effect_inventory=(),
)

# --- Phase B: the organo-oxoacids of As and Sb (the Blue Book), exact
#     analogues of phosphonic/phosphinic above and registered immediately after
#     them so an organyl As/Sb oxoacid reaches the ACID suffix path. These are
# oxoacids, NOT organometallics. Fail-closed (None -> cascade-
#     continuation) for a complex organyl, same as the phosphorus siblings.
from .handlers.pnictogen_oxoacid import (  # noqa: E402
    _is_arsinic_acid,
    _is_arsinous_acid,
    _is_arsonic_acid,
    _is_arsonous_acid,
    _is_phosphinous_acid,
    _is_phosphonous_acid,
    _is_stibinic_acid,
    _is_stibinous_acid,
    _is_stibonic_acid,
    _is_stibonous_acid,
    name_arsinic_acid,
    name_arsinous_acid,
    name_arsonic_acid,
    name_arsonous_acid,
    name_phosphinous_acid,
    name_phosphonous_acid,
    name_stibinic_acid,
    name_stibinous_acid,
    name_stibonic_acid,
    name_stibonous_acid,
)

# a phase: the six trivalent -ous organo-oxoacids register in the same
# + acid-suffix window as their -onic/-inic siblings, so an organyl -ous
# acid reaches its substituent-prefix PIN (the Blue Book diphenylarsinous acid)
# instead of the round-trippable-but-wrong substitutive form
# ((hydroxy(phenyl)arsanyl)benzene). Fail-closed for a complex organyl.
for _pn_priority, _pn_id, _pn_pred, _pn_handler in (
    (2352, "arsonic_acid", _is_arsonic_acid, name_arsonic_acid),
    (2354, "arsinic_acid", _is_arsinic_acid, name_arsinic_acid),
    (2356, "stibonic_acid", _is_stibonic_acid, name_stibonic_acid),
    (2358, "stibinic_acid", _is_stibinic_acid, name_stibinic_acid),
    (2360, "phosphonous_acid", _is_phosphonous_acid, name_phosphonous_acid),
    (2362, "phosphinous_acid", _is_phosphinous_acid, name_phosphinous_acid),
    (2364, "arsonous_acid", _is_arsonous_acid, name_arsonous_acid),
    (2366, "arsinous_acid", _is_arsinous_acid, name_arsinous_acid),
    (2368, "stibonous_acid", _is_stibonous_acid, name_stibonous_acid),
    (2370, "stibinous_acid", _is_stibinous_acid, name_stibinous_acid),
):
    _register_inner(
        handler_id=_pn_id,
        priority=_pn_priority,
        predicate=_pn_pred,
        handler=_pn_handler,
        iupac_section="P-67.1.1.2",
        description=(
            f"{_pn_id.replace('_', ' ')} functional class naming "
            "(substituent-prefix PIN, direct-return)"
        ),
        side_effect_inventory=(),
    )
del _pn_priority, _pn_id, _pn_pred, _pn_handler

# --- Plan-02 commit 02-21: phosphinic_acid (Tier-1.5 SHIM; the audit +;
#     direct-return; pool.add() + _inject_stereo_if_missing).
from .handlers.phosphinic_acid import (  # noqa: E402
    _is_phosphinic_acid,
    name_phosphinic_acid,
)

_register_inner(
    handler_id="phosphinic_acid",
    priority=2400,
    predicate=_is_phosphinic_acid,
    handler=name_phosphinic_acid,
    iupac_section="P-68.3.1.2.2",
    description="Phosphinic acid functional class naming (direct-return)",
    side_effect_inventory=(),
)

# --- Plan-02 commit 02-22: ring_assembly (Tier-1.5 SHIM; the audit +;
#     direct-return; predicate = ring_assembly_info AND not chain_is_parent;
#     fires BEFORE complex_ring per composer.py:979 dispatch ordering).
from .handlers.ring_assembly import (  # noqa: E402
    _is_ring_assembly,
    name_ring_assembly,
)

_register_inner(
    handler_id="ring_assembly",
    priority=2500,
    predicate=_is_ring_assembly,
    handler=name_ring_assembly,
    iupac_section="P-28",
    description="Ring assembly / biaryl naming (direct-return)",
    side_effect_inventory=(),
)

# --- Plan-02 commit 02-23: polycyclic (Tier-1.5 SHIM with mutex; the audit +
# predicate gates on (polycyclic_name AND not chain_is_parent AND
#     not _is_complex_ring_system) to mirror inline gate semantics. Cases that
#     fall through complex_ring rejection are captured by the inline fallback
#     block still present at composer.py:1116+ in Plan-02 (closed in Plan-03).
from .handlers.polycyclic import _is_polycyclic, name_polycyclic  # noqa: E402

_register_inner(
    handler_id="polycyclic",
    priority=2600,
    predicate=_is_polycyclic,
    handler=name_polycyclic,
    iupac_section="P-25",
    description="Polycyclic aromatic (retained name) naming (direct-return)",
    side_effect_inventory=(),
)

# --- Plan-02 commit 02-24: partial_sat (Tier-1.5 SHIM with same complex_ring
# mutex pattern as polycyclic; the audit + Predicate gates on
#     (is_cyclic AND not chain_is_parent AND not _is_complex_ring_system);
#     post-complex_ring rejection fallback retained in inline block.
from .handlers.partial_sat import _is_partial_sat, name_partial_sat  # noqa: E402

_register_inner(
    handler_id="partial_sat",
    priority=2700,
    predicate=_is_partial_sat,
    handler=name_partial_sat,
    iupac_section="P-25.3",
    description="Partially saturated carbocycle naming (Tier B; tetralin-shape)",
    side_effect_inventory=(),
)

# --- Plan-02 commit 02-25: simple_molecule (LIFT; the audit +).
#     Predicate `not principal_chain and not ring_systems` is mutually
#     exclusive with all other Plan-02 handlers (atom-only molecules); safe
#     to fire at any priority. Priority 2800 per audit.
from .handlers.simple_molecule import (  # noqa: E402
    _is_simple_molecule,
    name_simple_molecule,
)

_register_inner(
    handler_id="simple_molecule",
    priority=2800,
    predicate=_is_simple_molecule,
    handler=name_simple_molecule,
    iupac_section="P-14",
    description="Single-atom / noble-gas / simple-molecule naming",
    side_effect_inventory=(),
)

# --- imidic_ester@90: the imidic acid esters the =NH oxygen-ester handler below does not own
# (S esters, N-substituted esters, hydrazonates; the Blue Book).
#     90 sits ahead of oxime@100 and hydrazone@200, which claim the C=N of such an ester, and ahead
# of ester_family / thioether / imine; the predicate is exact and the handler
#     returns None outside its scope, so every other molecule reaches the same handlers as before.
from .handlers.imidic_ester import _is_imidic_ester, name_imidic_ester  # noqa: E402

_register_inner(
    handler_id="imidic_ester",
    priority=90,
    predicate=_is_imidic_ester,
    handler=name_imidic_ester,
    iupac_section="P-65.6.3.3.7.1",
    description="Imidic acid esters: imidothioates, N-substituted imidates, hydrazonates, carbamimidothioates",
    side_effect_inventory=(),
)

# --- diacylhydrazide: R-CO-NH-NH-CO-R' (the Blue Book), ahead of chain_diamide,
# noncarbon_ester and ester_family, whose names for the class are wrong (the OPSIN gate holds
#     them off the output); the predicate requires the hydrazide principal group and exactly two acyl groups.
from .handlers.diacylhydrazide import _is_diacylhydrazide, name_diacylhydrazide_handler  # noqa: E402

_register_inner(
    handler_id="diacylhydrazide",
    priority=1480,
    predicate=_is_diacylhydrazide,
    handler=name_diacylhydrazide_handler,
    iupac_section="P-66.3.3.3",
    description="1,2-Diacylhydrazines: the senior hydrazide substituted by the other acyl group",
    side_effect_inventory=(),
)

# --- a phase Plan-03 commit 03-04: imidate (Tier-D FRN handler;
# internal notes-FRN.md LOCK at priority 2900).
# Rationale per AUDIT + RESEARCH:
# - Sits in "specialty intercept" tier alongside simple_molecule
#       (structurally parallel: SMARTS-match intercept BEFORE Tier-A ring/
#       chain composite fires).
# - Fires AFTER partial_sat (partial_sat doesn't match acyclic
#       iminoesters).
# - Fires BEFORE tier_a_ring (prevents Tier-A from omitting =NH
#       in ring/chain assembly for compounds where iminoester is the
#       defining feature).
#     - Handler internal gate (returns None on no-match) preserves
# cascade-continuation per -04 first-match-AND-succeeds-wins.
from .handlers.imidate import _is_imidate, name_imidate  # noqa: E402

_register_inner(
    handler_id="imidate",
    priority=2900,
    predicate=_is_imidate,
    handler=name_imidate,
    iupac_section="P-65.1.7",
    description="Iminoester (alkyl alkanimidate) functional-class handler (Phase 163 FRN-D)",
    side_effect_inventory=(),  # predicate purity invariant
)

# --- a phase closure: chalcogen_ester (Tier-E FRN handler;
#     selenoester + telluroester functional-class). Priority 2950 sits in the
# specialty-intercept tier alongside imidate — fires BEFORE Tier-A
#     ring/chain composite so the {X-alkyl} {chain}X-suffix form is emitted
#     correctly for R-C(=O)-Se-R' and R-C(=O)-Te-R'. The audit originally
# backlogged this to a phase; closed inline as part of the FRN canary
#     Tier-A push.
from .handlers.chalcogen_ester import (  # noqa: E402
    _is_chalcogen_ester,
    name_chalcogen_ester,
)

_register_inner(
    handler_id="chalcogen_ester",
    priority=2950,
    predicate=_is_chalcogen_ester,
    handler=name_chalcogen_ester,
    iupac_section="P-65.6",
    description="Chalcogen ester (Se-/Te-alkyl alkane{seleno,telluro}ate) functional-class handler (Phase 163 FRN-E)",
    side_effect_inventory=(),  # predicate purity invariant
)

# --- -05 (a phase): nitrite_ester (functional-class). Priority 2960
# in the specialty-intercept tier (after chalcogen_ester, before
# tier_a_ring). Co-shipped with the nitroso [#6] guard so R-O-N=O ->
#     "<alkyl> nitrite" instead of leaving CCON=O nameless.
from .handlers.nitrite_ester import (  # noqa: E402
    _is_nitrite_ester,
    name_nitrite_ester,
)

_register_inner(
    handler_id="nitrite_ester",
    priority=2960,
    predicate=_is_nitrite_ester,
    handler=name_nitrite_ester,
    iupac_section="P-67",
    description="Nitrite ester (<alkyl> nitrite) functional-class handler (WSD-05)",
    side_effect_inventory=(),  # predicate purity invariant
)

# --- nitrate_ester (functional-class '<organyl> nitrate').
# Priority 2962 in the specialty-intercept tier, beside nitrite_ester.
#     Fires only for one nitric-acid ester group and no principal group, so a
#     molecule with a senior group keeps the 'nitrooxy' prefix.
from .handlers.nitrate_ester import (  # noqa: E402
    _is_nitrate_ester,
    name_nitrate_ester,
)

_register_inner(
    handler_id="nitrate_ester",
    priority=2962,
    predicate=_is_nitrate_ester,
    handler=name_nitrate_ester,
    iupac_section="P-67.1.3.2",
    description="Nitrate ester (<alkyl> nitrate) functional-class handler",
    side_effect_inventory=(),  # predicate purity invariant
)

# --- W3-P08: thiocyanate_ester (<organyl> thiocyanate).
# Priority 2965 in the specialty-intercept tier (after nitrite_ester,
# before tier_a_ring). Fires only when principal_group is None so a
#     senior-group molecule (thiocyanate as a plain prefix) is never hijacked.
#     Distinct from isothiocyanate (C-N=C=S -> substitutive isothiocyanato).
from .handlers.thiocyanate import (  # noqa: E402
    _is_thiocyanate,
    name_thiocyanate,
)

_register_inner(
    handler_id="thiocyanate",
    priority=2965,
    predicate=_is_thiocyanate,
    handler=name_thiocyanate,
    iupac_section="P-65.6.3.3.7.2",
    description="Thiocyanate ester (<organyl> thiocyanate) functional-class handler (W3-P08)",
    side_effect_inventory=(),  # predicate purity invariant
)

# --- Plan-02 commit 02-26: ion_dispatch (a phase addition; the audit +).
# Per internal notes, ion / salt / zwitterion / radical species use a
#     PRE-POOL inline bypass at composer.py:751-768 — that call site STAYS
#     unchanged. This inner-dispatch entry exists for architectural
# uniformity (so all HANDLER_POLICIES + a phase additions appear in
#     the table) but is structurally unreachable: the inline bypass at
#     composer.py:751-768 returns BEFORE control reaches dispatch_inner.
#     Priority 50 places ion_dispatch first in priority order per the
#     audit (lowest priority = first iteration).
from .handlers.ion_dispatch import (  # noqa: E402
    _is_ion_dispatch,
    name_ion_dispatch,
)

_register_inner(
    handler_id="ion_dispatch",
    priority=50,
    predicate=_is_ion_dispatch,
    handler=name_ion_dispatch,
    iupac_section="P-65.6.2.1/P-63.8.1/P-77/P-71/P-72/P-73/P-74",
    description="Ion / salt / zwitterion / radical pre-pool bypass (D-09)",
    side_effect_inventory=(),
)

# --- Plan-03 commit 03-01: ring_nitrile (Tier-2 mid-tier; the audit +).
#     Predicate: principal_group == 'nitrile' AND is_cyclic AND not chain_is_parent.
#     Body lift: composer.py:4537-4605 (_assemble_ring_nitrile_name, 69 LOC).
#     Inline branch composer.py:1337-1348 REMOVED at this commit.
from .handlers.ring_nitrile import _is_ring_nitrile, name_ring_nitrile  # noqa: E402

_register_inner(
    handler_id="ring_nitrile",
    priority=5100,
    predicate=_is_ring_nitrile,
    handler=name_ring_nitrile,
    iupac_section="P-66.5.1",
    description="Ring-nitrile (cyclic carbonitrile) direct-return handler",
    side_effect_inventory=(),
)

# --- Plan-03 commit 03-02: amide (Tier-2 mid-tier with polyfunctional + Tier-A
# mutex; the audit +). Predicate:
#       principal_group in {primary_amide, secondary_amide, tertiary_amide}
#       AND pg_count == 1
#       AND NOT is_polyfunctional (mutex with polyfunctional inline branch at
#           composer.py:870, which fires BEFORE amide in inline cascade order)
#       AND (NOT is_cyclic OR chain_is_parent) (Tier-A mutex — same pattern
#           as partial_sat handler in Plan-02 commit 02-24)
#     Body lift: composer.py:4154-4295 (_assemble_amide_name, 142 LOC).
#     Inline branch composer.py:1343-1356 RETAINED as Tier-A-rejection fallback
#     (composer.py thinning in commit 03-10 consolidates this).
from .handlers.amide import _is_amide, name_amide  # noqa: E402

_register_inner(
    handler_id="amide",
    priority=5200,
    predicate=_is_amide,
    handler=name_amide,
    iupac_section="P-66.5.3",
    description="Amide (primary/secondary/tertiary, single-group; non-cyclic non-polyfunctional fast-path)",
    side_effect_inventory=(),
)

# The hydroxamic acid (-C(=O)-NH-OH, /) and the N-substituted sulfonimidic acid
# have no handler of their own: the substituent on the N of the group is a prefix like the others
# and is built where the other prefixes are (``rules/n_substituted_acids.py``, read by ``general_acyclic`` and
# ``polyfunctional``).

# --- Task V: N-substituted sulfonamide handler.
#     secondary/tertiary_sulfonamide were PERCEIVED and carried a SUFFIX_FORMS
#     row, but no producer rendered the N-substituent: the suffix paths emitted
#     `methanesulfonamide` for CS(=O)(=O)NC (N-methyl carbon DROPPED) and
#     `sulfanylbenzene` for c1ccccc1S(=O)(=O)NC, both killed one gate later by
#.
#
# Priority 2970 -- it MUST fire before tier_a_ring. Measured: at 5213
#     (after tier_a_ring) EVERY ring-bearing member of the class was still lost,
#     because Tier-A claimed the molecule first and emitted `sulfanylbenzene`
#     for CNS(=O)(=O)c1ccccc1. The predicate is narrow -- principal_group is
#     secondary/tertiary_sulfonamide only -- so this takes from Tier-A exactly
#     the rows Tier-A was naming WRONG; primary_sulfonamide is excluded, leaving
#     `benzenesulfonamide` / `4-methylbenzenesulfonamide` on the Tier-A path
#     byte-identical. Fail-safe: returns None, so Tier-A and then
# general_acyclic remain the backstops.
from .handlers.n_substituted_sulfonamide import (  # noqa: E402
    _is_n_substituted_sulfonamide,
    name_n_substituted_sulfonamide,
)

_register_inner(
    handler_id="n_substituted_sulfonamide",
    priority=2970,
    predicate=_is_n_substituted_sulfonamide,
    handler=name_n_substituted_sulfonamide,
    iupac_section="P-66.1.1.3.1.1",
    description="N-substituted sulfonamide -> N-<sub><parent>sulfonamide PIN (Task V; P-66.1.1.3.1.1)",
    side_effect_inventory=(),
)

# --- Plan-03 commit 03-03: amine (Tier-2 mid-tier with polyfunctional + Tier-A
# mutex; the audit +). Predicate:
#       principal_group in {secondary_amine, tertiary_amine}
#       AND NOT is_polyfunctional
#       AND (NOT is_cyclic OR chain_is_parent) (Tier-A mutex)
#     Body lift: composer.py:4296-4536 (_assemble_amine_name, 241 LOC).
#     Inline branch composer.py:1374-1386 RETAINED as Tier-A-rejection fallback.
from .handlers.amine import _is_amine, name_amine  # noqa: E402

_register_inner(
    handler_id="amine",
    priority=5300,
    predicate=_is_amine,
    handler=name_amine,
    iupac_section="P-66.6.1",
    description="Amine (secondary/tertiary; non-cyclic non-polyfunctional fast-path)",
    side_effect_inventory=(),
)

# --- Wave2 T2a: N-substituted acyclic imine. BB VERBATIM
#     'N-methylethanimine (PIN)'. Bare imines keep the generic suffix path;
#     this fires only when the broadened imine SMARTS perceived an
#     N-substituent on the imine nitrogen (amine-handler mutex gates).
from .handlers.imine import _is_n_substituted_imine, name_imine  # noqa: E402

_register_inner(
    handler_id="imine",
    priority=5290,
    predicate=_is_n_substituted_imine,
    handler=name_imine,
    iupac_section="P-62.3.1.1",
    description="N-substituted acyclic imine (italic-N prefix on the imine parent)",
    side_effect_inventory=(),
)

# --- functional-group perception fix (a phase): hydroxylamine handler. Parent hydride "hydroxylamine"
# with N-/O- substituent locants. Fires when the perceived
#     hydroxylamine FG is the PCG (senior to amine in SENIORITY_ORDER) — otherwise
#     the N,O are dropped and the molecule names as the bare chain (CCCNO -> propane).
from .handlers.hydroxylamine import _is_hydroxylamine, name_hydroxylamine  # noqa: E402

_register_inner(
    handler_id="hydroxylamine",
    priority=5250,
    predicate=_is_hydroxylamine,
    handler=name_hydroxylamine,
    iupac_section="P-68.3.1.2.1",
    description="Substituted hydroxylamine (N-/O- substituents on the hydroxylamine parent)",
    side_effect_inventory=(),
)

# --- W3-P15: azine handler. Substitutive 'ylidene' derivatives of hydrazine
# R2C=N-N=CR2 -> di(propan-2-ylidene)hydrazine (symmetric) /
#     (butan-2-ylidene)(cyclohexylidene)hydrazine (unsymmetric). pg=None (no
#     characteristic group); the predicate perceives the acyclic C=N-N=C motif
#     on the graph directly (NOT a global-table SMARTS — the motif recurs
#     ring-internally in kekulised diazines). Fail-closed; reuses the ylidene
#     BFS + substituent pipeline.
from .handlers.azine import _is_azine, name_azine  # noqa: E402

_register_inner(
    handler_id="azine",
    priority=5240,
    predicate=_is_azine,
    handler=name_azine,
    iupac_section="P-68.3.1.2.3",
    description="Azine (R2C=N-N=CR2) named substitutively as an 'ylidene' derivative of hydrazine",
    side_effect_inventory=(),
)

# --- Plan-03 commit 03-04: ring_ester (Tier-2 mid-tier direct-return; audit
# +). Predicate:
#       principal_group == 'ester'
#       AND exocyclic_esters from rules.esters.detect_exocyclic_esters(mol)
#       AND NOT _is_complex_ring_system(mol)
#     ring_ester fires BEFORE polyfunctional + ester-family + Tier-A in the
#     inline cascade order (composer.py:850), AND BEFORE partial_sat (which
#     can match cyclic-ester molecules and return None, blocking ring_ester).
#     Priority 1450 places ring_ester between lactam (1400) and the reserved
#     polyfunctional slot (1500), preserving inline cascade order.
#     Body lift: composer.py:3204-3455 (_assemble_ring_with_ester_prefixes, 254 LOC).
#     Inline branch composer.py:850-865 REMOVED at this commit.
from .handlers.ring_ester import _is_ring_ester, name_ring_ester  # noqa: E402

_register_inner(
    handler_id="ring_ester",
    priority=1450,
    predicate=_is_ring_ester,
    handler=name_ring_ester,
    iupac_section="P-66.6.3",
    description="Ring-attached ester with acyloxy prefix on ring parent",
    side_effect_inventory=(),
)


# --- D3: chain_diamide (acyclic diamide with optional N-substituents).
#     Priority 1490 places it between ring_ester(1450) and ester_family(1500),
#     intercepting mixed primary + N-substituted acyclic diamides BEFORE the
#     polyfunctional / ester_family path double-counts the terminal secondary
# amide (-> 'unknown') or principal_group_branch_overlap sweeps the N-alkyl carbons.
#     TIGHT predicate (exactly 2 chain-end amides) so mono-amides, diacids,
#     esters, and triamides fall through unchanged. oxamide (2-C diamide) is
#     caught upstream at dispatch and never reaches here.
from .handlers.diamide import _is_chain_diamide, name_chain_diamide_handler  # noqa: E402

_register_inner(
    handler_id="chain_diamide",
    priority=1490,
    predicate=_is_chain_diamide,
    handler=name_chain_diamide_handler,
    iupac_section="P-66.1.1.1.1 / P-66.1.1.3.1.1",
    description=(
        "Chain diamide with optional N-substituents (N1-methyl / N1,N4-dimethyl "
        "forms per BB P-66.1.1.3.1.1)."
    ),
    side_effect_inventory=(),
)


# --- Plan-07 commit 07-01: ester_family composite (closes 3 of 8 deferred
# handlers: polyfunctional, multi_ester, ester). Per internal notes +
# -02 Option A composite-handler resolution path. Priority
#     1500 fires AFTER ring_ester(1450) per inline cascade order.
# --- W3-P07: non-carbon ester handler (pseudoester / sulfonic ester / sulfinic
#     ester). Distinct principal_group values ('pseudoester' / 'sulfonic_ester' /
#     'sulfinic_ester') that never collide with 'ester', so priority 1495 (just
# before ester_family) fires them via a disjoint predicate. IUPAC
# / /.
from .handlers.noncarbon_ester import (  # noqa: E402
    _is_noncarbon_ester,
    name_noncarbon_ester_handler,
)

# --- an ester of carbonic acid as the senior class ('dimethyl carbonate'): a structural predicate on the 'ester' group
#     whose matches are the one carbonate carbon; ahead of the noncarbon, ring-N pseudoester and ester-family entries.
from .handlers.carbonate_ester import (  # noqa: E402
    _is_carbonate_ester,
    name_carbonate_ester,
)

_register_inner(
    handler_id="carbonate_ester",
    priority=1489,
    predicate=_is_carbonate_ester,
    handler=name_carbonate_ester,
    iupac_section="P-65.6.3.2",
    description="Carbonate diester (an ester of carbonic acid) named by functional class",
)

_register_inner(
    handler_id="noncarbon_ester",
    priority=1495,
    predicate=_is_noncarbon_ester,
    handler=name_noncarbon_ester_handler,
    iupac_section="P-65.6.3.1.2 / P-65.6.3.2.1 / P-65.6.3.4",
    description=(
        "Non-carbon ester: pseudoester (R-CO-O-Z, Z Group-13/14/15) / sulfonic "
        "ester (R-SO2-O-R') / sulfinic ester (R-S(=O)-O-R'). Names via the shared "
        "esters.name_noncarbon_ester (neutral-acid -> '-ate' + O-side organyl)."
    ),
    side_effect_inventory=(),
)

# (the Blue Book, "N(cyclic)"): an ester on a ring N, offered ahead of the ring producers.
from .handlers.noncarbon_ester import _is_ring_n_pseudoester, name_ring_n_pseudoester_handler  # noqa: E402

_register_inner(
    handler_id="ring_n_pseudoester",
    priority=1494,
    predicate=_is_ring_n_pseudoester,
    handler=name_ring_n_pseudoester_handler,
    iupac_section="P-65.6.3.4.1",
    description="Ester on a ring N ('2,5-dioxopyrrolidin-1-yl acetate'); None lets the ring producers name it.",
    side_effect_inventory=(),
)

from .handlers.ester_family import _is_ester_family, name_ester_family  # noqa: E402

_register_inner(
    handler_id="ester_family",
    priority=1500,
    predicate=_is_ester_family,
    handler=name_ester_family,
    iupac_section="P-65.6.3",
    description=(
        "Composite handler for polyfunctional/multi_ester/ester cascade. "
        "Internal sub-paths: polyfunctional -> multi_ester (dicarboxylic_diester "
        "/ polyol_polyester / independent) -> ester. LIFT from composer.py:846-938 "
        "per CONTEXT D-28 + ADR-19-02 §3.1 Option A."
    ),
    side_effect_inventory=(),
)


# --- a phase Plan-03-02: tier_a_ring composite (a phase Plan-06
# substrate; UNCHANGED handler body). Per internal notes + -02
# Option A: encodes the Tier-A pool-compete cascade
#     (composer.py:1006-1322, ~316 LOC) as a SINGLE composite handler
# so the dispatch_inner first-match-wins interface (a phase
# internal notes / a phase amendment) stays untouched.
#
# Priority 4500 places tier_a_ring between sulfoxide / sulfone
# / thioether / phosphine_oxide / phosphate_ester /
# phosphine / phosphinic_acid / ring_assembly / polycyclic
# / partial_sat / simple_molecule (which fire BEFORE Tier-A
# in the legacy inline cascade order) AND before ring_nitrile /
# amide / amine (which fire AFTER Tier-A as the post-cascade
# fall-through tier). Priority 4500 is per RESEARCH Risk E priority
# race analysis.
#
# Internal cascade order (see handlers/tier_a_ring.py for full body):
# 1. complex_ring detection + assembly
# 2. polycyclic fallback when complex_ring rejected
# 3. partial_sat fallback when complex_ring rejected
# 4. heterocycle + lactone safety net
# 5. benzene
# 6. a phase chain push-to-pool
# 7. select_best_candidate selector + handler-level stereo injection
from .handlers.tier_a_ring import (  # noqa: E402
    _is_tier_a_ring,
    name_tier_a_ring,
)

_register_inner(
    handler_id="tier_a_ring",
    priority=4500,
    predicate=_is_tier_a_ring,
    handler=name_tier_a_ring,
    iupac_section="P-44.1",
    description=(
        "Tier-A ring composite (complex_ring + benzene + heterocycle + "
        "partial_sat + chain-push + select_best_candidate cascade per "
        "Phase 160 D-28). LIFT from composer.py:1006-1322 per CONTEXT "
        "D-06 + ADR-19-02 §3.2 Option A. Substrate from Phase 160 "
        "Plan-06 (handler file UNCHANGED in Phase 160.1)."
    ),
    side_effect_inventory=(),
)


# --- a phase Plan-02-03: general_acyclic catch-all (DECOMP-01 closure).
# Per internal notes + -02 + -04 first-match-AND-succeeds-wins.
#     Predicate _is_general_acyclic returns True for the chain-fallback
# section's effective domain (per.2-06 CASE B refinement: defers
#     to inline amide/amine cascade branches in composer.py:917-931 since
#     handler-side _is_amide/_is_amine predicates are stricter than the
#     inline guards). Priority 99999 fires LAST so all specialized handlers
# get first chance. Closes the general_acyclic deferral from a phase
# Plan-03 SUMMARY + brings INNER_DISPATCH_TABLE to 33 entries.
from .handlers.general_acyclic import (  # noqa: E402
    _is_general_acyclic,
    name_general_acyclic,
)

_register_inner(
    handler_id="general_acyclic",
    priority=99999,
    predicate=_is_general_acyclic,
    handler=name_general_acyclic,
    iupac_section="P-14 + P-23 + P-44",
    description=(
        "General catch-all chain/ring fallback (DECOMP-01 closure; Phase 160.2). "
        "Verbatim lift of composer.py:951-1055 chain-fallback section. Catch-all "
        "predicate per CONTEXT D-08 + AP-160.2-06 CASE B refinement (defers to "
        "inline amide/amine cascade branches that the handler-side _is_amide / "
        "_is_amine predicates reject); priority 99999 ensures specialized handlers "
        "fire first. NamingResult.tree=None per Phase 160 CONTEXT D-05 first-wave "
        "policy."
    ),
    side_effect_inventory=(),
)


# --- a phase Plan-02-03: lock the inner dispatch table per a phase
# internal notes + fix (160.1-REVIEW). Eager freeze eliminates the
#     lazy-init race in _SORTED_ENTRIES_CACHE (lines 304-308). All 33 entries
# have now been registered: 32 from a phase + 160.1 + 1 from a phase
# (general_acyclic). Per.2-04 the freeze MUST land in the
#     SAME commit as the last _register_inner call.
freeze_inner_table()

# Eagerly populate the sorted cache to close entirely (no lazy-init race):
_SORTED_ENTRIES_CACHE = tuple(
    sorted(INNER_DISPATCH_TABLE.values(), key=lambda e: e.priority)
)


__all__ = [
    "InnerDispatchEntry",
    "InnerDispatchResult",
    "INNER_DISPATCH_TABLE",
    "_register_inner",
    "freeze_inner_table",
    "dispatch_inner",
    "get_inner_dispatch_stats",
    "reset_inner_dispatch_stats",
]
