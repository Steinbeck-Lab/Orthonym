"""Scoped-per-call memoization infrastructure (M1, Levers C1 + E).

A byte-identity-preserving cache whose lifetime is exactly ONE top-level naming
call. The engine re-names the same substituent fragments many times inside one
molecule -- the dispatch cascade, the ``_retry_cascade_on_gate_rejection``
re-entries and the recursive Tier-4 cascade all re-derive the same fragment
prefixes -- so a per-call cache removes that redundant work without changing any
emitted name. See `internal notes` Part 2.

Design invariants (each is load-bearing for the 0-wrong / byte-identity contract):

* **Scope is per top-level call.** A ``contextvars.ContextVar`` holds the cache
  dict; it is created at the outermost naming entry and torn down on exit, so
  cross-molecule staleness, tier drift and env-flag changes are structurally
  impossible and memory stays bounded.
* **Fail-open, never fail-wrong.** With no active scope (or ``ORTHONYM_MEMO=off``)
  every call recomputes. A cache MISS can never corrupt output; only a false HIT
  could, and that is exactly what a COMPLETE key and ``verify`` mode prevent.
* **``verify`` mode is the continuous completeness check.** It always recomputes
  and raises :class:`MemoMismatch` the instant a stored value disagrees with a
  fresh one for the same key -- turning an incomplete key into a loud failure
  rather than a silent wrong name.

Dependency-light on purpose (``contextvars`` + ``os`` and the provenance context variables).
"""
import contextlib
import contextvars
import os
import threading
from collections import OrderedDict

from ..metrics.provenance import built_without_record as _pv_built_without_record
from ..metrics.provenance import in_sort_key as _pv_in_sort_key
from ..metrics.provenance import note_sort_key_promotion as _pv_note
from ..metrics.provenance import sort_key_promotions as _pv_promotions
from ..metrics.provenance import wider_tier_ctx
from ..var_scope import var_scope
from ..rules.isotope_alternative import alternative_skeleton_active
from .locant_omission import isotopic_scope_reason, retained_c2_unit_has_isotope_label, unnumbered_label_scope_active

#: verify-mode mismatch log (process-global, across scopes). A ``MemoMismatch`` is
#: RAISED as a loud failure, but the recursive naming cascade wraps the hot loops in
#: broad ``except Exception`` and CATCHES it (degrading to a von-Baeyer name), so the
#: raise alone is invisible from a full-engine ``verify`` run -- "0 MemoMismatch
#: exceptions" is NOT "0 incomplete-key events" (a review P3 Crit-2). This list is
#: appended BEFORE the raise, so a validation harness can COUNT incomplete-key events
#: over a whole corpus even when every raise is swallowed. Read/reset via the helpers.
_VERIFY_MISMATCHES = []


def verify_mismatch_count():
    """Number of verify-mode same-key-different-result events since the last reset."""
    return len(_VERIFY_MISMATCHES)


def reset_verify_mismatches():
    """Clear the verify-mode mismatch log (call before a validation corpus run)."""
    _VERIFY_MISMATCHES.clear()

# Read the mode ONCE at import. The A/B / gate harnesses set ORTHONYM_MEMO in the
# subprocess environment before the engine imports, so an import-time read is
# correct for them. Unit tests that must exercise all three modes in one process
# override the module global ``_MODE`` directly (the functions below read the
# global on every call, so a monkeypatch takes effect immediately).
_MODE = os.environ.get("ORTHONYM_MEMO", "on").strip().lower()
if _MODE not in ("on", "off", "verify"):
    _MODE = "on"

# The per-call cache dict, keyed by ``(namespace, key)``. ``None`` means "no scope
# is open" -> fail-open (recompute, never cache).
_cache_var = contextvars.ContextVar("orthonym_memo_cache", default=None)

#: True while the default (PIN) tier re-names a molecule it could not name, with the
#: best-effort ring-substituent producers admitted under the PIN-vocabulary guard
#: (``rules.pin_vocabulary.promote_at_pin_tier``; ``Orthonym.name``). Values computed
#: in that re-run can differ from the first run's for the same key, so every cache
#: below keys them apart: neither run is ever served the other's value, and the first
#: run stays byte-identical to the engine without the re-run.
pin_promotion_var = contextvars.ContextVar("orthonym_pin_promotion", default=False)


#: Namespaces whose value is a pure function of the key -- a structure analysis or an
#: OPSIN parse that runs no naming producer, so no site whose behaviour the promotion
#: re-run changes (``rules.pin_vocabulary.promotion_site_probe``). The re-run reuses
#: the first run's entries for them instead of recomputing (branch review fixes: the
#: C-substituted sugar enumeration was 2.1 of the 2.8 s re-run of a dev2000 cardiac
#: glycoside). ``fg_detect``, ``sugar_c_substituted`` and ``opsin_extended_smiles``
#: are the process-wide pure namespaces (``pure_cache_or_compute``);
#: ``polycyclic.main_ring_struct`` is the von Baeyer main-ring analysis of a ring
#: system. ``ORTHONYM_MEMO=verify`` recomputes them in the re-run and compares.
_PROMOTION_INDEPENDENT = frozenset({
    "fg_detect", "sugar_c_substituted", "opsin_extended_smiles",
    "polycyclic.main_ring_struct",
    # four process-wide pure namespaces keyed by SMILES strings alone: an InChIKey,
    # two identity verdicts and an offer match
    "self_consistency_full_key", "full_inchikey_offer_match",
    "protonation_site_verdict", "radical_identity_verdict",
})


#: True while an isotope-labelled molecule's skeleton is named with its identical
#: N- and C-prefixes cited apart (``composition_primitives.
#: identical_prefixes_cited_apart``). Its values differ from the grouped run's for
#: the same key, so the caches below key them apart, as for the promotion re-run.
prefixes_apart_var = contextvars.ContextVar("orthonym_prefixes_apart", default=False)


#: Roadmap N5: True (the default) while the writers spell the Blue Book's forms
#: (``assembly.book_prefixes.book_forms_enabled``); ``book_prefixes.mechanical_forms()``
#: sets it False for a run that wants the spellings before N5. Some of those runs share
#: one memo scope with the book spellings (the terminal-fragment writer's mechanical
#: pre-pass, the assembly tier's von Baeyer gate), and their values differ for the same
#: key, so the caches below key them apart, as for the promotion re-run.
book_forms_var = contextvars.ContextVar("orthonym_book_forms", default=True)

#: The kinds of book spelling kept inside ``book_prefixes.mechanical_forms(keep_forms=...)``:
#: every writer gives its mechanical spelling except those of the kept kinds ('ring': the
#: single-ring names of ``rules.monocycle_forms``). A middle rung of the retry that follows a
#: book-spelled name no round trip confirmed: one failing spelling must not take the kept
#: kinds with it.
kept_forms_var = contextvars.ContextVar("orthonym_kept_forms", default=frozenset())


#: The kinds of book spelling switched OFF inside ``book_prefixes.book_forms_minus(kinds)``: every
#: writer gives its book spelling except those of the dropped kinds ('chain': the N/O group
#: prefixes and 'cyano'). The rung that follows a book-spelled name no round trip confirmed when
#: the failing spelling is one kind: the other book spellings stay.
dropped_forms_var = contextvars.ContextVar("orthonym_dropped_forms", default=frozenset())


#: True while a neutral amine is named for the cation its caller makes of it by a hydron on the nitrogen
#: (``locant_omission.suffix_nitrogen_gains_hydron``): the locant of a group on a one-carbon parent is
#: decided as if the nitrogen held that hydrogen, so a value computed in that scope differs from the plain
#: one for the same key and the caches below key them apart, as for the promotion re-run.
suffix_nitrogen_hydron_var = contextvars.ContextVar("orthonym_suffix_nitrogen_hydron", default=False)

#: True while the neutral ring of a ring ion or radical is named for its cumulative suffix
#: (``rules.ion_locants.name_neutral_ring_for_ion``): the ring P, As and Sb heterone producer stays silent there, so the
#: suffix is added to the ring name with the heterone cited as 'oxo' (an acyl-type centre has no suffix form to build on,
#: the Blue Book). A value computed in that scope differs from the plain one for the same key.
ion_parent_var = contextvars.ContextVar("orthonym_ion_parent", default=False)


_VB = []


def _cage_ceiling_scopes():
    """``(pin ceilings only, lifted ceilings)`` of the running call (``rules.vonbaeyer_universal``; imported on the first
    call, as that module imports the naming machinery)."""
    if not _VB:
        from ..rules import vonbaeyer_universal
        _VB.append(vonbaeyer_universal)
    return _VB[0].pin_ceilings_only(), _VB[0].lifted_ceilings_active()


def _ck(namespace, key):
    """The cache key for ``(namespace, key)`` in the current run (see above)."""
    if namespace in _PROMOTION_INDEPENDENT:
        return (namespace, key)
    tag = () if book_forms_var.get() else (
        ("mechanical-forms",) + tuple(sorted(kept_forms_var.get())))
    if dropped_forms_var.get():
        tag = tag + ("minus",) + tuple(sorted(dropped_forms_var.get()))
    if suffix_nitrogen_hydron_var.get():
        tag = tag + ("suffix-n-hydron",)
    if ion_parent_var.get():
        tag = tag + ("ion-parent",)
    from ..rules.ring_pnictogen_heterone import heterone_as_prefix_active
    if heterone_as_prefix_active():
        tag = tag + ("heterone-as-prefix",)  # the parent of an amine oxide keeps a ring P/As heterone as 'oxo'
    if wider_tier_ctx.get():
        tag = tag + ("wider-tier",)       # the PIN spellings are off in a wider-tier call
    from .two_readings import relaxed_active
    if relaxed_active():
        tag = tag + ("relaxed-n-group",)  # an imidic acid's N-substituent read with its own groups (assembly.two_readings)
    from ..rules.adducts import in_component_adduct_scope
    if in_component_adduct_scope():
        tag = tag + ("component-adduct",)  # a tin or lead radical piece takes its radical name in that scope
    if retained_c2_unit_has_isotope_label():
        # the retained two-carbon parents cite their substituent locants while an isotope label sits on
        # the parent (``composition_primitives.retained_acetic_from_prefixes``), so a value computed in
        # that scope differs from the plain one for the same key; the isotope path renames the skeleton
        # in that scope inside the call that named it without
        tag = tag + ("retained-c2-label",)
    if unnumbered_label_scope_active():
        # the producers of retained names spell the systematic name where a label sits on a position the
        # retained name does not number (``locant_omission.label_on_unnumbered_position``); the isotope path
        # renames the skeleton in that scope inside the call that named it without
        tag = tag + ("systematic-unnumbered",)
    reason = isotopic_scope_reason()
    if reason is not None:
        # the skeleton of a labelled molecule is named with its labels stripped inside this scope (``rules.isotopes``),
        # where a producer may refuse or spell otherwise; a value computed there is not the plain one (lead 2026-11-24:
        # a 'substituent' sentinel stored there was served to the plain naming of the same prefix)
        tag = tag + ("isotopic:" + reason,)
    pin_only, lifted = _cage_ceiling_scopes()
    if pin_only:
        tag = tag + ("pin-ceilings",)      # every cage analysis takes the PIN ceilings (``vonbaeyer_universal``)
    if lifted:
        tag = tag + ("lifted-ceilings",)   # the late best-effort offer's larger ring-system ceilings
    if alternative_skeleton_active():
        # the series, senior-hub and multiplied-anion ester producers make no offer in that scope
        # (``rules.isotope_alternative``); the namer renames a labelled skeleton in it inside the call that named it without
        tag = tag + ("isotope-alternative",)
    if prefixes_apart_var.get():
        if pin_promotion_var.get():
            return (namespace, key, "pin-promotion", "prefixes-apart") + tag
        return (namespace, key, "prefixes-apart") + tag
    if pin_promotion_var.get():
        return (namespace, key, "pin-promotion") + tag
    return (namespace, key) + tag


def has(namespace, key) -> bool:
    """True when the open scope holds a value for ``(namespace, key)``."""
    cache = _cache_var.get()
    return cache is not None and _ck(namespace, key) in cache


def run_context_key():
    """The run context a value is computed in (the components of every cache key above, without a namespace or key):
    two values computed under different contexts are not interchangeable."""
    return _ck("run-context", None)


class MemoMismatch(Exception):
    """Raised in ``verify`` mode when a cached result disagrees with a fresh
    recompute for the same key -- i.e. the cache key is INCOMPLETE and a hit
    would have shipped a wrong name. Carries the offending namespace/key and both
    values so the missing key component can be identified."""

    def __init__(self, namespace, key, stored, fresh):
        self.namespace = namespace
        self.key = key
        self.stored = stored
        self.fresh = fresh
        super().__init__(
            f"MEMO VERIFY MISMATCH in namespace {namespace!r}: a cached result "
            f"differs from a fresh recompute for the SAME key -- the key is "
            f"incomplete and a cache hit would ship a wrong name.\n"
            f"  key={key!r}\n  stored={stored!r}\n  fresh={fresh!r}"
        )


def push_scope():
    """Open a memo scope for this (and nested) calls, unless one is already open.

    Returns a ContextVar token when THIS call created the scope (the caller owns
    teardown and must pass the token to :func:`pop_scope`), or ``None`` when a
    scope already existed (a nested re-entry -- it shares the outer cache and must
    NOT reset it).

    A scope opened inside :func:`seeded_scopes` starts with the entries it was given (see there), and
    one opened inside :func:`recording_scopes` is handed to the recorder.
    """
    if _cache_var.get() is not None:
        return None
    scope = {}
    seed = _seed_var.get()
    if seed:
        scope.update(seed)
        scope[_SIDE_KEY] = dict(seed.get(_SIDE_KEY, ()))
    for recorder in _recorders_var.get():
        recorder.append(scope)
    return _cache_var.set(scope)


def pop_scope(token):
    """Tear down the scope created by the matching :func:`push_scope`. A ``None``
    token (nested re-entry) is a no-op, so only the outermost frame tears down."""
    if token is not None:
        _cache_var.reset(token)


def fresh_scope():
    """An EMPTY copy of the open scope for a computation whose ambient declarations differ from the
    enclosing one's (a scope's caches are keyed on the assumption that they stay what they were when it
    opened: ``locant_omission.isotopic_naming_scope``). Returns a token for :func:`pop_sandbox`; with no
    scope open nothing changes (no caching, as before)."""
    return _cache_var.set({} if _cache_var.get() is not None else None)


# Entries one naming of a molecule hands to the next naming of the same molecule (the junior-parent
# namings of ``spelling_offer``). Each naming keeps a memo scope of its own (nothing a naming computes in
# its own context reaches another); only the entries of the namespaces below are given on, those whose
# value is a pure function of the key: the name of a nested ``name_compound`` call and of a lipid acid
# fragment, each keyed by the SMILES and the ambient state it ran in, whatever the molecule above asked.
_SHAREABLE_NAMESPACES = frozenset({"name_compound_nested", "lipids_fragment_name"})

#: the entries a scope opened here starts with (``seeded_scopes``)
_seed_var = contextvars.ContextVar("orthonym_memo_seed", default=None)
#: the lists that receive every scope opened here (``recording_scopes``), outermost first
_recorders_var = contextvars.ContextVar("orthonym_memo_recorders", default=())


@contextlib.contextmanager
def recording_scopes():
    """Collect every top-level memo scope (see :func:`push_scope`) opened in the body, in the order
    opened, in the list it yields. The scopes stay readable after their naming has ended."""
    recorded = []
    token = _recorders_var.set(_recorders_var.get() + (recorded,))
    try:
        yield recorded
    finally:
        _recorders_var.reset(token)


def shareable_entries(scopes, into=None) -> dict:
    """The entries of ``scopes`` that another naming of the molecule may start with (see
    ``_SHAREABLE_NAMESPACES``), added to ``into``: the stored values, and for each the side record the
    nested-call memo replays on a hit (``side_put``)."""
    out = {_SIDE_KEY: {}} if into is None else into
    side = out.setdefault(_SIDE_KEY, {})
    for scope in scopes:
        for key, value in scope.items():
            if isinstance(key, tuple) and key and key[0] in _SHAREABLE_NAMESPACES:
                if (_MARK_KEY, key) in scope:
                    continue            # built inside a sort key without its records (``cache_or_compute``)
                out[key] = value
            elif (isinstance(key, tuple) and len(key) == 2 and key[0] == _ABSTENTION_KEY
                  and isinstance(key[1], tuple) and key[1] and key[1][0] in _SHAREABLE_NAMESPACES
                  and (_MARK_KEY, key[1]) not in scope):
                out[key] = value        # the abstention record a hit on that entry replays
        side.update({k: v for k, v in scope.get(_SIDE_KEY, {}).items()
                     if k[0] in _SHAREABLE_NAMESPACES and (_MARK_KEY, k) not in scope})
    return out


def scope_entries(scopes) -> dict:
    """Every entry of ``scopes`` and its side record, for the offers of the default tier
    (``default_tier_offer``): they name the same molecule again after its naming left it without a name,
    with the breadth flags of their own engines, and every key carries what its value depends on (the
    breadth flags where a value depends on them; ``ORTHONYM_MEMO=verify`` with one scope around the
    naming and its offers: 3 of 360 panel rows mismatch, all of them rows that ran out of time, whose
    values depend on the budget left)."""
    out = {_SIDE_KEY: {}}
    for scope in scopes:
        out.update((k, v) for k, v in scope.items() if k != _SIDE_KEY)
        out[_SIDE_KEY].update(scope.get(_SIDE_KEY, {}))
    return out


def seeded_scopes(entries):
    """Every top-level memo scope opened in the body starts with a copy of ``entries``
    (:func:`shareable_entries`)."""
    return var_scope(_seed_var, entries)


def push_sandbox(shared=None):
    """Open a throwaway COPY of the current scope for a speculative computation.

    Reads still hit what the enclosing scope already holds; writes land in the
    copy and are discarded by :func:`pop_sandbox`, so the enclosing naming can
    never be served a value the speculation computed in its own context. With no
    scope open, nothing changes (no caching, as before). Always returns a token
    for :func:`pop_sandbox`.

    ``shared`` is the copy an earlier speculation of the same family opened
    (:func:`current_scope` reads it back after the first push): the new one reads
    and writes that copy, so speculations that ask for the same entries compute
    them once. The caller decides which speculations are one family.
    """
    if shared is not None:
        return _cache_var.set(shared)
    cur = _cache_var.get()
    return _cache_var.set(dict(cur) if cur is not None else None)


def current_scope():
    """The dict of the open memo scope (the sandbox of a speculation inside one), or None when no scope is open."""
    return _cache_var.get()


def pop_sandbox(token):
    """Discard the sandbox opened by the matching :func:`push_sandbox`."""
    _cache_var.reset(token)


# Scope-bound SIDE store (a performance pass a lever verify-honesty). The nested replay-memo
# needs to keep per-key metadata (the provenance vars a call touched + the budget
# units it charged) that is internal notes-RELATIVE, so it must NOT go through
# ``cache_or_compute`` (``verify`` mode would recompute and flag it as a mismatch
# even though the emitted NAME is identical). It lives here instead: a plain dict
# kept inside the scope cache under a reserved non-tuple key, so it is torn down
# with the scope and is never compared by ``verify`` (which only ever inspects the
# ``(namespace, key)`` tuple keys it was called with). Absent a scope, there is no
# side store and no cache hit ever occurs, so a replay is never needed.
_SIDE_KEY = "__nested_memo_side__"


def side_get(namespace, key):
    """Return the scope-bound side value for ``(namespace, key)``, or ``None``."""
    cache = _cache_var.get()
    if cache is None:
        return None
    side = cache.get(_SIDE_KEY)
    return None if side is None else side.get(_ck(namespace, key))


def side_put(namespace, key, value) -> None:
    """Store a scope-bound side value for ``(namespace, key)`` (no verify compare).
    A no-op with no active scope (fail-open: no scope -> no hit -> no replay)."""
    cache = _cache_var.get()
    if cache is None:
        return
    side = cache.get(_SIDE_KEY)
    if side is None:
        side = {}
        cache[_SIDE_KEY] = side
    side[_ck(namespace, key)] = value


# ---------------------------------------------------------------------------
# Perf lever A8 (2026-09-13): process-wide cache for the PURE namespaces
# ---------------------------------------------------------------------------
# The scope cache above dies with each top-level ``name()`` call, so work that is a
# pure function of a STRUCTURE or a NAME is redone for every molecule. Measured over
# 300 fixed-seed molecules: of the values computed inside a scope, 34 % of
# ``fg_detect``, 32 % of ``sugar_c_substituted`` and 26 % of the in-process OPSIN
# parses had already been computed for an earlier molecule.
#
# ONLY namespaces whose key is complete may use this. ``name_substituent`` and
# ``fused_core`` are NOT promoted here. Their keys USED to carry no tier/breadth flags
# (2026-09-12 a lever finding, one ChEBI row flipped pin_unverified -> pin_verified);
# a performance pass a lever added ``general_fallback`` / ``allow_aromatic_general`` /
# ``full_coverage`` (and ``best_effort``) to both keys, so the completeness bar is now
# met — but promoting them to this cross-molecule cache is a separate, unmeasured
# optimization left for later; they stay scope-only for now.
# In ``verify`` mode nothing is served from here; the value is recomputed and compared
# exactly as in :func:`cache_or_compute`.
_PROCESS_MAX = int(os.environ.get("ORTHONYM_PROCESS_CACHE", "20000") or 0)
_process_cache: "OrderedDict[tuple, object]" = OrderedDict()


def process_cache_stats() -> dict:
    """``{"size", "maxsize", "hits", "misses"}`` for the process-wide pure cache."""
    return {"size": len(_process_cache), "maxsize": _PROCESS_MAX,
            "hits": _PROCESS_HITS[0], "misses": _PROCESS_MISSES[0]}


_PROCESS_HITS = [0]
_PROCESS_MISSES = [0]


def clear_process_cache() -> None:
    """Drop every process-wide entry (tests; a worker that changes engine flags), the spelling-check memo too."""
    from ..perception.molcache import clear_inchikey_memo
    from ..validation import spelling_memo
    spelling_memo.clear()
    clear_inchikey_memo()
    _process_cache.clear()
    _process_gate.clear()
    _PROCESS_HITS[0] = _PROCESS_MISSES[0] = 0


def pure_cache_or_compute(namespace, key, compute_fn):
    """Memoise a value that is a pure function of ``key`` for the LIFE OF THE PROCESS.

    Same contract as :func:`cache_or_compute` except that the entry outlives the naming
    scope. Bounded LRU (``ORTHONYM_PROCESS_CACHE`` entries, default 20,000; ``0``
    disables). ``ORTHONYM_MEMO=off``/``verify`` bypass it exactly as they bypass the
    scope cache. The caller guarantees the key determines the value.
    """
    from .two_readings import relaxed_active
    if _MODE != "on" or _PROCESS_MAX <= 0 or relaxed_active():
        # the relaxed reading (assembly.two_readings) keeps its values in its own naming's scope: none outlives it
        return cache_or_compute(namespace, key, compute_fn)
    ck = _ck(namespace, key)
    try:
        val = _process_cache[ck]
    except KeyError:
        pass
    except TypeError:  # unhashable key -> scope semantics
        return cache_or_compute(namespace, key, compute_fn)
    else:
        _process_cache.move_to_end(ck)
        _PROCESS_HITS[0] += 1
        if ck in _process_gate:
            note_nacyl_gate()
        return val
    mark = nacyl_gate_mark()
    promotions = _pv_promotions()
    val = cache_or_compute(namespace, key, compute_fn)
    _PROCESS_MISSES[0] += 1
    if _pv_built_without_record(promotions):
        return val                      # a sort key's value is kept only in its scope, marked (``cache_or_compute``)
    try:
        _process_cache[ck] = val
        if nacyl_gate_mark() != mark:
            _process_gate.add(ck)
        if len(_process_cache) > _PROCESS_MAX:
            _process_gate.discard(_process_cache.popitem(last=False)[0])
    except TypeError:
        pass
    return val


def cache_or_compute(namespace, key, compute_fn, compared=None):
    """Return the memoized value for ``(namespace, key)``, computing it via
    ``compute_fn`` on a miss.

    * ``ORTHONYM_MEMO=off`` OR no active scope -> always ``compute_fn()``
      (fail-open; never caches).
    * ``on`` -> return the cached value if present, else compute + store + return.
    * ``verify`` -> ALWAYS recompute; if a value is already stored for the key and
      differs, raise :class:`MemoMismatch`; then store + return the fresh value.
      ``compared`` (a function of a value) is the part of a value that must agree,
      for a value that also carries what its computation cost (the work units a
      hit replays: a recompute in a warmer scope costs less for the same answer).
    """
    if _MODE == "off":
        return compute_fn()
    cache = _cache_var.get()
    if cache is None:
        return compute_fn()
    ck = _ck(namespace, key)
    if _MODE == "verify":
        mark = nacyl_gate_mark()
        val = compute_fn()
        if nacyl_gate_mark() != mark:
            cache[(_GATE_KEY, ck)] = True
        _part = compared or (lambda v: v)
        if ck in cache and _part(cache[ck]) != _part(val):
            # Record BEFORE raising: the naming cascade swallows the exception, so
            # this counter is the only observable signal of an incomplete key over a
            # full-engine corpus run (a review P3 Crit-2).
            _VERIFY_MISMATCHES.append((namespace, key))
            raise MemoMismatch(namespace, key, cache[ck], val)
        cache[ck] = val
        return val
    # mode == "on"
    if _MARK_ANY in cache and (_MARK_KEY, ck) in cache:
        # built inside a sort key, where the records of its pieces were not written (``metrics.provenance._SORT_KEY``):
        # served there (counted, so what is built from it is marked too), computed again anywhere else
        if _pv_in_sort_key():
            _pv_note()
        else:
            for stale in (ck, (_MARK_KEY, ck), (_GATE_KEY, ck), (_ABSTENTION_KEY, ck)):
                cache.pop(stale, None)
    if ck in cache:
        # a value whose computation recorded an abstention replays that one record, so a decline served from the
        # memo reports the reason its computation found (one record per key: bounded)
        record = cache.get((_ABSTENTION_KEY, ck), _NO_RECORD)
        if record is not _NO_RECORD:
            from ..metrics.abstention import restore_abstention
            restore_abstention(record)
        if (_GATE_KEY, ck) in cache:
            note_nacyl_gate()
        return cache[ck]
    from ..metrics.abstention import peek_abstention
    before = peek_abstention()
    mark = nacyl_gate_mark()
    promotions = _pv_promotions()
    val = compute_fn()
    cache[ck] = val
    if _pv_built_without_record(promotions):
        cache[(_MARK_KEY, ck)] = cache[_MARK_ANY] = True
    if nacyl_gate_mark() != mark:
        cache[(_GATE_KEY, ck)] = True
    after = peek_abstention()
    if after is not before:
        cache[(_ABSTENTION_KEY, ck)] = after
    return val


_ABSTENTION_KEY = "__abstention__"
_NO_RECORD = object()
#: a value built inside a sort key of the promotion re-run whose pieces' records were not written
#: (``metrics.provenance._SORT_KEY``) is marked ``(_MARK_KEY, ck)``; ``_MARK_ANY`` says the scope holds one
_MARK_KEY = "__sort_key_value__"
_MARK_ANY = "__sort_key_values__"

#: The N-acyl float gate (``decomposition.engine.gate_nonsuffix_nacyl_float``) behaves differently inside the peptide handler's
#: refusal scope (``engine._NACYL_FLOAT_REFUSALS``) and outside it, so a value whose computation reached the gate
#: depends on the scope, and one that did not, does not. The gate counts every decision it makes
#: (:func:`note_nacyl_gate`); a memo entry whose computation moved the count is marked (``(_GATE_KEY, ck)``), and a hit
#: on a marked entry counts once more, so a computation that a hit stands for reads as having reached the gate. The
#: fragment cache shares a name across the scope only when its naming never reached the gate
#: (``fragment_naming.name_fragment_recursively``).
_GATE_KEY = "__nacyl_gate__"
_gate = threading.local()
_process_gate: set = set()


def note_nacyl_gate() -> None:
    """Count one decision of the N-acyl float gate (or a memo hit standing for a computation that made one)."""
    _gate.count = getattr(_gate, "count", 0) + 1


def nacyl_gate_mark() -> int:
    """The gate count of this thread: a computation reached the gate when the count moved across it."""
    return getattr(_gate, "count", 0)


from ..validation import spelling_memo as _spelling_memo  # noqa: E402,F401 - installs the spelling-check memo
