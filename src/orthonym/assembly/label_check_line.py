"""The work line of the PIN-label checks (item 5 speed; user decision 2026-12-19).

On a wider tier two checks spend PIN-tier namings on a name the main naming has already built: the strict twin
(``namer.Orthonym._tier_row_and_pin_form``: a pin_verified name keeps its label only when the strict path builds the
same name; the twin only lowers) and PIN-first (``assembly.pin_first.pin_tier_checked``: the PIN tier's pin_verified
row replaces the wider row). On the heaviest molecules they cost about a fifth of the time and decide no label: every
pin_verified row of the measurement reached its first check after at most 56 ``Orthonym._classify`` calls, while the
slow rows reach it after hundreds and none of them ends pin_verified.

So when a top-level naming has made more than :data:`LABEL_CHECK_WORK_LINE` classify calls by its first check, both
checks are skipped for the whole naming: the twin's skip is its own outcome for a name it does not confirm
(pin_unverified, or systematic_verified for a zwitterion drawing named as the neutral compound), PIN-first's skip keeps
the wider row. A skip never makes a PIN label; it can only leave one unconfirmed.

The count is a work count, not a clock: the same input in the same state gives the same answer. It lives in a module
``threading.local`` rather than a ContextVar (the isotope skeleton memo keys on context variables, and fresh frames
run in an empty context), it opens at the outermost entry method of a naming, and the decision is taken once, at the
first check, so every later check of the naming (book-retry rungs, metal and halogen drawings) agrees with it.
"""
import functools
import logging
import threading

#: ``Orthonym._classify`` calls of one top-level naming above which its PIN-label checks are skipped. Measured on lons2
#: (main 2895270eaa, best-effort): every pin_verified row of 7,754 (all best-effort pin_verified rows of the A/B sets
#: and 2,509 PubChem rows of 60 or more heavy atoms) at most 56 at its first check; 14 of the 97 rows of the time-out
#: sample that still took 35 s or more fall under 35 s with the checks skipped.
LABEL_CHECK_WORK_LINE = 120

#: the public naming calls that open a naming
_ENTRY_METHODS = ("name", "name_tiered", "name_with_confidence", "name_with_tree")

logger = logging.getLogger(__name__)
_state = threading.local()


def work_scope(fn):
    """Wrap an entry method: the outermost call opens a fresh count and decision, a nested call only runs."""
    @functools.wraps(fn)
    def _wrapper(*args, **kwargs):
        depth = getattr(_state, "depth", 0)
        if not depth:
            _state.count, _state.skip = 0, None
        _state.depth = depth + 1
        try:
            return fn(*args, **kwargs)
        finally:
            _state.depth = depth
    return _wrapper


def counted(fn):
    """Wrap the counted unit of work (``Orthonym._classify``): one count per call inside an open naming."""
    @functools.wraps(fn)
    def _wrapper(*args, **kwargs):
        if getattr(_state, "depth", 0):
            _state.count += 1
        return fn(*args, **kwargs)
    return _wrapper


def label_checks_skipped() -> bool:
    """True when the PIN-label checks of the open naming are skipped; decided at the first call of the naming. Outside
    a naming (a producer called directly) False: the checks run as before."""
    if not getattr(_state, "depth", 0):
        return False
    if _state.skip is None:
        _state.skip = _state.count > LABEL_CHECK_WORK_LINE
        if _state.skip:
            logger.info("PIN-label checks skipped: %d classify calls before the first check (line %d)",
                        _state.count, LABEL_CHECK_WORK_LINE)
    return _state.skip


def install(cls) -> None:
    """Wrap the entry methods of ``cls`` (the Orthonym class) outermost and count its ``_classify`` calls, once
    (orthonym/__init__.py)."""
    if getattr(cls._classify, "_label_check_counted", False):
        return
    for method in _ENTRY_METHODS:
        wrapped = work_scope(getattr(cls, method))
        setattr(cls, method, wrapped)
    counted_classify = counted(cls._classify)
    counted_classify._label_check_counted = True
    cls._classify = counted_classify
