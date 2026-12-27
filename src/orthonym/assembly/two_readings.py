"""Two readings of an imidic acid whose N-substituent holds a heteroatom or a group of its own.

"Substitutive nomenclature, suffix mode" (the Blue Book): "Preferred names of imidic acids
are those derived from systematic substitutive preferred IUPAC names of carboxylic acids"; "SENIORITY ORDER FOR
CLASSES", Table 4.1, class 7a: the imidic acids rank with the acids, above the esters (class 9) and the
amides (class 11). So R-C(=N-R')-OH is named as the imidic acid with R' as an N-prefix, whatever R' holds
(``rules.n_substituted_acids``).

The perception of the group reads its N-substituent in one of two ways:

* the strict reading (the default): the N-substituent is a hydrocarbon group with no functional group of its own;
  any other group is read as an imine and an alcohol or thiol, as before;
* the relaxed reading: the N-substituent may hold heteroatoms and groups of its own, within the limits of
  ``rules.n_substituted_acids._relaxed_n_group_ok``.

Not every molecule the relaxed reading perceives has a producer that writes its name: where it has none, the
wider tiers write a name without the acid suffix, or none, and today's name is lost. So the relaxed reading is
opened only in a second reading, and kept only where it is better (:func:`install`): the strict reading stays the
name of every molecule the relaxed one does not improve.

The switch is a context variable, off by default: a naming that runs outside an opened relaxed reading (a frame
with an empty context, an entry the step does not cover, a nested naming of a strict reading) reads the group as
before.
"""
import contextvars
import functools
from contextlib import contextmanager

#: True inside an opened relaxed reading (see the module docstring)
RELAXED_N_GROUP: contextvars.ContextVar = contextvars.ContextVar("orthonym_relaxed_n_group", default=False)


def relaxed_active() -> bool:
    """True inside an opened relaxed reading."""
    return RELAXED_N_GROUP.get()


@contextmanager
def relaxed_reading():
    """Run the naming inside the block in the relaxed reading."""
    token = RELAXED_N_GROUP.set(True)
    try:
        yield
    finally:
        RELAXED_N_GROUP.reset(token)


_TRIGGER = None


def triggers(smiles) -> bool:
    """True when the input (as drawn: labels and charges kept) has a C(=N-C)X group, X = OH, SH, SeH, TeH, O-, S-,
    whose N-side holds an atom that is not carbon (an explicit isotopic hydrogen counts) or a non-aromatic multiple bond: a molecule whose group the
    relaxed reading may read otherwise than the strict one. A structural test, read on the outermost input only; a
    molecule it misses is named in the strict reading alone."""
    from rdkit import Chem
    global _TRIGGER
    if _TRIGGER is None:
        _TRIGGER = Chem.MolFromSmarts('[#6X3](=[NX2][#6])[OX2H1,SX2H1,SeX2H1,TeX2H1,OX1-,SX1-]')
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else smiles
    if mol is None:
        return False
    for match in mol.GetSubstructMatches(_TRIGGER):
        centre, n_idx = match[0], match[1]
        side, stack = set(), [nb.GetIdx() for nb in mol.GetAtomWithIdx(n_idx).GetNeighbors() if nb.GetIdx() != centre]
        while stack:
            idx = stack.pop()
            if idx in side or idx in (centre, n_idx):
                continue
            side.add(idx)
            stack.extend(nb.GetIdx() for nb in mol.GetAtomWithIdx(idx).GetNeighbors())
        if any(mol.GetAtomWithIdx(i).GetSymbol() != "C" for i in side):
            return True
        for bond in mol.GetBonds():
            if (bond.GetBeginAtomIdx() in side and bond.GetEndAtomIdx() in side and not bond.GetIsAromatic()
                    and bond.GetBondType() != Chem.BondType.SINGLE):
                return True
    return False


# ---------------------------------------------------------------------------------------------------------------
# The step (plan section 3): the strict reading first; the relaxed reading only where it is better.
# ---------------------------------------------------------------------------------------------------------------

#: classify calls of the strict wider naming above which the step keeps that naming's row: every gained or raised
#: row of the census made at most 38 there, the rows that a second and third naming made slow 65 to 109
STEP_LINE = 60

#: the breadth flags of a wider tier (``assembly.pin_first``)
_WIDER_FLAGS = ("_general_fallback", "_general_fallback_unverified", "_allow_aromatic_general", "_full_coverage")

#: tier order for "a higher tier" (an abstention below every name)
_RANK = {"pin_verified": 4, "pin_unverified": 3, "systematic_verified": 2, "best_effort": 1}

#: the outcomes of the step that take the relaxed reading's row
RELAXED_OUTCOMES = frozenset({"relaxed-pin", "pin-ask", "relaxed-up"})

#: the entry methods as the label-check line wraps them (``install`` keeps them here before wrapping)
_INNER: dict = {}


def _work_count() -> int:
    """The ``_classify`` calls of the last top-level naming (``label_check_line``)."""
    from . import label_check_line
    return getattr(label_check_line._state, "count", 0)


def _applies(namer, smiles) -> bool:
    """Whether the call opens the step: the outermost naming of a PIN-style engine (no naming open, no forced
    principal group or parent, no book retry, not inside a relaxed reading), names read back by OPSIN, and an input
    the trigger takes (:func:`triggers`)."""
    from ..namer import _BOOK_RETRY_OWNED
    from ..tiers import verification_active
    from . import label_check_line
    from .fragment_naming import name_scope_depth
    if (getattr(namer, "style", None) != "pin" or getattr(namer, "_principal_group_override", None) is not None
            or getattr(namer, "_forced_parent_rank", 0) or relaxed_active() or _BOOK_RETRY_OWNED.get()
            or name_scope_depth() > 0 or getattr(label_check_line._state, "depth", 0)):
        return False
    try:
        return verification_active() and triggers(smiles)
    except Exception:  # noqa: BLE001 - an input the trigger cannot read is named as before
        return False


def _later(call):
    """``call()``, a later reading of the step; None when it fails or runs out of an engine budget: the strict row in
    hand then stands. The caller's wall-clock limit (``wallclock.WallClockTimeout``) is not caught, and the package never
    catches it: a limit that fires in a later reading ends the call, and the strict row in hand is lost with it. The
    work lines of the step (``_line``, the heavy PIN naming) keep the later readings to the light molecules."""
    from .fragment_naming import OptionalNamingCapExceeded, PerfBudgetExceeded
    try:
        return call()
    except (Exception, PerfBudgetExceeded, OptionalNamingCapExceeded):  # noqa: BLE001 - see the docstring
        return None


def _tiered(namer, args, kwargs, relaxed: bool):
    """A top-level ``name_tiered`` of ``namer`` in the strict or the relaxed reading, and its work count."""
    fn = _INNER["name_tiered"]
    if relaxed:
        with relaxed_reading():
            row = fn(namer, *args, **kwargs)
    else:
        row = fn(namer, *args, **kwargs)
    return row, _work_count()


def _pin_twin(namer):
    """The PIN-tier engine of a wider ``namer`` (the strict twin ``pin_first`` uses, built once)."""
    twin = getattr(namer, "_pin_twin", None)
    if twin is None:
        from .default_tier_offer import default_tier_engine
        twin = namer._pin_twin = default_tier_engine(namer)
    return twin


def _pin_step(namer, args, kwargs, first: dict, count: int):
    """The PIN tier's choice, given its strict row ``first`` and that naming's work count ``count``: the strict row
    when it is pin_verified or the naming was heavy (``label_check_line.LABEL_CHECK_WORK_LINE``); else the relaxed
    row when it is pin_verified and its own string read back (``opsin == "verified"``, the test of
    ``pin_first._pin_tier_row``); else the strict row."""
    from .label_check_line import LABEL_CHECK_WORK_LINE
    if first.get("tier") == "pin_verified":
        return first, "strict-pin"
    if count > LABEL_CHECK_WORK_LINE:
        return first, "strict-heavy"
    found = _later(lambda: _tiered(namer, args, kwargs, True))
    if found is not None:
        row = found[0]
        if row.get("tier") == "pin_verified" and row.get("opsin") == "verified":
            return row, "relaxed-pin"
    return first, "strict"


def _wider_step(namer, args, kwargs, first: dict, count: int):
    """A wider tier's choice, given its strict row ``first`` and that naming's work count ``count``: the strict row
    when it is pin_verified or the naming passed :data:`STEP_LINE`; else the PIN tier's choice (:func:`_pin_step`, the
    same procedure as the PIN tier's own, so a PIN here is the PIN tier's PIN) when it took the relaxed reading; a
    heavy strict PIN naming ends the step; else the relaxed wider row when its tier is higher than the strict row's and
    below pin_verified (a PIN at a wider tier is only the PIN tier's: where the PIN tier's strict row is a PIN and the
    wider strict row is not, the step does not ask the relaxed PIN tier, and no relaxed wider row may stand in for it),
    else the strict row (today's name)."""
    from .label_check_line import LABEL_CHECK_WORK_LINE
    if first.get("tier") == "pin_verified":
        return first, "strict-pin", namer
    if count > STEP_LINE:
        return first, "strict-line", namer
    twin = _pin_twin(namer)
    strict_pin = _later(lambda: _tiered(twin, args, kwargs, False))
    if strict_pin is None:
        return first, "strict", namer
    if strict_pin[0].get("tier") != "pin_verified":
        if strict_pin[1] > LABEL_CHECK_WORK_LINE:
            return first, "strict-heavy-pin", namer
        row, how = _pin_step(twin, args, kwargs, strict_pin[0], strict_pin[1])
        if how == "relaxed-pin":
            return row, "pin-ask", twin
    found = _later(lambda: _tiered(namer, args, kwargs, True))
    if (found is not None and found[0].get("tier") != "pin_verified"
            and _RANK.get(found[0].get("tier"), 0) > _RANK.get(first.get("tier"), 0)):
        return found[0], "relaxed-up", namer
    return first, "strict", namer


def _choose(namer, args, kwargs, first: dict, count: int):
    """``(row, outcome, engine)``: the step's row for ``namer``, the outcome's name and the engine that named it."""
    if any(getattr(namer, flag, False) for flag in _WIDER_FLAGS):
        return _wider_step(namer, args, kwargs, first, count)
    row, how = _pin_step(namer, args, kwargs, first, count)
    return row, how, namer


def _result_name(method: str, result):
    """The name an entry method's result carries."""
    if method == "name":
        return result
    if method == "name_with_tree":
        return getattr(result, "name", None)
    return result.get("name") if isinstance(result, dict) else None


def _line(namer) -> int:
    """The work line above which the first (strict) naming of the step is the answer: :data:`STEP_LINE` at a wider
    tier, the label-check line at the PIN tier."""
    from .label_check_line import LABEL_CHECK_WORK_LINE
    return STEP_LINE if any(getattr(namer, flag, False) for flag in _WIDER_FLAGS) else LABEL_CHECK_WORK_LINE


def _last_state(namer) -> dict:
    """The namer's records of its last naming (``_last_selected_offer``, ``_last_dispatch_class``, ...)."""
    return {k: v for k, v in vars(namer).items() if k.startswith("_last_")}


def _restore_last_state(namer, state: dict) -> None:
    """Put back the records of the naming whose result the step returns: a later reading that the step did not take
    leaves none of its own."""
    for key in [k for k in vars(namer) if k.startswith("_last_") and k not in state]:
        delattr(namer, key)
    for key, value in state.items():
        setattr(namer, key, value)


def _step_scope(method: str, fn):
    """Wrap the entry method ``method`` (``fn``, the method as the label-check line wraps it) with the step. The
    method's own strict naming comes first and is the answer unless the step takes the relaxed reading, so a molecule
    the step does not improve is named as today; a heavy first naming (``_line``) ends the step there. ``name_tiered``
    chooses on its own rows; the other entry methods choose on tiered rows and then name in the chosen reading, whose
    result they return only when it carries the chosen row's name. A call that raises when it names nothing
    (``on_failure="raise"``, ``raise_on_limit=True``) raises only when the step keeps the strict reading."""
    @functools.wraps(fn)
    def _wrapper(self, *args, **kwargs):
        smiles = args[0] if args else kwargs.get("smiles")
        if not _applies(self, smiles):
            return fn(self, *args, **kwargs)
        from ..errors import OrthonymLimitError
        try:                                              # the strict reading: today's naming, at today's cost
            first, failure = fn(self, *args, **kwargs), None
        except OrthonymLimitError as exc:                 # a raising call (on_failure="raise", raise_on_limit=True)
            first, failure = None, exc
        count = _work_count()
        last = _last_state(self)
        if method == "name_tiered":
            if failure is not None:
                raise failure
            row, how, engine = _choose(self, args, kwargs, first, count)
        elif count > _line(self):
            wider = any(getattr(self, flag, False) for flag in _WIDER_FLAGS)
            row, how, engine = None, ("strict-line" if wider else "strict-heavy"), self
        else:
            try:
                strict_row, strict_count = _tiered(self, (smiles,), {}, False)
                row, how, engine = _choose(self, (smiles,), {}, strict_row, strict_count)
            except Exception:  # noqa: BLE001 - the method's strict result stands
                row, how, engine = None, "strict", self
        self._two_readings_outcome = how
        if how in RELAXED_OUTCOMES:
            if method == "name_tiered":
                return row

            def _relaxed_call():
                with relaxed_reading():
                    return _INNER[method](engine, *args, **kwargs)
            result = _later(_relaxed_call)
            if result is not None and _result_name(method, result) == row.get("name"):
                if method == "name_with_confidence" and isinstance(result, dict) and engine is not self:
                    result["tier"] = row.get("tier")      # the PIN tier's record, labelled as pin_first labels it
                return result
        _restore_last_state(self, last)
        if failure is not None:
            raise failure                                 # today's answer of a raising call that names nothing
        return first
    return _wrapper


def install(cls) -> None:
    """Wrap the entry methods of ``cls`` (the Orthonym class) with the step, outside the label-check line's wrappers
    (``orthonym/__init__.py`` calls it after ``label_check_line.install``), once."""
    from .label_check_line import _ENTRY_METHODS
    if _INNER:
        return
    for method in _ENTRY_METHODS:
        inner = getattr(cls, method)
        _INNER[method] = inner
        setattr(cls, method, _step_scope(method, inner))
