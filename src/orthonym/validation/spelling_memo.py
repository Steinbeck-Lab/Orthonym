"""A process-wide memo of the PIN spelling checks (``pin_spelling._run``; perf lane 2026-12-08, lever L3).

The checks are a function of the molecule, the name and the registered checks only: they import the standard
library, RDKit and their own package (``tests/unit/validation/test_pin_spelling_interface.py``) and read no context
variable. The key is therefore the molecule with every property (``ToBinary(AllProps)``), the name and the registry
(rule ids and check functions, which tests swap). Two side effects of a run land on the caller's molecule: the SMILES
writer's ``_smilesAtomOutputOrder`` / ``_smilesBondOutputOrder``, which later code reads (``assembly/fragment_key``);
a hit sets them as the run left them. A run that changes anything else on the molecule (ring info a check initialises,
say) is not stored, so a hit leaves the molecule as a run would. A hit also skips the repeat log warning of a check that
raises.

``ORTHONYM_MEMO=off`` runs every check; ``verify`` runs them on every hit too and raises
:class:`SpellingMemoMismatchError` when the outcome list or the molecule after the run (:func:`_state`) differs. Bounded by entries and by key size; ``assembly.memo.clear_process_cache`` empties it."""
from __future__ import annotations

import os
from collections import OrderedDict

from rdkit import Chem

from . import pin_spelling

_MODE = os.environ.get("ORTHONYM_MEMO", "on").strip().lower()
_MAX_ENTRIES = 2048
_MAX_KEY_BYTES = 32768
_ORDER_PROPS = ("_smilesAtomOutputOrder", "_smilesBondOutputOrder")
_memo: "OrderedDict[tuple, tuple]" = OrderedDict()


class SpellingMemoMismatchError(AssertionError):
    """Verify mode: a stored outcome, or the molecule a hit leaves, differs from a fresh run."""


def _after(mol) -> tuple:
    return tuple(mol.GetProp(p) if mol.HasProp(p) else None for p in _ORDER_PROPS)


def _state(mol) -> tuple:
    """What a reader sees of ``mol`` after a run: every property and the two output orders as text. A run leaves the
    orders as unsigned-int vectors and a hit sets them as text (``GetProp`` gives the same text; every reader that takes
    them as a list writes the SMILES again just before), so the comparison leaves their stored type out."""
    copy = Chem.Mol(mol)
    orders = tuple(copy.GetProp(p) if copy.HasProp(p) else None for p in _ORDER_PROPS)
    for prop in _ORDER_PROPS:
        if copy.HasProp(prop):
            copy.ClearProp(prop)
    return copy.ToBinary(Chem.PropertyPickleOptions.AllProps), orders


def _replay(mol, props) -> None:
    for prop, value in zip(_ORDER_PROPS, props):
        if value is not None:
            mol.SetProp(prop, value, computed=True)


def memo(mol, name, registry, compute):
    if _MODE == "off" or isinstance(mol, Chem.RWMol):
        return compute()
    try:
        binary = mol.ToBinary(Chem.PropertyPickleOptions.AllProps)
    except Exception:  # noqa: BLE001 - a molecule that cannot be keyed is checked afresh
        return compute()
    if len(binary) > _MAX_KEY_BYTES:
        return compute()
    key = (binary, name, tuple((rule, tuple(fns)) for rule, fns in registry.items()))
    entry = _memo.get(key)
    if entry is not None:
        out, props = entry
        if _MODE == "verify":
            fresh = compute()
            replayed = Chem.Mol(binary)
            _replay(replayed, props)
            if tuple(fresh) != out or _state(replayed) != _state(mol):
                raise SpellingMemoMismatchError(name)
        _replay(mol, props)
        try:
            _memo.move_to_end(key)
        except KeyError:
            pass
        return list(out)
    before = _state(mol)[0]
    out = compute()
    if _state(mol)[0] != before:
        return out      # the run changed the molecule beyond the output orders (ring info, say): a hit could not replay it
    _memo[key] = (tuple(out), _after(mol))
    while len(_memo) > _MAX_ENTRIES:
        try:
            _memo.popitem(last=False)
        except KeyError:
            break
    return out


def clear() -> None:
    _memo.clear()


pin_spelling._run_memo = memo
