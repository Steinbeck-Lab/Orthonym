"""Per-naming-call cache of a molecule's atom and bond tuples (audit 2026-09-03, S2).

Why: ``for a in mol.GetAtoms()`` runs through RDKit's Python sequence wrapper
(``rdkit/Chem/__init__.py``: ``__iter__`` -> ``__getitem__`` -> ``_sizeCalc`` per
step). A 58-atom walk costs about 88 us that way, 53 us through
``GetAtomWithIdx`` and 14 us over a materialised tuple. The engine walks the
same input molecule hundreds of times per name -- every dispatch predicate
scans the atoms once -- so on a dev split this wrapper was 24% of engine CPU.

What ``atoms_of(mol)`` / ``bonds_of(mol)`` promise:

* **Same atoms, same order** as ``mol.GetAtoms()`` / ``mol.GetBonds()``. The
  tuple is built from ``GetAtomWithIdx(i)`` for ``i`` in index order, which is
  exactly the wrapper's iteration order.
* **Scope = one top-level naming call.** The tuple lives in the memo scope that
  ``assembly.memo`` opens around ``name()``; with no open scope nothing is cached
  and every call rebuilds. Cross-molecule staleness is structurally impossible.
* **Never a stale tuple.** Only immutable-by-convention ``Chem.Mol`` objects are
  cached; a ``Chem.RWMol`` (the only type on which atoms can be removed,
  replaced or added) is always rebuilt. The entry keeps a strong reference to
  the molecule, so ``id(mol)`` cannot be recycled by a new molecule while the
  entry exists, and a hit is also checked against the live atom/bond count.
* **Verify mode.** ``ORTHONYM_MOLCACHE=verify`` rebuilds on every hit and raises
  :class:`MolCacheMismatchError` if any cached atom's identity, element or charge
  differs from the live molecule -- the same continuous completeness check
  ``assembly.memo`` offers. ``ORTHONYM_MOLCACHE=off`` disables caching.

Atom and bond wrappers reference the live C++ objects, so property edits made
in place on a ``Chem.Mol`` (aromaticity, charges, isotopes) are visible through
the cached tuple exactly as through a fresh ``GetAtoms()``.
"""
from __future__ import annotations

import os
from typing import Tuple

import functools
from collections import OrderedDict

from rdkit import Chem
from rdkit.Chem import inchi as _inchi

from ..assembly.memo import _cache_var
from .quinoid_view import quinoid_kekule_view

_MODE = os.environ.get("ORTHONYM_MOLCACHE", "on").strip().lower()
if _MODE not in ("on", "off", "verify"):
    _MODE = "on"

_NS_ATOMS = "molcache.atoms"
_NS_BONDS = "molcache.bonds"
_NS_INCHIKEY = "molcache.inchikey"
_NS_NEIGHBORS = "molcache.neighbors"


class MolCacheMismatchError(AssertionError):
    """Verify mode: a cached atom/bond tuple no longer matches the live molecule."""


def _fresh_atoms(mol) -> Tuple[Chem.Atom, ...]:
    get = mol.GetAtomWithIdx
    return tuple(get(i) for i in range(mol.GetNumAtoms()))


def _fresh_bonds(mol) -> Tuple[Chem.Bond, ...]:
    get = mol.GetBondWithIdx
    return tuple(get(i) for i in range(mol.GetNumBonds()))


def _atom_sig(atoms):
    return [(a.GetIdx(), a.GetAtomicNum(), a.GetFormalCharge(), a.GetIsotope()) for a in atoms]


def _bond_sig(bonds):
    return [(b.GetIdx(), b.GetBeginAtomIdx(), b.GetEndAtomIdx(), int(b.GetBondType())) for b in bonds]


def _cached(mol, ns, fresh, count, sig):
    if _MODE == "off" or isinstance(mol, Chem.RWMol):
        return fresh(mol)
    cache = _cache_var.get()
    if cache is None:
        return fresh(mol)
    key = (ns, id(mol))
    entry = cache.get(key)
    if entry is not None and entry[0] is mol and len(entry[1]) == count(mol):
        if _MODE == "verify":
            live = fresh(mol)
            if sig(live) != sig(entry[1]):
                raise MolCacheMismatchError(ns, id(mol))
        return entry[1]
    value = fresh(mol)
    cache[key] = (mol, value)   # the strong ref to mol pins id(mol) for the scope
    return value


def atoms_of(mol) -> Tuple[Chem.Atom, ...]:
    """``tuple(mol.GetAtoms())`` in index order, cached per naming call."""
    return _cached(mol, _NS_ATOMS, _fresh_atoms, Chem.Mol.GetNumAtoms, _atom_sig)


def bonds_of(mol) -> Tuple[Chem.Bond, ...]:
    """``tuple(mol.GetBonds())`` in index order, cached per naming call."""
    return _cached(mol, _NS_BONDS, _fresh_bonds, Chem.Mol.GetNumBonds, _bond_sig)


def _fresh_neighbors(mol) -> Tuple[Tuple[int, ...], ...]:
    return tuple(tuple(n.GetIdx() for n in a.GetNeighbors()) for a in atoms_of(mol))


def neighbors_of(mol) -> Tuple[Tuple[int, ...], ...]:
    """``tuple(tuple(n.GetIdx() for n in atom.GetNeighbors()) for atom in mol.GetAtoms())``, cached per
    naming call: the neighbour atom indices of every atom, in the order ``GetNeighbors()`` gives them. A
    walk of a fragment through these tuples costs plain list steps, where the same walk through
    ``GetAtomWithIdx(i).GetNeighbors()`` costs two RDKit calls and a generator per atom. The bonds of a
    ``Chem.Mol`` cannot change (an RWMol is never cached), so the tuple is exact for the scope."""
    return _cached(mol, _NS_NEIGHBORS, _fresh_neighbors, Chem.Mol.GetNumAtoms, lambda t: t)


def _inchi_sig(mol):
    """Everything an in-place edit could change that the standard InChI reads: element, charge,
    isotope, explicit H count and chiral tag per atom; bond order and bond stereo per bond.
    Cheap (tens of microseconds via the cached tuples) against ~1 ms for the InChIKey."""
    return (tuple((a.GetAtomicNum(), a.GetFormalCharge(), a.GetIsotope(), a.GetNumExplicitHs(),
                   int(a.GetChiralTag())) for a in atoms_of(mol)),
            tuple((int(b.GetBondType()), int(b.GetStereo())) for b in bonds_of(mol)))


def inchikey_of(mol) -> str:
    """``Chem.MolToInchiKey(mol)`` cached per mol object within the naming scope (Lever F,
    2026-09-12). The entry pins ``mol`` (so its id cannot be recycled) and stores the
    :func:`_inchi_sig` fingerprint; a hit is served only when the live fingerprint is equal,
    so an in-place edit of charge, isotope, H count, chirality or bond order/stereo forces a
    recompute. RWMol is never cached. Verify mode recomputes on every hit and raises on a
    difference. A miss is looked up by the molecule's content (:func:`_inchikey_by_content`)."""
    if _MODE == "off" or isinstance(mol, Chem.RWMol):
        return _inchi.MolToInchiKey(mol)
    cache = _cache_var.get()
    if cache is None:
        return _inchikey_by_content(mol)
    key = (_NS_INCHIKEY, id(mol))
    sig = _inchi_sig(mol)
    entry = cache.get(key)
    if entry is not None and entry[0] is mol and entry[2] == sig:
        if _MODE == "verify" and _inchi.MolToInchiKey(mol) != entry[1]:
            raise MolCacheMismatchError(_NS_INCHIKEY, id(mol))
        return entry[1]
    value = _inchikey_by_content(mol)
    cache[key] = (mol, value, sig)
    return value


_INCHIKEY_MAX_ENTRIES = 16384
_INCHIKEY_MAX_KEY_BYTES = 16384
_inchikey_memo: "OrderedDict[bytes, str]" = OrderedDict()


def _inchikey_by_content(mol) -> str:
    """``Chem.MolToInchiKey(mol)`` kept process-wide by the molecule's content (perf lane 2026-12-08, lever L2): the
    key is ``mol.ToBinary`` with no properties (atoms, bonds, charges, isotopes, H counts, stereo, conformers), which
    holds all the standard InChI reads, so a hit is the value a recomputation gives. Bounded by entries and key size;
    verify mode recomputes on every hit; :func:`clear_inchikey_memo` empties it."""
    try:
        binary = mol.ToBinary(Chem.PropertyPickleOptions.NoProps)
    except Exception:  # noqa: BLE001 - a molecule that cannot be keyed is computed afresh
        return _inchi.MolToInchiKey(mol)
    if len(binary) > _INCHIKEY_MAX_KEY_BYTES:
        return _inchi.MolToInchiKey(mol)
    value = _inchikey_memo.get(binary)
    if value is not None:
        if _MODE == "verify" and _inchi.MolToInchiKey(mol) != value:
            raise MolCacheMismatchError(_NS_INCHIKEY, "content")
        try:
            _inchikey_memo.move_to_end(binary)
        except KeyError:
            pass
        return value
    value = _inchi.MolToInchiKey(mol)
    _inchikey_memo[binary] = value
    while len(_inchikey_memo) > _INCHIKEY_MAX_ENTRIES:
        try:
            _inchikey_memo.popitem(last=False)
        except KeyError:
            break
    return value


def clear_inchikey_memo() -> None:
    _inchikey_memo.clear()


class _Unparsed(Exception):
    """RDKit could not read the SMILES: not cached (``functools.lru_cache`` keeps no raised call)."""


_PARSE_MAX_LEN = 500


@functools.lru_cache(maxsize=8192)
def _parsed_binary(smi: str) -> bytes:
    mol = _parse(smi)
    if mol is None:
        raise _Unparsed(smi)
    return mol.ToBinary(Chem.PropertyPickleOptions.AllProps)


def _parse(smi):
    """``Chem.MolFromSmiles(smi)`` with the Kekule view of a quinoid six-membered ring (``perception.quinoid_view``), the
    one parse of every path of :func:`parse_smiles`, so the cached, uncached and verify paths agree."""
    return quinoid_kekule_view(Chem.MolFromSmiles(smi))


def parse_smiles(smi):
    """``Chem.MolFromSmiles(smi)`` for a plain string, with the Kekule view of a quinoid six-membered ring (``_parse``)
    (perf lane 2026-12-08, lever L1): the molecule a parse gives,
    kept process-wide as its binary with every property, and handed out as a fresh ``Chem.Mol`` per call, so a caller
    may edit it. A molecule rebuilt that way equals a fresh parse (atoms, bonds, valences, H counts, properties, ring
    info, stereo flags; checked on 7,310 SMILES); bytes, not molecule objects, are kept because many cached molecules
    slow the garbage collector. A SMILES RDKit cannot read, a CXSMILES (``|``) and a SMILES over 500 characters are not
    cached (an unreadable one is logged each time). Verify
    mode parses afresh and raises :class:`MolCacheMismatchError` on any difference; ``off`` always parses."""
    if _MODE == "off" or not isinstance(smi, str) or len(smi) > _PARSE_MAX_LEN or "|" in smi:
        return _parse(smi)      # a CXSMILES may carry coordinates, which the binary keeps as 32-bit floats
    try:
        mol = Chem.Mol(_parsed_binary(smi))
    except _Unparsed:
        return None
    if _MODE == "verify":
        fresh = _parse(smi)
        props = Chem.PropertyPickleOptions.AllProps
        if fresh is None or fresh.ToBinary(props) != mol.ToBinary(props):
            raise MolCacheMismatchError("parse_smiles", smi)
    return mol


@functools.lru_cache(maxsize=65536)
def canon_smiles(smi: str) -> str:
    """``Chem.CanonSmiles(smi)``: a pure function of the string, so a process-wide LRU is exact."""
    return Chem.CanonSmiles(smi)


def caches(mol) -> bool:
    """True when :func:`cached_by_key` would store a value for ``mol`` (a naming scope is open, the
    cache is on, and ``mol`` is not an RWMol): a caller skips building a costly key when it is False."""
    return _MODE != "off" and not isinstance(mol, Chem.RWMol) and _cache_var.get() is not None


def cached_by_key(mol, ns: str, key, fresh):
    """Memoise ``fresh()`` under ``(ns, id(mol), key)`` for the naming scope (Lever E, 2026-09-12).
    The entry pins ``mol`` so its id cannot be recycled; RWMol is never cached; verify mode
    recomputes on every hit and raises :class:`MolCacheMismatchError` on a difference. The caller
    puts everything the value depends on into ``key`` (see ring_selection.ring_system_score)."""
    if _MODE == "off" or isinstance(mol, Chem.RWMol):
        return fresh()
    cache = _cache_var.get()
    if cache is None:
        return fresh()
    ck = (ns, id(mol), key)
    entry = cache.get(ck)
    if entry is not None and entry[0] is mol:
        if _MODE == "verify":
            live = fresh()
            if live != entry[1]:
                raise MolCacheMismatchError(ns, id(mol), key)
        return entry[1]
    value = fresh()
    cache[ck] = (mol, value)
    return value
