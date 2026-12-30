"""A ring cation whose ring carries an exocyclic double bond is named on the hydro form of its ring.

A ring ketone, thione or imine leaves its ring atom without a ring double bond, so the neutral ring takes hydro prefixes,
and the cation formed from it keeps them: "A cation derived formally by adding one or more hydrons to any position of a
neutral parent hydride ..., or whose degree of hydrogenation has been modified is named by replacing the final
letter 'e' of the parent hydride name, if any, by the suffix 'ium'" (the Blue Book), as in
'2,2-dimethyl-1,3-dioxo-2,3-dihydro-1H-isoindol-2-ium (PIN)'. RDKit perceives such a ring as
aromatic when its nitrogens all carry a group, and the ring-cation writers then spelled it as the mancude ring:
'1,3-dimethyl-2-oxopyrimidin-1-ium' for '1,3-dimethyl-2-oxo-2,3-dihydropyrimidin-1-ium'. OPSIN reads both to the same
structure, so the read-back could not stop it.

The 'ium' is a suffix, so its locant comes before the hydro prefixes: "principal characteristic
groups and free valences (suffixes)" before (e)(i), the low locants of the hydro prefixes;
puts hydro prefixes "after priority has been given to indicated hydrogen, added indicated hydrogen, and
suffixes"; and skeletal cationic centres go before cationic suffixes. The book form writer
(``rules.monocycle_forms``) numbers the ring that way.

Where that form is not built (a fused ring system, a form that needs indicated hydrogen, a cationic nitrogen with no
ring double bond), the writer's own name is kept and recorded below the PIN, since its ring is spelled without the hydro
prefixes the book form needs.
"""
from __future__ import annotations

import functools


def _exocyclic_ring_system(mol, center_idx: int):
    """The ring system of a ring nitrogen cation ``center_idx`` when it holds a perceived-aromatic atom with an
    exocyclic double bond, else None."""
    atom = mol.GetAtomWithIdx(center_idx)
    if atom.GetSymbol() != "N" or atom.GetFormalCharge() != 1 or not atom.IsInRing():
        return None
    from ..assembly.strict_ring_prefix import aromatic_with_exocyclic_double_bond
    from .ring_centres import _ring_system_of
    ring_system = _ring_system_of(mol, center_idx)
    if ring_system is None or not aromatic_with_exocyclic_double_bond(mol, ring_system):
        return None
    return list(ring_system)


def _book_form_name(mol, ring, center_idx: int):
    """The name of the cation drawn with its charge on ``center_idx``, on the book form of its single ring; None when
    the form is not built or needs indicated hydrogen."""
    from .ions import _elide_terminal_e, _join_prefix_stem, _p74_ring_substituent_prefix
    from .monocycle_forms import monocycle_form
    from .ring_ion_stereo import ring_stereo_front
    ring_set = set(ring)
    branches = [a for a in ring for nb in mol.GetAtomWithIdx(a).GetNeighbors() if nb.GetIdx() not in ring_set]
    form = monocycle_form(mol, ring, branch_atoms=branches, allow_cation=True)
    if form is None or form.indicated_hydrogen is not None or center_idx not in form.numbering:
        return None
    prefix = _p74_ring_substituent_prefix(mol, ring, form.numbering, set())
    if prefix is None:
        return None
    stem, front = ring_stereo_front(mol, form.parent, form.numbering)
    if not stem:
        return None
    return f"{front}{_join_prefix_stem(prefix, _elide_terminal_e(stem))}-{form.numbering[center_idx]}-ium"


def _charge_forms(mol, ring, center_idx: int):
    """The drawn cation and, in a perceived-aromatic ring, the same cation with the charge on each other ring nitrogen
    that can carry it (the hydrogens and groups stay where they are drawn), as ``(mol, cationic atom)``."""
    from rdkit import Chem
    yield mol, center_idx
    if not all(mol.GetAtomWithIdx(a).GetIsAromatic() for a in ring):
        return
    for a in ring:
        if a == center_idx or mol.GetAtomWithIdx(a).GetSymbol() != "N" or mol.GetAtomWithIdx(a).GetFormalCharge():
            continue
        moved = Chem.RWMol(mol)
        moved.GetAtomWithIdx(center_idx).SetFormalCharge(0)
        moved.GetAtomWithIdx(a).SetFormalCharge(1)
        charges = [atom.GetFormalCharge() for atom in moved.GetAtoms()]
        try:
            moved = moved.GetMol()
            # no cleanup step: it would redraw a neutral N(=O) as N+-O-, another charge layout
            Chem.SanitizeMol(moved, Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_CLEANUP)
        except (RuntimeError, ValueError):
            continue
        if [atom.GetFormalCharge() for atom in moved.GetAtoms()] == charges:
            yield _relabelled(moved), a


def _relabelled(mol):
    """``mol`` with its CIP labels assigned afresh: the labels copied from the drawing were read on its Kekule bonds,
    and a moved charge moves the ring's double bonds, which can change the CIP ranking of a group on the ring (the same
    configuration is then (S) where the drawing reads (R))."""
    from ..perception.stereo import _CIP_ASSIGNED_PROP, assign_stereochemistry
    for item in (mol, *mol.GetAtoms(), *mol.GetBonds()):
        for prop in ("_CIPCode", _CIP_ASSIGNED_PROP):
            if item.HasProp(prop):
                item.ClearProp(prop)
    assign_stereochemistry(mol)
    return mol


def _lowest_book_form_name(mol, ring, center_idx: int):
    """The book-form name of the cation in the charge form with the lowest locants (the 'ium', then the hydro
    prefixes, then the prefixes, as ``form_choice.lower_locants`` ranks them), one name for every drawing of the
    cation; None when no charge form is built."""
    from ..assembly.form_choice import lower_locants
    names = {name for m, a in _charge_forms(mol, ring, center_idx)
             if (name := _book_form_name(m, ring, a)) is not None}
    if not names:
        return None
    return min(sorted(names), key=functools.cmp_to_key(lambda x, y: lower_locants(x, y) or (x > y) - (x < y)))


def _label_below_pin(name: str) -> str:
    if name:
        from ..metrics.provenance import record_non_pin_label
        record_non_pin_label(name)
    return name


def names_exocyclic_ring_cation(fn):
    """For ``ions._emit_ring_cumulative_suffix(mol, center_idx, suffix, ium_site=None)``: an 'ium' on a ring nitrogen
    whose ring carries an exocyclic double bond on a perceived-aromatic atom takes the book form of its ring
    ('1,3-dimethyl-2-oxo-2,3-dihydropyrimidin-1-ium'); a fused ring system, or a ring whose form is not built, keeps
    the writer's name below the PIN."""
    @functools.wraps(fn)
    def wrapper(mol, center_idx, suffix, ium_site=None):
        ring = _exocyclic_ring_system(mol, center_idx) if suffix == "ium" else None
        if ring is None:
            return fn(mol, center_idx, suffix, ium_site=ium_site)
        ri = mol.GetRingInfo()
        if all(ri.NumAtomRings(a) == 1 for a in ring):
            name = _lowest_book_form_name(mol, ring, center_idx)   # the same cation whichever atom ``ium_site`` names
            if name is not None:
                return name
        return _label_below_pin(fn(mol, center_idx, suffix, ium_site=ium_site))
    return wrapper


def labels_exocyclic_ring_zwitterion(fn):
    """For ``ions.emit_zwitterion_ring_carboxylate(mol, cation_idx, anion_idx)``: the same ring as a zwitterion with a
    carboxylate keeps the writer's name below the PIN (its two suffixes are not numbered by the book form writer)."""
    @functools.wraps(fn)
    def wrapper(mol, cation_idx, anion_idx):
        name = fn(mol, cation_idx, anion_idx)
        if name and _exocyclic_ring_system(mol, cation_idx) is not None:
            return _label_below_pin(name)
        return name
    return wrapper
