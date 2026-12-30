"""Stem writers decline a ring that carries an exocyclic double bond on a perceived-aromatic ring atom.

A ring ketone, thione or imine leaves its ring atom without a ring double bond, so the ring's name takes indicated hydrogen
and hydro prefixes: "Parent hydride with free valence 2H-isoindol-2-yl / Saturation prefix dihydro / Substituent: =O
dioxo" gives '1,3-dioxo-1,3-dihydro-2H-isoindol-2-yl (preferred prefix)' (the Blue Book). RDKit
perceives such a ring as aromatic when its nitrogens all carry a group, and the stem tables then spelled it as the mancude
ring: '1,3-dimethyl-2,6-dioxopyrimidin-4-yl' for '1,3-dimethyl-2,6-dioxo-1,2,3,6-tetrahydropyrimidin-4-yl'. OPSIN reads
both to the same structure, so the read-back could not stop it.

The writers below carry no hydro prefixes; each declines such a ring and the substituent enumerator's book form
(``rules.monocycle_forms``, through ``_book_monocycle_core_tail``) names it, or the azine added-hydrogen core does.
Heterocycles only: the book form names no carbocycle with an exocyclic double bond on a mancude ring, so a carbocycle
keeps today's writers ('cyclohexa-2,5-dien-1-ylidene' parents and prefixes, a separate case).
"""
from __future__ import annotations

import functools


def _exocyclic_aromatic(mol, ring) -> bool:
    """A heterocycle with an exocyclic double bond on a perceived-aromatic ring atom."""
    from ..assembly.strict_ring_prefix import aromatic_with_exocyclic_double_bond
    return (any(mol.GetAtomWithIdx(i).GetSymbol() != "C" for i in ring)
            and aromatic_with_exocyclic_double_bond(mol, ring))


def declines_exocyclic_ring(fn):
    """For ``decorated_ring_substituent_name(mol, ring_atoms, attachment_atom, ...)`` and
    ``_monocycle_core_tail(mol, core, ...)``: None for an all-aromatic heterocycle with an exocyclic double bond. The
    all-aromatic test changes nothing for a monocycle, which RDKit perceives wholly aromatic or not; a ring set that is
    not one monocycle returns None in both functions anyway."""
    @functools.wraps(fn)
    def wrapper(mol, ring_atoms, *args, **kwargs):
        ring = list(ring_atoms)
        if all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring) and _exocyclic_aromatic(mol, ring):
            return None
        return fn(mol, ring_atoms, *args, **kwargs)
    return wrapper


def declines_exocyclic_ring_outside_azines(fn):
    """For ``_decorated_heteroaryl_substituent_name(mol, frag_atoms, ring_atoms, attachment_atom, ...)``: the ring
    of the free valence with an exocyclic double bond declines unless the azine added-hydrogen core names it (the four
    azines: '2-oxo-1,2-dihydropyrimidin-4-yl', '2-oxopyridin-1(2H)-yl'). Azoles, triazines and a ring left saturated
    go to the book form ('5-sulfanylidene-4,5-dihydro-1H-1,2,4-triazol-3-yl', not '5-sulfanylidene-1H-1,2,4-triazol-
    3-yl')."""
    @functools.wraps(fn)
    def wrapper(mol, frag_atoms, ring_atoms, attachment_atom, *args, **kwargs):
        core = [r for r in mol.GetRingInfo().AtomRings() if attachment_atom in r]
        ring = list(core[0]) if len(core) == 1 else list(ring_atoms)
        if _exocyclic_aromatic(mol, ring):
            from ..assembly.substituent_enumerator import _azine_added_hydrogen_core
            if _azine_added_hydrogen_core(mol, ring, attachment_atom, []) is None:
                return None
        return fn(mol, frag_atoms, ring_atoms, attachment_atom, *args, **kwargs)
    return wrapper
