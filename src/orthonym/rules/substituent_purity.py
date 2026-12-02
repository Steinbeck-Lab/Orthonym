"""Organyl substituent-prefix naming for the parent-hydride / oxoacid namers.

Single source of truth for the question "is this substituent an organyl that can
be cited as a detachable prefix, and if so what is its prefix name?".  Used by
the oxoacids (phosphonic / arsonic / stibonic …), the mononuclear
hydrides (arsane / stibane / silane), the chalcogen chains, the
polyazanes and their siblings.

Two functions, deliberately not interchangeable:

``organyl_prefix_name``
    The NAMING primitive.  Delegates to the audited shared chokepoint
    ``assembly.substituent_enumerator.name_substituent`` — the same 5-tier
    cascade every ``general_engine`` locus uses — behind a strict acceptance
    filter, so a fragment the general machinery can already name honestly is no
    longer refused by a private approximation of it.

``is_simple_unbranched_organyl``
    A narrow ROUTING predicate.  True only for the small class the retired
    private walker accepted (unbranched alkyl attached at a terminus, or
    phenyl/naphthyl).  Kept for the one call site that uses the guard to choose
    *which producer* handles a fragment rather than to name it: widening a
    routing test silently changes which handler claims a molecule.

``_accepted_prefix_token`` is the private acceptance filter of ``organyl_prefix_name`` (one prefix token,
the stereo-expression obligation), also used by ``rules.centre_ligands``, which names the ligands of a
-uide or -onium centre through the same chokepoint without the carbon/halogen element bound.

There is deliberately no third, deprecated entry point.  ``pure_organyl_prefix_name``
existed only as a shim while the nine families migrated (a phase); all 23 of
its call sites now use one of the two functions above, so it was deleted rather
than left with zero callers -- a zero-caller shim is how the next session acquires
new ones.  ``_narrow_walk_name`` stays private and backs only the predicate.

What this module used to be, and why it changed
-----------------------------------------------
It used to wrap ``rules.phosphorus._characterize_substituent``, which follows
ONLY the carbon skeleton and therefore (a) silently DROPS a hanging heteroatom
(2-hydroxyethyl -> "ethyl"), (b) cannot tell propan-1-yl from propan-2-yl
(isopropyl -> "propyl"), and (c) miscounts a ring or benzyl as a linear alkyl
(cyclohexyl -> "hexyl", benzyl -> "heptyl").  A purity walk here rejected every
one of those, so the guard was correct — but the four refusals were artefacts of
the walker, not of nomenclature, and they fail-closed nine families at once.
The chokepoint has no such artefacts (it spells ``benzyl``, ``cyclohexylmethyl``,
``propan-2-yl``, ``naphthalen-1-yl``), so the walker is retired in its favour.

The bounded element set (and the reason for it)
----------------------------------------------------
``organyl_prefix_name`` accepts a fragment built only from **carbon, hydrogen and
halogen**, and fail-closes on every other element.  This is a nomenclature
constraint, not a walker artefact:

* lets the *principal characteristic group*, not the hub, decide the parent.
  A heteroatom in the organyl may carry a suffixable characteristic group that
  outranks the hub's, in which case citing the organyl as a mere prefix names a
  non-preferred structure — ``HO-CH2CH2-NH-NH2`` is ``2-hydrazinylethan-1-ol``,
  not ``(2-hydroxyethyl)hydrazine``, and ``HOOC-CH2-P(=O)(OH)2`` puts the
  carboxylic acid (senior inside class 7) in the suffix.
* A hydrocarbon fragment has no characteristic group at all, and the halogens
  are cited *only* as prefixes (Table 28), so neither can ever displace the
  hub's principal group.  Widening to them is therefore safe at every call site
  without a per-family seniority argument.

Extending the class to heteroatom organyls needs that per-family seniority
comparison; until it exists those fragments keep failing closed.

The stereo-expression obligation (-FIX Item 1)
----------------------------------------------------
Widening the class widened it to STEREOGENIC fragments, and the chokepoint's
generic stereo emitter (``assembly.substituent_naming._add_substituent_stereo``)
reads only **atom** ``_CIPCode`` — never **bond** ``_CIPCode``, as its own sibling
states verbatim at ``substituent_naming.py:150-152``. So ``C/C=C/[AsH2]`` and
``C/C=C\\[AsH2]`` — two different compounds — both came back ``prop-1-en-1-yl``
and both shipped ``(prop-1-en-1-yl)arsane``. Nothing downstream could catch it:
compares the InChIKey **skeleton** block, which excludes stereochemistry
by construction, and ``namer._final_stereo_check``'s backstop is log-only for
these handlers (it printed the correct diagnosis and returned the name anyway).

The repair has two halves, and both are needed:

1. **Express what is locatable.** ``substituent_naming._name_unsaturated_chain``
   is the one producer that holds the substituent's own numbering, so it now
   emits the full located block via ``_located_stereo_block`` —
   ``(1E)-prop-1-en-1-yl``, ``(2E)-but-2-en-1-yl``, ``(2R,3E)-pent-3-en-2-yl``.
   All three shapes are verbatim Blue Book PIN tokens; see that function's
   docstring for the citations and their section headings.
2. **Prove the rest and fail closed.** ``organyl_prefix_name`` requires the name
   to express EXACTLY as many descriptor tokens as the fragment defines stereo
   elements. What that still refuses is the multi-centre acyclic case
   (``CC[C@@H](C)[C@@H](C)[As](C)C``), where ``### `` demands a
   locant per descriptor and forbids fabricating one — so the two
   diastereomers now refuse instead of colliding on ``3-methylpentan-2-yl``.

Ring stereo needed no work: the ring path already emitted
``(2S,5R)-2,5-dimethylcyclohexyl`` and the obligation confirms it.
"""
import logging
from typing import List, Optional

from rdkit import Chem

logger = logging.getLogger(__name__)

# Halogens: cites them only as prefixes, so a halogen can never
# demand a suffix and can never outrank the hub's principal characteristic group.
_PREFIX_ONLY_ELEMENTS = frozenset({'F', 'Cl', 'Br', 'I', 'At'})

# Rejected chokepoint answers.  A space means a multi-word functional-class name
# leaked out where a single prefix TOKEN is required; the refusal sentinels
# themselves are recognised by the shared ``errors.is_refusal_sentinel``.
#
# B: this module's own ``('unknown', 'not supported')`` tuple was the
# FULLEST of the private copies of the refusal predicate — which is exactly why it
# had to go: being the most complete copy made it the one most likely to be
# mistaken for the definition. The sentinel families are now named in one place.


def _fragment_atoms(mol, start_idx: int, exclude_idx: int,
                    any_element: bool = False) -> Optional[List[int]]:
    """The connected subtree rooted at ``start_idx`` with ``exclude_idx`` as its
    only boundary, or None when the fragment leaves the C/H/halogen class.

    Also fail-closes on a charged or radical atom: an ion and a radical are
    SENIOR classes in so such a fragment is not a plain detachable prefix.

    ``any_element`` lifts the element bound, for a caller that has shown on the whole
    molecule that no group of the fragment outranks the hub (see ``organyl_prefix_name``).
    A radical still declines; a charged atom is allowed only when the fragment as a whole
    is neutral (a nitro group), as for the ligands of ``rules.centre_ligands``.

    Pure: no mol mutation.
    """
    subtree: List[int] = []
    seen = {exclude_idx}
    stack = [start_idx]
    while stack:
        i = stack.pop()
        if i in seen:
            continue
        seen.add(i)
        atom = mol.GetAtomWithIdx(i)
        sym = atom.GetSymbol()
        if not any_element and sym != 'C' and sym not in _PREFIX_ONLY_ELEMENTS:
            return None
        if atom.GetNumRadicalElectrons() != 0:
            return None
        if atom.GetFormalCharge() != 0 and not any_element:
            return None
        subtree.append(i)
        for nbr in atom.GetNeighbors():
            j = nbr.GetIdx()
            if j == exclude_idx or nbr.GetSymbol() == 'H':
                continue
            stack.append(j)
    if any_element and sum(mol.GetAtomWithIdx(i).GetFormalCharge() for i in subtree) != 0:
        return None
    return subtree or None


def organyl_prefix_name(mol, start_idx: int, exclude_idx: int,
                        any_element: bool = False) -> Optional[str]:
    """Return the detachable prefix name for the organyl rooted at ``start_idx``
    and bonded to ``exclude_idx``, or None (fail-closed).

    ``any_element`` names a fragment that holds atoms of other elements (an ether
    oxygen, a ring of oxygen or silicon, a nitro group), which the bound of this
    module's docstring declines. It is for the caller that has compared the classes
    of the WHOLE molecule and shown that no group of the fragment outranks the hub:
    ``rules.polyazane`` for a hydrazine that is the parent hydride
    (``validation.spelling.polyazane_parent``). The attachment atom is still a
    carbon, and the stereo-expression obligation below still holds.

    ``start_idx`` is FRAGMENT-side and ``exclude_idx`` is its parent-side
    neighbour — the dominant ``attach_idx`` convention of the shared chokepoint.
    The convention is verified rather than trusted (the codebase holds one
    documented violation of it, ``SubstituentInfo.attach_mol_idx``), so a call
    whose two indices are not bonded fail-closes with a warning instead of
    naming some unrelated subtree.

    Pure: no mol mutation.
    """
    n_atoms = mol.GetNumAtoms()
    if not (0 <= start_idx < n_atoms) or not (0 <= exclude_idx < n_atoms):
        return None
    if mol.GetBondBetweenAtoms(start_idx, exclude_idx) is None:
        logger.warning(
            "organyl_prefix_name: atoms %d and %d are not bonded; the caller "
            "must pass the FRAGMENT-side atom first and its parent-side "
            "neighbour second", start_idx, exclude_idx)
        return None
    # An ORGANYL is carbon-attached by definition: a halogen is allowed
    # inside the fragment but never as the attachment atom, so a terminal halide
    # keeps going to its caller's own halogen-prefix handling.
    if mol.GetAtomWithIdx(start_idx).GetSymbol() != 'C':
        return None

    frag = _fragment_atoms(mol, start_idx, exclude_idx, any_element)
    if frag is None:
        return None
    if start_idx not in frag:                    # unreachable by construction
        return None

    from ..assembly.substituent_enumerator import name_substituent
    return _accepted_prefix_token(
        mol, frag, name_substituent(mol, frag, start_idx, allow_mancude=False))


def _is_single_prefix_token(name) -> bool:
    """Only a single prefix TOKEN is usable as a detachable prefix: not a refusal sentinel, no space (a
    multi-word functional-class name leaked out)."""
    from ..errors import is_refusal_sentinel
    return not is_refusal_sentinel(name) and ' ' not in name


def _accepted_prefix_token(mol, frag, name) -> Optional[str]:
    """``name`` when it is usable as ONE detachable prefix token for the fragment ``frag``
    (a list of atom indices), else None: the acceptance filter of :func:`organyl_prefix_name`,
    shared with the namers that call the chokepoint for a fragment of another element class
    (``rules.centre_ligands``: the ligands of a -uide or -onium centre, where the anion or cation
    is senior to every group a ligand carries, so a heteroatom in a ligand never displaces
    the centre).

    Pure: no mol mutation.
    """
    if not _is_single_prefix_token(name):
        return None

    # -FIX Item 1: the STEREO-EXPRESSION obligation (see the module
    # docstring section below). The chokepoint's generic stereo emitter reads
    # only ATOM _CIPCode, so a fragment whose geometry or whose multi-centre
    # configuration it cannot locate comes back spelled as if achiral -- and a
    # stereo-stripped prefix names a DIFFERENT compound. cannot see it
    # (it compares the InChIKey SKELETON block, which excludes stereo by
    # construction), so the proof has to be made here.
    #
    # An identity, not an inequality: `<` would ship a partial-stereo name and
    # `>` an over-attributed one, and both name something other than the input.
    from .stereochemistry import (
        count_defined_stereo_in_fragment,
        count_expressed_stereo_descriptors,
    )
    defined = count_defined_stereo_in_fragment(mol, frag)
    if defined and count_expressed_stereo_descriptors(name) != defined:
        logger.debug(
            "organyl_prefix_name: fail-closed on unexpressed stereo -- %r "
            "expresses %d of the fragment's %d defined stereo elements",
            name, count_expressed_stereo_descriptors(name), defined)
        return None
    return name


def _narrow_walk_name(mol, start_idx: int, exclude_idx: int) -> Optional[str]:
    """The retired private walker, kept ONLY to back the narrow routing predicate.

    Returns the prefix name iff the substituent is a pure-hydrocarbon unbranched
    alkyl attached at a chain terminus, or a phenyl/naphthyl aryl, else None.
    Every guard here narrows; see the module docstring for why the class it
    accepts is smaller than the one nomenclature allows.
    """
    from .phosphorus import _characterize_substituent

    subtree = []
    seen = {exclude_idx}
    stack = [start_idx]
    while stack:
        i = stack.pop()
        if i in seen:
            continue
        seen.add(i)
        atom = mol.GetAtomWithIdx(i)
        if atom.GetSymbol() != 'C':          # only a carbon skeleton is allowed
            return None
        subtree.append(i)
        for nbr in atom.GetNeighbors():
            j = nbr.GetIdx()
            if j == exclude_idx or nbr.GetSymbol() == 'H':
                continue
            stack.append(j)

    if not subtree:
        return None

    if not all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in subtree):
        subtree_set = set(subtree)

        def _sub_carbons(idx):
            return [n for n in mol.GetAtomWithIdx(idx).GetNeighbors()
                    if n.GetIdx() in subtree_set]

        # The attachment atom must be a chain TERMINUS (<=1 in-subtree carbon):
        # _characterize_substituent emits the n-alkyl name, so an INTERNAL
        # attachment (isopropyl / sec-butyl) would be mislabelled.
        if len(_sub_carbons(start_idx)) > 1:
            return None
        for i in subtree:
            atom = mol.GetAtomWithIdx(i)
            # a ring in a non-fully-aromatic subtree (cyclohexyl, benzyl) is
            # miscounted as a linear alkyl -> fail-closed.
            if atom.IsInRing():
                return None
            if len(_sub_carbons(i)) > 2:     # branch point -> fail-closed
                return None
            for bond in atom.GetBonds():
                if (bond.GetBondType() != Chem.BondType.SINGLE
                        and not bond.GetIsAromatic()):
                    return None              # vinyl / alkynyl -> mislabel risk
    result = _characterize_substituent(mol, start_idx, {exclude_idx})
    return result[1] if result is not None else None


def is_simple_unbranched_organyl(mol, start_idx: int, exclude_idx: int) -> bool:
    """True iff the substituent is an unbranched alkyl attached at a terminus, or
    a phenyl/naphthyl aryl — the narrow class the retired walker accepted.

    A ROUTING predicate, not a namer.  Used where the answer selects a different
    producer (the contracted alkoxy-prefix builder), whose behaviour on
    ring-bearing, branched or unsaturated input is not established; widening the
    test there would change which producer claims a molecule rather than fix a
    refusal.
    """
    return _narrow_walk_name(mol, start_idx, exclude_idx) is not None


__all__ = [
    "organyl_prefix_name",
    "is_simple_unbranched_organyl",
]
