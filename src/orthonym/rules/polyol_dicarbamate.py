"""Carbamate esters of one polyol: the functional class multiplicative name ('2-methyl-2-propylpropane-1,3-diyl
dicarbamate').

"Polyesters formed from a single 'alcoholic' component", (the Blue Book): "When anions
are identical functional class multiplicative nomenclature is used. Names are formed by citing the multivalent group,
the multiplicative prefix, and the multiplied anionic component name. Multiplicative prefixes 'di', 'tri', etc. are used
when anions are unsubstituted; when substituted, prefixes 'bis', 'tris', etc. are used" ('ethane-1,2-diyl diacetate
(PIN)', 'propane-1,3-diyl bis(chloroacetate) (PIN)').: "All preferred IUPAC names for
esters are named by functional class nomenclature". The acid is carbamic acid, 'carbamic acid (PIN) (substitution
allowed ...)', its N-substituted forms without an N locant ('dimethylcarbamic acid (PIN)'). The book
prints no polyol carbamate; the name rests on these rules by analogy with the carboxylic esters, as the glyceride
assembler already names 'propane-1,2,3-triyl tricarbamate'.

Read only where the structure leaves no other reading (``validation.spelling.carbonic_units.covered_carbonic_units``:
one fragment, every carbonic group a carbamate, acyclic, no nitrogen on N, O or an acyl carbon, every other heteroatom in
a group junior to the esters or named only as a prefix): the acid sides are identical (stereo kept), the rest is one
alcoholic component holding every ester oxygen, and that component has a name as a multivalent group (the readers of
the carboxylic polyester builder, ``rules.esters``). Anything else returns None and the carbamate and ester handlers
name the molecule as before; an alcoholic component whose arms differ keeps its substitutive name, the PIN there
.
"""
from __future__ import annotations

from typing import List, Optional, Set, Tuple

from rdkit import Chem


def _acid_side(mol, nitrogen: int, carbon: int) -> Set[int]:
    """The nitrogen of a carbamate and every atom reached from it without passing the carbonyl carbon."""
    seen: Set[int] = set()
    stack = [nitrogen]
    while stack:
        a = stack.pop()
        if a in seen or a == carbon:
            continue
        seen.add(a)
        stack.extend(n.GetIdx() for n in mol.GetAtomWithIdx(a).GetNeighbors())
    return seen


def polyol_dicarbamate_matches(mol) -> Optional[List[Tuple[int, int, int, int]]]:
    """The ester matches (carbonyl C, carbonyl O, ester O, organyl C) of two or more identical carbamates of one
    alcoholic component, or None."""
    from ..validation.spelling.carbonic_units import covered_carbonic_units
    units = covered_carbonic_units(mol)
    if units is None or units.kind != "carbamate" or len(units.instances) < 2:
        return None
    matches = []
    acid_keys = set()
    acid_atoms: Set[int] = set()
    for atoms in units.instances:
        n, c, o, eo = atoms[0], atoms[1], atoms[2], atoms[3]
        organyl = [x.GetIdx() for x in mol.GetAtomWithIdx(eo).GetNeighbors() if x.GetIdx() != c]
        if len(organyl) != 1:
            return None
        side = _acid_side(mol, n, c)
        acid_atoms |= side | {c, o}
        acid_keys.add(Chem.MolFragmentToSmiles(mol, sorted(side | {c, o}), isomericSmiles=True, canonical=True))
        matches.append((c, o, eo, organyl[0]))
    if len(acid_keys) != 1:
        return None
    # the rest is one alcoholic component that holds every ester oxygen
    rest = set(range(mol.GetNumAtoms())) - acid_atoms
    if not rest:
        return None     # the acid sides hold each other: carbamates joined through their nitrogens (L-MULTCARBAMATE)
    start = next(iter(rest))
    seen: Set[int] = set()
    stack = [start]
    while stack:
        a = stack.pop()
        if a in seen:
            continue
        seen.add(a)
        stack.extend(x.GetIdx() for x in mol.GetAtomWithIdx(a).GetNeighbors() if x.GetIdx() in rest)
    if seen != rest:
        return None
    return matches


def polyol_dicarbamate_name(mol) -> Optional[str]:
    """'<multivalent group> dicarbamate' / 'bis(<substituted carbamate>)' for two or more identical carbamates of one
    alcoholic component, or None.

    The carboxylic polyester builder (``esters._functional_class_polyester``) also caps the valence at six and
    returns None while an isotope's alternative skeleton is named. Neither is needed here: the multivalent group comes
    from the same readers, which decline what they cannot name (seven carbamates decline), and an isotope-labelled
    carbamate is named on its own atoms ('ethane-1,2-diyl di[(13C)carbamate]', as the book writes
    '1,2-di[(13C)methyl]benzene (PIN)', the Blue Book). The name is read back by the final gate, as every name is."""
    matches = polyol_dicarbamate_matches(mol)
    if matches is None:
        return None
    from . import esters
    from .lipids import _acylate_for_site, _anion_is_substituted, _multiplied_acylate
    site = ("acyl", matches[0][0], matches[0][2])
    anion = _acylate_for_site(mol, site)
    if not anion or not anion.endswith("carbamate"):
        return None
    ester_oxygens = {m[2] for m in matches}
    exclude = ester_oxygens | {m[0] for m in matches}
    group = esters._polyol_organyl_name(mol, [m[3] for m in matches], ester_oxygens, exclude)
    if group is not None and esters._alcohol_side_has_stereocentre(mol, matches):
        group = None     # the bare '<alkane>-diyl' cites no configuration: the group reader states it
    if group is None:
        from .multiplicative_general import name_ester_organyl_group
        group = name_ester_organyl_group(mol, matches)
    if group is None:
        return None
    return f"{group} {_multiplied_acylate(anion, len(matches), _anion_is_substituted(mol, site))}"
