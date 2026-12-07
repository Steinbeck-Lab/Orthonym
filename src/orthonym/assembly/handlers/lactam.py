"""a phase lactam handler — direct-return shim with coverage gate.

Parallel to lactone handler; verbatim lift of composer.py:830-852
(inline branch) wrapping ``rules.lactams.is_monocyclic_lactam`` +
``rules.lactams.name_monocyclic_lactam``.

IUPAC cite: (lactams / cyclic amides).

References:
- composer.py:830-852 (inline dispatch branch; REMOVED at this commit).
- rules.lactams.{is_monocyclic_lactam, name_monocyclic_lactam}.
- internal notes-DECOMP.md row 'lactam' + purity proof.
"""
from __future__ import annotations

import logging
from typing import Any, Optional

from rdkit import Chem

from ..name_tree import NameTreeNode, NamingResult

logger = logging.getLogger(__name__)

#: a -CHO (or chalcogen analogue) group on a ring nitrogen: a carbaldehyde, senior to the lactam
_RING_N_FORMYL = Chem.MolFromSmarts('[CX3H1](=[O,S,Se,Te])[#7;R]')


def _is_lactam(features: Any) -> bool:
    """Predicate: features.mol contains a monocyclic lactam (SMARTS check) and no senior group owns the suffix.

    A lactam is a heterocyclic pseudoketone ("Cyclic anhydrides, esters and amides are named as
    pseudoketones; the resulting names are preferred IUPAC names"; "Method (1) generates preferred
    IUPAC names"), class 16 of Table 4.1, so a SEPARATE acid, ester, acid halide, amide, hydrazide, nitrile or aldehyde is the principal
    group and the ring C=O is the prefix 'oxo' ("In cyclic pseudoketones, the prefix 'oxo' and/or
    acyl group prefixes are used to denote a carbonyl group"): '5-oxopyrrolidine-2-carboxylic acid', not
    '5-carboxypyrrolidin-2-one'. The same guard the lactone handler applies ("A lactone, as a
    pseudoketone, ranks lower in the seniority of classes than an acid or an ester"); dispatch then reaches
    the general suffix assembler.

    A -CHO group on a ring nitrogen is such a group: "The suffix 'carbaldehyde' is used when the -CHO group is
    attached to a carbon atom of a ring or ring system, or to a heteroatom" (the Blue Book), and "aldehydes
    are senior to ketones", so the lactam ring is not the parent of '1-formylpyrrolidin-2-one'.
    """
    mol = getattr(features, 'mol', None)
    if mol is None or mol.HasSubstructMatch(_RING_N_FORMYL):
        return False
    from ...rules.lactams import is_monocyclic_lactam
    info = is_monocyclic_lactam(mol)
    if info is None:
        return False
    from .lactone import has_senior_group_outside
    return not has_senior_group_outside(
        mol, set(info["ring_atoms"]) | {info["carbonyl_o_idx"]},
        (info["carbonyl_idx"], info["carbonyl_o_idx"], info["nitrogen_idx"]))


def name_lactam(
    features: Any, mol: Any = None, style: str = "pin",
) -> Optional[NamingResult]:
    """Direct-return lactam handler with coverage guard."""
    from ...rules.lactams import is_monocyclic_lactam, name_monocyclic_lactam
    from ..candidate_pool import get_current_pool
    from ..composer import _inject_stereo_if_missing

    lactam_info = is_monocyclic_lactam(features.mol)
    if not lactam_info:
        return None

    total_heavy = features.mol.GetNumHeavyAtoms()
    ring_size = lactam_info.get('ring_size', 0)

    # Coverage guard (same as lactone): macrocycles bypass; so does a lactam with a C-acyl group on its nitrogen and no
    # other C=O or heterone (the lactam ring is then the parent, ``_holds_the_only_carbonyls``).
    if not (ring_size > 8 or total_heavy <= ring_size + 8
            or _holds_the_only_carbonyls(features.mol, lactam_info)
            or _the_ring_is_the_only_parent(features.mol, lactam_info)):
        return None

    lactam_name = name_monocyclic_lactam(features.mol)
    if not lactam_name:
        return None

    if logger.isEnabledFor(logging.DEBUG):
        _ha = features.mol.GetNumHeavyAtoms()
        logger.debug(
            "HANDLER_COVERAGE: handler=%s coverage=NA accounted=NA/%d name=%s",
            "lactam", _ha, lactam_name[:60],
        )

    pool = get_current_pool()
    pool.add(lactam_name, "lactam", features)
    # composer.py:852 inline: _inject_stereo_if_missing(features, pool.best().name, atom_to_locant=None)
    final_name = _inject_stereo_if_missing(
        features, pool.best().name, atom_to_locant=None,
    )
    return NamingResult(
        name=final_name,
        tree=NameTreeNode(parent_stem=final_name, class_id="lactam", iupac_section_cite="P-66.1", fragment_legacy=final_name),
        atom_to_locant_hint=None,
    )


def _holds_the_only_carbonyls(mol: Any, info: dict) -> bool:
    """True when the lactam nitrogen carries a C-acyl group and no carbon double-bonded to a chalcogen is left besides
    the lactam's C=O and that group's, nor any heterone atom (S=O, P=O: "the maximum number of carbonyl groups or doubly
    bonded oxygen atoms", the Blue Book): the lactam ring then holds as many C=O groups as the chain the acyl C=O
    could be a ketone of (a methanone or an alkanone), and the senior atom chooses between a ring and a chain ("N > P >
    ... > C. This criterion is applied ... to choose between rings and chains"), so the parent is the lactam ring
    however large the rest of the molecule is. A lactam without such a group keeps the size guard."""
    from ...rules.lactams import is_carbonyl_carbon, is_heterone_atom, ring_n_c_acyl
    n = info["nitrogen_idx"]
    acyl = [nb.GetIdx() for nb in mol.GetAtomWithIdx(n).GetNeighbors()
            if nb.GetIdx() not in set(info["ring_atoms"]) and ring_n_c_acyl(mol, nb.GetIdx(), n)]
    own = {info["carbonyl_idx"], *acyl}
    return bool(acyl) and not any((is_carbonyl_carbon(a) and a.GetIdx() not in own) or is_heterone_atom(a)
                                  for a in mol.GetAtoms())


#: groups that rank below the ketones and are cited only as prefixes beside a lactam (hydroxy compounds, amines, ethers and
#: sulfides, halogens, C=C and C#C): the lactam ring, the one holder of a C=O, is then the parent ("cyclic amides are
#: named as pseudoketones", heading "PSEUDOKETONES", the Blue Book; "The senior parent structure has the maximum
#: number of substituents corresponding to the principal characteristic group", the Blue Book). A closed list: a
#: group not on it (an ester of an inorganic acid such as a nitrite or a thiocyanate, an acid, a nitrile, an imide, a
#: nitro group) leaves the size guard as it was.
_JUNIOR_PREFIX_GROUPS = frozenset({
    "alcohol", "primary_alcohol", "secondary_alcohol", "tertiary_alcohol", "phenol", "thiol",
    "primary_amine", "secondary_amine", "tertiary_amine", "aromatic_amine",
    "ether", "aromatic_ether", "vinyl_ether", "thioether",
    "fluoro", "chloro", "bromo", "iodo", "alkene", "alkyne"})

#: atoms whose acids, esters, halides and amides the perceived groups do not all cover (an arsinite, a stibinite, a
#: borinic acid, a phosphorus acid halide): a lactam beside one of them keeps the size guard
_UNCOVERED_ACID_ATOMS = frozenset({"B", "P", "As", "Sb", "Bi"})
_HALOGENS = frozenset({"F", "Cl", "Br", "I"})
_CHALCOGENS = frozenset({"O", "S", "Se", "Te"})


def _the_ring_is_the_only_parent(mol: Any, info: dict) -> bool:
    """True when a lactam of any size is the parent. All of these hold:

    - the molecule the caller asked about (``outermost_name_input``) is one neutral part without radicals and has as many
      heavy atoms as ``mol`` (an ion or a salt reaches the handler as its neutral parent and keeps its own route);
    - the lactam C=O is the only carbonyl and no heterone atom is present;
    - no B, P, As, Sb or Bi atom, and no halogen bonded to a chalcogen (a thiohypochlorite, a hypochlorite);
    - every other perceived group is on :data:`_JUNIOR_PREFIX_GROUPS`, or is a reading of the lactam (it holds its C=O);
    - no ring of the same size with the same heteroatoms is bonded to the lactam ring (a ring assembly is the parent);
    - no acyclic part holds four or more heteroatoms (a chain that may take 'a' nomenclature)."""
    from ...perception.functional_groups import detect_functional_groups
    from ...rules.lactams import is_carbonyl_carbon, is_heterone_atom
    from ..fragment_naming import outermost_name_input
    outer = outermost_name_input()
    outer_mol = Chem.MolFromSmiles(outer) if outer else mol
    if (outer_mol is None or '.' in (outer or '') or outer_mol.GetNumHeavyAtoms() != mol.GetNumHeavyAtoms()
            or any(a.GetFormalCharge() or a.GetNumRadicalElectrons() for a in outer_mol.GetAtoms())):
        return False
    c = info["carbonyl_idx"]
    for a in mol.GetAtoms():
        if ((is_carbonyl_carbon(a) and a.GetIdx() != c) or is_heterone_atom(a) or a.GetSymbol() in _UNCOVERED_ACID_ATOMS
                or (a.GetSymbol() in _HALOGENS and any(n.GetSymbol() in _CHALCOGENS for n in a.GetNeighbors()))):
            return False
    for key, matches in detect_functional_groups(mol).items():
        if matches and key not in _JUNIOR_PREFIX_GROUPS and not all(c in m for m in matches):
            return False
    ring = set(info["ring_atoms"])
    def _kind(atoms):
        return len(atoms), sorted(mol.GetAtomWithIdx(i).GetSymbol() for i in atoms if mol.GetAtomWithIdx(i).GetSymbol() != 'C')
    own = _kind(ring)
    for other in mol.GetRingInfo().AtomRings():
        if not ring & set(other) and _kind(other) == own and any(
                mol.GetBondBetweenAtoms(i, j) is not None for i in ring for j in other):
            return False
    return _most_heteroatoms_in_an_acyclic_part(mol) < 4


def _most_heteroatoms_in_an_acyclic_part(mol: Any) -> int:
    """The largest number of chain heteroatoms (no C, no halogen, two or more neighbours) in one connected set of atoms
    outside rings: four of them may make an 'a' chain ("2,5,8,11-tetraoxatridecane"), however branched."""
    seen, best = set(), 0
    for start in (a.GetIdx() for a in mol.GetAtoms() if not a.IsInRing()):
        if start in seen:
            continue
        seen.add(start)
        stack, count = [start], 0
        while stack:
            atom = mol.GetAtomWithIdx(stack.pop())
            count += atom.GetSymbol() not in ('C', *_HALOGENS) and atom.GetDegree() >= 2
            for nb in atom.GetNeighbors():
                if nb.GetIdx() not in seen and not nb.IsInRing():
                    seen.add(nb.GetIdx())
                    stack.append(nb.GetIdx())
        best = max(best, count)
    return best


__all__ = ["name_lactam", "_is_lactam"]
