"""The N-substituted amine of a fused heterocycle, read by one namer.

An exocyclic amine nitrogen on a fused heterocycle is the principal characteristic group when no senior group is
present, and its groups are N-prefixes of the '-amine' suffix: 'N-methylquinolin-2-amine', on the model of
'4-methoxy-N-phenylaniline (PIN)' (the Blue Book). ``rules.fused_rings`` names those groups with
``_exocyclic_amine_n_substituents`` (the suffix side) but decided whether the nitrogen is accounted for with the
prefix identifier ``_identify_fused_substituent``, whose chain readers refuse a heteroatom ('3-chlorophenyl') or a
substituted ring group they cannot spell ('7,7-dimethyl-7H-benzo[c]fluoren-9-yl'). The two disagreed: the molecule was
declined although the suffix side named every group. This module lets the suffix side decide, for the fused
heterocycle namer only, and holds the checks a name built that way must pass to keep the PIN label.
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Set, Tuple

#: the principal-group keys of ``rules.seniority`` that are amines (class 19, "Amines")
_AMINE_PCG = frozenset({"primary_amine", "secondary_amine", "tertiary_amine", "aromatic_amine", "amine"})

#: the reason recorded when the fused core is not the senior parent amine
_PARENT_RULE = "P-62.2.1.1.1"
_PARENT_DETAIL = ("the amine nitrogen joins a ring system the fused core does not outrank (ring seniority), or the "
                  "groups on it carry a further amine: another parent amine names the PIN")


def usable_branch_name(name: Optional[str]) -> bool:
    """True for a group name an N-prefix may cite: not a refusal or failure sentinel, not the 'substituent'
    placeholder, one word (the same tests as the ring-decoration reader, ``ring_substituents``)."""
    from ..errors import is_failure_name, is_refusal_sentinel
    return bool(name) and name != "substituent" and " " not in name \
        and not is_refusal_sentinel(name) and not is_failure_name(name)


def amine_is_principal(mol) -> bool:
    """True when the principal characteristic group of the whole molecule is an amine (Table 4.1,
    the Blue Book: amines are class 19, below every class this namer spells as a suffix)."""
    from ..perception.functional_groups import detect_functional_groups
    from .seniority import get_principal_group
    try:
        pcg, _ = get_principal_group(mol, detect_functional_groups(mol))
    except Exception:  # noqa: BLE001 - unknown: the older reading stays
        return False
    return pcg in _AMINE_PCG


def amine_branches(mol, n_idx: int, core_atoms: Set[int]) -> Optional[Tuple[List[str], List[int]]]:
    """``(names, atoms)`` of the groups on the exocyclic amine nitrogen ``n_idx`` of the core, named by the suffix
    side (``fused_rings._exocyclic_amine_n_substituents``), or None when it is not such a nitrogen or a group has
    no usable name."""
    atom = mol.GetAtomWithIdx(n_idx)
    if atom.GetSymbol() != "N" or atom.IsInRing():
        return None
    from .fused_rings import _exocyclic_amine_n_substituents
    got = _exocyclic_amine_n_substituents(mol, n_idx, core_atoms)
    if not got or not got[0]:
        return None
    return got


def note_amine(result, locant, got: Tuple[List[str], List[int]]) -> None:
    """Record, in the collector's ``result``, the amine suffix at ``locant`` with the groups ``got`` on its nitrogen:
    the N-prefix names, the nitrogen's groups by suffix locant (``n_by_locant``: two or more amine suffixes cite
    'N4-', ``fused_amide_suffix.fused_n_sources``) and their atoms (``amine_branch_atoms``, for the parent check)."""
    names, atoms = got
    result['amino_substituents'].append(locant)
    for name in names:
        result['n_substituents'][name] += 1
    result.setdefault('n_by_locant', {})[locant] = list(names)
    result.setdefault('amine_branch_atoms', []).append(list(atoms))


def _amine_nitrogens(mol, atoms: Sequence[int]) -> bool:
    """True when ``atoms`` hold a nitrogen that is an amine: exocyclic, neutral, three single bonds, no bond to a
    carbon that is doubly bonded to O, S, Se, Te or N (an amide, a thioamide, an amidine)."""
    from rdkit import Chem
    for a in atoms:
        at = mol.GetAtomWithIdx(a)
        if at.GetSymbol() != "N" or at.IsInRing() or at.GetFormalCharge() or at.GetIsAromatic():
            continue
        if any(b.GetBondType() != Chem.BondType.SINGLE for b in at.GetBonds()):
            continue
        acyl = False
        for nb in at.GetNeighbors():
            for b in nb.GetBonds():
                other = b.GetOtherAtom(nb)
                if other.GetIdx() != a and b.GetBondType() == Chem.BondType.DOUBLE \
                        and other.GetSymbol() in ("O", "S", "Se", "Te", "N"):
                    acyl = True
        if not acyl:
            return True
    return False


def _assembly_units(mol, systems: List[Set[int]]) -> List[Set[int]]:
    """``systems`` with identical ring systems joined by a bond merged into one unit, a ring assembly (
    the Blue Book): its seniority is read on the whole assembly, "based on the appropriate criteria for rings
    and ring systems given in ", two pyridine rings and twelve atoms for
    '2,2'-bipyridine'."""
    from .ring_assembly_screen import ring_system_key
    units = [set(s) for s in systems]
    keys = [ring_system_key(mol, s) for s in units]
    merged = True
    while merged:
        merged = False
        for i in range(len(units)):
            for j in range(i + 1, len(units)):
                if keys[i] is not None and keys[i] == keys[j] and any(
                        mol.GetBondBetweenAtoms(a, b) for a in units[i] for b in units[j]):
                    units[i] |= units.pop(j)
                    keys.pop(j)
                    merged = True
                    break
            if merged:
                break
    return units


def core_is_the_amine_parent(mol, core_ring_atoms: Set[int], branch_atoms: Sequence[Sequence[int]],
                             core_amines: int = 1) -> bool:
    """True when the fused core is the parent amine of the groups on its amine nitrogens.

    (the Blue Book) names a secondary or tertiary amine as an N-substituted primary amine whose
    parent is chosen by the maximum number of principal characteristic groups (a group that carries a
    further amine nitrogen may be the parent of more amines), then the ring seniority of ("the
    general criteria for determining ring seniority given below are applied successively": (a) a heterocycle, (b) a
    nitrogen atom, (c) the heteroatom order, (d) more rings, (e) more skeletal atoms, (f) more heteroatoms, (g) the
    heteroatom order of all heteroatoms), ``bridged_fused_pin.selection.p44_2_1_key``, a ring assembly read whole
    (``_assembly_units``). The core keeps the PIN label when it carries more amine groups than a group can
    (``core_amines`` of the suffix against the one nitrogen it shares), or else when it outranks every ring
    system in the groups; on a tie the more substituted system is the parent, which this namer does
    not compare, so a tie is not certified either. A core that is itself one ring system of an assembly is not
    certified."""
    from .bridged_fused_pin.selection import p44_2_1_key, ring_systems
    core = {a for a in core_ring_atoms if mol.GetAtomWithIdx(a).IsInRing()}
    if not core:
        return False
    core_key = p44_2_1_key(mol, core)
    in_groups: Set[int] = set()
    for atoms in branch_atoms:
        if _amine_nitrogens(mol, atoms):
            return False
        in_groups.update(atoms)
    units = _assembly_units(mol, ring_systems(mol))
    if any(unit & core and not core >= unit for unit in units):
        return False       # the core is one part of a ring assembly: the assembly is the parent
    if core_amines > 1:
        return True        # the core carries more amines than any group on the nitrogen
    # the other parent amine is a ring system bonded to the nitrogen: one further along a group ('[(bipyridinyl)
    # methyl]') carries no amine of its own, and the carbon on the nitrogen is a chain, junior to a ring
    nitrogens = {nb.GetIdx() for a in core for nb in mol.GetAtomWithIdx(a).GetNeighbors()
                 if nb.GetIdx() not in core and nb.GetSymbol() == "N" and not nb.IsInRing()}
    on_nitrogen = {nb.GetIdx() for n in nitrogens for nb in mol.GetAtomWithIdx(n).GetNeighbors()
                   if nb.GetIdx() in in_groups}
    for unit in units:
        if unit & core or not unit <= in_groups or not unit & on_nitrogen:
            continue
        if not p44_2_1_key(mol, unit) > core_key:
            return False
    return True


def label_when_another_parent(mol, name: str, core_ring_atoms: Set[int], substituents) -> None:
    """Label ``name`` below the PIN when the fused core is not the parent amine (``core_is_the_amine_parent``)."""
    branches = (substituents or {}).get("amine_branch_atoms") or ()
    amines = len((substituents or {}).get("amino_substituents") or ())
    if branches and not core_is_the_amine_parent(mol, set(core_ring_atoms), branches, amines):
        from ..metrics.provenance import record_non_pin_label
        record_non_pin_label(name, _PARENT_RULE, _PARENT_DETAIL)
