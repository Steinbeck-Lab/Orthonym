"""Identical ring substituents get one group in the ring-prefix generator ('bis(2,3-dihydro-1,4-benzodioxin-6-yl)').

Heading "MULTIPLICATIVE PREFIXES 'DI', 'TRI', ETC. vs. 'BIS', 'TRIS', ETC." (the Blue Book): multiplicative
prefixes "are the principal method for describing a multiplicity of identical features of a structure in chemical names";
'bis(4,5-dihydrothiophen-2-yl)di(methyl)germane (PIN)'.

``composer._generate_ring_substituent_prefixes`` keys its groups by spelling. The fused-ring catalogue match covers one
fused ring system of the molecule, so of two identical fused groups the first is written by the catalogue writer and keyed
'(X)', the second by the general ring namer and keyed 'X': two groups, '(X)(X)methanone', or a lost copy downstream. This
module merges such keys after the loop, under a closed test:
- the spellings are equal apart from one pair of full enclosing marks;
- the atoms behind every copy are known: recorded by the general writer, or the catalogue match itself;
- every copy is the same group, indicated hydrogen and isotopes included (canonical isomeric SMILES of the whole group
  with its chain atom a dummy atom), no copy carries a stereocentre or a stereo double bond (copies that differ in
  descriptors are cited separately, heading "COMPOUNDS COMPOSED OF RINGS AND CHAINS", Example 1), and no copy
  carries a label of the labelled molecule whose skeleton is being named ("Different isotopic modifications on
  otherwise identical substituents ... cannot be combined together using multiplicative terms").
Anything else is left as it was. The merged key is the bare spelling with the writer's record, so the shared multiplier
chooser decides 'di' or 'bis' once for the group.
"""
from __future__ import annotations

from typing import Dict, List, Optional


def _bare(key) -> str:
    from .naming_utils import _is_fully_enclosed
    text = str(key)
    return text[1:-1] if text.startswith('(') and _is_fully_enclosed(text) else text


def _group_smiles(mol, ring_atoms, chain_set) -> Optional[str]:
    """Canonical isomeric SMILES of the whole substituent group that holds ``ring_atoms`` (everything reachable from
    them without entering the chain), its chain atom a dummy atom; None when the group carries stereo or a label."""
    from rdkit import Chem
    seen, stack, anchors = set(), list(ring_atoms), set()
    while stack:
        a = stack.pop()
        if a in seen:
            continue
        if a in chain_set:
            anchors.add(a)
            continue
        seen.add(a)
        stack.extend(n.GetIdx() for n in mol.GetAtomWithIdx(a).GetNeighbors())
    if any(mol.GetAtomWithIdx(a).GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED for a in seen | anchors) or any(
            b.GetStereo() != Chem.BondStereo.STEREONONE for b in mol.GetBonds()
            if b.GetBeginAtomIdx() in seen or b.GetEndAtomIdx() in seen):
        return None
    from .locant_omission import skeleton_label_on_atoms
    if skeleton_label_on_atoms(mol, seen, any_drawing=True):
        return None
    try:
        marked = Chem.RWMol(mol)
        for a in anchors:                    # a bare dummy: the chain atom's own hydrogens, charge and label are no part
            dummy = marked.GetAtomWithIdx(a)
            dummy.SetAtomicNum(0), dummy.SetIsotope(0), dummy.SetFormalCharge(0)
            dummy.SetNumExplicitHs(0), dummy.SetNoImplicit(True)
        return Chem.MolFragmentToSmiles(marked, atomsToUse=sorted(seen | anchors), isomericSmiles=True, canonical=True)
    except Exception:  # noqa: BLE001 -- no answer: no merge
        return None


def merge_identical_ring_groups(features, groups: Dict, group_atoms: Dict) -> None:
    """Merge, in place, the keys of ``groups`` (name -> locants) and ``group_atoms`` (name -> ring atom sets) that name
    the same ring substituent under the closed test of the module docstring."""
    from .prefix_derivation import derivation_of, with_derivation
    buckets: Dict[str, List] = {}
    for key in list(groups):
        buckets.setdefault(_bare(key), []).append(key)
    mol, chain_set = features.mol, set(features.principal_chain or ())
    for bare, keys in buckets.items():
        if len(keys) < 2:
            continue
        atom_sets: List[frozenset] = []
        for key in keys:
            recorded = list(group_atoms.get(key, ()))
            if not recorded and str(key) != bare:
                recorded = _catalogue_copy(features)     # the enclosed key of the fused catalogue writer
            if len(recorded) != len(groups[key]):
                break
            atom_sets.extend(recorded)
        else:
            smiles = {_group_smiles(mol, atoms, chain_set) for atoms in atom_sets}
            if len(smiles) != 1 or None in smiles:
                continue
            record = next((derivation_of(k) for k in keys if derivation_of(k) is not None), None)
            merged = with_derivation(bare, record)
            locants = [loc for k in keys for loc in groups.pop(k)]
            for k in keys:
                group_atoms.pop(k, None)
            groups[merged] = locants
            group_atoms[merged] = atom_sets


def _catalogue_copy(features) -> List[frozenset]:
    """The atoms of the fused ring system the catalogue match covers (one copy), or none."""
    from ..data.fused_heterocycles import match_fused_heterocycle_core
    match = match_fused_heterocycle_core(features.mol)
    return [frozenset(match[1].keys())] if match else []


__all__ = ["merge_identical_ring_groups"]
