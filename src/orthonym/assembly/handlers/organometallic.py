"""a phase organometallic handler — + + Salzer 1999.

SECOND tree-emitting handler in Orthonym (first was simple_molecule.py
from a phase Plan-10). Mirrors that file's shape per internal notes +
+ internal notes-ORGM.md

The handler is OUTER-CFR-only (per + a phase): it does
NOT add an inner-dispatch entry; the CFR-level ORGANOMETALLIC entry at
priority 50 routes here BEFORE SALT@100.

Byte-identical contract per internal notes: name_tree_to_string(result.tree)
== result.name for ALL non-None returns.

Cascade-continuation on None preserved per internal notes: any failure
(mol is None; metal_complex is None; multimetal compound; ValueError
from hapticity; result is None) returns None so CFR cascade falls
through to SALT@100 → ... → GENERAL.

Anti-patterns to avoid (PATTERNS lines 499-503):
- NEVER mutate features or mol inside the handler — predicate + handler
  purity (hard invariant).
- NEVER catch ALL exceptions; only catch ValueError from compute_hapticity
  per RESEARCH lines 540-544 to signal cascade-continuation.
- NEVER emit a tree whose name_tree_to_string(tree) does NOT byte-equal
  result.name — internal notes + RESEARCH line 757 byte-identical contract.
"""

from __future__ import annotations

from typing import Any, Optional

from ..name_tree import NameTreeNode, NamingResult


def name_organometallic(
    features: Any, mol: Any = None, style: str = "pin",
) -> Optional[NamingResult]:
    """a phase ORGM handler; CFR-routed at priority 50.

    Per internal notes: returns Optional[NamingResult] with tree populated
    when result is non-None. The CFR shim _handle_organometallic in
    routing/dispatch_table.py extracts result.name as Optional[str].

    Tier-1 fast path: retained-PIN lookup for style="pin" — ferrocene,
    ruthenocene, etc. Tier-1 systematic + Tier-2/3/4 forms go through
    the systematic-assembly path.

    Cascade-continuation on None per internal notes: any failure (mol is
    None; metal_complex is None; multimetal; ValueError from hapticity;
    result is None) returns None so CFR cascade falls through to
    SALT@100 → ... → GENERAL.
    """
    from rdkit import Chem

    if mol is None:
        return None

    # Lazy imports avoid circular dependency at module import time.
    from ...data.organometallics import RETAINED_METALLOCENES
    from ...perception.metals import detect_metal_complex, detect_metallacycle
    from ...rules.organometallics import (
        _assemble_metallacycle,
        assemble_organometallic_name,
        organometallic_charge_conserved,
    )

    # W8-P9 Task 9.5: a metal RING atom (metallacycle) is checked
    # FIRST — detect_metal_complex's Tier-3 sigma-ligand walker would
    # otherwise try to fold the whole ring backbone into one "ligand"
    # fragment (a topology _ligand_name_from_atoms cannot name), returning
    # None and cascading past this handler entirely (the Pt-metallacycle
    # atom-drop leak; backstopped by the Task 9.2 veto, but the metallacycle
    # namer below now supplies the correct name instead of just failing
    # closed).
    metallacycle_info = detect_metallacycle(mol)
    if metallacycle_info is not None:
        try:
            mc_result = _assemble_metallacycle(metallacycle_info, mol, style=style)
        except ValueError:
            return None
        if mc_result is None:
            return None  # narrow builder declined -- cascade (Task 9.2 backstops)
        full_name, _metal_part, _tree_nodes = mc_result
        if not organometallic_charge_conserved(full_name, mol):
            return None  # the name states a different net charge than the input
        tree = NameTreeNode(
            parent_stem=full_name,
            class_id='organometallic',
            iupac_section_cite='P-69.4 (skeletal replacement)',
        )
        return NamingResult(name=full_name, tree=tree, atom_to_locant_hint=None)

    metal_complex = detect_metal_complex(mol)
    if metal_complex is None:
        return None
    if metal_complex.is_multimetal:
        return None  # Risk R-08: a phase territory

    # Tier-1 fast path: retained PIN lookup for style="pin"
    canon_smi = Chem.MolToSmiles(mol)
    if style == "pin" and canon_smi in RETAINED_METALLOCENES:
        retained_name = RETAINED_METALLOCENES[canon_smi]
        tree = NameTreeNode(
            parent_stem=retained_name,
            class_id='organometallic',
            iupac_section_cite='P-69 / Salzer §5.4',
        )
        return NamingResult(name=retained_name, tree=tree, atom_to_locant_hint=None)

    # Systematic assembly path (also covers style="pin" for compounds
    # without retained PIN, e.g. Tier-2/3/4 + Tier-1 systematic style)
    try:
        result = assemble_organometallic_name(metal_complex, mol, style=style)
    except ValueError:
        # Per internal notes honest-fail-on-data: hapticity/naming failure
        # cascades to next CFR entry.
        return None

    if result is None:
        return None  # cascade to SALT@100

    full_name, _metal_name_part, _ligand_tree_nodes = result
    # 0-wrong charge-conservation veto (leads program N8c): the name must state
    # the net charge of the whole input, whichever assembler branch built it. A
    # dot-separated, charge-imbalanced input otherwise ships the neutral
    # complex's name (see organometallic_charge_conserved).
    if not organometallic_charge_conserved(full_name, mol):
        return None  # cascade to SALT@100
    # Use flat tree with full name as parent_stem to satisfy the byte-identical
    # round-trip contract (name_tree_to_string(tree) == result.name).
    # internal notes allows the metal_name_part + prefixes structure too; the
    # flat representation is the minimal compliant form. Sub-tree structure
    # can be refined in a phase+ if downstream consumers need it.
    tree = NameTreeNode(
        parent_stem=full_name,
        class_id='organometallic',
        iupac_section_cite='P-69 / IR-10 / Salzer 1999',
    )
    return NamingResult(name=full_name, tree=tree, atom_to_locant_hint=None)


__all__ = ["name_organometallic"]
