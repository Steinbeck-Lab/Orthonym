"""The carbamate esters of one polyol (``rules.polyol_dicarbamate``): named before the carbamate handler, whatever class
the seniority table reads for the molecule (it reads none for the carbamates, or a junior class beside them: an amine, a
ketone, an alcohol), so a dicarbamate with such a group is reached too. Returns None where the builder declines; the
carbamate and ester family handlers follow."""
from __future__ import annotations

from typing import Any, Optional

from ..name_tree import NameTreeNode, NamingResult


def _is_polyol_dicarbamate(features: Any) -> bool:
    mol = getattr(features, "mol", None)
    if mol is None or getattr(features, "species_type", "neutral") != "neutral":
        return False
    from ...rules.polyol_dicarbamate import polyol_dicarbamate_matches
    try:
        return polyol_dicarbamate_matches(mol) is not None
    except Exception:  # noqa: BLE001 -- no reading: the next handler
        return False


def name_polyol_dicarbamate(features: Any, mol: Any = None, style: str = "pin") -> Optional[NamingResult]:
    from ...rules.polyol_dicarbamate import polyol_dicarbamate_name
    from ..candidate_pool import get_current_pool
    name = polyol_dicarbamate_name(features.mol)
    if not name or get_current_pool().add(name, "polyol_dicarbamate", features) is None:
        return None
    return NamingResult(name=name, tree=NameTreeNode(
        parent_stem=name, class_id="polyol_dicarbamate", iupac_section_cite="P-65.6.3.3.3.1", fragment_legacy=name),
        atom_to_locant_hint=None)


__all__ = ["name_polyol_dicarbamate", "_is_polyol_dicarbamate"]
