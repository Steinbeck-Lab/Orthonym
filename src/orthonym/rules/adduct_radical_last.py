"""An adduct name with its radical component cited last, when OPSIN reads only that order.

OPSIN reads a radical component of an adduct name ('-yl', '-ylidene', '-ylidyne', and 'dihydrogen' as well) only as
the LAST component; anywhere else it reads it as a prefix of the next one (``adducts.readable_component_order``). The
body of the adduct naming refused such a name before ``readable_component_order`` could move the component
('pentan-1-ol—...—methanol—boranuidyl—magnesium(2+) (1/1/1/1/1/2/1)' fails, '...—magnesium(2+)—boranuidyl' reads):
its read-back check accepts the order twins of ``validation.twin_spellings.component_order_twins`` only up to
``_MAX_ROTATED`` (6) components, so a mixture of seven or more parts with one boranyl or ylidene part was named
nowhere. The order of the components of an adduct name carries no structure "Organic
adducts", the Blue Book), and an adduct name with a radical component is no PIN "General organic
method for naming Lewis adducts",:37556, "these 'adduct names' are not PINs"), so the moved name is recorded below
the PIN label. It ships only when OPSIN reads it back to exactly the drawn structure (``_parse_reproduces_depiction``).
Only where the OPSIN in use reads adducts with a radical component (``opsin_capabilities.radical_adduct_enabled``).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from rdkit import Chem

#: the most radical components tried (each move is one OPSIN read)
_MAX_MOVED = 3


def _radical_indices(ordered: List[Tuple[str, int]], frag_mols: Dict[str, Chem.Mol]) -> List[int]:
    """Indices of the components OPSIN reads only in the last position: a fragment with an unpaired electron, or
    dihydrogen. A bare metal atom ('[K]', '[Ir]', to which RDKit gives unpaired electrons) is cited by its element name
    ('potassium', 'iridium(0)'), which OPSIN reads in any position, so it is not moved."""
    from .adducts import _is_metal_atom_fragment
    out = []
    for i, (smi, _count) in enumerate(ordered):
        fm = frag_mols.get(smi)
        if smi == "[HH]":
            out.append(i)
        elif fm is not None and any(a.GetNumRadicalElectrons() for a in fm.GetAtoms()) and not (
                _is_metal_atom_fragment(fm) and fm.GetAtomWithIdx(0).GetTotalNumHs() == 0):
            out.append(i)
    return out


def radical_last_drawn_name(ordered: List[Tuple[str, int]], spellings: List[Optional[List[Tuple[str, int]]]],
                            frag_mols: Optional[Dict[str, Chem.Mol]], mol) -> Optional[str]:
    """The adduct name of the first of ``spellings`` (lists of (name, count) in the order of ``ordered``) with one
    radical component moved to the end that OPSIN reads back as drawn; None otherwise."""
    from orthonym.opsin_capabilities import radical_adduct_enabled
    if not radical_adduct_enabled():
        return None
    if frag_mols is None:
        frag_mols = {smi: Chem.MolFromSmiles(smi) for smi, _count in ordered}
    radicals = _radical_indices(ordered, frag_mols)
    if not radicals or len(radicals) > _MAX_MOVED:
        return None
    from .adducts import _assemble_adduct_name, _parse_reproduces_depiction
    for named in spellings:
        if not named or len(named) != len(ordered):
            continue
        for k in radicals:
            if k == len(named) - 1:
                continue        # already last: the order the caller tried
            moved = [named[i] for i in range(len(named)) if i != k] + [named[k]]
            name = _assemble_adduct_name(moved)
            if _parse_reproduces_depiction(name, mol):
                from orthonym.metrics.provenance import record_non_pin_fragment
                record_non_pin_fragment(name)
                return name
    return None


def radical_last_for_refused(ordered: List[Tuple[str, int]], named: List[Tuple[str, int]],
                             frag_mols: Dict[str, Chem.Mol], mol) -> Optional[str]:
    """:func:`radical_last_drawn_name` over the spellings an adduct naming tried before it refused: the components as
    named, with each neutral metal atom cited with the oxidation number zero, and with the oxidation numbers of the
    covalently bonded metals. Called only where the naming would return None, so no name that ships today changes."""
    from .adducts import _zero_metal_named
    from .adduct_stock_number import stock_numbered
    zeroed = _zero_metal_named(ordered, named, frag_mols)
    try:
        stocked = stock_numbered(ordered, zeroed or named, frag_mols)
    except Exception:  # noqa: BLE001 -- no stock spelling: the other spellings are still tried
        stocked = None
    return radical_last_drawn_name(ordered, [named, zeroed, stocked], frag_mols, mol)
