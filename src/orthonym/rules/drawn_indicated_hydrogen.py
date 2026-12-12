"""Which numbering of a catalogued ring system keeps its indicated hydrogen where the structure draws it.

A ring-yl writer maps a catalogue ring system (the fixed numbering of '1H-1,3-benzimidazole') onto the drawn ring
atoms and picks, among the mappings the ring graph allows, the one with the lowest free-valence locant. The ring graph
of 1H-benzimidazole has a symmetry that swaps its two nitrogens; the drawing does not, because one nitrogen carries the
hydrogen. A mapping that puts the catalogue's '1H' on the other nitrogen names the other tautomer
('1H-1,3-benzimidazol-5-yl' for a ring drawn with its N-H beside position 6). Both tautomers have one standard
InChIKey, so no key check sees the swap; a mixture name, which must reproduce the drawing, then fails.

The numbering criteria of the book put indicated hydrogen before free valences ("NUMBERING", the Blue Book,
"(b) indicated hydrogen ..." before "(c) principal characteristic groups and free valences"; '2H-pyran-6-carboxylic
acid (PIN)'). The atom that carries the hydrogen is fixed by the structure, so the free valence takes the locant
that numbering gives it: '1H-1,3-benzimidazol-6-yl'.
"""
from __future__ import annotations

import re
from typing import Any, Mapping

#: the indicated-hydrogen locants a catalogue name starts with: '1H-' in '1H-1,3-benzimidazole', '1H,3H-' in a name
#: with two
_LEADING_IH = re.compile(r"^((?:\d+[a-z]?H)(?:,\d+[a-z]?H)*)-")


def _carries_hydrogen_position(mol, idx: int) -> bool:
    """True when ring atom ``idx`` is drawn as an indicated-hydrogen position: a heteroatom with a hydrogen, or a
    neutral three-connected ring nitrogen whose hydrogen a substituent or the free valence replaces ('1-methyl-1H-
    pyrrole', '1H-indol-1-yl'); a carbon with single bonds only (the CH2 of '4H-pyran')."""
    atom = mol.GetAtomWithIdx(idx)
    if atom.GetSymbol() != "C":
        if atom.GetTotalNumHs() >= 1:
            return True
        return atom.GetSymbol() == "N" and atom.GetFormalCharge() == 0 and atom.GetDegree() == 3
    return not atom.GetIsAromatic() and all(b.GetBondTypeAsDouble() == 1.0 for b in atom.GetBonds())


def misplaced_indicated_hydrogen(mol, name: str, numbering: Mapping[int, Any]) -> int:
    """How many indicated-hydrogen locants of the catalogue ``name`` fall, under ``numbering`` (ring atom -> locant),
    on an atom the structure does not draw as a hydrogen position. 0 for a name without indicated hydrogen, and for
    the numbering that keeps the drawn tautomer. A writer ranks its candidate numberings by this count first, so the
    drawn tautomer is named wherever one of its numberings has it; where none has, the order is the writer's own as
    before."""
    match = _LEADING_IH.match(name or "")
    if not match:
        return 0
    at = {"".join(map(str, loc)) if isinstance(loc, tuple) else str(loc): idx for idx, loc in numbering.items()}
    return sum(1 for part in match.group(1).split(",")
               if part[:-1] not in at or not _carries_hydrogen_position(mol, at[part[:-1]]))
