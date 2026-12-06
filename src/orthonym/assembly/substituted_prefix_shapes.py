"""Three spellings of a substituted (compound) prefix that the bare-string reader of ``naming_utils`` did not read.

``naming_utils.is_substituted_substituent`` decides 'bis' against 'di' from the writer's record, from the structure, or,
for a writer that passes neither, from the name. The rule at the Blue Book: 'bis', 'tris', ... for
"compound or complex (i.e. substituted) prefixes"; heading "GENERAL METHODOLOGY",: "Compound and mixed
substituent prefixes require the derived multiplying terms 'bis', 'tris', 'tetrakis'". Each shape below is closed:
- 'R-peroxy' ('methylperoxy'; 'butylperoxy' once the italic prefix is set aside): heading "Peroxides, disulfides, diselenides, and ditellurides"
  "substitutively, by combining the prefix name for R′ additively with 'peroxy' giving the prefixes 'R′-peroxy'";
- a multiplier before an italic prefix at the front, then a parent group ('di-tert-butylphosphanyl',
  'di-tert-butylamino'; 'bis(dimethylphosphanyl)phosphinous acid (PIN)'); a bare 'di-tert-butyl' is not read;
- a retained acyl prefix after the leading locant, then a second locanted prefix ('3-formyl-4-nitrophenyl').
"""
from __future__ import annotations

import re

_MULTIPLIED_ITALIC = re.compile(r'^(?:di|tri|tetra)-?((?:tert|sec)-[a-z].*)$')
_ACYL_THEN_LOCANT = re.compile(r'^\d+[a-z]?-([a-z]+)-\d')
#: an acyl-peroxy group ('acetylperoxy', 'benzoylperoxy'): a peroxy ester written as a prefix, not read here (lead)
_ACYL_PEROXY = re.compile(r'(?:oyl|acetyl|formyl|carbonyl|sulfonyl|sulfinyl|phosphoryl)peroxy$')


def substituted_by_shape(lowered: str) -> bool:
    """Is the lower-case prefix name ``lowered`` substituted by one of the three closed shapes above?"""
    from .naming_utils import _RETAINED_ACYL_GROUPS, _is_single_simple_unit, strip_italicized_structural_prefix
    if lowered.endswith('ylperoxy') and len(lowered) > 8 and not _ACYL_PEROXY.search(lowered):
        return True
    m = _MULTIPLIED_ITALIC.match(lowered)
    if m:
        rest, _ = strip_italicized_structural_prefix(m.group(1))
        if rest and not _is_single_simple_unit(rest.lower()):
            return True
    m = _ACYL_THEN_LOCANT.match(lowered)
    return bool(m) and m.group(1) in _RETAINED_ACYL_GROUPS


__all__ = ["substituted_by_shape"]
