"""A completely and uniformly halogenated alkanoyl unit (an ester, salt or anion word, an acyl halide, an acyl or
acyloxy prefix) that cites its locants is no PIN.

 (the Blue Book): "All locants are omitted in compounds or substituent groups in which all
substitutable positions are completely substituted or modified, for example, by hydro, in the same way. Except for
hydrogen atoms attached to chalcogen atoms, such as in acids, alcohols, and to the carbon atoms of formyl groups
(aldehydes), all hydrogen atoms are considered substitutable"; 'heptafluorobutanoic acid (PIN)' (:3017). An alkanoyl
group of n carbons has 2n-1 substitutable hydrogen atoms, and its ester, carboxylate, acyl halide and acyl group carry
no other one. So 'methyl 2,2,3,3,4,4,4-heptafluorobutanoate' and '2,2,3,3,4,4,4-heptafluorobutanoyl chloride' are
correct names that are not the PIN ('methyl heptafluorobutanoate'). An amide keeps its locants: its N-H atoms are
substitutable ('2,2,3,3,3-pentafluoropropanamide').

Read: an unbranched alkane acid unit (2 to 20 carbons) ending in '-oate', '-oyl', '-oic acid', '-oic anhydride' or the
thio forms '-ethioate' / '-ethioyl', directly preceded by one halogen prefix whose multiplier is 2n-1 and which cites a
locant set.
"""
from __future__ import annotations

import re

from ..pin_spelling import SpellingFailure, register

_STEMS = {'eth': 2, 'prop': 3, 'but': 4, 'pent': 5, 'hex': 6, 'hept': 7, 'oct': 8, 'non': 9, 'dec': 10,
          'undec': 11, 'dodec': 12, 'tridec': 13, 'tetradec': 14, 'pentadec': 15, 'hexadec': 16, 'heptadec': 17,
          'octadec': 18, 'nonadec': 19, 'icos': 20}
_COUNTS = {'tri': 3, 'penta': 5, 'hepta': 7, 'nona': 9, 'undeca': 11, 'trideca': 13, 'pentadeca': 15,
           'heptadeca': 17, 'nonadeca': 19, 'henicosa': 21, 'tricosa': 23, 'pentacosa': 25, 'heptacosa': 27,
           'nonacosa': 29, 'hentriaconta': 31, 'tritriaconta': 33, 'pentatriaconta': 35, 'heptatriaconta': 37,
           'nonatriaconta': 39}
#: the acid unit: '-oate', '-oyl', '-oic acid', '-oic anhydride' / '-oic) anhydride', and the thio acid forms
#: '-ethioate' / '-ethioyl' (an S-ester or thioacyl group has no other substitutable hydrogen either)
_UNIT = re.compile(r"(?<![\w,'])(\d+(?:,\d+)+)-(" + "|".join(sorted(_COUNTS, key=len, reverse=True)) +
                   r")(fluoro|chloro|bromo|iodo)(" + "|".join(sorted(_STEMS, key=len, reverse=True)) +
                   r")an(?:oate|oyl|oic acid|oic\)? anhydride|ethioate|ethioyl)(?![a-z])")


@register('P-14.3.4.5')
def perhalo_acyl_locant_check(mol, name):
    """A failure when a completely and uniformly halogenated alkanoyl unit of ``name`` cites its locants."""
    if not name or 'an' not in name:          # no P10 guard: its 'osyl' also matches 'icosyl', and _UNIT is narrow
        return None
    for m in _UNIT.finditer(name):
        n = _STEMS[m.group(4)]
        count = _COUNTS[m.group(2)]
        if count == 2 * n - 1 and len(m.group(1).split(',')) == count:
            return SpellingFailure('P-14.3.4.5', f"'{m.group(0)}' is completely substituted in the same way; all its "
                                                 "locants are omitted ('heptafluorobutanoic acid (PIN)')")
    return None
