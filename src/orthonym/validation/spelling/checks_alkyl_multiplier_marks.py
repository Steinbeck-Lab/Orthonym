"""Spelling check: a multiplied long alkyl group whose name begins with a multiplying syllable (registered with
:func:`orthonym.validation.pin_spelling.register`).

Heading "Parentheses (round brackets)", rule (c): enclosing marks follow a multiplying prefix before "simple substituent
prefixes and functionalized parent hydrides beginning with a multiplicative prefix" (the Blue Book): 'di(dodecyl)
silane (PIN)' (the Blue Book), '1,4-di(tridecyl)benzene (PIN)' (the Blue Book), '1,3,5-tri(decyl)cyclohexane
(PIN) (not 1,3,5-tris(decyl)cyclohexane)' (the Blue Book). So a bare 'didodecyl', 'ditricosyl' or 'didecyl' is no
PIN. For 'undecyl' and 'henicosyl' the book prints neither spelling and the rule reads two ways ('un-', 'hen-' as a
multiplying syllable or not, heading "The prefix mono", the Blue Book), so both 'diundecyl' and 'di(undecyl)' stay
below the PIN. 'icosyl' begins with no multiplying term, as 'nonyl' does ('2,4,6,8-tetranonyl-...-octol (PIN)',
the Blue Book), so 'diicosyl' is not read.

The name side only: a multiplier followed directly by one of these stems can never be one group ('diundecyl' is two
undecyl groups), so the text test is safe; single groups ('tridecyl', 'tetradecyl', 'tricosyl', 'icosyl') are not read.
"""
from __future__ import annotations

import re

from ..pin_spelling import SpellingFailure, register

_MULT = r'(?:^|(?<=[-(\[\s,]))(?:di|tri|tetra|penta|hexa)'
_CONTESTED = re.compile(_MULT + r'\(?(?:undecyl|henicosyl)')
_FORCED_BARE = re.compile(_MULT + r'(?:(?:do|tri|tetra|penta|hexa|hepta|octa|nona)(?:decyl|cosyl))'     # not 'triacontyl': 'tetratriacontyl' is one C34 group
                          r'|(?:^|(?<=[-(\[\s,]))didecyl')


@register('P-16.3.4')
def alkyl_multiplier_marks_check(mol, name):
    """A bare multiplied long alkyl group that takes enclosing marks, or a multiplied group with two readings."""
    if not name:
        return None
    if _CONTESTED.search(name):
        return SpellingFailure('P-16.3.4', "a multiplied 'undecyl' or 'henicosyl' group reads two ways (the "
                                           "book prints neither spelling), so neither is a PIN")
    if _FORCED_BARE.search(name):
        return SpellingFailure('P-16.3.4', "a multiplied alkyl group whose name begins with a multiplying syllable is "
                                           "enclosed ('di(dodecyl)')")
    return None
