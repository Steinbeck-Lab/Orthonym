"""A fusion name that writes a 1,2- or 1,3-azole component without its bracketed locants is no PIN.

 "Heteromonocycles" (the Blue Book): "The names 'isothiazole', 'isoxazole', 'thiazole', and 'oxazole',
although permitted in general nomenclature, are not recommended for the names of components in preferred IUPAC fusion
names. The Hantzsch-Widman names 1,2-thiazole, 1,2-oxazole, 1,3-thiazole, and 1,3-oxazole, respectively, must be used;
the locants are enclosed in square brackets in the completed fusion name"; '2H-[1,2]oxazolo[5,4-c][1,3]oxazolo[3,2-a]
pyridine (PIN)' (:13074). So 'oxazolo[4,5-c]pyridin-2(3H)-one' (PIN '[1,3]oxazolo[4,5-c]pyridin-2(3H)-one') and
'5,6-dihydro-4H-cyclopenta[d]thiazol-2-amine' (PIN '5,6-dihydro-4H-cyclopenta[d][1,3]thiazol-2-amine') are correct
names that are not the PIN.

Read, in a name: an 'iso' azole stem ('isoxazol', 'isothiazol'); an azole fusion prefix '...azolo[' without '[1,2]' or
'[1,3]' in front of it; an azole parent component written right after a fusion bracket that is not '[1,2]' or '[1,3]'
('[d]thiazol'). Hantzsch-Widman names with more heteroatoms ('dioxazole', 'oxathiazole'), '1,3-thiazol-2-yl' and
benzo names ('1,3-benzothiazole') are not read.
"""
from __future__ import annotations

import re

from ..pin_spelling import SpellingFailure, register
from .models import P10

_STEM = r"(?:thi|ox|selen|tellur)azol"
_ISO = re.compile(r"iso(?:thi|x|selen|tellur)azol")
#: not after '[1,2]' / '[1,3]', a bracketed benzo name ('[1,3]benzothiazolo[', '[1,2]benzoxazolo[6,5-g]quinoline (PIN)',
#::13447), a bracketed multiplied Hantzsch-Widman name ('[1,2,4]dithiazolo') or an 'a' prefix ('oxathiazolo')
_PREFIX = re.compile(r"(?<!\[1,2\])(?<!\[1,3\])(?<!\]benz)(?<!\]benzo)(?<!\]di)(?<!a)" + _STEM + r"o\[")
_PARENT = re.compile(r"(?<!\[1,2)(?<!\[1,3)\]" + _STEM)


@register('P-25.3.2.1.2')
def fusion_azole_component_check(mol, name):
    """A failure when ``name`` writes an oxazole or thiazole fusion component without its bracketed locants."""
    if not name or P10.search(name):
        return None
    if not (_ISO.search(name) or _PREFIX.search(name) or _PARENT.search(name)):
        return None
    return SpellingFailure('P-25.3.2.1.2', "a 1,2- or 1,3-oxazole or thiazole fusion component is written with its "
                                           "locants in square brackets ('[1,3]thiazolo', '[1,2]oxazolo')")
