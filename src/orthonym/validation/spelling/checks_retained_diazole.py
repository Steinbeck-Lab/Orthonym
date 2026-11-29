"""A Hantzsch-Widman name for a ring that has a retained name is no PIN: pyrazole and imidazole.

 "Retained names of heteromonocycles" (the Blue Book): "Retained names for 'mancude' heteromonocycles
... are listed in Table 2.2"; 'imidazole (1H-isomer shown; the PIN is 1H-imidazole)' (:8131), 'pyrazole (1H-isomer
shown; the PIN is 1H-pyrazole)' (:8154), 'pyrazolidine (PIN)' (:8198), 'imidazolidine (PIN)' (:8207). The other
isomers keep the retained name with their indicated hydrogen, as '2H-pyran' and '4H-pyran' do. So '4H-1,2-diazole'
(PIN '4H-pyrazole'), '2H-1,3-diazole' (PIN '2H-imidazole') and '4,5-dihydro-3H-1,2-diazole' (PIN
'4,5-dihydro-3H-pyrazole') are correct names that are not the PIN.

Read: the name cites '1,2-diazol' or '1,3-diazol' as a ring of its own (not part of 'thiadiazole', 'oxadiazole' or a
fusion name built on 'imidazo' or 'pyrazolo'), or '[1,2]diazol' / '[1,3]diazol' in brackets (a phane amplificant
'[1,2]diazola', a fusion or spiro component); a lambda locant on the ring ('1λ4,2-diazole') does not match.
"""
from __future__ import annotations

import re

from ..pin_spelling import SpellingFailure, register
from .models import P10

_HW_DIAZOLE = re.compile(r"(?:(?<![a-z\]])(?:\d+[aH]*-)?1,[23]-|\[1,[23]\])diazol(?:e|idin|in|-|yl|ium|ate|id|a)")


#: the other retained heteromonocycles of Table 2.2 whose names are PINs, in their Hantzsch-Widman form: pyridazine,
#: pyrimidine and pyrazine ('1,2-/1,3-/1,4-diazine'), piperazine ('1,4-diazinane'), pyrrolidine ('azolidine'), piperidine
#: ('azinane'), morpholine and thiomorpholine ('1,4-oxazinane', '1,4-thiazinane'): 'pyrrolidine (PIN)', 'morpholine
#: (PIN)', 'thiomorpholine (S instead of O) (PIN)', 'piperidine (PIN)' (the Blue Book-8200). '1,2-diazinane' and
#: '1,3-diazinane' have no retained name and are not read.
_HW_OTHER = re.compile(r"(?:(?<![a-z\]])(?:\d+[aH]*-)?1,[234]-diazin(?!an)"
                       r"|(?<![a-z\]])1,4-diazinan"
                       r"|(?<![a-z\]])1,4-(?:ox|thi|selen|tellur)azinan"
                       r"|(?<![a-z\]\[,\d])(?<!\d-)az(?:olidin|inan))")


@register('P-22.2.1')
def retained_diazole_check(mol, name):
    """A failure when ``name`` names a pyrazole or imidazole ring by its Hantzsch-Widman name."""
    if not name or P10.search(name) or not (_HW_DIAZOLE.search(name) or _HW_OTHER.search(name)):
        return None
    return SpellingFailure('P-22.2.1', "the ring has a retained name (pyrazole, imidazole, pyrimidine, pyrazine, "
                                       "pyrrolidine, piperidine, piperazine, morpholine, ...), which the PIN uses")
