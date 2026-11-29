"""A diamide of oxalic acid named on the parent 'ethanediamide' is no PIN: the PIN parent is 'oxamide'.

 "Amide names formed by modifying retained names of acids", (the Blue Book): "Only the
following four retained names are preferred IUPAC names and can be substituted. The name 'oxamide' is a contracted
name from 'oxalamide' and substitution on the nitrogen atoms is allowed"; 'H2N-CO-CO-NH2 oxamide (PIN)'; 'oxamide
(PIN) (substitution allowed; see oxalic diamide' (Table 2.8,:17738); 'N1,N2-bis(cyanomethyl)oxamide
(PIN)',:33087). The book never writes 'ethanediamide'. So 'N1,N2-dimethylethanediamide' is a correct
name that is not the PIN 'N1,N2-dimethyloxamide' (OPSIN 2.9.0 does not read that form, so the name keeps its spelling
below the PIN label).

Read: the word 'ethanediamide' as the parent of the name or of one part of it.
"""
from __future__ import annotations

import re

from ..pin_spelling import SpellingFailure, register
from .models import P10

_ETHANEDIAMIDE = re.compile(r"(?<!m)ethanediamide(?![a-z])")   # not 'methanediamide'


@register('P-66.1.1.1.2.1')
def oxamide_parent_check(mol, name):
    """A failure when ``name`` cites 'ethanediamide' as its parent."""
    if not name or 'ethanediamide' not in name or P10.search(name) or not _ETHANEDIAMIDE.search(name):
        return None
    return SpellingFailure('P-66.1.1.1.2.1', "the diamide of oxalic acid takes the retained parent 'oxamide' in the "
                                             "preferred IUPAC name ('N1,N2-bis(cyanomethyl)oxamide (PIN)')")
