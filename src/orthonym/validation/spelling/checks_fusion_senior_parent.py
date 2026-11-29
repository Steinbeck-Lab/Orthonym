"""A fusion name whose parent component is a monocycle where a retained bicycle of the system is senior is no PIN.

 "Seniority criteria for selecting the parent component" (the Blue Book): "(b) a component containing
the greater number of rings"; '6H-pyrazino[2,3-b]carbazole (PIN) [carbazole (3 rings) is senior to quinoxaline (2
rings)]' (:12232); retained fused names are parent components ('benzo[g]quinoline (PIN)',:13978;
'4H-7λ5-pyrimido[1,2,3-cd]purin-7-ylium (PIN)',:41706). So '1H-naphtho[2,3-b]pyrrole' (PIN '1H-benzo[f]indole'),
'dipyrido[3,2-b:3',4'-d]pyridine' (a naphthyridine, or a multiparent '...dipyridine' name, is the PIN) and 'diimidazo[1,2-a:4',5'-d]pyrimidine' (a purine is
the parent) are correct names that are not the PIN.

Read, in one fusion word: a first-order component (its locants without primes before the colon) fused directly to the
parent, and the parent: 'naphtho[...]' on 'pyrrol' (indole, isoindole), 'pyrido[...]' on 'pyridin' (a naphthyridine or
quinolizine), 'imidazo[4,5-d|e]' on 'pyrimidin' (purine), 'pyrrolo[1,2-a]' on 'pyridin' or 'pyrrol' (indolizine, pyrrolizine),
'pyrazino[2,3-d]' on 'pyrimidin' (pteridine). A multiparent name ('benzo[1,2-c:4,5-c']dipyrrole'), a
higher-order component ('pyrido[2',3':4,5]thieno[2,3-b]pyridine') and 'naphtho' on rings without a retained benzo name
('naphtho[2,3-d][1,2,3]triazole') are not read.
"""
from __future__ import annotations

import re

from ..pin_spelling import SpellingFailure, register
from .models import P10

#: a first-order fusion bracket: '[2,3-b]', or a multiplied one '[3,2-b:3',4'-d]'
_FIRST = r"\[\d+,\d+-[a-z](?::\d+',\d+'-[a-z])*\]"
#: other first-order components between the one read and the parent ('pyrrolo[3,2-d]', '[1,2,4]triazolo[4,3-a]')
_BETWEEN = r"(?:(?:\[[\d,]+\])?[a-z]+?o" + _FIRST + r")*"
_SENIOR_BICYCLE = re.compile(
    r"(?<!')naphtho" + _FIRST + _BETWEEN + r"pyrrol(?!o)"
    r"|(?<!')(?:di)?pyrido" + _FIRST + _BETWEEN + r"pyridin(?!o)"
    r"|(?<!benz)(?<!')(?:di)?imidazo\[(?:[^\]]*:)?(?:4'?,5'?|5'?,4'?)-[de](?::[^\]]*)?\]" + _BETWEEN + r"pyrimidin(?!o)"
    r"|(?<!')pyrrolo\[1,2-a\]" + _BETWEEN + r"pyr(?:idin|rol)(?!o)"
    r"|(?<!')pyrazino\[(?:2,3|3,2)-d\]" + _BETWEEN + r"pyrimidin(?!o)")


@register('P-25.3.2.4')
def fusion_senior_parent_check(mol, name):
    """A failure when ``name`` fuses onto a monocyclic parent a component that, with it, forms a retained bicycle."""
    if not name or P10.search(name) or not _SENIOR_BICYCLE.search(name):
        return None
    return SpellingFailure('P-25.3.2.4', "a retained bicycle of the ring system (indole, naphthyridine, purine) has more "
                                         "rings than the monocyclic parent component and is the parent")
