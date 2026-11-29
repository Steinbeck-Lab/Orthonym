"""A substituted ethenyl prefix that cites a locant of its own and leaves out the free-valence locant is no PIN.

 "Citation of locants" (the Blue Book): "if any locants are essential... then all locants must be cited
for... that structural unit"; (:2953), "In the following examples locants are needed": '2-chloroethen-1-yl
(preferred prefix) 2-chlorovinyl' (:3003); (:17366): "The preferred IUPAC name is 2-phenylethen-1-yl"; and
'(2R)-2-bromo-2-{4-[(E)-2-{...}ethen-1-yl]phenyl}propanoic acid (PIN)' (:50807). So '2-phenylethenyl',
'2-(4-chlorophenyl)ethenyl' and '1-phenylethenyl' are correct prefixes that are not the preferred prefix
('2-phenylethen-1-yl', '1-phenylethen-1-yl'); where no isomer exists all locants go ('trichloroethenyl', 'oxoethenyl
(preferred prefix)':2983), so '1,2,2-triphenylethenyl' is not the preferred prefix either. A substituted ethynyl
group never has an isomer (its one substituent can only sit on C2), so it cites no locant: 'chlorodiazenyl (preferred
prefix)' and 'ethylidenehydrazinyl (preferred prefix) (not 2-ethylidenehydrazin-1-yl)',:2953-2988),
'bromoethyne (PIN)' (:4995); '2-phenylethynyl' is not the preferred prefix 'phenylethynyl'.

A unit that opens with a bare 'R'/'S' descriptor ('[(S)-oxiranylethynyl]') is no PIN either: "In preferred IUPAC names,
stereodescriptors, preceded by a locant, must be cited",:44624); a bare '(E)' is the book's own form
('[(E)-2-{...}ethen-1-yl]',:50807).

Read: an enclosed prefix unit (from its opening mark to the closing mark right after 'ethenyl'), with a leading
stereodescriptor left aside, that starts with a locant. 'ethenylidene', 'ethen-1-yl', an unenclosed 'ethenyl' (its
locant is the locant of the parent) and a unit that does not end in 'ethenyl' are not read.
"""
from __future__ import annotations

import re

from ..pin_spelling import SpellingFailure, register
from .models import P10

_UNIT_END = re.compile(r"eth(?:en|yn)yl(?=[)\]}])")
_STEREO = re.compile(r"^\((?:[0-9]*[EZRSrsξΞ]|[0-9]+[EZRS](?:,[0-9]+[EZRS])+)\)-")


def _unit_before(name, end):
    """The text of the enclosed unit that ends at ``end``, from just after its opening mark, or None."""
    depth, i = 0, end
    while i > 0:
        ch = name[i - 1]
        if ch in ')]}':
            depth += 1
        elif ch in '([{':
            if depth == 0:
                return name[i:end]
            depth -= 1
        i -= 1
    return None


@register('P-14.3.3')
def ethenyl_free_valence_locant_check(mol, name):
    """A failure when an enclosed substituted ethenyl unit cites a locant and not its free-valence locant, or an
    enclosed substituted ethynyl unit cites any locant."""
    if not name or ('ethenyl' not in name and 'ethynyl' not in name) or P10.search(name):
        return None
    for m in _UNIT_END.finditer(name):
        unit = _unit_before(name, m.end())
        if unit is None:
            continue
        if re.match(r"\([RSrs]\)-", unit):
            return SpellingFailure('P-91.2.1.2.1', f"'{unit}' cites a stereodescriptor without its locant; in preferred "
                                                   "IUPAC names stereodescriptors are preceded by a locant (:44624)")
        unit = _STEREO.sub('', unit)
        if re.match(r"\d", unit):
            return SpellingFailure('P-14.3.3', f"'{unit}' cites a locant of the ethenyl group and not its free-valence "
                                               "locant; the preferred prefix is '...ethen-1-yl' (all locants cited) "
                                               "or carries no locant at all ('phenylethynyl')")
    return None
