"""A fusion name of two identical rings whose other choice of parent gives an earlier fusion letter is no PIN.

"General principles" (the Blue Book): "Isomers are distinguished by lettering, continuously, each
peripheral side of the parent component ... beginning with a for the side numbered '1,2', b for '2,3' etc.. To the
letter as early in the alphabet as possible that denotes the side where the fusion occurs are prefixed ... the locants
of the attached component". When both components are the same ring, either can be the parent; the fused bond of the
attached ring then gives the letter. So 'pyrano[3,2-c]pyran' (the fused bond is side b of the attached pyran) is named
'pyrano[4,3-b]pyran' in a PIN.

Read: a two-component name of identical rings ('pyrano[i,j-L]pyran', 'furo[...]furan', 'thieno[...]thiophene', ...)
with adjacent locants i, j, no other fusion component in front of it (no ']' before the prefix) and the parent not
continued by a longer ring name; flagged when the attached ring's side letter for i, j is earlier than L.
"""
from __future__ import annotations

import re

from ..pin_spelling import SpellingFailure, register
from .models import P10

_PAIRS = (('pyrano', 'pyran'), ('thiopyrano', 'thiopyran'), ('furo', 'furan'), ('thieno', 'thiophen'),
          ('selenopheno', 'selenophen'), ('pyrrolo', 'pyrrol'), ('imidazo', 'imidazol'), ('pyrazolo', 'pyrazol'),
          ('pyrimido', 'pyrimidin'), ('pyrazino', 'pyrazin'), ('pyridazino', 'pyridazin'), ('oxepino', 'oxepin'),
          ('azepino', 'azepin'), ('thiepino', 'thiepin'))
#: the prefix stands at the start of the fusion word: after a non-letter or a 'hydro' prefix, never inside a longer
#: component name ('thiopyrano[3,2-c]pyran': pyran is the senior parent there, O > S)
_PAIR_RE = [re.compile(r"(?:(?<=hydro)|(?<![A-Za-z\]']))" + re.escape(pre) + r"\[(\d+),(\d+)-([a-z])\]" + re.escape(par) + r"e?(?![a-z\[])")
            for pre, par in _PAIRS]


@register('P-25.3.1.3')
def fusion_lowest_letter_check(mol, name):
    """A failure when ``name`` fuses two identical rings with a later letter than the other parent choice gives."""
    if not name or P10.search(name):
        return None
    for rx in _PAIR_RE:
        for m in rx.finditer(name):
            i, j, letter = int(m.group(1)), int(m.group(2)), m.group(3)
            if abs(i - j) != 1:
                continue
            other = chr(ord('a') + min(i, j) - 1)
            if other < letter:
                return SpellingFailure('P-25.3.1.3', "the two identical rings give an earlier fusion letter with the "
                                                     "other ring as the parent")
    return None
