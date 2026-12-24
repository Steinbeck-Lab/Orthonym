"""Spelling check: a guanidino prefix that names the other tautomer of the drawn group (registered with
:func:`orthonym.validation.pin_spelling.register`).

Heading "" (the Blue Book): "In the presence of a characteristic group having seniority over
guanidine (see item 11 in), the following prefixes are used." It gives one preferred prefix per drawing:
H2N-C(=NH)-NH- 'carbamimidoylamino (preferred prefix)' and (H2N)2C=N- '(diaminomethylidene)amino
(preferred prefix)', with the example (H2N)2C=N-CH2-CH2-CH2-COOH '4-[(diaminomethylidene)amino]butanoic
acid (PIN)'. The standard InChIKey of the read-back does not tell the two apart, so a name that spells the
other tautomer reads back and is a valid name, not the PIN of the drawing.

The structure side counts the plain guanidino groups by drawing, on any atom: -N=C(NH2)2 and -NH-C(=NH)-NH2, neutral
and outside rings. The name side counts each prefix with its multiplier ('bis(carbamimidoylamino)' two). A failure when
the name cites one prefix more often than the molecule draws its form: a group of the other form is then spelled with
it. No naming code, no OPSIN.
"""
from __future__ import annotations

import re
from typing import Optional

from rdkit import Chem

from ..pin_spelling import SpellingFailure, register

RULE = "P-66.4.1.2.1.3"

_YLIDENE = Chem.MolFromSmarts("[!#1]-[NX2;!R;+0]=[CX3;!R;+0](-[NX3;H2;+0])-[NX3;H2;+0]")      # (H2N)2C=N-
_IMINO = Chem.MolFromSmarts("[!#1]-[NX3;H1;!R;+0]-[CX3;!R;+0](=[NX2;H1;+0])-[NX3;H2;+0]")     # H2N-C(=NH)-NH-
_YLIDENE_PREFIX = "(diaminomethylidene)amino"
_IMINO_PREFIX = "carbamimidoylamino"
_MULTIPLIED = re.compile(r"(bis|tris|tetrakis)[(\[]$")
_TIMES = {"bis": 2, "tris": 3, "tetrakis": 4}


def drawn_guanidino_forms(mol) -> tuple:
    """(ylidene groups, imino groups): the plain guanidino groups, by the drawn tautomer."""
    return len(mol.GetSubstructMatches(_YLIDENE)), len(mol.GetSubstructMatches(_IMINO))


def cited_prefixes(name: str, prefix: str) -> int:
    """How many groups ``name`` cites with ``prefix``: each occurrence once, or as often as its 'bis(' / 'tris(' says."""
    total, start = 0, name.find(prefix)
    while start >= 0:
        times = _MULTIPLIED.search(name[max(0, start - 9):start])
        total += _TIMES[times.group(1)] if times else 1
        start = name.find(prefix, start + 1)
    return total


@register(RULE)
def guanidino_tautomer_check(mol, name) -> Optional[SpellingFailure]:
    """A failure when ``name`` cites a guanidino prefix more often than ``mol`` draws its form."""
    if not name or (_YLIDENE_PREFIX not in name and _IMINO_PREFIX not in name):
        return None
    ylidene, imino = drawn_guanidino_forms(mol)
    if cited_prefixes(name, _IMINO_PREFIX) > imino:
        return SpellingFailure(RULE, "a drawn (H2N)2C=N- group, whose preferred prefix is '(diaminomethylidene)amino', "
                                     "is spelled 'carbamimidoylamino', the prefix of H2N-C(=NH)-NH-")
    if cited_prefixes(name, _YLIDENE_PREFIX) > ylidene:
        return SpellingFailure(RULE, "a drawn H2N-C(=NH)-NH- group, whose preferred prefix is 'carbamimidoylamino', "
                                     "is spelled '(diaminomethylidene)amino', the prefix of (H2N)2C=N-")
    return None
