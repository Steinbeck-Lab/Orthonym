"""Spelling check: a name that substitutes anisole is no PIN (registered with
:func:`orthonym.validation.pin_spelling.register`).

Heading "Organic functional parent compounds (arranged alphabetically)": anisole is a retained name used as a PIN, "no
substitution on anisole for PINs" (the Blue Book); "Substitution is allowed on all structures except anisole and
tert-butoxy" (the Blue Book); '1-chloro-4-methoxybenzene (PIN; no substitution on anisole for PINs)'
(the Blue Book). A multiplied unit must be a functional parent "having substitutable hydrogen atoms" (heading
"Identical structural units", the Blue Book), which anisole has none of for PINs; the book's twin for toluene
names the units '...tris(4-methylbenzene) (PIN)' (the Blue Book). So '4,4',4''-methylidynetrianisole' is no PIN.
Not this case: 'anisole' itself, a labelled anisole
('(2H8)anisole') and anisole as one part of an adduct ('1,3,5-trinitrobenzene—anisole (1/1)'). Reads the name only.
"""
from __future__ import annotations

import re

from ..pin_spelling import SpellingFailure, register

_PLAIN_ANISOLE = re.compile(r'^(\([^()]*\d[A-Z][^()]*\))?anisole$')     # an isotope descriptor at most


@register('P-34.1.2')
def anisole_substitution_check(mol, name):
    """The name substitutes anisole or multiplies it as a unit."""
    if not name or 'anisole' not in name:
        return None
    for word in re.split(r'[—\s]+', name):
        if 'anisole' in word and not _PLAIN_ANISOLE.match(word):
            return SpellingFailure('P-34.1.2', "anisole takes no substitution in a PIN (the PIN is built on "
                                               "methoxybenzene)")
    return None
