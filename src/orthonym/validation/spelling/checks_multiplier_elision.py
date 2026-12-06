"""Spelling check the terminal 'a' of a numerical multiplying prefix before a suffix in 'a' or 'o'
(registered with :func:`orthonym.validation.pin_spelling.register`).

'Elision of vowels' (the Blue Book), "(c) the terminal letter 'a' in the names of numerical multiplicative
prefixes when followed by a suffix beginning with 'a' or 'o'": 'benzenehexol (not benzenehexaol)'
"'tetramine', not 'tetraamine'"; 'tetrone'. A name with 'tetraol', 'hexaamine' or 'pentaone' is valid (OPSIN
reads it) but not the PIN. Name side only, no structure.
"""
from __future__ import annotations

import re

from ..pin_spelling import SpellingFailure, register

_UNELIDED = re.compile(r"(?:tetra|penta|hexa|hepta|octa|nona|deca|icosa)(?:ol|olate|one|amine|al|oic acid|oate)(?![a-z])")


@register('P-16.7.1')
def multiplier_elision_check(mol, name):
    """ 'tetrol', 'tetramine', 'tetrone', never 'tetraol', 'tetraamine', 'tetraone'."""
    if _UNELIDED.search(name):
        return SpellingFailure('P-16.7.1', "the terminal 'a' of a multiplying prefix is elided before '-ol', "
                                           "'-amine' and '-one' ('benzenehexol', not 'benzenehexaol')")
    return None


# The terminal 'e' of a parent hydride (or of an 'ene'/'yne' ending) kept before a complete suffix whose multiplier
# begins with a vowel. Heading "Characteristic groups" (the Blue Book),: "If, and only if, the complete
# suffix (that is, the suffix plus its multiplying prefixes, if any) begins with a vowel, a terminal letter 'e' (if
# any) of the parent hydride name is elided" ('cyclobutan-1,1,2,2,3,3,4,4-octol', '...cyclotetracosan-2,5,...-octone').
# Only suffix words follow the multiplier, so a prefix after an 'ylidene' ('ethylidene-1,2,...-octamethyl') or a
# conjunctive name ('...-octaacetic acid', no elision) is not read.
_SUFFIX_WORD = (r"(?:ol|olate|one|amine|imine|thiol|thiolate|thione|selone|tellone|selenol|tellurol|al|amide|nitrile|"
                r"ium|ide|uide|carboxylic acid|carboxylate|carbaldehyde|carbonitrile|carboxamide|carbothioamide|"
                r"carbohydrazide|hydrazide|carboximidamide|carbothialdehyde|carbonyl|sulfonic acid|sulfonate|sulfonamide|"
                r"sulfonyl|sulfinic acid|sulfinamide|"
                r"oic acid|oate)")
#: a multiplier that begins with a vowel: 8, 11 and 20, and the composite numbers on 'octa' ('octadeca', 'octacosa',
#: 'octatriaconta', ...); its final 'a' may be elided ('octol')
_VOWEL_MULTIPLIER = r"(?:oct|undec|icos)(?:a(?:dec|cos|(?:tri|tetr|pent|hex|hept|oct|non)acont))?a?"
_KEPT_E = re.compile(r"(?<=[a-z])e(?:-[0-9][0-9A-Za-z,'′^αβ]*(?:\([0-9A-Za-z,'′^]+\))?-)?"
                     r"(?:" + _VOWEL_MULTIPLIER + _SUFFIX_WORD + r"(?![a-z])|" + _VOWEL_MULTIPLIER + r"kis\()")


@register('P-16.7.1')
def parent_e_elision_check(mol, name):
    """The parent's 'e' goes before a vowel-initial complete suffix: 'cyclobutan-1,1,2,2,3,3,4,4-octol', never
    'cyclobutane-1,1,2,2,3,3,4,4-octol'."""
    if _KEPT_E.search(name):
        return SpellingFailure('P-16.7.1', "the terminal 'e' of the parent is elided before a complete suffix that "
                                           "begins with a vowel ('cyclobutan-1,1,2,2,3,3,4,4-octol', 'propan-2-ol')")
    return None
