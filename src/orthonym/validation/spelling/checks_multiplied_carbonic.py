"""Spelling check identical urea, thiourea, selenourea or carbamate units named substitutively (registered with
:func:`orthonym.validation.pin_spelling.register`).

"Preferred IUPAC multiplicative names" (the Blue Book): "Multiplicative nomenclature is preferred to
substitutive nomenclature for generating preferred IUPAC names to express multiple occurrences of identical parent
structures, other than alkanes when (1) ... (3)". Urea and carbamic acid are functional parents that may be substituted
, so they can be the identical units; the units are joined through a
nitrogen ('N,N′-(hydrazine-1,2-diyl)dibenzamide (PIN)') or, for carbamates, through the
'alcoholic' component of the ester ('ethane-1,2-diyl diacetate (PIN)'). Where four or more
heterounits make a chain, a skeletal replacement ('a') name is the PIN instead; where three units
hold two identical ones, the multiplicative name is printed as the PIN beside the substitutive one ('3,3′-[furan-3,4-
diylbis(oxyethane-2,1-diyloxy)]difuran (PIN, a multiplicative name)'). In every case the substitutive name on
one of the units, 'N-methyl-N'-{2-[(methylcarbamoyl)amino]ethyl}urea', is no PIN.

The structure is read by :func:`orthonym.validation.spelling.carbonic_units.symmetric_carbonic_units` (identical units with
stereo and isotopes kept, every other group junior to them or a prefix, one kind of unit); the name only for its last
word: a name that ends on the unit's parent word ('urea', 'thiourea', 'selenourea', 'carbamate') with no multiplying
prefix before that word, or before the bracket group that holds it, is substitutive and fails. A multiplied urea-type
name fails too when its locants are not the N locants of the units ((i),: "The symbols N,N′ are used
for the 'unprimed' parent structure and N′′,N′′′ for the 'primed parent structure'"): '4,4'-methylenebis[N-(2-hydroxy
ethyl)-N'-phenylurea]' joins the units through a phenyl group of each, which is no unit of urea.
A name on another parent fails as well, because every other group of the molecule ranks after the units or is a
prefix ('4,4'-bis[(dibutylcarbamothioyl)amino]-1,1'-biphenyl' cites the thioureas as
prefixes of a hydride), except a skeletal replacement ('a') name, which ends on an amide or ester word
('5,8-dioxa-2,11-diazadodecanediamide'), or a phane name: those are not judged.
"""
from __future__ import annotations

import re

from ..pin_spelling import SpellingFailure, register
from .carbonic_units import symmetric_carbonic_units

#: a multiplying prefix at the end of the text before the unit word or its bracket group: it follows the linking group
#: directly ('methylenediurea', 'ethane-1,2-diyl)bis(', 'triyl tricarbamate'); a substituent prefix ends in 'yl', 'o',
#: 'oxy', 'amino', 'ylidene' or a bracket, never in one of these words
_MULTIPLIER = re.compile(r"(?:di|tri|tetra|penta|hexa|hepta|octa|nona|deca|bis|tris|tetrakis|pentakis|hexakis|heptakis|"
                         r"octakis|nonakis|decakis)$")
_OPEN = {")": "(", "]": "[", "}": "{"}
#: the N-locant block of a multiplied urea-type name: 'N,N''-' (two units), 'N,N'',N''''-' (three)
_N_LOCANTS = re.compile(r"^(?:\([^()]*\)-)?N,N''(?:,N'{4})*-")

_FAILURE = SpellingFailure('P-51.3.1', "identical urea or carbamate units take a multiplicative name ('N,N''-(ethane-1,2-"
                                       "diyl)bis(N'-methylurea)', 'ethane-1,2-diyl dicarbamate'); a substitutive name "
                                       "on one of them is no PIN")
_PREFIX_FAILURE = SpellingFailure('P-41', "identical urea or carbamate units are the senior class of the molecule; a "
                                         "name that cites them as prefixes of another parent is no PIN")
#: the last word of a skeletal replacement ('a') name (an amide, a thioamide, an ester or acid of the chain) or a phane
_A_OR_PHANE = re.compile(r"(?:amide|oate|oic acid|phane[^ ]*)\W*$|phane")
_CAS_FAILURE = SpellingFailure('P-62.2.5.2', "identical urea units joined through a nitrogen are located by N locants "
                                             "('N,N''-'); a locant of a substituent of the unit is no unit locant")


def _trailing_group_start(word: str):
    """The index of the bracket that opens the bracket group closing ``word``, or None."""
    depth = 0
    for i in range(len(word) - 1, -1, -1):
        ch = word[i]
        if ch in _OPEN:
            depth += 1
        elif ch in "([{":
            depth -= 1
            if depth == 0:
                return i
    return None


def name_form(name: str, parent: str):
    """'substitutive', 'multiplied' or None (the name does not end on ``parent``) for the last word of ``name``."""
    word = name.strip().split()[-1]
    core = word.rstrip(")]}")
    if not core.endswith(parent) or (parent == "urea" and re.search(r"(?:thio|seleno)urea$", core)):
        return None
    if core != word:
        start = _trailing_group_start(word)
        if start is None:
            return None
        return "multiplied" if _MULTIPLIER.search(word[:start]) else None
    return "multiplied" if _MULTIPLIER.search(core[:-len(parent)]) else "substitutive"


@register('P-51.3.1')
def multiplied_carbonic_check(mol, name):
    """Identical urea, thiourea, selenourea or carbamate units named on one of them, or multiplied without N locants."""
    if not name or mol is None:
        return None
    units = symmetric_carbonic_units(mol)
    if units is None:
        return None
    form = name_form(name, units.kind)
    if form == "substitutive":
        return _FAILURE
    if form is None and not _A_OR_PHANE.search(name.strip()):
        return _PREFIX_FAILURE
    if form == "multiplied" and units.kind != "carbamate" and not _N_LOCANTS.match(name.strip()):
        return _CAS_FAILURE
    return None
