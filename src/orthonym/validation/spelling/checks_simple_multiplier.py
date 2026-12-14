"""Spelling checks: the multiplier of a simple prefix with locants, and of a catenation prefix
(registered with :func:`orthonym.validation.pin_spelling.register`). Name side only, no structure.

1. Heading "Parentheses (round brackets) are used to enclose multiplied components that are"
   (the Blue Book): "(a) simple substituent prefixes having locants; di(propan-2-yl) (preferred prefix)" and
   "(b) simple substituent prefixes modified by 'ene' and 'yne' endings and that have locants; di(prop-1-en-2-yl)"
   (the Blue Book). 'bis', 'tris', ... before such a prefix fails ('2,6-bis(propan-2-yl)...'). The forms are
   the closed ones of ``assembly.simple_locanted_prefix`` (own copy here; a test ties the two); the retained names with
   indicated hydrogen are read by ``checks_marks.bis_before_indicated_hydrogen_check``.
2. Heading "The prefixes 'bis', 'tris', 'tetrakis', etc. are also used to avoid ambiguity:", "(a) before
   a mononuclear subset of a polynuclear acyclic structure", 'bis(sulfanyl) (preferred prefix; defines two -SH groups
   ... whereas disulfanyl defines the -SSH group'; "(e) before names beginning with a multiplicative prefix 'di'",
   'bis(disulfanyl) ... (not didisulfanyl)'; '5,7-bis(sulfanylidene)-5,7-dihydro-1H,3H-thieno[3,4-f]
   [2]benzofuran-1,3-dione (PIN)'. A locant set of two or more followed by 'di', 'tri', ... and a catenation
   prefix ('2,4-disulfanyl', '1,3-disulfanylidene', '2,4-didisulfanyl') fails.
"""
from __future__ import annotations

import re

from ..pin_spelling import SpellingFailure, register
from .models import P10

# --- 1. simple prefixes with locants (a copy of ``assembly.simple_locanted_prefix``) ---
_CARBON_STEMS = ("eth", "prop", "but", "pent", "hex", "hept", "oct", "non", "dec", "undec", "dodec", "tridec",
                 "tetradec", "pentadec", "hexadec", "heptadec", "octadec", "nonadec", "icos")
_RETAINED_RINGS = ("pyridin", "pyrimidin", "pyrazin", "pyridazin", "naphthalen", "anthracen", "phenanthren", "furan",
                   "thiophen", "quinolin", "isoquinolin", "quinoxalin", "quinazolin", "cinnolin", "phthalazin",
                   "acridin")
_L = r"\d+(?:,\d+)*"
_STEREO = r"(?:\(\d*[RSEZrs](?:,\d*[RSEZrs])*\)-)?"
_UNSAT = rf"(?:an|a?-{_L}-(?:di|tri)?(?:en|yn)(?:-{_L}-(?:di|tri)?yn)?)"
_HYDROCARBON = re.compile(rf"{_STEREO}(?:cyclo)?(?:{'|'.join(_CARBON_STEMS)}){_UNSAT}-\d+-yl(?:idene)?")
_RING = re.compile(rf"(?:{'|'.join(_RETAINED_RINGS)})-\d+-yl(?:idene)?")
_DERIVED = re.compile(r"(?<![a-z])(bis|tris|tetrakis|pentakis|hexakis|heptakis|octakis|nonakis|decakis)(?=[(\[{])")


def _enclosed(name: str, start: int):
    """The text inside the enclosing mark that opens at ``start``, or None when it is not closed."""
    depth = 0
    for j in range(start, len(name)):
        if name[j] in "([{":
            depth += 1
        elif name[j] in ")]}":
            depth -= 1
            if depth == 0:
                return name[start + 1:j]
    return None


def simple_form(content: str) -> bool:
    """Is ``content`` a simple prefix with locants of the closed forms ('propan-2-yl', 'pyridin-2-yl')?"""
    return bool(_HYDROCARBON.fullmatch(content) or _RING.fullmatch(content))


@register('P-16.3.4')
def simple_prefix_derived_multiplier_check(mol, name):
    """A simple prefix with locants takes 'di': 'di(propan-2-yl)', 'di(prop-1-en-2-yl)', never 'bis(propan-2-yl)'."""
    if P10.search(name):
        return None
    for m in _DERIVED.finditer(name):
        content = _enclosed(name, m.end())
        if content is not None and simple_form(content):
            return SpellingFailure('P-16.3.4', f"'{m.group(1)}' before the simple prefix '{content[:50]}' "
                                               f"(needs 'di', 'tri', ...)")
    return None


# --- 2. catenation prefixes ---
#: the mononuclear subsets of polynuclear acyclic structures and the names that begin with 'di' (clauses a and e);
#: the same set as ``assembly.naming_utils.CATENATION_AMBIGUOUS_PREFIXES``, longest first
_CATENATION = tuple(sorted((
    'alumanyl', 'arsanyl', 'azanyl', 'boranyl', 'gallanyl', 'indiganyl', 'thallanyl', 'diarsanyl', 'diazanyl', 'diazenyl', 'dibismuthanyl', 'diboranyl', 'digermanyl', 'dioxidanyl',
    'diphosphanyl', 'diplumbanyl', 'diselanyl', 'disilanyl', 'distannanyl', 'distibanyl', 'disulfanyl', 'ditellanyl',
    'oxidanyl', 'phosphanyl', 'selanyl', 'selanylidene', 'stibanyl', 'sulfanyl', 'sulfanylidene', 'tellanyl',
    'tellanylidene', 'triselanyl', 'trisulfanyl', 'tritellanyl'), key=len, reverse=True))
_SIMPLE_WORD = {2: "di", 3: "tri", 4: "tetra", 5: "penta", 6: "hexa", 7: "hepta", 8: "octa", 9: "nona", 10: "deca"}
_LOCANT = r"(?:\d+[a-z]?|[A-Z][a-z]?\d*)(?:\^\d+)?'*"
_LOCANT_SET = re.compile(rf"(?:^|(?<=[-\s(\[{{]))({_LOCANT}(?:,{_LOCANT})+)-")


@register('P-16.3.6')
def catenation_prefix_multiplier_check(mol, name):
    """Several catenation groups take 'bis': 'bis(sulfanyl)', 'bis(sulfanylidene)', 'bis(disulfanyl)', never
    '2,4-disulfanyl' or '2,4-didisulfanyl'."""
    if P10.search(name):
        return None
    for m in _LOCANT_SET.finditer(name):
        word = _SIMPLE_WORD.get(m.group(1).count(",") + 1)
        rest = name[m.end():]
        if word is None or not rest.startswith(word):
            continue
        unit = next((c for c in _CATENATION if rest.startswith(c, len(word))), None)
        if unit is not None and not rest.startswith("idene", len(word) + len(unit)):
            return SpellingFailure('P-16.3.6', f"'{word}{unit}' for {m.group(1).count(',') + 1} groups "
                                               f"(needs 'bis({unit})', ...)")
    return None
