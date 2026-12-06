"""A simple substituent prefix with locants, enclosed and multiplied by 'di', 'tri', ... ('di(propan-2-yl)').

Heading "Parentheses (round brackets) are used to enclose multiplied components that are"
(the Blue Book): "(a) simple substituent prefixes having locants; di(propan-2-yl) (preferred prefix)";
"(b) simple substituent prefixes modified by 'ene' and 'yne' endings and that have locants; di(prop-1-en-2-yl)".
Printed: '1,4-di(propan-2-yl)cyclohexane (PIN)', '2,6-di(butan-2-yl)cyclohexyl (preferred prefix)',
'1,1-dimethyl-3,4-di(prop-1-en-2-yl)germolane (PIN)', 'di(naphthalen-2-yl)ethanedione (PIN)',
'1,2-di(furan-2-yl)-2-hydroxyethan-1-one (PIN)'.

The forms are closed: an acyclic or monocyclic hydrocarbon prefix on a listed carbon stem, a listed retained ring name
with one attachment locant, and the retained names with indicated hydrogen (``indicated_hydrogen_unit``, yl forms).
A name outside them keeps 'bis' where it had it: a substituted prefix with or without locants ('dichloro-1,3,5-
triazin-2-yl'), a hydro, 'a' or fusion name, a name that begins with 'di' ('disulfan-1-yl'), an
acyl or an ion. ``validation.spelling.checks_simple_multiplier`` reads the same forms with its own copy.
"""
from __future__ import annotations

import re

#: carbon stems of the acyclic and monocyclic hydrocarbon prefixes ('prop' -> 'propan-2-yl', 'cyclohex-2-en-1-yl')
CARBON_STEMS = ("eth", "prop", "but", "pent", "hex", "hept", "oct", "non", "dec", "undec", "dodec", "tridec",
                "tetradec", "pentadec", "hexadec", "heptadec", "octadec", "nonadec", "icos")
#: retained ring names without indicated hydrogen, as their stem stands before '-2-yl'
RETAINED_RINGS = ("pyridin", "pyrimidin", "pyrazin", "pyridazin", "naphthalen", "anthracen", "phenanthren", "furan",
                  "thiophen", "quinolin", "isoquinolin", "quinoxalin", "quinazolin", "cinnolin", "phthalazin", "acridin")

_L = r"\d+(?:,\d+)*"
_STEREO = r"(?:\(\d*[RSEZrs](?:,\d*[RSEZrs])*\)-)?"
_UNSAT = rf"(?:an|a?-{_L}-(?:di|tri)?(?:en|yn)(?:-{_L}-(?:di|tri)?yn)?)"
_HYDROCARBON = re.compile(rf"{_STEREO}(?:cyclo)?(?:{'|'.join(CARBON_STEMS)}){_UNSAT}-\d+-yl(?:idene)?")
_RING = re.compile(rf"(?:{'|'.join(RETAINED_RINGS)})-\d+-yl(?:idene)?")


def simple_prefix_with_locants(name: str) -> bool:
    """Is ``name`` a simple substituent prefix with locants of the closed forms ('propan-2-yl', '(2S)-butan-2-yl',
    'prop-2-en-1-yl', 'pyridin-2-yl', '1H-pyrrol-2-yl')?"""
    if not name:
        return False
    if _HYDROCARBON.fullmatch(name) or _RING.fullmatch(name):
        return True
    from .indicated_hydrogen_unit import retained_indicated_hydrogen_unit
    return name.endswith(("yl", "ylidene")) and retained_indicated_hydrogen_unit(name)


__all__ = ["CARBON_STEMS", "RETAINED_RINGS", "simple_prefix_with_locants"]
