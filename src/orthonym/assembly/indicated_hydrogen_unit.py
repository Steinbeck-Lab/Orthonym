"""A retained parent name that opens with indicated hydrogen ('1H-indole', '9H-carbazole', '1H-indol-5-ol').

Such a unit is an unsubstituted parent hydride, or a functionalized one, and is multiplied by 'di', 'tri', ...: heading
"General methodology" (the Blue Book), (a) "Simple components are unsubstituted parent hydrides ...; All of
these are multiplied by the multiplicative prefixes 'di', 'tri', etc."; heading "Use of multiplicative prefixes 'bis',
'tris', etc.": 'bis' only "because of potential ambiguity"; an indicated hydrogen is no substituent
('di(1H-imidazol-1-yl)methanethione (PIN)'). The list is closed: a Hantzsch-Widman name ('2H-oxete',
'1H-azepin-3-ol'), a fusion or benzo name, a locant-led name, a 'thio' or 'seleno' replacement name and an ion are not in
it and keep the multiplier they had. ``validation.spelling.checks_marks`` reads the same list with its own copy.
"""
from __future__ import annotations

import re

#: the retained names, as their stem stands before a suffix ('indol-3-yl', 'pyrrole-2,5-dione')
RETAINED_STEMS = ("indol", "isoindol", "indazol", "inden", "carbazol", "purin", "pyrrol", "imidazol", "pyrazol", "pyran",
                  "xanthen", "fluoren", "phenalen", "quinolizin", "pyrrolizin", "perimidin", "phenothiazin",
                  "phenoxazin", "phenoselenazin", "phenotellurazin")
#: one simple suffix after the stem (no ion: salts and ions follow their own multiplier use, 'bis(methanaminium)')
SIMPLE_SUFFIXES = ("yl", "ylidene", "ylidyne", "one", "dione", "thione", "ol", "diol", "thiol", "amine", "diamine",
                   "imine", "carboxylic acid", "carbaldehyde", "carbonitrile", "carboxamide", "sulfonic acid")

_UNIT = re.compile(
    r"\d+[a-z]?H(?:,\d+[a-z]?H)*-(?:" + "|".join(RETAINED_STEMS) + r")e?"
    r"(?:-[0-9,]+(?:\(\d+[a-z]?H\))?-(?:" + "|".join(SIMPLE_SUFFIXES) + r"))?")


def retained_indicated_hydrogen_unit(name: str) -> bool:
    """Is ``name`` one of the retained names with indicated hydrogen, bare or with one simple suffix?"""
    return bool(name) and _UNIT.fullmatch(name) is not None


__all__ = ["RETAINED_STEMS", "SIMPLE_SUFFIXES", "retained_indicated_hydrogen_unit"]
