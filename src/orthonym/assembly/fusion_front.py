"""a multiplied component that opens with an attached component of a fusion name takes 'bis', 'tris', ...
(read by :func:`naming_utils.get_multiplier_prefix`)."""
from __future__ import annotations

import re
from typing import Optional

#: locants, indicated hydrogen and lambda locants in front of a name ('2H-', '1,3-', '1H,3H-', '1λ4,3-')
_LEAD_RE = re.compile(r"(?:\d[0-9A-Za-zλδ',]*-)+")
#: an attached component of a fusion name with its fusion descriptor ('benzo[a]', 'thieno[3,2-b]', 'naphtho[2,1-b]',
#: 'cyclopenta[a]', '[1,2,4]triazolo[1,5-a]', '[1]benzothieno[3,2-b]'); a von Baeyer or spiro descriptor ('bicyclo[',
#: 'spiro[') is no fusion descriptor
_FUSION_FRONT_RE = re.compile(r"(?:\[[0-9,]+\])?[a-z]+[ao]\[")
_NOT_FUSION_FRONT_RE = re.compile(r"[a-z]*(?:cyclo|spiro)\[")


def opens_with_fusion_component(name: Optional[str]) -> bool:
    """(the Blue Book, "before attached components in fusion nomenclature to distinguish a
    multiplicative prefix from multiplied attached fusion components"; 'bis(benzo[a]anthracen-1-yl) (preferred
    prefix) ... whereas dibenzo[a]anthracen-1-yl might be interpreted as a dibenzoanthracene ring system'): does
    this prefix or parent open, after its locants and indicated hydrogen, with an attached component of a fusion name?
    Either a component with its fusion descriptor ('benzo[a]anthracen-1-yl', 'thieno[3,2-b]thiophen-2-yl') or a
    benzo name behind locants ('1,3-benzothiazol-2-yl', '2H-1,3-benzodioxol-5-yl', '1-benzofuran-2-yl'); the locants
    stand between 'di' and 'benzo' as they stand between 'di' and 'oxazol' in the printed 'bis(1,2-oxazol-3-yl) ...
    whereas di(1,2-oxazol-3-yl) might be interpreted as a dioxazole ring system'. A benzo word without locants
    ('benzyl', 'benzoyl', 'benzenesulfonyl') is no fusion name."""
    from .naming_utils import _is_fully_enclosed
    if not name:
        return False
    core = name.strip()
    while _is_fully_enclosed(core):
        core = core[1:-1]
    lead = _LEAD_RE.match(core)
    rest = core[lead.end():] if lead else core
    # a prefix, a parent, an acid, an anion: the front alone decides ('bis(cyclobuta[1,2-c]furan) (PIN)')
    if _FUSION_FRONT_RE.match(rest) and not _NOT_FUSION_FRONT_RE.match(rest):
        return True
    return bool(lead) and rest.startswith("benz")
