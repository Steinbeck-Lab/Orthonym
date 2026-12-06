"""A completely and uniformly halogenated ring parent that cites its locants is no PIN.

(the Blue Book): "All locants are omitted in compounds or substituent groups in which all
substitutable positions are completely substituted or modified, for example, by hydro, in the same way. Except for
hydrogen atoms attached to chalcogen atoms, such as in acids, alcohols, and to the carbon atoms of formyl groups
(aldehydes), all hydrogen atoms are considered substitutable"; 'heptafluorobutanoic acid (PIN)',
'decahydronaphthalene (PIN)', '1-chloro-2-(pentafluoroethyl)benzene (PIN)'. The engine already
writes 'hexafluorobenzene' and 'pentachlorophenyl'. So '2,3,4,5,6-pentafluorobenzoic acid',
'2,3,4,5,6-pentachlorophenol' and '2,3,4,5-tetrabromothiophene' are correct names that are not the PIN
('pentafluorobenzoic acid').

Read: a ring parent word of the table below (a multiplied benzene unit 'bis(...benzene)' has five positions), with no
locant of its own, directly preceded by one halogen prefix whose
multiplier equals the number of substitutable positions of that parent and which cites a locant set; a parent followed
by a locant ('pyridine 1-oxide') is not read. Acyl prefixes ('benzoyl') are not read.

With the structure, any ring parent is read: a molecule in the class of ``uniform_halogen_class`` (this package's own
RDKit reading) whose name cites the locant set of its halogen prefix, with no other locant left once that set goes
('1,2,3,4,5,6,7,8,9,10-decafluoropyrene'), is no PIN. The top-level exit of ``name()`` ships the locant-free form when
it reads back (``assembly.uniform_halogen_twin``); this reading lowers the cited form when it does not.
"""
from __future__ import annotations

import re

from ..pin_spelling import SpellingFailure, register
from .models import P10

#: ring parent word -> number of substitutable positions (C-H; an O-H, the formyl H and the acid H do not count)
_PARENTS = {'benzene': 6, 'phenol': 5, 'phenolate': 5, 'benzoic acid': 5, 'benzoate': 5, 'benzonitrile': 5,
            'benzaldehyde': 5, 'phenyl': 5, 'pyridine': 5, 'pyrazine': 4, 'pyrimidine': 4, 'pyridazine': 4,
            'thiophene': 4, 'furan': 4, 'naphthalene': 8, 'quinoline': 7, 'isoquinoline': 7,
            'benzoic) anhydride': 5, 'benzoic anhydride': 5, 'benzene-1-sulfonic acid': 5, 'benzene-1-sulfonate': 5}
_COUNTS = {'tetra': 4, 'penta': 5, 'hexa': 6, 'hepta': 7, 'octa': 8}
_UNIT = re.compile(r"(?<![\w,'])(\d+(?:,\d+)+)-(" + "|".join(sorted(_COUNTS, key=len, reverse=True)) +
                   r")(fluoro|chloro|bromo|iodo)(" + "|".join(re.escape(w) for w in sorted(_PARENTS, key=len, reverse=True)) +
                   r")(?![\w-]|\s+\d|\s*\()")


@register('P-14.3.4.5')
def perhalo_ring_locant_check(mol, name):
    """A failure when a completely and uniformly halogenated ring parent of ``name`` cites its locants."""
    if not name or P10.search(name):
        return None
    structural = _structural_reading(mol, name)
    if structural is not None:
        return structural
    for m in _UNIT.finditer(name):
        count, locants = _COUNTS[m.group(2)], m.group(1).split(',')
        # one position of a multiplied benzene unit carries the link: 'bis(pentafluorobenzene)' has five
        expected = 5 if m.group(4) == 'benzene' and re.search(r"(?:bis|tris|tetrakis)\($", name[:m.start()]) else _PARENTS[m.group(4)]
        if count == expected and len(locants) == count == len(set(locants)):
            return SpellingFailure('P-14.3.4.5', f"'{m.group(0)}' is completely substituted in the same way; all its "
                                                 "locants are omitted ('hexafluorobenzene')")
    return None


def _structural_reading(mol, name):
    from .uniform_halogen_class import (
        locant_free_spelling,
        salt_class,
        uniform_halogen_class,
        uniform_substituent_class,
        uniform_suffix_class,
    )
    found = [c for c in (d(mol) for d in (uniform_halogen_class, uniform_substituent_class, uniform_suffix_class)) if c]
    if found:
        # a ring of sulfonyl halides is in the last two classes: the name decides which spelling applies
        twin = next((t for t in (locant_free_spelling(name, f) for f in found) if t), None)
    else:
        found = salt_class(mol, decide=lambda m: uniform_halogen_class(m) or uniform_suffix_class(m))
        twin = locant_free_spelling(name, found, ion_word=True) if found else None
    if twin is None or twin == name:
        return None
    return SpellingFailure('P-14.3.4.5', f"'{name}' is completely substituted in the same way; all its locants are "
                                         f"omitted ('{twin}')")
