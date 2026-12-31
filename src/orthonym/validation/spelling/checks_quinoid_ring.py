"""Spelling check: a quinoid six-membered ring spelled as benzene (registered with
:func:`orthonym.validation.pin_spelling.register`).

Heading "" (the Blue Book): "'Hydro' prefixes are used to modify the degree of hydrogenation of
monocyclic mancude compounds having retained or systematic names, except for the hydro derivatives of benzene, for which
the traditional names 'cyclohexene' and 'cyclohexadiene' are the preferred IUPAC names", 'cyclohexa-1,4-diene (PIN) (not
1,4-dihydrobenzene)'. A six-membered ring of carbon atoms whose exocyclic double bonds go to carbon has fewer
than three ring double bonds, so it is a cyclohexadiene, a cyclohexene or a cyclohexane with ylidene prefixes, never
benzene; RDKit perceives it as aromatic ('C=c1ccccc1=C'), and a name on 'benzene', 'phenyl', 'benzoic acid' or
'biphenyl' ('1,2-dimethylidenebenzene') reads back to the input, so the read-back cannot see the spelling.

The structure side reads a copy of the molecule sanitized again, so the answer does not depend on the view of the ring a
caller holds (``perception.quinoid_view``), over its distinct components (an adduct name cites each component once, with
a ratio): Q quinoid rings (isolated six-membered rings of carbon atoms all perceived aromatic, whose exocyclic double
bonds, one or more, all go to carbon) and S6 other isolated six-membered all-carbon rings not perceived aromatic. Each of
them is spelled with a six-membered ring word in a right name ('cyclohexa-2,5-dien-1-ylidene', 'cyclohexane',
'cyclohexyl'). The name side counts those words, each with the multipliers that enclose it ('bis(', 'oxybis(', 'bi(',
'dicyclohexyl'); a word inside a spiro descriptor and 'cyclohexadec-' are not counted. A failure when the name holds fewer
such words than Q + S6. No claim without a quinoid ring. No naming code, no OPSIN.
"""
from __future__ import annotations

import re
from typing import Optional

from rdkit import Chem

from ..pin_spelling import SpellingFailure, register

RULE = "P-31.2.3.1"

_RING_WORD = re.compile(r"cyclohex(?=-|a-|an|en|yl|adien)")
_TIMES = {"bi": 2, "di": 2, "bis": 2, "ter": 3, "tri": 3, "tris": 3, "quater": 4, "tetra": 4, "tetrakis": 4, "penta": 5,
          "pentakis": 5, "hexa": 6, "hexakis": 6}
_DIRECT = re.compile(r"(bi|di|ter|quater|tri|tetra|penta|hexa)$")
_GROUPED = re.compile(r"(bis|tris|tetrakis|pentakis|hexakis|bi|di|ter|quater|tri|tetra)$")
_OPEN, _CLOSE = "([{", ")]}"


def ring_counts(mol) -> Optional[tuple]:
    """(Q, S6) over the distinct components of ``mol`` (see the module docstring), or None when it cannot be read."""
    if not isinstance(mol, Chem.Mol):
        return None
    seen, q, s6 = set(), 0, 0
    try:
        for frag in Chem.GetMolFrags(Chem.Mol(mol), asMols=True, sanitizeFrags=False):
            frag = Chem.Mol(frag)
            Chem.SanitizeMol(frag)
            key = Chem.MolToSmiles(frag)
            if key in seen:
                continue
            seen.add(key)
            ri = frag.GetRingInfo()
            for ring in ri.AtomRings():
                if len(ring) != 6 or any(ri.NumAtomRings(i) != 1 for i in ring):
                    continue
                atoms = [frag.GetAtomWithIdx(i) for i in ring]
                if any(a.GetAtomicNum() != 6 for a in atoms):
                    continue
                members = set(ring)
                partners = [b.GetOtherAtom(a).GetAtomicNum() for a in atoms for b in a.GetBonds()
                            if b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtomIdx(a.GetIdx()) not in members]
                aromatic = all(a.GetIsAromatic() for a in atoms)
                if aromatic and partners and all(n == 6 for n in partners):
                    q += 1
                elif not aromatic:
                    s6 += 1
    except Exception:  # noqa: BLE001 - a molecule that cannot be read again makes no claim
        return None
    return q, s6


def _weight(name: str, pos: int) -> int:
    """The multiplier of the ring word at ``pos``: a multiplier written onto it ('dicyclohexyl', 'bicyclohexyl') times
    those of the enclosing marks ('bis(', 'oxybis(', 'bi('); 0 inside a spiro descriptor."""
    weight = 1
    m = _DIRECT.search(name[:pos])
    if m:
        weight *= _TIMES[m.group(1)]
    depth = 0
    for i in range(pos - 1, -1, -1):
        c = name[i]
        if c in _CLOSE:
            depth += 1
        elif c in _OPEN:
            if depth:
                depth -= 1
                continue
            if c == "[" and name[:i].endswith("spiro"):
                return 0
            m = _GROUPED.search(name[:i])
            # 'bis(' may close a linker word ('oxybis(', 'methylenebis('); 'di(' or 'tri(' must start a word
            if m and (m.group(1).endswith("s") or m.start() == 0 or not name[m.start() - 1].isalpha()):
                weight *= _TIMES[m.group(1)]
    return weight


def ring_words(name: str) -> int:
    """The six-membered ring words of ``name``, each counted with its multipliers."""
    return sum(_weight(name, m.start()) for m in _RING_WORD.finditer(name))


@register(RULE)
def quinoid_ring_check(mol, name):
    """A failure when ``name`` spells a quinoid six-membered ring of ``mol`` with no six-membered ring word."""
    if not name:
        return None
    counts = ring_counts(mol)
    if counts is None or not counts[0]:
        return None
    have = ring_words(name)
    if have < counts[0] + counts[1]:
        return SpellingFailure(RULE, f"{counts[0]} quinoid ring(s) and {counts[1]} other six-membered carbocycle(s) "
                                     f"but {have} six-membered ring word(s): a quinoid ring is spelled as benzene")
    return None
