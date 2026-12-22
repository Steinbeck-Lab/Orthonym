"""How much of a name a reader of the spelling checks can model (DT3 step B, ``pin_spelling_report``).

A spelling check abstains on a parent it does not know (:func:`.models.ring_or_chain_model` models an
unbranched chain, a carbocyclic, retained or Hantzsch-Widman monocycle, naphthalene and anthracene), so
"no spelling failure" on a name whose parents no reader models says nothing about its numbering, its order
of prefixes or its locants. The coverage of a name is the share of its units (a unit is the parent
structure or a substituent group in its own enclosing marks, the Blue Book) whose parent
a reader models. A name whose every unit is decided is *fully covered*; only for such a name is a pass of
the numbering checks a statement about the name and not about the part of it the checks could read. A one-position
unit ('amino', 'oxy', 'sulfamoyl' in their preferred spelling, ``_one_atom_unit``) is decided without a model: it has
nothing to number.

No naming code and no OPSIN: the name is read lexically (``models.read_units``).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from .models import P10, read_units, ring_or_chain_model
from .units import STEM_RE


@dataclass(frozen=True)
class NameCoverage:
    """``units`` parent-bearing units of the name, ``decided`` of them modelled by a reader;
    ``unmodelled`` the parent tokens of the others; ``p10`` the name carries a lexical mark of a
    Chapter class (the substitutive checks abstain on it``models.P10``)."""
    units: int
    decided: int
    unmodelled: tuple
    p10: bool
    # units only ``_substituted_methyl_unit`` reads ('[(2,4-dichlorophenyl)methoxy]'): the re-run certificate declines
    # them on a diarylamine (``assembly.pin_rerun``); a reader of another unit kind needs the same decline
    methyl_units: int = 0

    @property
    def full(self) -> bool:
        """Every unit is modelled, the name has at least one unit, and it is no name."""
        return self.units > 0 and self.decided == self.units and not self.p10

    @property
    def fraction(self) -> float:
        return self.decided / self.units if self.units else 0.0


def name_coverage(name: Optional[str]) -> Optional[NameCoverage]:
    """The coverage of ``name``, or None when its enclosing marks do not pair (no reader reads it)."""
    if not name:
        return None
    parsed = read_units(name)
    if parsed is None:
        return None
    _s, _encs, units = parsed
    total = decided = methyl = 0
    unmodelled = []
    modelled_words = {}             # word index of a top-level unit -> its acid text, when a reader models it
    for p in units:
        if not p.parent:                # the content of an enclosure with no parent token is text
            continue
        if _acid_class_word(p, modelled_words):
            continue
        total += 1
        if _one_atom_unit(p):
            decided += 1
            continue
        if _substituted_methyl_unit(p, units):
            decided += 1
            methyl += 1
            continue
        enclosed = p.unit.encl is not None
        model = _model(p, enclosed)
        if model is None and enclosed:
            model = _model(p, False)
        if model is not None:
            decided += 1
            if not enclosed:
                modelled_words[p.unit.word] = p.parent + (p.endings[-1][1] or "" if p.endings else "")
        else:
            unmodelled.append(p.parent)
    return NameCoverage(total, decided, tuple(unmodelled), bool(P10.search(name)), methyl)


#: the class word of a carboxylic acid ('pentanoic acid', '(2E)-but-2-enoic acid', 'benzene-1,2-dicarboxylic acid',
#: 'benzoic acid', 'acetic acid': the reader models 'acetic' as the ethane chain, ``models.ACET_PARENTS``) names no
#: position: it is no unit of its own after a modelled unit that ends in a carboxylic acid ending (the '-oic acid'
#: and '-carboxylic acid' suffixes, the Blue Book). Not the peroxy and chalcogen acids ('-peroxoic',
#: '-thioic', '-selenoic', '-telluroic'), the imidic and hydroxamic acids ('N-hydroxyacetamide
#: (PIN) (not acetohydroxamic acid)', the Blue Book), or the sulfonic and sulfinic acids (no check reads the
#: choice between '4-sulfobenzoic acid' and '4-carboxybenzene-1-sulfonic acid'); not an 'S-acid' or 'O-acid' and not
#: a word joined to the next component of an adduct ('acid—hydrogen').
_CARBOXYLIC_ENDING = re.compile(r"(?:(?<!thi)(?<!pero)(?<!selen)(?<!tellur)oic|carboxylic|^acetic)$")


def _acid_class_word(p, modelled_words) -> bool:
    """True when ``p`` is the bare word 'acid' right after a top-level unit that a reader models and that ends in a
    carboxylic acid ending (see above)."""
    if p.parent != "acid" or p.unit.encl is not None:
        return False
    if p.prefixes or p.parent_locs or p.endings or p.hydro or p.ih or p.repl or p.stereo:
        return False
    before = modelled_words.get(p.unit.word - 1)
    return before is not None and bool(_CARBOXYLIC_ENDING.search(before))


def _model(p, enclosed: bool):
    try:
        return ring_or_chain_model(p, enclosed)
    except Exception:  # noqa: BLE001 - a reader defect is a unit nobody decides
        return None


#: parents of one position with no numbering choice: '(methylamino)', '{[...]methyl}[...]amino', '(hexyloxy)',
#: '[(5-methyl-1,2-oxazol-3-yl)sulfamoyl]'. Their own prefixes sit on that position, so the numbering checks have
#: nothing to decide on them; the units inside their prefixes are counted on their own. Such a unit is DECIDED
#: without a reader model (the one exception to "decided = modelled"), so it is admitted only where its spelling
#: is the preferred prefix: not an acyl, sulfonyl or phenyl group on 'amino' ('acetamido', 'benzenesulfonamido',
#: 'anilino' are the preferred prefixes, the Blue Book), not a methyl, ethyl, propyl, butyl or phenyl
#: group on 'oxy' (contracted to 'methoxy' ... 'phenoxy'; "not tert-butyloxy"; '2-hydroxyethoxy'),
#: and no locant at all ('dimethylsulfamoyl', not 'N,N-dimethylsulfamoyl'). 'carbonyl', 'silyl', 'sulfanyl'
#: and 'imino' are not admitted (a carbonyl's ester or acyl reading, a silyl parent hydride are things no check reads);
#: a substituted 'methyl' or 'methoxy' only with one prefix the reader can tell (``_substituted_methyl_unit``).
_ONE_ATOM_PARENTS = frozenset({"amino", "oxy", "sulfamoyl"})
_NOT_ON_AMINO = re.compile(r"(?:oyl|carbonyl|acetyl|formyl|sulfonyl|sulfinyl|imidoyl|phenyl|oxo|hydroxy|amino)$")
_NOT_ON_OXY = re.compile(r"(?:methyl|ethyl|propyl|butyl|phenyl|hydroxy|oxo|amino|oyl|carbonyl)$")


def _one_atom_unit(p) -> bool:
    """True when ``p`` is an enclosed substituent unit whose parent is one of ``_ONE_ATOM_PARENTS`` in its preferred
    spelling (see above): no hydro prefix, ending or locant, and no prefix the preferred form would contract."""
    if p.parent not in _ONE_ATOM_PARENTS or p.unit.encl is None:
        return False
    if p.hydro or p.ih or p.repl or p.endings or p.parent_locs:
        return False
    bad = {"amino": _NOT_ON_AMINO, "oxy": _NOT_ON_OXY}.get(p.parent)
    for pr in p.prefixes:
        if pr.locs:
            return False
        if bad is not None and bad.search(pr.raw.strip("()[]{}")):
            return False
    return True


#: a substituted 'methyl' or 'methoxy' unit has one position too, so it is decided when its single prefix is one whose
#: preferred spelling the reader can tell: a halogen ('trifluoromethyl', 'fluoromethoxy'), on 'methyl' a hydroxy,
#: carboxy or cyano group ('3-[2,3-bis(carboxymethyl)naphthalen-1-yl]propanoic acid (PIN)', the Blue Book;
#: '4-(cyanomethyl)heptanedinitrile (PIN)') or a cycloalkyl group ('cyclohexylmethyl'); or an enclosed
#: prefix whose own unit is a ring '-yl' the reader models ('[(2,4-dichlorophenyl)methoxy]', '[(morpholin-4-yl)methyl]')
#: or an 'oxy' / 'amino' unit decided above. A lone 'phenyl' is not read: 'benzyl' and 'benzyloxy' are the preferred
#: prefixes and "cannot be substituted". Two prefixes on one unit, an acyl, a chain '-yl', 'oxo', an
#: 'ylidene' or a sulfanyl or silyl group are not read (the order and marks of several prefixes, a longer chain and
#: those groups are things no check here decides).
_METHYL_SIMPLE = re.compile(r"fluoro|chloro|bromo|iodo")
_ON_METHYL_ONLY = frozenset({"hydroxy", "carboxy", "cyano"})
_CYCLOALKYL = re.compile(r"cyclo(?:" + STEM_RE + r")yl")


def _substituted_methyl_unit(p, units) -> bool:
    """True when ``p`` is an enclosed 'methyl' or 'methoxy' unit whose one prefix the reader can tell (see above)."""
    if p.parent not in ("methyl", "methoxy") or p.unit.encl is None:
        return False
    if p.hydro or p.ih or p.repl or p.endings or p.parent_locs or p.stereo or len(p.prefixes) != 1:
        return False
    pr = p.prefixes[0]
    if pr.locs:
        return False
    if pr.kind == "simple":
        key = pr.key or ""
        if _METHYL_SIMPLE.fullmatch(key):
            return True
        if pr.mult != 1:
            return False
        return p.parent == "methyl" and (key in _ON_METHYL_ONLY or _CYCLOALKYL.fullmatch(key) is not None)
    inner = [u for u in units if u.unit.encl is not None and u.unit.encl.parent is p.unit.encl
             and u.unit.encl.content == pr.raw]
    if pr.kind != "enclosed" or pr.mult > 3 or len(inner) != 1:      # 'bis(4-chlorophenyl)methyl'
        return False
    u = inner[0]
    if u.parent in ("oxy", "amino"):
        return _one_atom_unit(u)
    if u.parent == "phenyl" or _CYCLOALKYL.fullmatch(u.parent or ""):
        return bool(u.prefixes) and _model(u, True) is not None
    model = _model(u, True)
    return (model is not None and model[0] in ("ring", "fused") and bool(u.endings)
            and u.endings[-1][1] == "yl")
