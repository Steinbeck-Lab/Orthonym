"""Shared readings of a name for the spelling checks: the abstention marks, the parsed
units of a name, and the numbering models of parents whose numbering symmetries are known from
the name alone (an unbranched carbon chain, a carbocyclic, retained or Hantzsch-Widman
monocycle, naphthalene, anthracene). No naming code, no OPSIN."""
from __future__ import annotations

import re

from .lexer import UnbalancedMarksError
from .units import MULT_RE, REPL_ELEMENT, STEM_RE, STEMS, parse_name

#: lexical marks of the classes (carbohydrates, nucleosides, stereoparents, amino acids and
#: peptides, carotenoids, coordination names): the substitutive checks abstain on them. 'osyl' (a glycosyl group:
#: 'glucosyl', 'fucosyl', 'glycosyl') is not read after 'ic'/'oc'/'ac', which are the alkyl groups 'icosyl', 'docosyl',
#: 'tetracosyl' ... (a long alkyl ester is no carbohydrate), nor the oxo groups 'iodosyl', 'chlorosyl', 'fluorosyl',
#: 'bromosyl', 'nitrosyl'; 'psicosyl' is listed on its own, and 'telluronic' is no uronic acid
P10 = re.compile(r"(pyranos|furanos|psicos|(?<![ioa]c)(?<!iod)(?<!lor)(?<!uor)(?<!rom)(?<!itr)osyl|(?<!ell)uronic|ose\b|osid|glycer|L-|D-|DL-|\bα-|\bβ-|adenosin|guanosin|uridin|cytidin|"
                 r"thymidin|inosin|cholest|androst|pregn|estr|gonan|morphinan|ergolin|abieta|labda|kaura|"
                 r"carotene|retin|prostan|leukotrien|tocopher|alanyl|glycyl|valyl|leucyl|lysyl|prolyl|seryl|"
                 r"threonyl|tyrosyl|phenylalanyl|tryptophyl|cysteinyl|methionyl|histidyl|arginyl|aspartyl|"
                 r"glutamyl|glutaminyl|asparaginyl|isoleucyl|glycine|alanine|valine|leucine|serine|threonine|"
                 r"cysteine|methionine|proline|tyrosine|tryptophan|histidine|lysine|arginine|aspartic|glutamic|"
                 r"glutamine|asparagine|isoleucine|phenylalanine|κ|η|μ)")


def show(text):
    """A unit's text for a failure detail: child enclosures shown as '(...)'."""
    return re.sub(r"\x01\d+\x02", "(...)", text).replace("\x03", "[...]").replace("\x04", "[").replace(
        "\x05", "]").replace("\x06", "(").replace("\x07", ")")


def read_units(name):
    """parse_name(name), or None when the marks do not pair (the check reports that)."""
    try:
        return parse_name(name)
    except UnbalancedMarksError:
        return None


#: retained and Hantzsch-Widman monocycles: name stem -> (size, {locant: element}, mancude)
RINGS = {
    'pyridin': (6, {1: 'N'}, True), 'piperidin': (6, {1: 'N'}, False), 'piperazin': (6, {1: 'N', 4: 'N'}, False),
    'morpholin': (6, {1: 'O', 4: 'N'}, False), 'thiomorpholin': (6, {1: 'S', 4: 'N'}, False),
    'pyrimidin': (6, {1: 'N', 3: 'N'}, True), 'pyrazin': (6, {1: 'N', 4: 'N'}, True),
    'pyridazin': (6, {1: 'N', 2: 'N'}, True),
    'furan': (5, {1: 'O'}, True), 'thiophen': (5, {1: 'S'}, True), 'pyrrol': (5, {1: 'N'}, True),
    'oxolan': (5, {1: 'O'}, False), 'thiolan': (5, {1: 'S'}, False), 'pyrrolidin': (5, {1: 'N'}, False),
    'oxan': (6, {1: 'O'}, False), 'thian': (6, {1: 'S'}, False), 'azetidin': (4, {1: 'N'}, False),
    'oxetan': (4, {1: 'O'}, False), 'thietan': (4, {1: 'S'}, False), 'aziridin': (3, {1: 'N'}, False),
    'oxiran': (3, {1: 'O'}, False), 'thiiran': (3, {1: 'S'}, False), 'azepan': (7, {1: 'N'}, False),
    'azocan': (8, {1: 'N'}, False), 'oxepan': (7, {1: 'O'}, False),
    'imidazol': (5, {1: 'N', 3: 'N'}, True), 'pyrazol': (5, {1: 'N', 2: 'N'}, True),
    'imidazolidin': (5, {1: 'N', 3: 'N'}, False), 'pyrazolidin': (5, {1: 'N', 2: 'N'}, False),
    '1,3-thiazol': (5, {1: 'S', 3: 'N'}, True), '1,3-oxazol': (5, {1: 'O', 3: 'N'}, True),
    '1,2-oxazol': (5, {1: 'O', 2: 'N'}, True), '1,2-thiazol': (5, {1: 'S', 2: 'N'}, True),
    '1,3-thiazolidin': (5, {1: 'S', 3: 'N'}, False), '1,3-oxazolidin': (5, {1: 'O', 3: 'N'}, False),
    '1,2-oxazolidin': (5, {1: 'O', 2: 'N'}, False),
    '1,4-dioxan': (6, {1: 'O', 4: 'O'}, False), '1,3-dioxan': (6, {1: 'O', 3: 'O'}, False),
    '1,3-dioxolan': (5, {1: 'O', 3: 'O'}, False), '1,3-dithiolan': (5, {1: 'S', 3: 'S'}, False),
    '1,3,5-triazin': (6, {1: 'N', 3: 'N', 5: 'N'}, True), '1,2,4-triazin': (6, {1: 'N', 2: 'N', 4: 'N'}, True),
    '1,2,4-triazol': (5, {1: 'N', 2: 'N', 4: 'N'}, True), '1,2,3-triazol': (5, {1: 'N', 2: 'N', 3: 'N'}, True),
    'tetrazol': (5, {1: 'N', 2: 'N', 3: 'N', 4: 'N'}, True),
    '1,2,4-oxadiazol': (5, {1: 'O', 2: 'N', 4: 'N'}, True), '1,3,4-oxadiazol': (5, {1: 'O', 3: 'N', 4: 'N'}, True),
    '1,3,4-thiadiazol': (5, {1: 'S', 3: 'N', 4: 'N'}, True), '1,2,4-thiadiazol': (5, {1: 'S', 2: 'N', 4: 'N'}, True),
    '1,2,5-oxadiazol': (5, {1: 'O', 2: 'N', 5: 'N'}, True), '1,2,5-thiadiazol': (5, {1: 'S', 2: 'N', 5: 'N'}, True),
}
#: (the Blue Book) "their order of citation follows the sequence: F, Cl, Br, I, O, S,
#: Se, Te, N, P, As, Sb, Bi, Si, Ge, Sn, Pb, B, Al, Ga, In, Tl. The locant '1' is given to a heteroatom
#: that occurs first in the seniority sequence"; the same order for 'a' names
_SENIOR = ['F', 'Cl', 'Br', 'I', 'O', 'S', 'Se', 'Te', 'N', 'P', 'As', 'Sb', 'Bi', 'Si', 'Ge', 'Sn', 'Pb', 'B',
           'Al', 'Ga', 'In', 'Tl']
#: retained functional parents with the principal group fixed at C1 of benzene
_BENZ_FUNC = {'benzoic': 1, 'benzoate': 1, 'benzaldehyde': 1, 'benzonitrile': 1, 'benzamide': 1, 'benzoyl': 1,
              'phenol': 1, 'phenoxy': 1, 'aniline': 1, 'anilino': 1, 'phenyl': 1, 'benzenesulfonic': 1,
              'benzenesulfonamide': 1, 'benzenesulfonyl': 1, 'benzohydrazide': 1, 'benzenethiol': 1,
              'benzamido': 1, 'phenolate': 1, 'benzoyloxy': 1, 'phenylsulfanyl': None}
#: the retained acet- parents read as the ethane chain with the principal group at C1: 'acetic acid (PIN)', 'acetamide
#: (PIN)' (the Blue Book), 'acetonitrile (PIN)', their esters; a prefix written with no locant sits at C2, the one
#: position whose hydrogen a prefix can take ('All locants are omitted for parent compounds when all
#: substitutable hydrogen atoms have the same locant'). The prefix 'acetamido' is not read: no book row cites one with a
#: group on C2.
#: in general nomenclature these prefixes on a retained acid name replace an oxygen atom of the acid group, not a
#: hydrogen of C2 ('peroxyacetic acid' is 'ethaneperoxoic acid'; the Blue Book)
_ACID_REPLACEMENT = re.compile(r"(?:di|tri)?(?:peroxy|thio|seleno|telluro)")
ACET_PARENTS = {'acetic': 'ethanoic', 'acetate': 'ethanoate', 'acetamide': 'ethanamide',
                'acetonitrile': 'ethanenitrile'}
UNSAT = re.compile(r"^(?:(?:" + MULT_RE + r")?(?:en|ene|yn|yne))$")
_UNSAT_SUFFIX = re.compile(r"^((?:" + MULT_RE + r")?(?:en|yn))(e?)(di)?(oic|oate|oyl|oyloxy|al|amide|amido|nitrile|"
                           r"ohydrazide|hydrazide|oyl chloride|imidamide|imidothioate|imidate|hydrazonate|ethioic|oxamide|"
                           r"thioamide|ohydroxamic|imidic|imidothioic|imidoselenoic|imidotelluroic)?$")


def _ring_perms(n):
    perms = []
    for start in range(n):
        for direction in (1, -1):
            perms.append({(start + direction * i) % n + 1: i + 1 for i in range(n)})
    return perms


def _chain_perms(n):
    return [{i: i for i in range(1, n + 1)}, {i: n + 1 - i for i in range(1, n + 1)}]


#: an element locant ('N', 'N4', "N'", 'O'): its element, superscript and primes
ELEMENT_LOCANT = re.compile(r"([A-Z][a-z]?)(\d*)('*)")


def int_locs(locs):
    out = []
    for loc in locs:
        if not re.fullmatch(r"\d+", loc):
            return None
        out.append(int(loc))
    return out


#: the symmetry of the fixed numbering of naphthalene (1-8) and anthracene (1-10)
#: (peripheral nonfusion atoms; read off the book's numbering)
_FUSED_PERMS = {
    'naphthalene': [{i: i for i in range(1, 9)},
                    {1: 4, 2: 3, 3: 2, 4: 1, 5: 8, 6: 7, 7: 6, 8: 5},
                    {1: 5, 2: 6, 3: 7, 4: 8, 5: 1, 6: 2, 7: 3, 8: 4},
                    {1: 8, 2: 7, 3: 6, 4: 5, 5: 4, 6: 3, 7: 2, 8: 1}],
    'anthracene': [{i: i for i in range(1, 11)},
                   {1: 4, 2: 3, 3: 2, 4: 1, 5: 8, 6: 7, 7: 6, 8: 5, 9: 9, 10: 10},
                   {1: 5, 2: 6, 3: 7, 4: 8, 5: 1, 6: 2, 7: 3, 8: 4, 9: 10, 10: 9},
                   {1: 8, 2: 7, 3: 6, 4: 5, 5: 4, 6: 3, 7: 2, 8: 1, 9: 10, 10: 9}],
}


#: the two endings of a one-bond unsaturated substituent chain written on its bare stem: one 'en' or 'yn' and
#: then the free valence, each with one locant ('prop-2-en-1-yl', 'prop-1-en-2-yl', 'pent-4-yn-1-yl')
_ONE_BOND_UNSAT = ('en', 'yn')


def _bare_stem_alkenyl(p, stem):
    """True for an enclosed substituent unit on a bare carbon-chain stem of three or more atoms that carries one
    double or triple bond and one free valence, each locanted ('[(2E)-3-phenylprop-2-en-1-yl]'): the
    substituent groups of unsaturated acyclic hydrocarbons, 'but-3-en-2-yl (preferred prefix)' (the Blue Book).
    The stem has no euphonic 'a' there because the first ending begins with a vowel; a stem that needs it
    ('hexa-2,4-dien-1-yl') is read through its 'a' tail. A replacement chain ('2-oxa-1-thiaeth-1-en-1-yl') and every
    other shape keep no model."""
    n = STEMS.get(stem, 0)
    if p.repl or n < 3 or len(p.endings) != 2:
        return False
    (unsat_locs, unsat, unsat_added), (fv_locs, fv, fv_added) = p.endings
    if not (unsat in _ONE_BOND_UNSAT and fv == 'yl' and not unsat_added and not fv_added
            and len(unsat_locs) == 1 and len(fv_locs) == 1):
        return False
    bond, free = unsat_locs[0], fv_locs[0]
    return bond.isdigit() and free.isdigit() and 1 <= int(bond) < n and 1 <= int(free) <= n


def ring_or_chain_model(p, is_subst_unit):  # noqa: C901 -- one reading per parent kind
    """(kind, n, perms, feats) of a unit whose parent's numbering symmetries are known from the
    name alone (an unbranched carbon chain, a carbocyclic or retained / Hantzsch-Widman
    monocycle, naphthalene, anthracene), or None. ``feats['prefix']`` holds (key, locants) of the
    prefixes on numbered positions, ``feats['prefix_src']`` the prefixes themselves in the same
    order (a prefix whose locants are all element locants goes to ``feats['letter']``)."""
    par = p.parent
    acet = par in ACET_PARENTS
    if acet:
        par = ACET_PARENTS[par]
    if not par or 'multiplicative' in p.notes or 'isotope_or_other' in p.notes or 'enc_after_parent' in p.notes:
        return None
    feats = {'hetero': {}, 'suffix': [], 'addedH': [], 'unsat_b': [], 'double_b': [], 'hydro': [],
             'prefix': [], 'prefix_src': [], 'ih': []}
    implied = []
    for locs, raw in p.repl:
        mm = re.fullmatch(r"(?:(" + MULT_RE + r"))?(.+)", raw)
        el = REPL_ELEMENT.get(mm.group(2))
        il = int_locs(locs)
        if el is None or il is None:
            return None
        for x in il:
            feats['hetero'][x] = el
    m = re.fullmatch(r"cyclo(" + STEM_RE + r")(a|an|ane|ene|en|yl|ylidene|ane?(?:carbonitrile|carboxylic|"
                     r"carboxamide|carbaldehyde|thiol|ol|amine|one|carbonyl))?", par)
    mc = re.fullmatch(r"(" + STEM_RE + r")(a|an|ane|ene|en|yl|ylidene|anoic|anoate|anoyl|anal|anamide|anenitrile|"
                      r"anedioic|anedioate|anediamide|anedinitrile|anedioyl|anamido|ane?thiol|anoyloxy)?", par)
    if m and STEMS[m.group(1)] >= 3:
        n = STEMS[m.group(1)]
        kind = 'ring'
        tail = m.group(2) or ''
        if tail in ('yl', 'ylidene') or (tail.startswith('an') and len(tail) > 3):
            implied = [1]
    elif par in ('benzene', 'benzen'):
        n, kind = 6, 'ring'
    elif par in _BENZ_FUNC:
        if _BENZ_FUNC[par] is None:
            return None
        n, kind = 6, 'ring'
        implied = [1]
    elif mc and not (is_subst_unit and mc.group(2) in (None, '') and not _bare_stem_alkenyl(p, mc.group(1))):
        n = STEMS[mc.group(1)]
        kind = 'chain'
        tail = mc.group(2) or ''
        if tail in ('yl', 'ylidene', 'anoic', 'anoate', 'anoyl', 'anal', 'anamide', 'anenitrile', 'anamido',
                    'anoyloxy'):
            implied = [1]
        elif tail.startswith('anedi'):
            implied = [1, n]
    elif re.fullmatch(r"naphthalen(?:e)?", par) and not p.hydro and not p.ih:
        n, kind = 'naphthalene', 'fused'
    elif re.fullmatch(r"anthracen(?:e)?", par) and not p.hydro and not p.ih:
        n, kind = 'anthracene', 'fused'
    else:
        key = None
        pl = ','.join(p.parent_locs) if p.parent_locs else ''
        for cand in ((pl + '-' + par) if pl else None, par):
            if cand is None:
                continue
            for stem in sorted(RINGS, key=len, reverse=True):
                if cand.startswith(stem) and re.fullmatch(r"e?", cand[len(stem):]):
                    key = stem
                    break
            if key:
                break
        if not key:
            return None
        n, het, _manc = RINGS[key]
        feats['hetero'].update(het)
        kind = 'ring'
    feats['suffix'] += implied
    kinds = set()
    for locs, txt, added in p.endings:
        il = int_locs(locs)
        if il is None:
            return None
        txt = txt or ''
        mu = _UNSAT_SUFFIX.match(txt)
        if UNSAT.match(txt) or (mu and mu.group(4)):
            feats['unsat_b'] += il
            if 'en' in (mu.group(1) if mu else txt):
                feats['double_b'] += il
            if mu and mu.group(4):
                feats['suffix'] += [1] if not mu.group(3) else [1, n]
                kinds.add(mu.group(4))
            continue
        if txt or added:
            feats['suffix'] += il
        if txt:
            kinds.add(re.sub(r"^(?:" + MULT_RE + r")", '', txt))
        if added:
            feats['addedH'] += [int(x) for x in re.findall(r"(\d+)H", added)]
    if len(kinds) > 1:
        # suffixes of two kinds (a cationic and a radical centre, two free valences of different
        # bond order): criterion (c) of holds them as one set, and the book ranks the kinds
        # within it ('4,4-dimethylpiperazin-4-ium-1-ylium (PIN)' the Blue Book,
        # 'anthracen-9(10H)-yl-10-ylidene (PIN)') by rules this model does not hold
        return None
    for locs, _raw in p.hydro:
        il = int_locs(locs)
        if il is None:
            return None
        feats['hydro'] += il
    for g in p.ih:
        il = int_locs([x[:-1] for x in g])
        if il is None:
            return None
        feats['ih'] += il
    feats['letter'] = []
    for pr in p.prefixes:
        if not pr.locs:
            if not acet or _ACID_REPLACEMENT.fullmatch(pr.key or ''):
                return None
            feats['prefix'].append((pr.key, [2] * max(1, pr.mult)))
            feats['prefix_src'].append(pr)
            continue
        mms = [ELEMENT_LOCANT.fullmatch(loc) for loc in pr.locs]
        if all(mms):
            # N-, O-, S- prefixes sit on the suffix group: they take part in criterion (f) with
            # their superscript (the suffix position)
            for mm in mms:
                feats['letter'].append((mm.group(1), int(mm.group(2)) if mm.group(2) else None))
            continue
        il = int_locs(pr.locs)
        if il is None:
            return None
        feats['prefix'].append((pr.key, il))
        feats['prefix_src'].append(pr)
    feats['stereo'] = _parent_stereo(p.stereo)
    feats['prefix_cip'] = [(il, pr.raw) for pr, (_key, il) in zip(feats['prefix_src'], feats['prefix'])]
    feats['prefix_class'] = [(pr.key, _own_locants(pr.raw)) for pr in feats['prefix_src']]
    allpos = feats['suffix'] + feats['unsat_b'] + feats['hydro'] + feats['ih'] + feats['addedH'] + \
        [x for _, lst in feats['prefix'] for x in lst] + list(feats['hetero'])
    if kind == 'fused':
        perms = _FUSED_PERMS[n]
        if any(x not in perms[0] for x in allpos) or feats['unsat_b']:
            return None
        return kind, len(perms[0]), perms, feats
    if any(x < 1 or x > n for x in allpos):
        return None
    perms = _chain_perms(n) if kind == 'chain' else _ring_perms(n)
    return kind, n, perms, feats


_STEREO_TOKEN = re.compile(r"(\d+)([A-Za-z]+)")
_CIP_CODES = ('R', 'S', 'r', 's', 'Z', 'E', 'M', 'P')


def _parent_stereo(blocks):
    """``[(locant, code)]`` of the stereo blocks of a unit ('2R,6S', '2Z,9E'), or None when a descriptor is
    one the (j) term of :func:`vector` cannot place (a primed or lettered locant, 'rel', 'cis')."""
    out = []
    for block in blocks:
        for tok in block.split(','):
            m = _STEREO_TOKEN.fullmatch(tok.strip())
            if m is None or m.group(2) not in _CIP_CODES:
                return None
            out.append((int(m.group(1)), m.group(2)))
    return out


#: the rank of a CIP descriptor for (the Blue Book): "Z, R, M, and r (pseudoasymmetry) that are
#: preferred to E, S, P, and s". The same table and the same key as ``naming_utils.cip_locant_rank_key``, which the
#: numbering of the names reads; the checks import no naming code (test_pin_spelling_interface), so it is held here
#: and ``tests/unit/validation/test_pin_spelling_numbering_stereo.py`` holds the two together.
_J_RANK = {'z': 0, 'r': 0, 'm': 0, 'e': 1, 's': 1, 'p': 1}
_DESCRIPTOR_BLOCK = re.compile(r"\(([^()]*)\)")
_DESCRIPTOR_TOKEN = re.compile(r"(?:\d+[a-z]?)?([rsRSEZMP])")


def _prefix_codes(raw):
    """The CIP descriptors a prefix cites, in the order it cites them: ``['R', 'S']`` for
    '(2R,3S)-3-chlorobutan-2-yl', ``['R']`` for '[(1R)-1-chloroethyl]sulfanyl'."""
    out = []
    for block in _DESCRIPTOR_BLOCK.findall(raw):
        toks = block.split(',')
        if all(_DESCRIPTOR_TOKEN.fullmatch(t) for t in toks):
            out += [_DESCRIPTOR_TOKEN.fullmatch(t).group(1) for t in toks]
    return out


def _own_locants(raw):
    """The locants a prefix cites inside its own name, in order, its stereodescriptors left out: ('1',) for
    '(1S)-1-chloropropoxy', ('3', '2') for '(2R,3S)-3-chlorobutan-2-yl'. (the Blue Book) orders
    prefixes of identical letters by them, so two prefixes are one to (g) only when these are the same too."""
    text = _DESCRIPTOR_BLOCK.sub(
        lambda m: '' if all(_DESCRIPTOR_TOKEN.fullmatch(t) for t in m.group(1).split(',')) else m.group(0), raw)
    return tuple(re.findall(r"\d+[a-z]?", text))


def _stereo_key(items):
    """The (j) key of one numbering: ``(locant, code)`` pairs ranked in order of locant, the first point of
    difference deciding; at one locant the preferred member of its pair, then (Sequence Rule 4a) a chiral
    before a pseudoasymmetric one. () without a descriptor."""
    rows = sorted((loc, _J_RANK[code.lower()], 0 if code.isupper() else 1) for loc, code in items)
    return (tuple((loc, rank) for loc, rank, _kind in rows), tuple(kind for _loc, _rank, kind in rows)) if rows else ()


def _cip_term(feats, mp, n, kind):
    """The (j) term of :func:`vector`: the descriptors of the parent and of the prefixes, together, at the
    locants numbering ``mp`` gives them (``### NUMBERING``, the Blue Book; ``(2Z,4S,8R,9E)-undeca-
    2,9-diene-4,8-diol (PIN)``, ; ``1-[(2R)-butan-2-yl]-3-[(2S)-butan-2-yl]benzene (PIN)``). A prefix's
    descriptors stand at the locant it is attached at, after those of the parent at that locant. () when the
    descriptors of the unit cannot all be placed. A unit with an isotopic descriptor has no model
    (``ring_or_chain_model``): (i), which comes before (j), is not modelled here."""
    if feats.get('stereo') is None:
        return ()
    items = []
    for loc, code in feats['stereo']:
        if code in ('Z', 'E'):
            if loc not in feats['double_b']:
                return ()
            items.append(((bond_loc(mp[loc], mp[loc % n + 1 if kind == 'ring' else loc + 1], n, kind), 0), code))
        elif loc in mp:
            items.append(((mp[loc], 0), code))
        else:
            return ()
    for il, raw in feats['prefix_cip']:
        for x in il:
            if x in mp:
                items += [((mp[x], k), code) for k, code in enumerate(_prefix_codes(raw), 1)]
    return _stereo_key(items)


def prefix_labels(feats):
    """The labels of the terms of :func:`vector` after :data:`LABELS`: one per prefix (the prefixes of one
    alphanumerical key and own locants are one), then the stereodescriptors."""
    return [f'prefix {k}' for k, _own in dict.fromkeys(feats['prefix_class'])] + ['stereodescriptors (j)']


def bond_loc(a, b, n, kind):
    if kind == 'ring' and {a, b} == {1, n}:
        return n
    return min(a, b)


def vector(feats, mp, n, kind, letters_first=True):
    """The locant sets of a unit under numbering ``mp``, in the order of the criteria.
    ``letters_first``: an element locant ('N4') ranks below a numeral; False
    ranks it above (the order the PIN 'N4,2-dimethylpentane-2,4-diamine' needs)."""
    def tr(lst):
        return sorted(mp[x] for x in lst)

    def trb(lst):
        out = []
        for k in lst:
            k2 = k % n + 1 if kind == 'ring' else k + 1
            out.append(bond_loc(mp[k], mp[k2], n, kind))
        return sorted(out)

    het = feats['hetero']
    senior_first = []
    if kind == 'ring' and het:
        top = min(_SENIOR.index(e) if e in _SENIOR else 99 for e in het.values())
        inv = {mp[x]: x for x in mp}
        a1 = inv[1]
        senior_first = [0 if (a1 in het and (_SENIOR.index(het[a1]) if het[a1] in _SENIOR else 99) == top) else 1]
    lrank, nrank = (0, 1) if letters_first else (1, 0)
    letters_ = sorted((lrank, el, mp[s] if s is not None else 0) for el, s in feats.get('letter', []))
    numerals = [(nrank, '', x) for x in tr([x for _, lst in feats['prefix'] for x in lst])]
    v = [senior_first, tr(list(het)),
         [mp[x] for x in sorted(het, key=lambda x: (_SENIOR.index(het[x]) if het[x] in _SENIOR else 99, mp[x]))],
         tr(feats['ih']), tr(feats['suffix']), tr(feats['addedH']),
         sorted(tr(feats['hydro']) + trb(feats['unsat_b'])), trb(feats['double_b']),
         sorted(letters_ + numerals)]
    # (g) compares the prefix cited first: prefixes with one alphanumerical key and the same own locants
    # are one prefix to it. leaves the stereodescriptors out, so two prefixes that
    # differ only in R and S are one and their locants one set; the choice between them is (j)'s, after (i), not this vector's.
    by_class = {}
    for cls, (_key, lst) in zip(feats['prefix_class'], feats['prefix']):
        by_class.setdefault(cls, []).extend(lst)
    for lst in by_class.values():
        v.append(tr(lst))
    v.append(_cip_term(feats, mp, n, kind))
    return v


LABELS = ['senior heteroatom at 1', 'heteroatoms', 'heteroatoms by seniority', 'IH', 'suffix/free valence',
           'added H', 'hydro/ene/yne', 'double bonds', 'all prefixes']
