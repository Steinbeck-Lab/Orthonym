"""Spelling checks of enclosing marks, multiplying prefixes, hyphens and the order of prefixes
(registered with :func:`orthonym.validation.pin_spelling.register`).

All read the name lexically (:mod:`.lexer`, :mod:`.units`); no naming code, no OPSIN.
"""
from __future__ import annotations

import re

from ..pin_spelling import SpellingFailure, register
from .lexer import UnbalancedMarksError, enclosures, normalise
from .models import P10, read_units, show
from .units import split_simple

# ------------------------------------------------------------------ enclosing marks
_CYCLE = ['(', '[', '{']


@register('P-16.5')
def enclosing_marks_check(mol, name):
    """() "Enclosing marks must not be omitted from preferred IUPAC names"; the marks
    must pair. nesting order ``{[({[( )]})]}``: the level of a counted mark is one
    more than the highest level among its counted descendants; the parentheses of added indicated
    hydrogen and the brackets of fusion, spiro, ring-assembly and von Baeyer descriptors are
    ignored; consecutive marks of one level
    take the next level. "Parentheses are used to enclose terms modified by the
    numerical prefixes 'bis', 'tris', 'tetrakis', etc."."""
    s = normalise(name)
    try:
        encs = enclosures(s)
    except UnbalancedMarksError as e:
        return SpellingFailure('P-16.5', f'unbalanced enclosing marks: {e}')
    if P10.search(name):
        return None
    lev = {}

    def kids(e):
        out = []
        for c in e.children:
            if c.counted:
                out.append(c)
            else:
                out.extend(kids(c))
        return out

    def level(e):
        if id(e) in lev:
            return lev[id(e)]
        ks = kids(e)
        lv = 1 + max((level(k) for k in ks), default=0)
        if e.kind == 'subst':
            first = [k for k in ks if k.start == e.start + 1]
            if first and first[0].typ == _CYCLE[(lv - 1) % 3]:
                lv += 1
        lev[id(e)] = lv
        return lv

    for e in encs:
        if e.kind != 'subst':
            continue
        lv = level(e)
        exp = _CYCLE[(lv - 1) % 3]
        if e.typ != exp:
            return SpellingFailure('P-16.5.4', f"'{e.typ}' at nesting level {lv} (expected '{exp}') "
                                               f"around '{e.content[:50]}'")
    for m in re.finditer(r"(?:^|[-\s\])}',\d])(bis|tris|tetrakis|pentakis|hexakis)(?=[a-z])", s):
        word = re.match(r"[a-z]+", s[m.end(1):]).group(0)
        pre, rest = split_simple(word)
        if not pre or rest:
            continue      # 'trispiro', 'trisila', 'bistibinane': no multiplied substituent prefix
        return SpellingFailure('P-16.5.1.10', f"'{m.group(1)}' not followed by an enclosing mark: "
                                             f"...{s[m.start(1):m.start(1) + 20]}")
    return None


_DIVALENT = {'oxy', 'dioxy', 'peroxy', 'carbonyl', 'sulfonyl', 'sulfinyl', 'carbonothioyl', 'sulfanediyl',
             'azanediyl', 'diazenyl', 'methylene', 'phosphoryl'}


@register('P-16.5.1.1')
def compound_prefix_enclosure_check(mol, name):
    """() parentheses around compound and complex prefixes. A run of three or more
    simple components in which a divalent component follows the first is a compound prefix
    whose leading part is not enclosed ('pentyloxycarbonyl' for '(pentyloxy)carbonyl':
    keeps only methoxy, ethoxy, propoxy, butoxy, phenoxy and tert-butoxy as simple alkoxy
    prefixes; '(benzyloxy)carbonyl (preferred prefix)'); one locant in front of three
    concatenated components is a locant of the second ('2-methoxyethylsulfamoyl')."""
    if P10.search(name):
        return None
    parsed = read_units(name)
    if parsed is None:
        return None
    _s, _encs, ps = parsed
    for p in ps:
        toks = p.unit.toks
        for i, t in enumerate(toks):
            if t.kind != 'TXT':
                continue
            pre, rest = split_simple(t.text)
            comps = [x for x in pre if x[1] not in ('tert', 'sec')]
            if len(comps) < 3 or rest:
                continue
            if any(x[1] in _DIVALENT for x in comps[1:]):
                return SpellingFailure('P-16.5.1.1', f"compound component not enclosed in '{t.text}'")
            if i > 0 and toks[i - 1].kind == 'LOC' and len(toks[i - 1].locs) == 1 and comps[0][0] is None:
                return SpellingFailure('P-16.5.1.1', f"compound component not enclosed in "
                                                     f"'{toks[i - 1].text}-{t.text}'")
        for i, t in enumerate(toks):
            if t.kind != 'TXT' or i < 2 or toks[i - 1].kind != 'ENC' or toks[i - 2].kind != 'LOC':
                continue
            if not all(loc.isdigit() for loc in toks[i - 2].locs):
                continue
            pre, rest = split_simple(t.text)
            comps = [x for x in pre if x[1] not in ('tert', 'sec')]
            if len(comps) >= 2 and not rest and comps[-1][1] in _DIVALENT | {'sulfanyl', 'selanyl', 'amino'}:
                return SpellingFailure('P-16.5.1.1', f"'{toks[i - 2].text}-({toks[i - 1].text[:25]})' sits on "
                                                     f"'{comps[0][1]}' of '{t.text}', which is not enclosed")
    return None


# ------------------------------------------------------------------ alphanumerical order
def _inner_locs(raw):
    """The locants inside a prefix in order of appearance (stereodescriptors removed)."""
    t = re.sub(r"\([^()]*?(?:R|S|E|Z)\)-?", '', normalise(raw))
    out = [int(m.group(1)) for m in re.finditer(r"(?<![A-Za-z\d])(\d+)(?=[,\-])", t)]
    return out or None


@register('P-14.5')
def alphanumerical_order_check(mol, name):
    """() simple prefixes are arranged alphabetically, multiplying prefixes do not
    alter the order; a substituent prefix begins with the first letter of its
    complete name; with identical letters, the lower locants at the first point
    of difference come first; hydro prefixes are cited after the alphabetized
    prefixes."""
    if P10.search(name):
        return None
    parsed = read_units(name)
    if parsed is None:
        return None
    _s, _encs, ps = parsed
    for p in ps:
        keys = [pr for pr in p.prefixes if not pr.nested]
        for a, b in zip(keys, keys[1:]):
            ka, kb = a.key.lower(), b.key.lower()
            if not ka or not kb:
                continue
            n = min(len(ka), len(kb))
            if ka[:n] > kb[:n]:
                return SpellingFailure('P-14.5', f"'{a.raw}' cited before '{b.raw}' in '{show(p.unit.text)[:60]}'")
            if ka == kb and a.kind == b.kind == 'enclosed':
                ia = re.findall(r"(?:^|[-(\[{])(as|s|sec|tert|cis|trans|N|O|S)-", normalise(a.raw))
                ib = re.findall(r"(?:^|[-(\[{])(as|s|sec|tert|cis|trans|N|O|S)-", normalise(b.raw))
                if ia != ib:
                    continue        # italic letters decide before locants
                la, lb = _inner_locs(a.raw), _inner_locs(b.raw)
                if la is not None and lb is not None and len(la) == len(lb) and la != lb and la > lb:
                    return SpellingFailure('P-14.5.4', f"'{a.raw}' cited before '{b.raw}': same letters, "
                                                       f"higher locants first")
        if p.order_after_hydro:
            return SpellingFailure('P-31.2.1', f"detachable prefix '{p.order_after_hydro[0].raw}' cited "
                                               f"after a hydro prefix")
    return None


# ------------------------------------------------------------------ 'bis' for substituted prefixes
def _organyl_word(s, enc):
    """The enclosure is the organyl group of an ester or salt word: an '-yl' group followed by a space and the class
    word ('di(3-formyl-4-nitrophenyl) sulfate'), not a multiplied parent or suffix."""
    content = enc.unit.encl.content
    end = enc.unit.encl.start + len(content) + 2
    return content.endswith('yl') and s[end:end + 1] == ' '


@register('P-16.3.5')
def multiplying_prefix_check(mol, name):
    """() "The numerical prefixes 'bis', 'tris', 'tetrakis', etc. are used to
    indicate a multiplicity of: (a) compound or complex (i.e. substituted) prefixes", e.g.
    'bis(2-chloropropan-2-yl)'; "any component which is substituted
    automatically requires use of the multiplicative forms 'bis', 'tris', etc."; hydro prefixes
    count ('bis(4,5-dihydrothiophen-2-yl)di(methyl)germane (PIN)'). 'di', 'tri', ... before
    an enclosure whose unit carries a detachable prefix fails; 'di([4-2H]benzoyl)' (an isotope
    descriptor) and 'di(1H-imidazol-1-yl)' (indicated hydrogen) are simple."""
    if P10.search(name):
        return None
    parsed = read_units(name)
    if parsed is None:
        return None
    s, _encs, ps = parsed
    hyphened = re.search(r"(?:^|[-\s(\[{,'\d])(di|tri|tetra|penta|hexa|hepta|octa|nona|deca)-[(\[{]", s)
    if hyphened:
        # the rule at: "No hyphen is placed after a numerical prefix cited in front of a compound
        # substituent enclosed by parentheses" ('1,4-di-(tert-butylperoxy)benzene')
        return SpellingFailure('P-16.2.4.2', f"'{hyphened.group(1)}-' before an enclosed component")
    for m in re.finditer(r"(?:^|[-\s(\[{,'\d])(di|tri|tetra|penta|hexa|hepta|octa|nona|deca)(?=[(\[{])", s):
        start = m.end(1)
        enc = next((p for p in ps if p.unit.encl is not None and p.unit.encl.start == start), None)
        if enc is None:
            continue
        if 'multiplicative' in enc.notes and not _organyl_word(s, enc):
            continue        # a multiplied parent or suffix ('benzene-1,3,5-tri([13C]carboxylic acid) (PIN)')
        if enc.prefixes or enc.hydro:
            return SpellingFailure('P-16.3.5', f"'{m.group(1)}' before the substituted component "
                                               f"'{show(enc.unit.text)[:50]}' (needs 'bis', 'tris', ...)")
    return None


#: the front of a component that opens with an attached fusion component: locants or indicated hydrogen, then a
#: component with its fusion descriptor ('benzo[a]', 'thieno[3,2-b]'; not 'bicyclo[', 'spiro[') or a benzo name
_FUSION_LEAD = re.compile(r"(?:\d[0-9A-Za-zλδ',]*-)+")
_FUSION_FRONT = re.compile(r"(?:\[[0-9,]+\])?[a-z]+[ao]\[")
_VON_BAEYER_OR_SPIRO_FRONT = re.compile(r"[a-z]*(?:cyclo|spiro)\[")


def _opens_with_fusion_component(content):
    """The enclosed component opens with an attached component of a fusion name: one with its fusion descriptor, or a
    benzo name behind locants ('1,3-benzothiazol-2-yl'); 'benzyl', 'benzoyl', 'benzenesulfonyl' are no fusion names."""
    lead = _FUSION_LEAD.match(content)
    rest = content[lead.end():] if lead else content
    if _FUSION_FRONT.match(rest) and not _VON_BAEYER_OR_SPIRO_FRONT.match(rest):
        return True
    return bool(lead) and rest.startswith("benz")


@register('P-16.3.6')
def fusion_component_multiplier_check(mol, name):
    """() 'bis', 'tris', ... "before attached components in fusion nomenclature to distinguish a
    multiplicative prefix from multiplied attached fusion components": 'bis(benzo[a]anthracen-1-yl) (preferred prefix)
    ... whereas dibenzo[a]anthracen-1-yl might be interpreted as a dibenzoanthracene ring system'; the locants
    in between change nothing ('bis(1,2-oxazol-3-yl) ... whereas di(1,2-oxazol-3-yl) might be interpreted as a dioxazole
    ring system'). 'di', 'tri', ... before an enclosure that opens with an attached fusion component
    ('di(1,3-benzothiazol-2-yl)', 'di(benzo[c]acridin-7-yl)') fails."""
    if P10.search(name):
        return None
    parsed = read_units(name)
    if parsed is None:
        return None
    s, _encs, ps = parsed
    for m in re.finditer(r"(?:^|[-\s(\[{,'\d])(di|tri|tetra|penta|hexa)(?=[(\[{])", s):
        start = m.end(1)
        enc = next((p for p in ps if p.unit.encl is not None and p.unit.encl.start == start), None)
        if enc is None:
            continue                # a multiplied parent or ester word too ('bis(cyclobuta[1,2-c]furan)')
        if _opens_with_fusion_component(enc.unit.encl.content):
            return SpellingFailure('P-16.3.6', f"'{m.group(1)}' before the fusion component "
                                               f"'{show(enc.unit.encl.content)[:50]}' (needs 'bis', 'tris', ...)")
    return None


@register('P-16.3.4')
def bis_before_simple_component_check(mol, name):
    """() parentheses with 'di', 'tri', ... enclose "simple components
    containing brackets": 'di(bicyclo[3.2.1]octan-3-yl) (preferred prefix)', '3,5-di([1,1'-
    biphenyl]-3-yl)pyridine (PIN)'; 'bis', 'tris', ... are for substituted components
    and the ambiguities of. 'bis' before an unsubstituted
    component whose brackets are a ring-assembly, von Baeyer or spiro descriptor fails, unless
    the component carries skeletal replacement ('a') prefixes, a fusion
    descriptor or begins with a multiplying prefix."""
    if P10.search(name):
        return None
    res = read_units(name)
    if res is None:
        return None
    s, _encs, ps = res
    for m in re.finditer(r"(?:^|[-\s(\[{,'\d])(bis|tris|tetrakis)(?=[(\[{])", s):
        start = m.end(1)
        enc = next((p for p in ps if p.unit.encl is not None and p.unit.encl.start == start), None)
        if enc is None or 'multiplicative' in enc.notes or enc.prefixes or enc.hydro or enc.repl:
            continue
        kinds = {c.kind for c in enc.unit.encl.children}
        if not kinds & {'assembly', 'vonbaeyer', 'spiro'} or kinds & {'fusion', 'component_loc', 'annulene'}:
            continue
        if re.match(r"(?:\d+[a-z]?'*(?:,\d+[a-z]?'*)*-)?(?:di|tri|tetra|bi)(?!cyclo|spiro)", enc.unit.encl.content):
            continue
        return SpellingFailure('P-16.3.4', f"'{m.group(1)}' before the simple component "
                                           f"'{enc.unit.encl.content[:50]}' (needs 'di', 'tri', ...)")
    return None


#: a retained parent name with indicated hydrogen, bare or with one simple suffix ('1H-indole', '1H-indol-3-yl',
#: '1H-isoindole-1,3(2H)-dione'); the same closed list as ``assembly.indicated_hydrogen_unit`` (no Hantzsch-Widman,
#: fusion, locant-led or 'thio' name, no ion: salts keep their own use, 'bis(methanaminium) sulfate (PIN)')
_IH_RETAINED_STEMS = ("indol", "isoindol", "indazol", "inden", "carbazol", "purin", "pyrrol", "imidazol", "pyrazol",
                      "pyran", "xanthen", "fluoren", "phenalen", "quinolizin", "pyrrolizin", "perimidin",
                      "phenothiazin", "phenoxazin", "phenoselenazin", "phenotellurazin")
_IH_SIMPLE_SUFFIXES = ("yl", "ylidene", "ylidyne", "one", "dione", "thione", "ol", "diol", "thiol", "amine", "diamine",
                       "imine", "carboxylic acid", "carbaldehyde", "carbonitrile", "carboxamide", "sulfonic acid")
_IH_SIMPLE_COMPONENT = re.compile(
    r"\d+[a-z]?H(?:,\d+[a-z]?H)*-(?:" + "|".join(_IH_RETAINED_STEMS) + r")e?"
    r"(?:-[0-9,]+(?:\(\d+[a-z]?H\))?-(?:" + "|".join(_IH_SIMPLE_SUFFIXES) + r"))?")


@register('P-16.3.2')
def bis_before_indicated_hydrogen_check(mol, name):
    """Heading "General methodology", (a): "Simple components are unsubstituted parent hydrides ...;
    unsubstituted prefixes ... All of these are multiplied by the multiplicative prefixes 'di', 'tri', etc."; 'bis' only
    for an ambiguity; an indicated hydrogen is no substituent ('di(1H-imidazol-1-yl)methanethione (PIN)').
    'bis', 'tris', ... before an unsubstituted component that is a retained name with indicated hydrogen
    ("3,3'-methylenebis(1H-indole)", 'tris(1H-indol-3-yl)') fails; 'bis(2H-tetrazol-5-yl)' (Hantzsch-Widman),
    'bis(1H-pyrrolo[2,3-b]pyridin-3-yl)' (fusion) and 'bis(1H-1,2,4-triazol-1-yl)' (locant-led) keep 'bis'
    for an ambiguity.
    """
    if P10.search(name):
        return None
    res = read_units(name)
    if res is None:
        return None
    s, _encs, ps = res
    for m in re.finditer(r"(bis|tris|tetrakis|pentakis|hexakis)(?=[(\[{])", s):
        start = m.end(1)
        enc = next((p for p in ps if p.unit.encl is not None and p.unit.encl.start == start), None)
        if enc is None or enc.prefixes or enc.hydro or enc.repl:
            continue
        if _IH_SIMPLE_COMPONENT.fullmatch(enc.unit.encl.content):
            return SpellingFailure('P-16.3.2', f"'{m.group(1)}' before the simple component "
                                               f"'{enc.unit.encl.content[:50]}' (needs 'di', 'tri', ...)")
    return None


#: parents with one substitutable position or a mononuclear parent hydride (
#:): every substituent prefix but the first is enclosed
_ONE_POSITION_PARENTS = re.compile(
    r"^(?:methane|silane|germane|stannane|plumbane|borane|phosphane|arsane|stibane|bismuthane|"
    r"methanol|methanethiol|methanone|methanethione|silanol|silanecarboxylic|acetonitrile|acetic|"
    r"phosphinic)$")
_CARRIER = re.compile(r"(?:yl|ylidene|oxy|carbonyl|sulfonyl|sulfinyl)$")


@register('P-16.5.1.1')
def one_position_parent_enclosure_check(mol, name):
    """On a mononuclear parent or a parent with one substitutable position, the leading run of
    letters of the name splits into two or more substituent prefixes and ends in a group that
    carries the earlier ones ('methyldiselanyl(methylsulfanyl)methane' for the PIN
    '(methyldiselanyl)(methylsulfanyl)methane'): a compound prefix without its
    parentheses or a second substituent without them (
    '(chloromethyl)(methyl)silane (PIN)', 'chloro(methyl)silane (PIN)'). A run of two or more
    simple prefixes without marks ('bromodichlorofluoromethane', 'trichlorofluoromethane') fails
    too: the second and further prefixes are enclosed, a multiplier outside the marks
    ('bromodi(chloro)(fluoro)methane'; USER ruling 2026-12-18 over the book's own
    'bromo(chloro)fluoromethane (PIN)')."""
    if P10.search(name):
        return None
    res = read_units(name)
    if res is None:
        return None
    _s, _encs, ps = res
    for p in ps:
        if p.unit.encl is not None or not _ONE_POSITION_PARENTS.match(p.parent or ''):
            continue
        if any(t.kind in ('LOC', 'IH', 'ASM', 'OTHER') for t in p.unit.toks):
            continue
        first = next((t for t in p.unit.toks if t.kind == 'TXT'), None)
        if first is None:
            continue
        pre, _rest = split_simple(first.text)
        comps = [x for x in pre if x[1] not in ('tert', 'sec')]
        if len(comps) >= 2 and _CARRIER.search(comps[-1][1]) and first.text != p.parent:
            return SpellingFailure('P-16.5.1.1', f"'{first.text}' on '{p.parent}': a compound or second "
                                                 f"substituent prefix without parentheses")
        if len(comps) >= 2 and first.text != p.parent:
            return SpellingFailure('P-16.5.1.1', f"'{first.text}' on '{p.parent}': a second substituent prefix "
                                                 f"without parentheses")
    return None


# ------------------------------------------------------------------ hyphen after an enclosing mark
_CLOSE_THEN_LOCANT = re.compile(r"[)\]}](?=\d)")


@register('P-16.2.4.1')
def hyphen_after_enclosure_check(mol, name):
    """(): hyphens are used "after parentheses, if the closing parenthesis is
    followed by a locant" ('1-(chloromethyl)-4-nitrobenzene (PIN)'). A closing mark directly
    followed by a digit has lost it ('N-{...}1H-indazole-3-carboxamide'). Fusion and von Baeyer
    brackets are followed by letters, superscripts by ']'."""
    s = normalise(name)
    m = _CLOSE_THEN_LOCANT.search(s)
    if m:
        return SpellingFailure('P-16.2.4.1', f"no hyphen between '{s[m.start()]}' and the locant: "
                                             f"...{s[max(0, m.start() - 15):m.start() + 6]}")
    return None


# ------------------------------------------------------------------ 'bi' before 'cyclo'
@register('P-28.2.1')
def assembly_component_enclosure_check(mol, name):
    """(heading) "Ring assemblies with a single bond junction", "(1) by
    placing the prefix 'bi' before the name of the corresponding parent hydride
    enclosed in parentheses, if necessary. Parentheses are used to avoid confusion with von Baeyer
    names": '1,1'-bi(cyclohexane)', '[1,1'-bi(cyclohexan)]-4-yl-4'-ylidene',
    '4,4'-dimethyl[1,1'-bi(cyclohexan)]-2-ol (PIN)'. 'bi' set directly before 'cyclo'
    reads as the von Baeyer prefix 'bicyclo', and a von Baeyer name always has its descriptor
    ('bicyclo[2.2.1]heptane'): 'bicyclo' not followed by '[' is the assembly of a cycloalkane
    without its parentheses ('[1,1'-bicyclohexane]-4-ol'), not a PIN. Lexical only."""
    m = re.search(r"bicyclo(?!\[)", normalise(name))
    if m:
        return SpellingFailure('P-28.2.1', "'bi' before 'cyclo' without parentheses reads as a von "
                                           "Baeyer prefix: ..." + normalise(name)[max(0, m.start() - 8):m.end() + 10])
    return None


#: a simple substituent prefix qualified by a locant and joined bare to the next part of the name: 'pyridin-2-ylamino',
#: 'N-propan-2-ylbenzohydrazide', 'cyclopenta-2,4-dien-1-ylidenemethanone'. Not: an ester or salt word (a space
#: follows), a composite free valence ('naphthalen-3-yl-1(2H)-ylidene', a locant follows), '-ylium', '-ylene', '-ylidyne'
#: (nor a radical '-ylo' prefix, '3-(1-yloethyl)cyclopentyl (PIN)'; '-yloxy', '-yloxolane', '-yloxane' are read)
_BARE_LOCANTED_YL = re.compile(r"\d'*-(?:yl(?!idene|ium|idyne|ene|o(?!x))|ylidene)(?=[a-z]|-[A-Za-z])")


@register('P-16.5.1.3')
def locanted_simple_prefix_enclosure_check(mol, name):
    """(the Blue Book): "Parentheses are placed also around prefixes denoting simple substituent groups
    qualified by locants"; '(pyridin-2-yl)oxy (preferred prefix)', '2-[di(butan-2-yl)amino]butan-2-ol (PIN)'
    , '(propan-2-yl)cyanamide (PIN)'. A locanted '-yl' / '-ylidene' prefix joined bare to the next part
    of the name is no PIN spelling."""
    if not name or P10.search(name):
        return None
    m = _BARE_LOCANTED_YL.search(name)
    if not m:
        return None
    return SpellingFailure('P-16.5.1.3', f"the locanted prefix ending at {name[max(0, m.start() - 12):m.end()]!r} is "
                                         "not enclosed in parentheses")
