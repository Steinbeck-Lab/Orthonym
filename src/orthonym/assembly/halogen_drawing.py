"""A chlorine or bromine with a nonstandard bonding number, named through its iodine drawing.

RDKit gives chlorine and bromine the bonding number 1 only, and none to their anions, so it reads no SMILES of a
λ3-chlorane (``CC(C)(C)Cl=C``) or of a two-bond chloranuide (``C[Cl-]C``), and the engine has no molecule to name.
Iodine has the bonding numbers 1, 3, 5 and 7 in RDKit, and the producers of the λ-iodanes, the iodanuides and the
iodine rings name its drawing. :func:`iodine_drawing_row` names the molecule drawn with iodine in place of every such
atom and writes the chlorine or bromine stem for each iodine stem of that name. An input with iodine of its own
(:attr:`HalogenDrawing.own_iodine`) gives a name whose iodine stems are not all drawn atoms: each choice of stems to
respell is read back, and the first that OPSIN reads to the input's drawing ships.

What the element changes, and how each is kept out of a shipped name:

* Parent and numbering: none. The halogens stand together in every seniority order these follow: "For
  naming and numbering purposes, the following decreasing order of element seniority is followed: F > Cl > Br > I >
  At > O > ..." (the Blue Book), the classes of ("λ7, λ5 and λ3 halogen compounds in the order
  F > Cl > Br > I"), the heteroatoms of rings and chains.
* Alphanumerical order and the lowest locants it decides: the stem is a letter of a prefix's
  name. :func:`stem_may_change_the_spelling` declines a name where the stem begins a prefix, or where another part of
  the name shares the letters of the stem's prefix up to the stem.
* Elision: a vowel elided before the 'i' of 'iod' ('benziodoxole') is not elided before 'chlor' or
  'brom'; a stem right after other letters is declined, except after 'yl' or a multiplying prefix.
* CIP rule 1a ranks I above Br and Se, Cl below them: a descriptor can differ. The read-back
  compares the full standard InChIKey, stereo layer included, so such a name is declined, never shipped.

The name ships only when OPSIN reads it back to the full standard InChIKey of the input, with the label
systematic_verified: the input is drawn with chlorine or bromine, and the name of another drawing is never certified
as its PIN. The default tier declines it (NO_VERIFIED_PIN); a wider tier with no name to ship declines UNNAMEABLE.

Kept out of ``namer.py`` so that file stays within its size budget."""
import functools
import logging
import re
from typing import NamedTuple, Optional

from rdkit import Chem

#: the halogens drawn with iodine, and the stem written for 'iod' in the iodine drawing's name
_STEMS = {'Cl': 'chlor', 'Br': 'brom'}

_MULTIPLIER = r'(?:di|tri|tetra|penta|hexa|hepta|octa|nona|deca|bis|tris|tetrakis)'
#: the iodine stem as (the start of) a substituent prefix: 'iodyl', 'iodosyl', 'iodonio', 'λ3-iodanyl', '...ylidene'
_SUBSTITUENT_FORM = re.compile(r'iod(?:yl|osyl|onio|an(?:uid|id)?yl)')
#: the stem as the parent of an enclosed prefix: a λ hydride ('λ3-iodanyl'), an 'a' prefix ('1λ3-ioda-2,5-dioxa...'),
#: a Hantzsch-Widman ring ('1λ3-iodinan-1-yl', 'iodolane', 'iodetane', 'iodirane', 'iodepane')
_PARENT_STEM = re.compile(r'iod(?:an|a|in|ol|et|ir|ep)')
#: a locant ('2', "1,2'", 'N') right before the stem or its λ: the stem begins the prefix the locant belongs to
_LOCANT_END = re.compile(r"(?:[0-9][0-9,']*|[A-Z][0-9,'A-Z]*)$")


class HalogenDrawing(NamedTuple):
    iodine_smiles: str      # the input drawn with iodine in place of each halogen RDKit cannot read
    stem: str               # 'chlor' or 'brom'
    key: str                # the full standard InChIKey of the input
    radical: bool           # the input has a radical centre (OPSIN reads the name with -r)
    smiles: str = ''        # the input, compared atom by atom with the read-back (``validation.depiction_match``)
    own_iodine: bool = False  # the input has iodine of its own: not every iodine stem of the drawing's name is respelled


def relaxed_mol(smiles: str) -> Optional[Chem.Mol]:
    """``smiles`` read without RDKit's valence check (every other sanitization step runs), or None
    (``validation.depiction_match._relaxed``; a function-local import keeps ``orthonym.validation`` out of
    this module's import)."""
    from ..validation.depiction_match import _relaxed
    return _relaxed(smiles)


def halogen_drawing(smiles) -> Optional[HalogenDrawing]:
    """The iodine drawing of ``smiles``, or None: not a string, no Cl or Br in it, RDKit reads it (nothing to draw
    again), unreadable atoms not all chlorine or all bromine, a charge other than -1, 0 or +1
    on one, or an iodine drawing RDKit does not read with the hydrogens and radical electrons of the input."""
    if not isinstance(smiles, str) or ('Cl' not in smiles and 'Br' not in smiles) \
            or Chem.MolFromSmiles(smiles) is not None:
        return None
    mol = relaxed_mol(smiles)
    if mol is None:
        return None
    table = Chem.GetPeriodicTable()
    unread = [a for a in mol.GetAtoms() if a.GetSymbol() in _STEMS
              and a.GetTotalValence() not in table.GetValenceList(a.GetAtomicNum() - a.GetFormalCharge())]
    symbols = {a.GetSymbol() for a in unread}
    if len(symbols) != 1 or any(abs(a.GetFormalCharge()) > 1 for a in unread):
        return None
    radicals = {a.GetIdx(): unpaired_electrons(a) for a in unread}
    if any(radicals[a.GetIdx()] and a.GetFormalCharge() for a in unread):
        return None     # an odd-electron charged centre has no name of the λ-convention
    work = Chem.RWMol(mol)
    for atom in unread:
        drawn = work.GetAtomWithIdx(atom.GetIdx())
        drawn.SetNumExplicitHs(atom.GetTotalNumHs())   # the hydrogens of the input, not those iodine would take
        drawn.SetNoImplicit(True)
        drawn.SetNumRadicalElectrons(radicals[atom.GetIdx()])
        drawn.SetAtomicNum(53)
    try:
        Chem.SanitizeMol(work)
        iodine_smiles = Chem.MolToSmiles(work)
    except Exception:  # noqa: BLE001 -- an iodine drawing RDKit cannot read is not offered
        return None
    if any(work.GetAtomWithIdx(i).GetNumRadicalElectrons() != n for i, n in radicals.items()):
        return None     # iodine would hold another bonding number: not the input's structure
    if Chem.MolFromSmiles(iodine_smiles) is None:
        return None
    key = Chem.MolToInchiKey(mol)
    if not key:
        return None
    return HalogenDrawing(iodine_smiles, _STEMS[symbols.pop()], key,
                          any(radicals.values()) or any(a.GetNumRadicalElectrons() for a in mol.GetAtoms()), smiles,
                          any(a.GetAtomicNum() == 53 for a in mol.GetAtoms()))


def unpaired_electrons(atom) -> int:
    """1 when the halogen ``atom`` has an odd number of nonbonding electrons, else 0: seven valence electrons, less
    its formal charge and its bonds (hydrogens included). "Nonstandard bonding numbers": a neutral chlorine
    with two bonds is the λ3 radical ('1λ3-chlorinan-1-yl', read by OPSIN as ``Cl1CCCCC1`` with -r); RDKit, which reads
    the atom without its valence check, gives it none."""
    return (7 - atom.GetFormalCharge() - atom.GetTotalValence()) % 2


def _depth(text: str) -> int:
    return sum(ch in '([{' for ch in text) - sum(ch in ')]}' for ch in text)


def stem_may_change_the_spelling(iodine_name: str) -> bool:
    """True when writing 'chlor' or 'brom' for an 'iod' of ``iodine_name`` could need another spelling. Errs on the
    side of True.

    * A letter right before the stem, other than the 'yl' of a substituent or a multiplying prefix: a vowel may be
      elided before 'iod' ('benziodoxol') that is kept before a consonant.
    * The stem in a substituent prefix -- inside an enclosing mark, or a substituent form ('iodyl', 'iodanyl') --
      when it begins the prefix (after a locant, a multiplying prefix or an opening mark): the prefix sorts by the
      stem and may move.
    * The stem after other letters of its prefix ('difluoro-λ3-iodanyl') when another part of the name begins with
      the same letters ('difluoroethyl'): the comparison of the two reaches the stem.
    A stem in the parent (the hydride, the ring, an 'a' prefix of the parent) is in no prefix."""
    return any(stem_risk(iodine_name, found.start()) for found in re.finditer('iod', iodine_name))


def stem_risk(iodine_name: str, i: int) -> Optional[str]:
    """Why respelling the 'iod' at offset ``i`` of ``iodine_name`` could need another spelling
    (:func:`stem_may_change_the_spelling`): 'elision' (a letter before the stem), 'order' (the stem sorts a prefix),
    or None."""
    before = iodine_name[:i]
    if before[-1:].isalpha() and not re.search(r'(?:yl|' + _MULTIPLIER + r')$', before):
        return 'elision'
    word = re.match(r'[a-z]+', iodine_name[i:]).group(0)
    if _depth(before) == 0 and not _SUBSTITUENT_FORM.match(word):
        return None
    head = before[:-1] if before.endswith('-') else before
    lam = re.search(r'λ\d+$', head)
    if lam:
        head = head[:lam.start()]
    if _LOCANT_END.search(head) or re.search(_MULTIPLIER + r'$', head):
        return 'order'
    if lam and head.endswith('-'):
        head = head[:-1]
    key = re.search(r'[a-z]*$', head).group(0)
    if not key:
        return 'order'
    rest = iodine_name[:len(head) - len(key)] + ' ' + iodine_name[i + len(word):]
    if any(w.startswith(key) or re.sub('^' + _MULTIPLIER, '', w).startswith(key)
           for w in re.split(r'[^a-z]+', rest) if w):
        return 'order'
    return None


def _ranks(keys):
    return [sorted(range(len(keys)), key=lambda j: (keys[j], j)).index(j) for j in range(len(keys))]


def prefix_order_kept(iodine_name: str, name: str) -> bool:
    """True when the respelled ``name`` cites its detachable prefixes in the order of the iodine drawing's name, unit by
    unit, and that order is still the alphanumerical one: the spelling parser (``validation.spelling.units``) reads
    both names into the same units with as many prefixes each, and the prefixes' keys sort the same way.
    "Simple prefixes ... are arranged alphabetically" (the Blue Book) and (the lowest locants
    to the prefix cited first) then give the respelled name the iodine name's citation order and numbering. A
    prefix the parser misreads ('iodosyl' as 'iodo') keeps a key that sorts on the same side of every prefix cited
    before it; a prefix cited after the stem's sorts after 'iod', hence after 'chlor' and 'brom'."""
    from ..validation.spelling.units import parse_name
    try:
        _s, encs_b, before = parse_name(iodine_name)
        _s, encs_a, after = parse_name(name)
    except Exception:  # noqa: BLE001 -- a name the parser cannot read keeps the decline
        return False
    if len(before) != len(after) or len(encs_b) != len(encs_a):
        return False
    # every enclosure the respelling changed is an enclosed prefix the parser read
    read = {id(p.enc) for u in after for p in u.prefixes if p.kind == 'enclosed' and p.enc is not None}
    if any(eb.content != ea.content and id(ea) not in read for eb, ea in zip(encs_b, encs_a)):
        return False
    for b, a in zip(before, after):
        kb = [p.key.lower() for p in b.prefixes if not p.nested]
        ka = [p.key.lower() for p in a.prefixes if not p.nested]
        if len(kb) != len(ka) or _ranks(kb) != _ranks(ka) or ka != sorted(ka):
            return False
    return True


def _respelled(iodine_name: str, chosen, stem: str) -> Optional[str]:
    """``iodine_name`` with ``stem`` for the 'iod' at each offset of ``chosen`` (offsets in :func:`_spelled_apart`'s
    text, where 'benziod' keeps the 'o' of 'benzo' before the stem: the Blue Book, elides it only
    before a vowel); None when a chosen stem may need another spelling that :func:`prefix_order_kept` cannot settle."""
    text = _spelled_apart(iodine_name)
    risks = [stem_risk(text, i) for i in chosen]
    if 'elision' in risks or any(r == 'order' and (_depth(text[:i]) == 0 or not _PARENT_STEM.match(text, i))
                                 for r, i in zip(risks, chosen)):
        return None     # a simple prefix ('iodyl', 'iodosyl'): the parser does not read it, its order stays unproven
    out = text
    for i in sorted(chosen, reverse=True):
        start = i - 1 if out[max(0, i - 6):i] == 'benzo-' else i
        out = out[:start] + stem + out[i + 3:]
    out = out.replace('benzo-iod', 'benziod')
    if 'order' in risks and not prefix_order_kept(iodine_name, out):
        return None
    return out


def _spelled_apart(iodine_name: str) -> str:
    return iodine_name.replace('benziod', 'benzo-iod')


#: the most iodine stems of a name whose subsets are read back for an input with iodine of its own (2^8 reads)
_MAX_STEMS = 8


def _candidate_names(iodine_name: str, drawing: HalogenDrawing):
    """The respelled names to read back, in order: every stem for an input without iodine of its own; else each
    choice of stems, fewest first."""
    from itertools import combinations
    offsets = [m.start() for m in re.finditer('iod', _spelled_apart(iodine_name))]
    if not drawing.own_iodine:
        choices = [offsets]
    elif len(offsets) > _MAX_STEMS:
        choices = []
    else:
        choices = [list(c) for k in range(1, len(offsets)) for c in combinations(offsets, k)]
    for chosen in choices:
        name = _respelled(iodine_name, chosen, drawing.stem)
        if name is not None:
            yield name


def _declined(namer, smiles: str) -> dict:
    """The ``name_tiered`` row of a decline: NO_VERIFIED_PIN at the default tier, UNNAMEABLE at a wider one."""
    from ..errors import LIMIT_CATALOG
    from ..namer import _default_tier_declined_row
    row = _default_tier_declined_row(smiles)[1]
    if namer._default_tier_policy_applies():
        return row
    return {**row, 'name': LIMIT_CATALOG['UNNAMEABLE']['message'], 'limit_code': 'UNNAMEABLE'}


def iodine_drawing_row(namer, smiles) -> Optional[dict]:
    """The ``name_tiered`` row of an input RDKit cannot read because of a chlorine or bromine with a nonstandard
    bonding number, or None for any other input (the caller names it as before).

    The row is the iodine drawing's row with the chlorine or bromine name, read back by OPSIN to the input's full
    standard InChIKey, labelled systematic_verified, with the iodine drawing's name under ``iodine_name``; or a
    decline (:func:`_declined`).

    The chlorine or bromine name is read back by OPSIN itself, so a best-effort name of the iodine drawing that only a
    twin spelling verifies ('(4-chlorophenyl)(sulfamoyl)iodanuide', OPSIN reads no '-uide' halogen) gives none
    ('...chloranuide'); the iodine drawing is then named again at the complete tier, whose names OPSIN reads
    ('(4-chlorophenyl)(sulfamoyl)-λ3-iodanide' -> '...-λ3-chloranide', the name the complete tier ships). Only a
    drawing best-effort names, and with no respelling read back, is named again: one it leaves without a name the
    complete tier, which names less, does not name either (three PubChem mixtures paid 15 s for nothing)."""
    drawing = halogen_drawing(smiles)
    if drawing is None:
        return None
    if namer._default_tier_policy_applies():
        return _declined(namer, smiles)
    first = namer.name_tiered(drawing.iodine_smiles)
    found = _respelled_row(first, drawing)
    if (found is None and getattr(namer, "_general_fallback_unverified", False)
            and first.get('tier') != 'abstain' and first.get('name')):
        from ..tiers import emit_tier_flags
        from .default_tier_offer import _engine_like
        found = _respelled_row(_engine_like(namer, **emit_tier_flags("complete")).name_tiered(drawing.iodine_smiles),
                               drawing)
    if found is None:
        return _declined(namer, smiles)
    row, name, iodine_name = found
    from rdkit.Chem import rdMolDescriptors
    return {**row, 'name': name, 'tier': 'systematic_verified', 'is_pin': False, 'source': 'iodine_drawing',
            'iodine_name': iodine_name, 'formula': rdMolDescriptors.CalcMolFormula(relaxed_mol(smiles)),
            'verified': 'opsin', 'spelling_failures': []}


def _respelled_row(row: dict, drawing: HalogenDrawing):
    """``(row, name, iodine name)``: the iodine drawing's ``row`` and the first chlorine or bromine respelling of its
    name that reads back (:func:`_reads_back`); None when the row declines or no respelling reads back."""
    iodine_name = row.get('name')
    # 'benzo' elides its 'o' before the vowel of 'iod' ('benziodoxole') and keeps it before 'chlor'/'brom'
    # (the Blue Book: "the terminal letter 'o' of 'benzo' in names of 'benzoheterocycles' formed by
    # fusion of a benzene ring to a heteromonocycle whose name begins with a vowel"): that elision is spelled here
    if row.get('tier') == 'abstain' or not iodine_name:
        return None
    name = next((n for n in _candidate_names(iodine_name, drawing) if _reads_back(n, drawing)), None)
    return None if name is None else (row, name, iodine_name)


def _reads_back(name: str, drawing: HalogenDrawing) -> bool:
    """OPSIN (the engine's jar) reads ``name`` to the full standard InChIKey of the input, and to the input's drawing
    atom by atom (``validation.depiction_match``: the key does not see a hydrogen on an over-valent halogen,
    ``C1CC[Cl]CC1`` and ``C1CC[ClH]CC1`` share one). The parse is read without RDKit's valence check, as the input is:
    the shared parser of ``validation/atom_coverage.py`` drops a parse RDKit cannot sanitize, and RDKit sanitizes no
    λ3-chlorane."""
    from ..jvm_bridge import opsin_stdout
    from ..validation.atom_coverage import _opsin_cli_stdout, find_opsin_jar
    jar = find_opsin_jar()
    if not jar:
        return False
    text, served = opsin_stdout(name, allow_radicals=drawing.radical, jar_path=jar)
    if not served:
        text = None if drawing.radical else _opsin_cli_stdout(name, jar)
    lines = (text or '').strip().split('\n')
    read = lines[0].strip() if lines else ''
    mol = relaxed_mol(read) if read else None
    if mol is None or Chem.MolToInchiKey(mol) != drawing.key:
        return False
    from ..validation.depiction_match import depiction_matches
    return depiction_matches(relaxed_mol(drawing.smiles), read, halogens_only=True)


def halogen_drawing_scope(fn):
    """The decorator of ``Orthonym.name``, ``name_tiered`` and ``name_with_confidence`` that names a caller's input
    through :func:`iodine_drawing_row` (or a substituted metallocene through its cyclopentyl drawing, an amine beside a
    hydrogen halide through its salt drawing, ``hx_salt_drawing``, or a charge-separated drawing that gets no name as
    drawn through a fallback of ``decline_fallback``); any other input, and a nested call, runs ``fn`` as before. ``name_tiered``
    returns the row, ``name_with_confidence`` its record, ``name`` its name; a decline gives the label (``name``
    raises the limit with ``raise_on_limit``)."""
    kind = fn.__name__

    @functools.wraps(fn)
    def _wrapper(self, smiles, *args, **kwargs):
        from .fragment_naming import is_top_level_naming
        from .hx_salt_drawing import caller_call, is_open
        top = is_top_level_naming()
        if not top or is_open():
            return _named(self, smiles, args, kwargs, top, False)
        # the caller's own call: an amine beside a hydrogen halide may be named through its salt drawing, and no naming
        # inside this one (the salt drawing, the drawing as written, a respelling) asks again
        with caller_call():
            return _named(self, smiles, args, kwargs, top, True)

    def _named(self, smiles, args, kwargs, top, caller):
        from .ocene_drawing import ocene_drawing_row      # a substituted metallocene, through its cyclopentyl drawing
        row = iodine_drawing_row(self, smiles) if top else None
        if row is None and top:
            try:
                row = ocene_drawing_row(self, smiles)
            except Exception:  # noqa: BLE001 -- a drawing that fails to build is no name: the caller names the input
                logging.getLogger(__name__).debug("ocene drawing failed for %s", smiles, exc_info=True)
                row = None
        if row is None and caller:
            from .hx_salt_drawing import hx_salt_row
            try:
                row = hx_salt_row(self, smiles)
            except Exception:  # noqa: BLE001 -- a salt drawing that fails is no name: the input is named as drawn
                logging.getLogger(__name__).debug("salt drawing failed for %s", smiles, exc_info=True)
                row = None
        if row is None and top:
            from .decline_fallback import has_fallback, named_or_fallback
            if has_fallback(smiles):
                # named as drawn first; only a decline takes a fallback (``decline_fallback``)
                done, out = named_or_fallback(self, kind, fn, smiles, args, kwargs)
                if done:
                    return out
                row = out
        if row is None:
            return fn(self, smiles, *args, **kwargs)
        if kind == 'name_tiered':
            return row
        from ..errors import _make
        limit = None if row['tier'] != 'abstain' else _make(row['limit_code'], row['name'], smiles)
        if kind == 'name_with_confidence':
            from .coverage_scoring import unmeasured_confidence
            record = unmeasured_confidence(name=row['name'], handler=row.get('source') or 'iodine_drawing')
            return {**record, 'tier': row['tier'] if limit is None else None,
                    'limit': None if limit is None else limit.as_dict(), 'spelling_failures': []}
        if limit is not None:
            self._default_tier_row = (row['name'], row)
            if kwargs.get('raise_on_limit'):
                raise limit
        return row['name']
    return _wrapper
