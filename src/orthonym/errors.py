"""Named limit/error catalog for out-of-scope inputs (a phase).

Inside the engine, a structure that gets no name has a *label* in place of a name
(``unknown organic compound``, ``cobalt compound (not supported)``), because the
engine reads the result of its own nested naming calls as a string. A label is a
reason, not a name, so the public calls do not return it by default: the caller's
own ``name_compound(...)`` or ``Orthonym().name(...)`` returns ``""`` and logs the
reason (``failure_mode``); ``on_failure="label"`` returns the label and
``on_failure="raise"`` raises the limit.

This module adds AUTONOM-style *named limit codes* so a caller can distinguish
**"can't handle"** from **"got it wrong"**. The codes (the keys of
``LIMIT_CATALOG``) are the stable contract; the texts of the labels are not. The
structured `OrthonymLimitError` is surfaced by `on_failure="raise"` (or
`Orthonym.name(..., raise_on_limit=True)`), `name_with_confidence()['limit']`,
`classify_limit()` and the warning that the empty result logs.

Provenance (each code cites the AUTONOM analog it mirrors):
internal notes `
("Hard limits & error catalog"): 40 codes in 0x104–0x18f, limits table
(125 total atoms / 44 per chain·ring·assembly / 32 stem candidates /
2 components / 255 chars), representative refusals (out of organic
range), (radicals), (bare atom: `[H]`/`[Na+]`)
(inorganic: `O`/`N`), (unidentified FG), (atoms not assignable).
"""

from typing import Dict, Optional

from rdkit import Chem

# The heavy-atom count above which an input the engine has not named gets the code
# STRUCTURE_TOO_LARGE instead of UNNAMEABLE (classify_failure_limit). The code is a
# label given after the attempt: the engine sets no size limit and attempts every
# input, whatever its size.
ATOM_LIMIT = 125

# Elements Orthonym names as organic skeletons / substituents. Single source
# of truth — re-exported from orthonym.namer for backward compatibility
# (data.cation_words imports _METAL_NAMES there).
_ORGANIC_ELEMENTS = {
    'C', 'H', 'N', 'O', 'S', 'P', 'Se', 'F', 'Cl', 'Br', 'I', 'B', 'Si',
}

# Metal element -> name mapping for descriptive messages.
_METAL_NAMES = {
    'Li': 'lithium', 'Na': 'sodium', 'K': 'potassium', 'Rb': 'rubidium',
    'Cs': 'caesium', 'Be': 'beryllium', 'Mg': 'magnesium', 'Ca': 'calcium',
    'Sr': 'strontium', 'Ba': 'barium', 'Al': 'aluminium', 'Ga': 'gallium',
    'In': 'indium', 'Tl': 'thallium', 'Sn': 'tin', 'Pb': 'lead',
    'Bi': 'bismuth', 'Ti': 'titanium', 'V': 'vanadium', 'Cr': 'chromium',
    'Mn': 'manganese', 'Fe': 'iron', 'Co': 'cobalt', 'Ni': 'nickel',
    'Cu': 'copper', 'Zn': 'zinc', 'Zr': 'zirconium', 'Mo': 'molybdenum',
    'Ru': 'ruthenium', 'Rh': 'rhodium', 'Pd': 'palladium', 'Ag': 'silver',
    'Cd': 'cadmium', 'W': 'tungsten', 'Re': 'rhenium', 'Os': 'osmium',
    'Ir': 'iridium', 'Pt': 'platinum', 'Au': 'gold', 'Hg': 'mercury',
    # Phase B honesty fix: 'As' and 'Ge' were the two p-block metalloids missing
    # from this table, so an UNNAMEABLE arsenic input fell through to the generic
    # 'inorganic compound (not supported)' message -- factually wrong for a
    # carbon-bearing organoarsenic compound such as C7H9AsO3. Their row-mates
    # (Sn, Pb, Sb, Bi, Te) were already present, which is why antimony reported
    # correctly and arsenic did not. Affects FAILURE DIAGNOSTICS only: this table
    # is consulted after naming has already failed, so no successful name moves.
    'As': 'arsenic', 'Ge': 'germanium',
    # the metals admitted to the scope table on 2026-10-30 (data/metal_scope.py)
    'Fr': 'francium', 'Hf': 'hafnium', 'Nb': 'niobium', 'Pr': 'praseodymium', 'Ra': 'radium',
    'Ta': 'tantalum', 'U': 'uranium',
    'Sb': 'antimony', 'Te': 'tellurium', 'Yb': 'ytterbium', 'La': 'lanthanum',
    'Ce': 'cerium', 'Nd': 'neodymium', 'Sm': 'samarium', 'Eu': 'europium',
    'Gd': 'gadolinium', 'Tb': 'terbium', 'Dy': 'dysprosium', 'Ho': 'holmium',
    'Er': 'erbium', 'Tm': 'thulium', 'Lu': 'lutetium', 'Sc': 'scandium',
    'Y': 'yttrium',
}


def _build_descriptive_fallback_names() -> frozenset:
    """Build the descriptive-fallback name set (the strings Orthonym emits
    when an input is out of scope / unnameable).

    The OPSIN validity gate (`namer._final_opsin_validity_gate`) skips
    re-gating these — they are intentional descriptive fallbacks that do
    not OPSIN-parse, so re-suppressing them is wasted work and must not
    alter output. Relocated here (ML retirement, -01) from the
    deleted `ml_fallback.quality_gate`; behaviour is byte-identical.
    """
    base = {
        "unknown organic compound",
        "compound with wildcard atoms (not supported)",
        "inorganic compound (not supported)",
    }
    for metal_name in _METAL_NAMES.values():
        base.add(f"{metal_name} compound (not supported)")
    return frozenset(base)


# Descriptive-fallback names the OPSIN validity gate must not re-gate
# (byte-identity anchor for `namer._final_opsin_validity_gate`).
_DESCRIPTIVE_FALLBACK_NAMES: frozenset = _build_descriptive_fallback_names()


# Symbolic Orthonym codes -> (generic message, AUTONOM analog). The per-instance
# message may be more specific (e.g. the metal name); these are the defaults.
LIMIT_CATALOG: Dict[str, Dict[str, str]] = {
    'WILDCARD_ATOMS': {
        'message': 'compound with wildcard atoms (not supported)',
        'design_note_ref': 'ERR-311',
    },
    'UNSUPPORTED_ELEMENT': {
        'message': 'inorganic compound (not supported)',
        'design_note_ref': 'ERR-210/266',
    },
    'ISOLATED_ATOM': {
        'message': 'isolated atom or substructure too small to name',
        'design_note_ref': 'ERR-263/266',
    },
    # Given after the attempt, to an unnamed input with more than ATOM_LIMIT heavy
    # atoms; no input is refused for its size.
    'STRUCTURE_TOO_LARGE': {
        'message': f'no name for this structure of more than {ATOM_LIMIT} heavy atoms',
        'design_note_ref': 'ERR-212',
    },
    'UNNAMEABLE': {
        'message': 'unknown organic compound',
        'design_note_ref': 'ERR-270/274',
    },
    # A fullerene cage (perception.fullerene): the engine has no fullerene naming, and the
    # structure is declined at once, before the ring analyses, at every tier.
    'FULLERENE': {
        'message': 'fullerene (not supported)',
        'design_note_ref': 'P-27.1.1',
    },
    # G0 fail-closed safety (DD7 S1): a ring system Orthonym recognises as
    # complex (polycomponent-fused, bridged-fused, or aromatic-in-a-von-Baeyer
    # cage) but cannot yet name CORRECTLY. Raised mid-assembly to refuse rather
    # than emit a structurally-wrong de-aromatised cage / phantom substituent.
    # The message is the generic unnameable string (so the default always-emit
    # path is unchanged and ``is_failure_name``/``is_unknown`` still fire); the
    # CODE carries the "coverage gap, not garbage" signal. The correct PINs are
    # Phase-G1+ bridged/polycomponent-fusion builds.
    'UNSUPPORTED_RING_SYSTEM': {
        'message': 'unknown organic compound',
        'design_note_ref': 'ERR-274',
    },
    # The default tier (``--emit-tier pin``) emits a name only when the strict PIN
    # path built it and verified it (tier pin_verified), or when it is one of the
    # default tier's exceptions (the exact-match list names, the name formats OPSIN
    # has no grammar for, a strict-path PIN whose stereodescriptors OPSIN cannot
    # read). Any other name it built is declined with this code; the wider tiers
    # return that name with its tier. The label the plain call returns is this
    # message, never an UNSUPPORTED_ELEMENT text: the structure's elements are
    # supported, the engine built a name for it.
    'NO_VERIFIED_PIN': {
        'message': 'unknown organic compound',
        'design_note_ref': 'default tier',
    },
}


class OrthonymLimitError(Exception):
    """The reason a structure is out of scope.

    Returned by :func:`orthonym.classify_limit`, and raised when you ask for it
    with ``on_failure="raise"`` (or ``raise_on_limit=True``). It tells "cannot
    handle this structure" apart from a name.

    Attributes
    ----------
    code : str
        The reason code: ``WILDCARD_ATOMS``, ``UNSUPPORTED_ELEMENT``,
        ``ISOLATED_ATOM``, ``STRUCTURE_TOO_LARGE``, ``UNSUPPORTED_RING_SYSTEM``,
        ``FULLERENE`` (a fullerene cage, declined at once), ``UNNAMEABLE`` or
        ``NO_VERIFIED_PIN`` (the default tier built a name but not a verified preferred IUPAC
        name; a wider tier returns it).
    message : str
        The label that ``on_failure="label"`` returns in place of a name.
    design_note_ref : str or None
        A reference to the design note the code follows.
    smiles : str or None
        The input, when known.

    Examples
    --------
    >>> from orthonym import Orthonym, OrthonymLimitError
    >>> try:
    ...     Orthonym().name("F[Xe]F", on_failure="raise")
    ... except OrthonymLimitError as err:
    ...     print(err.code, "|", err.message)
    UNSUPPORTED_ELEMENT | inorganic compound (not supported)
    """

    def __init__(self, code: str, message: str,
                 design_note_ref: Optional[str] = None,
                 smiles: Optional[str] = None):
        self.code = code
        self.message = message
        self.design_note_ref = design_note_ref
        self.smiles = smiles
        super().__init__(f"[{code}] {message}")

    def as_dict(self) -> Dict[str, Optional[str]]:
        return {
            'code': self.code,
            'message': self.message,
            'design_note_ref': self.design_note_ref,
        }


def _make(code: str, message: Optional[str] = None,
          smiles: Optional[str] = None) -> OrthonymLimitError:
    entry = LIMIT_CATALOG[code]
    return OrthonymLimitError(
        code=code,
        message=message if message is not None else entry['message'],
        design_note_ref=entry['design_note_ref'],
        smiles=smiles,
    )


def unsupported_ring_system(smiles: Optional[str] = None) -> OrthonymLimitError:
    """Build the G0 fail-closed refusal for a complex ring system Orthonym
    cannot yet name correctly (DD7 S1). Raised mid-assembly by the von-Baeyer /
    bicyclo / polycomponent-fusion paths; caught once at ``Orthonym.name``
    (default path returns ``.message`` = 'unknown organic compound';
    ``raise_on_limit=True`` re-raises this error)."""
    return _make('UNSUPPORTED_RING_SYSTEM', smiles=smiles)


def no_verified_pin(message: str, smiles: Optional[str] = None) -> OrthonymLimitError:
    """The default tier's decline of a name that is not a verified PIN and not one
    of its exceptions (``Orthonym.name`` with ``raise_on_limit=True``). ``message``
    is the label the plain call returns for the structure."""
    return _make('NO_VERIFIED_PIN', message=message, smiles=smiles)


def _names_every_element(symbols) -> bool:
    """True when an input made of the elements ``symbols`` that no producer names is the engine's
    gap and not an unsupported element: every element is a metal the scope table admits and at least
    one metal is complete (``data.metal_scope.has_complete_scope``; zinc). The failure label of such
    an input is UNNAMEABLE. Imported here: ``orthonym.data`` loads the retained-name tables."""
    from .data.metal_scope import has_complete_scope
    return has_complete_scope(symbols)


def unsupported_element_branch(symbol: str,
                               smiles: Optional[str] = None
                               ) -> OrthonymLimitError:
    """Fail-closed refusal for a substituent branch that Orthonym cannot name
    and that carries an element outside ``_ORGANIC_ELEMENTS``.

    Raised mid-assembly and caught at the single ``Orthonym.name`` catch point,
    exactly like ``unsupported_ring_system``. It exists because SKIPPING such a
    branch is not a smaller error than mis-naming it — it ships a name for a
    DIFFERENT molecule: with the refusal sentinel no longer leaking through as a
    string, ``CCS[Zn]SCC`` went from the visibly-broken
    'zinc compound (not supported)ylethane' to the plausible and therefore far
    more dangerous 'ethane', which no failure predicate can flag.

    The message names the element when known, so the refusal stays as
    informative as the descriptive fallback it mirrors. A branch of a metal the
    scope table has completed (zinc) is the engine's gap, not an unsupported
    element: the refusal is UNNAMEABLE, as ``classify_failure_limit`` labels
    the whole input; its text stays the descriptive fallback of the metal.
    """
    metal = _METAL_NAMES.get(symbol)
    message = (f'{metal} compound (not supported)' if metal
               else LIMIT_CATALOG['UNSUPPORTED_ELEMENT']['message'])
    return _make('UNNAMEABLE' if _names_every_element((symbol,)) else 'UNSUPPORTED_ELEMENT',
                 message=message, smiles=smiles)


def is_failure_name(name: Optional[str]) -> bool:
    """Tell a label, or no name, from a name.

    When the engine cannot name a structure, the plain call returns the empty
    string, and with ``on_failure="label"`` a label in place of a name, such as
    ``'inorganic compound (not supported)'`` or ``'unknown organic compound'``.
    This function is true for those labels and for an empty result, and false for
    a real name. The default result is ``""``; the limit codes (the keys of
    ``LIMIT_CATALOG``) are the stable contract, and the texts of labels are not, so
    test for a code, not for a label.

    Parameters
    ----------
    name : str or None
        What a naming call returned.

    Returns
    -------
    bool
        True when ``name`` is empty or a label (it contains ``unknown`` or
        ``(not supported)``).

    Examples
    --------
    >>> from orthonym import name_compound
    >>> from orthonym.errors import is_failure_name
    >>> is_failure_name(name_compound("F[Xe]F"))
    True
    >>> is_failure_name(name_compound("F[Xe]F", on_failure="label"))
    True
    >>> is_failure_name(name_compound("CCO"))
    False
    """
    if not name:
        return True
    # A descriptive fallback ('<metal> compound (not supported)', 'inorganic
    # compound (not supported)', 'compound with wildcard atoms (not supported)')
    # is ALSO a failure signal — Orthonym emits it precisely when it cannot name
    # the input. The old check saw only ''/'unknown', so after name() started
    # normalizing an empty fail-closed result to the descriptive fallback
    # (determinism fix), a metal-bearing unnameable input returned e.g. 'antimony
    # compound (not supported)' and was wrongly treated as a REAL name (raise_on_limit
    # never fired; the trivial fallback never triggered).
    low = name.lower()
    return 'unknown' in low or '(not supported)' in low


class UnnameableSubstituentError(Exception):
    """A branch of the CANDIDATE being built has no correct substituent name.

    Raised by a prefix producer INSTEAD of writing a failure sentinel into the
    prefix. The old convention wrote the literal ``'unknown'`` as the prefix
    text (``composer._generate_ring_substituent_prefixes``), and the handler
    then welded it into a real-looking name --
    ``(2E)-2-methyl-5-unknownpent-2-enoic acid`` -- which ``Orthonym.name`` and
    ``name_tiered`` shipped whenever the OPSIN validity gate was off.

    The consumer voids that CANDIDATE, never the molecule. ``dispatch_inner``
    treats the signal as the handler's gate-fail (-04: the next handler
    is tried); ``assemble_name`` returns its documented empty result when the
    signal escapes the inline cascade or the general_acyclic safety net; and a
    consumer with its own decline value returns that (``name_polyfunctional``
    None, ``name_quaternary_aminium`` ''). The whole-molecule failure path --
    the general engine lane and every late rescue in ``Orthonym.name`` -- then
    runs exactly as it did for the welded string (all of it keyed on
    ``is_failure_name``, which reads '' and the welded string alike).

    Deliberately NOT an ``OrthonymLimitError`` (that one aborts ``_name_impl``
    and skips the late rescues) and NOT a ``ValueError`` (``name_compound``
    re-raises ``ValueError`` as "invalid SMILES").
    """

    def __init__(self, detail: str = ''):
        super().__init__(detail)
        self.detail = detail


# The substituent cascade's placeholder. `assembly.substituent_enumerator`'s
# tiers return this bare word as an absolute last resort, meaning "there is a
# substituent here and I could not name it". It is a REFUSAL, not a name, but it
# is not a descriptive fallback either, so `is_failure_name` does not see it.
CASCADE_PLACEHOLDER = 'substituent'


class CascadeRefusal(str):
    """The cascade's own refusal: the placeholder word, carrying where it came from.

    It compares and hashes as the bare word, so every reader that tests for the word is
    unchanged; a reader that must tell "the writer declined this fragment" from a name
    asks ``isinstance`` (``is_cascade_refusal``) instead of testing the text of a name that
    may have been decorated or joined on the way. A name built around the placeholder is
    a plain ``str``, not this type.
    """
    __slots__ = ()


#: the one value the cascade's refusal returns hand back
CASCADE_REFUSAL = CascadeRefusal(CASCADE_PLACEHOLDER)


def is_cascade_refusal(name) -> bool:
    """True when ``name`` is the substituent cascade's refusal itself (see ``CascadeRefusal``)."""
    return isinstance(name, CascadeRefusal)


def is_refusal_sentinel(name: Optional[str]) -> bool:
    """True if ``name`` is any refusal sentinel and so must never be CONSUMED
    as a name component (a substituent prefix, a parent stem, an ester word...).

    This is the slot-level predicate. It is deliberately built ON TOP of
    ``is_failure_name`` rather than beside it: that function already recognises
    three of the four sentinel families exactly (empty, ``'unknown ...'``, and the
    ``'... (not supported)'`` descriptive fallbacks), and duplicating them is how
    this class of bug reached six copies in the first place. What it does NOT
    recognise is the substituent cascade's bare ``'substituent'`` placeholder,
    because that string is not a whole-molecule failure signal — a caller asking
    "did naming fail?" of a finished name must not be told yes merely because the
    word appears. Hence one extra leg here, and no re-implementation.

    The failure this closes: a sentinel accepted into a substituent slot is
    silently welded into a name — ``CCS[Zn]SCC`` produced
    ``'zinc compound (not supported)ylethane'``, which every "did I get a
    non-empty string?" caller reads as success.

    ⚠ **The placeholder leg is a SUBSTRING test, not equality.** Measured
    2026-08-04 over the 10,000-row head-to-head: exact equality missed every
    *decorated* occurrence, because the placeholder reaches a slot check with a
    locant or italic element prefix already attached —
    ``'N-substituentformamide'``, ``'N-substituenthydroxyphosphonooxytricos…'``,
    ``'…-3-amino-sulfanyl-N-substituentpropanamide'``. 310 rows shipped such a
    name. Widening is safe by measurement, not by assumption: **0 of the 3,616
    round-tripping names in that corpus contain the substring**, so the
    predicate cannot fire on a name known to be correct (the ``check-target``
    bar). The other three families were already substring-matched by
    :func:`is_failure_name`, which is why only this leg leaked.
    """
    if is_failure_name(name):
        return True
    return CASCADE_PLACEHOLDER in name.lower()


def classify_scope_limit(mol: Chem.Mol) -> Optional[OrthonymLimitError]:
    """Pre-naming structural refusal — ONLY for zero-false-positive classes
    (a wildcard atom, a fullerene cage).

    The sole provably-safe pre-check is a wildcard (`*`, atomic number 0): no
    definite molecule contains one and the namer would silently drop it
    (`CC*`->"ethane"). Everything else (bare atoms, metals, oversize) is left to
    `classify_failure_limit`, which keys off an actual naming failure and so can
    never refuse an input Orthonym does in fact name (e.g. `[H][H]`->molecular
    hydrogen, sodium salts).
    """
    if mol is None:
        return None
    if any(atom.GetAtomicNum() == 0 for atom in mol.GetAtoms()):
        return _make('WILDCARD_ATOMS')
    # A fullerene cage: refused before any producer runs (it cost 11-18 s to decline).
    return fullerene_limit(mol)


def is_fullerene(mol: Chem.Mol) -> bool:
    """True when ``mol`` holds a fullerene cage. A cheap atom-count prefilter comes first: a cage has at least
    ``MIN_CAGE_ATOMS`` atoms."""
    from .perception.fullerene import MIN_CAGE_ATOMS, has_fullerene_cage
    return mol is not None and mol.GetNumAtoms() >= MIN_CAGE_ATOMS and has_fullerene_cage(mol)


def fullerene_failure_limit(mol: Chem.Mol,
                             smiles: Optional[str] = None) -> Optional[OrthonymLimitError]:
    """The FULLERENE limit when ``mol`` holds a fullerene cage, at every tier, else None: the label of a cage that no
    producer named."""
    return _make('FULLERENE', smiles=smiles) if is_fullerene(mol) else None


def fullerene_limit(mol: Chem.Mol,
                     smiles: Optional[str] = None) -> Optional[OrthonymLimitError]:
    """The FULLERENE limit when ``mol`` holds a fullerene cage that this request does not name, else None.

    A C60 skeleton with at most one addend on a [6,6] bond, whose attached ring the fusion producer names
    (``rules.bridged_fused_pin.fullerene``), is named in a best-effort request, and its name is read back by the
    engine's own reader (``validation.fullerene_read_back``): it passes. Every other cage, and this one in a PIN, valid
    or complete request, is declined at once."""
    if not is_fullerene(mol):
        return None
    from .rules.bridged_fused_pin.fullerene import fullerene_in_scope
    if fullerene_in_scope(mol):
        return None
    return _make('FULLERENE', smiles=smiles)


def classify_failure_limit(mol: Chem.Mol,
                           smiles: Optional[str] = None) -> OrthonymLimitError:
    """Map an already-failed input to a named limit code.

    Returns a code that explains *why* Orthonym could not produce a real name.
    The ``.message`` is byte-identical to the legacy ``_descriptive_fallback``
    string for that branch (so the default always-emit output never changes);
    the ``.code`` / ``.design_note_ref`` add the new "can't handle" signal. The
    richer detail for the size/isolated branches lives in the code, not the
    message, precisely to preserve the legacy strings.
    """
    if mol is None or mol.GetNumAtoms() == 0:
        return _make('UNNAMEABLE', message='unknown', smiles=smiles)

    # Wildcard atoms (atomic number 0) — definite scope violation.
    if any(atom.GetAtomicNum() == 0 for atom in mol.GetAtoms()):
        return _make('WILDCARD_ATOMS', smiles=smiles)

    # A fullerene cage no producer named (the decline made at once, before the producers run, in every request but
    # the best-effort one for the C60 skeleton of ``fullerene_limit``).
    cage = fullerene_failure_limit(mol, smiles=smiles)
    if cage is not None:
        return cage

    # Non-organic elements. Pick the reported metal DETERMINISTICALLY by lowest
    # atomic number — NOT atom-index order. Atom-index order varies with the
    # SMILES spelling, so a multi-metal molecule (e.g. an Hg+Sb organometallic)
    # emitted 'mercury compound (not supported)' on some spellings and 'antimony
    # compound (not supported)' on others (determinism defect flagged by the
    # w2f-p11 gate). Which metal a fail-closed diagnostic names is arbitrary;
    # only determinism matters. Single-metal molecules (the common case) are
    # byte-identical — the sole metal is trivially lowest.
    non_organic = {atom.GetSymbol() for atom in mol.GetAtoms()
                   if atom.GetSymbol() not in _ORGANIC_ELEMENTS}
    # B3 honesty floor: the ORIGINAL non_organic test above is
    # ELEMENT-SET-based, so a bare carbon-free ion built entirely from
    # `_ORGANIC_ELEMENTS` (nitrate O=[N+]([O-])[O-], sulfite, [S-2], [H+]) has
    # an EMPTY non_organic set and used to fall through to the "unknown
    # organic compound" sentinel below -- factually dishonest for a molecule
    # containing no carbon at all. Make the test STRUCTURAL as well: no atom
    # with atomic number 6 anywhere in the fragment means this is not an
    # organic compound, full stop, regardless of which specific elements it
    # is built from. A molecule that DOES contain carbon is completely
    # unaffected (falls through to the organic-unnameable branch exactly as
    # before -- never over-broadened).
    has_carbon = any(atom.GetAtomicNum() == 6 for atom in mol.GetAtoms())
    if non_organic or not has_carbon:
        pt = Chem.GetPeriodicTable()
        metals = sorted((s for s in non_organic if s in _METAL_NAMES),
                        key=lambda s: pt.GetAtomicNumber(s))
        if metals:
            # Every element a metal of the scope table with at least one complete metal (zinc): the
            # engine attempted the compound in every drawing and found no name; the element is
            # supported, so the label is UNNAMEABLE. The text stays the descriptive fallback of the
            # metal: it is the string of the plain call, and the default tier reads the text
            # 'unknown organic compound' as the decline of a name that was built (NO_VERIFIED_PIN).
            code = 'UNNAMEABLE' if _names_every_element(non_organic) else 'UNSUPPORTED_ELEMENT'
            return _make(
                code,
                message=f"{_METAL_NAMES[metals[0]]} compound (not supported)",
                smiles=smiles,
            )
        return _make(
            'UNSUPPORTED_ELEMENT',
            message='inorganic compound (not supported)',
            smiles=smiles,
        )

    # Organic but unnameable. Message stays the legacy "unknown organic compound"
    # for byte-identity; the CODE distinguishes more than ATOM_LIMIT heavy atoms /
    # isolated / generic. Every input was attempted before this label is given.
    heavy = sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() > 1)
    if heavy > ATOM_LIMIT:
        code = 'STRUCTURE_TOO_LARGE'
    elif heavy <= 1:
        code = 'ISOLATED_ATOM'
    else:
        code = 'UNNAMEABLE'
    return _make(code, message='unknown organic compound', smiles=smiles)
