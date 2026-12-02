"""The descriptor check of a name for its input: is every CIP stereodescriptor right?

A name that OPSIN reads only without its stereodescriptors (a lowercase ``r``/``s``, a
descriptor OPSIN 2.9.0 does not know) is shipped by the default tier's stereo-layer carve-out
after the stereo-stripped parse proved the constitution, and the best-effort tier's
cis/trans offer starts from the same name. Neither may ship a name whose descriptors are
wrong, so both ask :func:`stereo_block_units` for the reading by which the name describes the
input. ``orthonym.namer`` imports :func:`stereo_block_units` and
:func:`stereo_descriptors_verified` as ``_stereo_block_units`` and
``_stereo_descriptors_verified``; its callers resolve those names at call time.
"""
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from rdkit import Chem



#: One CIP descriptor of a stereodescriptor block: an optional locant (digits, an
#: optional letter like '4a', primes) and the code. The locant is absent only
#: where the stereogenic unit has none ("preceded by a numerical or letter
#: locant ... when such locants are present"), e.g. the sulfur of
#: 'ethyl (R)-4-nitrobenzene-1-sulfinate'.
_CIP_DESCRIPTOR_TOKEN_RE = re.compile(r"^(\d+[a-z]?['′]*)?([RSrsEZ])$")


def _cip_descriptor_tokens(blocks) -> Optional[list]:
    """One list of ``(locant, code)`` per descriptor block of ``blocks`` (the blocks
    ``rules.stereochemistry.strip_stereo_blocks`` removed, in that order), primes
    dropped from the locant (``None`` for a locant-free code); ``None`` when a block
    holds anything else (a relative-configuration word such as 'rel' / 'cis', 'R*',
    'RS', ...): such a descriptor does not assert one configuration of one stereogenic
    unit, so it cannot be checked."""
    by_block = []
    for block in blocks:
        if not (block.startswith("(") and block.endswith(")")):
            return None
        tokens = []
        for tok in block[1:-1].split(","):
            m = _CIP_DESCRIPTOR_TOKEN_RE.match(tok.strip())
            if not m:
                return None
            loc = m.group(1)
            tokens.append((loc.replace("'", "").replace("′", "") if loc else None,
                           m.group(2)))
        by_block.append(tokens)
    return by_block


def _bare_skeleton(mol):
    """A copy of ``mol`` with the same atom and bond indices, every bond single and
    every atom neutral, non-aromatic and hydrogen-free: the graph two tautomers,
    two Kekulé structures or two charge forms of one constitution share."""
    rw = Chem.RWMol(mol)
    for a in rw.GetAtoms():
        a.SetIsAromatic(False)
        a.SetFormalCharge(0)
        a.SetNoImplicit(True)
        a.SetNumExplicitHs(0)
        a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    for b in rw.GetBonds():
        b.SetBondType(Chem.BondType.SINGLE)
        b.SetIsAromatic(False)
        b.SetStereo(Chem.BondStereo.STEREONONE)
    rw.UpdatePropertyCache(strict=False)
    return rw


@dataclass(frozen=True)
class StereoBlockUnits:
    """One descriptor block of a name and what the accepted reading of it binds
    (:func:`stereo_block_units`).

    ``text``: the block as ``rules.stereochemistry.strip_stereo_blocks`` returns it
    (``'(1r,4r)'``). ``span``: ``(start, end)`` in the name, the block with its
    following hyphen (``name[start:end] == '(1r,4r)-'``). ``multiplicity``: how many
    copies of its group the name cites the block for (1 outside a multiplied group).
    ``units``: the stereo units of the input the reading binds to the tokens of the
    block, ``multiplicity`` per token, as ``('a', atom_idx)`` (a stereocentre) or
    ``('b', bond_idx)`` (a double bond), in ascending order. ``token_units``: the same units
    per token of the block, in the order of its tokens (``multiplicity`` each)."""
    text: str
    span: Tuple[int, int]
    multiplicity: int
    units: Tuple[Tuple[str, int], ...]
    token_units: Tuple[Tuple[Tuple[str, int], ...], ...] = ()


#: ``(word, count)`` of every multiplying prefix, longest word first (set on first use).
_BLOCK_MULTIPLIERS: Optional[Tuple[Tuple[str, int], ...]] = None


def _block_multiplier_words() -> Tuple[Tuple[str, int], ...]:
    """The multiplying prefixes of ``data.multipliers`` (``di`` ... ``icosa`` and
    ``bis`` ... ``icosakis``) as ``(word, count)``, the longest word first."""
    global _BLOCK_MULTIPLIERS
    if _BLOCK_MULTIPLIERS is None:
        from ..data.multipliers import COMPLEX_MULTIPLIERS, SIMPLE_MULTIPLIERS
        words = {word: n for table in (SIMPLE_MULTIPLIERS, COMPLEX_MULTIPLIERS)
                 for n, word in table.items()}
        _BLOCK_MULTIPLIERS = tuple(sorted(words.items(),
                                          key=lambda kv: (-len(kv[0]), kv[0])))
    return _BLOCK_MULTIPLIERS


def _block_multiplicity(name: str, start: int) -> int:
    """How many copies of its group a descriptor block that starts at ``start`` in
    ``name`` is cited for: the product of the multiplying prefixes (``bis``, ``tris``,
    ... or ``di``, ``tri``, ... written directly before the opening mark) of every
    enclosing group. ``bis[(1r,4r)-4-methylcyclohexyl]phosphane`` (the Blue Book,
    "Achiral cyclic compounds") cites ``(1r,4r)`` for both rings; a block
    outside every multiplied group is cited once.

    The groups are found with ``assembly.naming_utils.enclosing_opener``; the block's
    own parentheses are not an enclosing group (``start`` is the block's first
    character)."""
    from ..assembly.naming_utils import enclosing_opener
    words = _block_multiplier_words()
    multiplicity, pos = 1, start
    while True:
        opener = enclosing_opener(name, pos)
        if opener is None:
            return multiplicity
        head = name[:opener]
        for word, n in words:
            if head.endswith(word):
                multiplicity *= n
                break
        pos = opener


def _stereo_unit_given_by_parse(mol, omol, inv, unit) -> bool:
    """Does the OPSIN parse ``omol`` of the stereo-stripped name already specify the
    unit ``unit`` of ``mol`` (a retained parent's own configuration, a 17β, ...)?
    ``inv`` maps an atom index of ``mol`` to the index of its atom in ``omol``."""
    kind, idx = unit
    if kind == 'a':
        return (omol.GetAtomWithIdx(inv[idx]).GetChiralTag()
                != Chem.ChiralType.CHI_UNSPECIFIED)
    b = mol.GetBondWithIdx(idx)
    ob = omol.GetBondBetweenAtoms(inv[b.GetBeginAtomIdx()], inv[b.GetEndAtomIdx()])
    return ob is not None and ob.GetStereo() != Chem.BondStereo.STEREONONE


def without_blocks(name: str, located, kept=()) -> str:
    """``name`` without its located descriptor blocks (``rules.stereochemistry.locate_stereo_blocks``, each with its
    hyphen), except the blocks whose index is in ``kept``."""
    for i, (s, e, _t) in reversed(list(enumerate(located))):
        if i not in kept:
            name = name[:s] + name[e:]
    return name


def _unit_codes(mol) -> Dict[tuple, str]:
    """The CIP code of every labelled stereo unit of ``mol`` (the centres engine), as ``{('a'|'b', idx): code}``."""
    from ..perception.stereo import assign_stereochemistry
    mol = Chem.Mol(mol)
    assign_stereochemistry(mol)
    return {**{('a', a.GetIdx()): a.GetProp('_CIPCode') for a in mol.GetAtoms() if a.HasProp('_CIPCode')},
            **{('b', b.GetIdx()): b.GetProp('_CIPCode') for b in mol.GetBonds() if b.HasProp('_CIPCode')}}


def _given_codes_agree(mol, omol, inv, given, codes, ocodes) -> bool:
    """Does every unit of ``mol`` in ``given`` carry, in the parse ``omol`` (``inv``: atom of ``mol`` -> atom of
    ``omol``), the CIP code it carries in ``mol``? The kept blocks' units are checked one by one, not only through
    the InChIKey, which does not see a lone ring centre whose partner is unspecified."""
    for kind, idx in given:
        if kind == 'a':
            ounit = ('a', inv[idx])
        else:
            b = mol.GetBondWithIdx(idx)
            ob = omol.GetBondBetweenAtoms(inv[b.GetBeginAtomIdx()], inv[b.GetEndAtomIdx()])
            ounit = ('b', ob.GetIdx() if ob is not None else -1)
        if ocodes.get(ounit) != codes.get((kind, idx)):
            return False
    return True


def stereo_block_units(name: str, smiles: Optional[str], reduced: str,
                       kept: Tuple[int, ...] = (), words: bool = False) -> Optional[List[StereoBlockUnits]]:
    """The reading by which ``name`` describes the stereo of ``smiles``, or ``None``
    when there is none. One :class:`StereoBlockUnits` per descriptor block of
    ``name``, in the order ``rules.stereochemistry.strip_stereo_blocks`` removes them;
    the stereo-layer carve-out and the best-effort prefix-order fallback ask only
    whether the reading exists (:func:`stereo_descriptors_verified`), and a caller
    that rewrites a block reads its span and its atoms here, from the reading that was
    accepted.

    critic-1 / R63 (claims conformance, 2026-09-27): is every stereodescriptor of
    ``name`` right, for a name OPSIN rejects only for its stereo layer?

    The stereo-layer carve-out of the validity gate ships such a name after
    judged the stereo-STRIPPED parse (``reduced``, ``rules.stereochemistry.strip_stereo``), so the
    constitution is OPSIN-checked and the descriptors are not. They were shipped
    unchecked, and some were wrong: '(7R,8S)-7-chloro-1-(3,5-dihydroxyphenyl)-2-
    methylundecyl acetate' for an input whose stereocentres are the name's C1 and C2
    (C7 is unspecified, C8 is a CH2), and '(2S,3R)-3-oxoestr-4-en-17β-yl
    3-phenylpropanoate', whose C2 is a CH2 and C3 the ketone carbon.
    "NAMING OF STEREOISOMERS" (the Blue Book): "They are preceded by a
    numerical or letter locant to describe the position of the stereogenic unit
    when such locants are present" -- a descriptor asserts the configuration of the
    unit at its locant, so a descriptor on a CH2 is a wrong name, not a narrower
    OPSIN grammar.

    Generalises ``namer._pseudoasymmetric_name_verified`` (r/s only) to every CIP
    descriptor. A reading exists iff, for some reading of ``reduced`` onto the input:

    1. every descriptor block is a list of CIP code tokens (R, S, r, s, E, Z),
       each with its locant where the unit has one; anything else (``rel``,
       ``cis``, ``RS``, ``R*``) is not verifiable;
    2. every token lands on DISTINCT stereogenic units of the input whose CIP
       label (``perception.stereo.assign_stereochemistry``, the centres engine) is
       that code -- a stereocentre for R/S/r/s, a double bond at that atom for
       E/Z. A located token is read in OPSIN's own numbering of ``reduced`` (the
       ``$_AV`` atom labels of ``-o extendedsmi``), so a locant on a CH2, a
       heteroatom or out of range finds no such unit; a locant-free token may be
       any unit with its code. A block cited under a multiplier (``bis[...]``,
       ``tris[...]``) is cited for every copy of its group: each of its tokens
       lands on as many distinct units as the multiplicity
       (:func:`_block_multiplicity`), one per copy;
    3. every stereo unit of the input that the CIP labelling labels (the units a
       token can name, as in 2.) is either one of those cited units or one that the
       OPSIN parse of ``reduced`` already specifies (the retained parent's implied
       configuration, a 17β, ...): a name that cites a block for fewer copies than
       the input holds leaves a labelled unit uncited and has no reading;
    4. the input with exactly the cited units made unspecified has the FULL
       InChIKey of ``reduced``'s OPSIN parse -- so each unit the parse specifies is
       what the rest of the name says. A token that restates a unit the parent
       already fixes (tropane's 1R,5S) is kept specified on both sides.

    Conditions 2 and 3 fix every labelled unit of the input, and condition 4 the
    constitution, the parent's units and any other stereo the InChI sees, so the cited
    codes fix the units they name and the name denotes the input. Condition 3 is
    stated on the units, not through the InChI of the reduced input: that InChI drops
    a lone ring centre whose partner is unspecified, so a leftover centre of a pair of
    ring centres would not show in the key. A tagged atom that carries no CIP label
    (one of the two ring centres of cis,trans-1,3,5-trimethylcyclohexane that are
    not the pseudoasymmetric one) is not a unit a descriptor can name, and is left
    to condition 4. Fails closed (``None``) on anything it cannot establish.

    ``kept``: the blocks ``reduced`` still carries (OPSIN read them and placed them on their own groups); only the
    other blocks are searched, never on a unit the parse gives, and every given unit must carry the input's code.
    """
    if not name or not smiles or not reduced:
        return None
    try:
        import itertools
        from ..namer import _self_consistency_full_key   # call time: a patch of it is seen
        from ..rules.stereochemistry import locate_stereo_blocks, strip_stereo_blocks
        stripped, blocks = strip_stereo_blocks(name, words)
        by_block = _cip_descriptor_tokens(blocks)
        located = locate_stereo_blocks(name, words)
        if (not by_block or [text for _s, _e, text in located] != blocks
                or any(name[s:e] != text + "-" for s, e, text in located)
                or (without_blocks(name, located, kept) if kept else stripped) != reduced):
            return None
        multiplicity = [_block_multiplicity(name, s) for s, _e, _t in located]
        # (locant, code, multiplicity, index of its block), in the order of the name
        tokens = [(loc, code, multiplicity[bi], bi)
                  for bi, block_tokens in enumerate(by_block)
                  for loc, code in block_tokens if bi not in kept]
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        from ..perception.stereo import assign_stereochemistry
        assign_stereochemistry(mol)
        atom_code = {a.GetIdx(): a.GetProp('_CIPCode') for a in mol.GetAtoms()
                     if a.HasProp('_CIPCode')
                     and a.GetProp('_CIPCode') in ('R', 'S', 'r', 's')}
        bond_code = {b.GetIdx(): b.GetProp('_CIPCode') for b in mol.GetBonds()
                     if b.GetBondType() == Chem.BondType.DOUBLE
                     and b.HasProp('_CIPCode') and b.GetProp('_CIPCode') in ('E', 'Z')}
        from .opsin_roundtrip import _AV_LINE_RE, _extended_smiles
        ext = _extended_smiles(reduced)
        if not ext:
            return None
        m = _AV_LINE_RE.match(ext.strip())
        if not m:
            return None
        labels = [t.strip().replace("'", "").replace('′', '')
                  for t in m.group(2).split(';')]
        omol = Chem.MolFromSmiles(m.group(1))
        if (omol is None or omol.GetNumAtoms() != len(labels)
                or omol.GetNumAtoms() != mol.GetNumAtoms()):
            return None
        reduced_key = _self_consistency_full_key(m.group(1))
        if not reduced_key:
            return None
        n = omol.GetNumAtoms()
        labelled = ({('a', i) for i in atom_code}
                    | {('b', i) for i in bond_code})
        matches = [mt for mt in mol.GetSubstructMatches(
            omol, useChirality=False, uniquify=False, maxMatches=10_000)
            if len(mt) == n]
        if not matches:
            # A tautomer, Kekulé or charge-form difference between the parse and
            # the input (the constitution itself is already verified): map the
            # bare graphs, which keep the atom indices.
            matches = [mt for mt in _bare_skeleton(mol).GetSubstructMatches(
                _bare_skeleton(omol), useChirality=False, uniquify=False,
                maxMatches=10_000) if len(mt) == n]
        by_label: Dict[str, List[int]] = {}
        for oi, lab in enumerate(labels):
            by_label.setdefault(lab, []).append(oi)
        tried: Dict[frozenset, bool] = {}
        codes, ocodes = (_unit_codes(mol), _unit_codes(omol)) if kept else ({}, {})
        for mt in matches:
            inv = {mi: oi for oi, mi in enumerate(mt)}
            given = {u for u in labelled
                     if _stereo_unit_given_by_parse(mol, omol, inv, u)}
            if kept and not _given_codes_agree(mol, omol, inv, given, codes, ocodes):
                continue
            # per token, the ways to choose its units: ``multiplicity`` distinct
            # units among those at its locant that carry its code
            options = []
            for loc, code, mult, _bi in tokens:
                c = []
                for oi in (by_label.get(loc, ()) if loc is not None
                           else range(n)):
                    mi = mt[oi]
                    if code in ('E', 'Z'):
                        c.extend(('b', b.GetIdx())
                                 for b in mol.GetAtomWithIdx(mi).GetBonds()
                                 if bond_code.get(b.GetIdx()) == code)
                    elif atom_code.get(mi) == code:
                        c.append(('a', mi))
                c = [u for u in c if not (kept and u in given)]
                ways = list(itertools.islice(
                    itertools.combinations(dict.fromkeys(c), mult), 64))
                if not ways:
                    break
                options.append(ways)
            else:
                for combo in itertools.islice(itertools.product(*options), 64):
                    cited = [u for part in combo for u in part]
                    if len(set(cited)) != len(cited):
                        continue
                    unspecify = [u for u in cited if u not in given]
                    # condition 3: no other labelled unit of the input is left uncited
                    if not labelled.difference(unspecify) <= given:
                        continue
                    key = frozenset(unspecify)
                    if key not in tried:
                        if len(tried) >= 128:
                            return None
                        rw = Chem.RWMol(mol)
                        for kind, idx in unspecify:
                            if kind == 'a':
                                rw.GetAtomWithIdx(idx).SetChiralTag(
                                    Chem.ChiralType.CHI_UNSPECIFIED)
                            else:
                                rw.GetBondWithIdx(idx).SetStereo(
                                    Chem.BondStereo.STEREONONE)
                        tried[key] = (_self_consistency_full_key(
                            Chem.MolToSmiles(rw)) == reduced_key)
                    if tried[key]:
                        block_units: List[List[tuple]] = [[] for _ in located]
                        for (_l, _c, _m, bi), part in zip(tokens, combo):
                            block_units[bi].append(tuple(part))
                        return [StereoBlockUnits(
                                    text=text, span=(s, e),
                                    multiplicity=multiplicity[bi],
                                    units=tuple(sorted(u for part in block_units[bi] for u in part)),
                                    token_units=tuple(block_units[bi]))
                                for bi, (s, e, text) in enumerate(located)]
        return None
    except Exception:
        return None


def swap_open(by_block) -> bool:
    """Can two descriptor blocks (``_cip_descriptor_tokens``) be read swapped onto each other's groups? A located token
    is read on ANY atom that carries its locant, so blocks that cite one locant with different codes can
    ('1-[(1r,4r)-4-ethylcyclohexyl]-3-[(1s,4s)-4-methylcyclohexyl]urea', review 2026-11-19); a locant-free token may
    land on any unit with its code, so it can trade places with the opposite code of another block
    (:func:`_free_token_swap_open`). Blocks that give one locant the same code cannot be read into each other's codes;
    one block can still be read on another group whose own centre the name leaves unspecified
    ('1-[(2R)-2-methylbutyl]-3-(2-methylpentyl)urea' for an input whose pentyl C2 is R: the limit the single-block
    reading always had, roadmap C2b)."""
    return _located_swap_open(by_block) or _free_token_swap_open(by_block)


def _located_swap_open(by_block) -> bool:
    """Do two blocks cite one locant with different codes?"""
    codes: Dict[str, Dict[int, set]] = {}
    for bi, block in enumerate(by_block or ()):
        for loc, code in block:
            if loc is not None:
                codes.setdefault(loc, {}).setdefault(bi, set()).add(code)
    return any(len(by) > 1 and len(set().union(*by.values())) > 1 for by in codes.values())


_OPPOSITE = {"R": "S", "S": "R", "r": "s", "s": "r", "E": "Z", "Z": "E"}


def _free_token_swap_open(by_block) -> bool:
    """Does a locant-free token of one block face its opposite code (R/S, r/s, E/Z) in another block? The two can pass
    swapped: '(1R,3s)-3-[(S)-hydroxy(pyridin-2-yl)methyl]-1-methyl-3-phenylcyclobutan-1-ol' passed for the input whose
    ring C1 is S and whose methyl C1 is R, '1R' read on the methyl carbon and '(S)' on the ring (ChEMBL 37 exposure
    count, 2026-11-19: 12 of 950 names OPSIN cannot read). Other codes cannot trade places: an 'R' token never lands
    on an 'r' unit."""
    tokens = [(bi, loc, code) for bi, block in enumerate(by_block or ()) for loc, code in block]
    return any(bi != bj and loc is None and _OPPOSITE.get(code) == c2
               for bi, loc, code in tokens for bj, _l2, c2 in tokens)


def _swapped_reading_passes(name: str, smiles: str, reduced: str, kept, reading, by_block,
                            words: bool = False) -> bool:
    """Does ``name`` also read onto the input with a locant-free token's unit and a unit of the opposite code of another
    block both inverted, the isomer a swapped reading names? Then the reading does not decide which group carries which
    code. Fails closed (True) when it cannot tell."""
    pairs, free_units, other = [], [], []
    for bi, block in enumerate(by_block):
        if bi in kept:
            continue
        for (loc, code), units in zip(block, reading[bi].token_units):
            (free_units if loc is None else other).extend((bi, code, u) for u in units)
    for bi, code, u in free_units:
        for bj, c2, v in other:
            if bj != bi and _OPPOSITE.get(code) == c2:
                pairs.append((u, v))
    if len(pairs) > 32:
        return True
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return True
    flip_bond = {Chem.BondStereo.STEREOE: Chem.BondStereo.STEREOZ, Chem.BondStereo.STEREOZ: Chem.BondStereo.STEREOE,
                 Chem.BondStereo.STEREOCIS: Chem.BondStereo.STEREOTRANS,
                 Chem.BondStereo.STEREOTRANS: Chem.BondStereo.STEREOCIS}
    for pair in pairs:
        rw = Chem.RWMol(mol)
        for kind, idx in pair:
            if kind == "a":
                rw.GetAtomWithIdx(idx).InvertChirality()
            else:
                b = rw.GetBondWithIdx(idx)
                if b.GetStereo() not in flip_bond:
                    return True
                b.SetStereo(flip_bond[b.GetStereo()])
        try:
            alt = Chem.MolToSmiles(rw)
        except Exception:
            return True
        if stereo_block_units(name, alt, reduced, tuple(kept), words) is not None:
            return True
    return False


def _swap_is_symmetric(smiles: str, reduced: str, by_block) -> bool:
    """Is every atom that a swap-open locant (:func:`swap_open`) can name in ONE constitutional symmetry class of
    the input? Then the groups the blocks may swap between are equivalent, and either reading names one compound
    ('bis[(1r,4r)-4-methylcyclohexyl][(1s,4s)-4-methylcyclohexyl]phosphane', "Achiral cyclic
    compounds"). The atoms are those carrying the locant in OPSIN's numbering of ``reduced`` (``$_AV``)."""
    from .opsin_roundtrip import _AV_LINE_RE, _extended_smiles
    mol = Chem.MolFromSmiles(smiles)
    m = _AV_LINE_RE.match((_extended_smiles(reduced) or "").strip())
    omol = Chem.MolFromSmiles(m.group(1)) if m and mol is not None else None
    if omol is None:
        return False
    labels = [x.strip().replace("'", "").replace('′', '') for x in m.group(2).split(';')]
    mt = (mol.GetSubstructMatch(omol) or _bare_skeleton(mol).GetSubstructMatch(_bare_skeleton(omol)))
    if len(mt) != mol.GetNumAtoms() or len(labels) != len(mt):
        return False
    rank = list(Chem.CanonicalRankAtoms(mol, breakTies=False, includeChirality=False))
    codes = _unit_codes(mol)
    coded = {idx for kind, idx in codes if kind == 'a'} | {
        a for kind, idx in codes if kind == 'b'
        for a in (mol.GetBondWithIdx(idx).GetBeginAtomIdx(), mol.GetBondWithIdx(idx).GetEndAtomIdx())}
    blocks_at: Dict[str, set] = {}
    for bi, block in enumerate(by_block):
        for loc, code in block:
            if loc is not None:
                blocks_at.setdefault(loc, set()).add((bi, code))
    for loc, cited in blocks_at.items():
        if len({bi for bi, _c in cited}) > 1 and len({c for _b, c in cited}) > 1:
            if len({rank[mt[oi]] for oi, lab in enumerate(labels) if lab == loc and mt[oi] in coded}) > 1:
                return False
    return True


def _opsin_placed_blocks(name: str, located, by_block):
    """``(kept, reduced)``: ``kept`` = the blocks OPSIN reads (the stereo-free name with that block alone parses),
    ``reduced`` = ``name`` without the other blocks, which OPSIN must read too. OPSIN places each kept block on its
    own group; the unread blocks, searched by locant, must not be :func:`swap_open` among themselves. ``None`` when
    that does not hold."""
    from .opsin_roundtrip import _extended_smiles
    kept = tuple(i for i in range(len(located)) if _extended_smiles(without_blocks(name, located, (i,))))
    unread = [by_block[i] for i in range(len(located)) if i not in kept]
    if not kept or not unread or _located_swap_open(unread):
        return None
    reduced = without_blocks(name, located, kept)
    return (kept, reduced) if _extended_smiles(reduced) else None


def checked_block_units(name: str, smiles: Optional[str], reduced: str,
                        symmetric: bool = True) -> Optional[List[StereoBlockUnits]]:
    """:func:`stereo_block_units` for a name whose blocks are not :func:`swap_open` or swap only between equivalent
    groups (:func:`_swap_is_symmetric`); for any other, the reading with the blocks OPSIN reads placed by OPSIN and only the others searched (their units; a kept block
    has none), or ``None`` (C2b, 2026-11-19). ``symmetric=False`` leaves out the symmetric-swap reading: it checks each
    shared locant on its own, so two equivalent groups can each take half of two blocks
    ('1-[(1R,2S)-2-methylcyclohexyl]-3-[(1S,2R)-2-methylcyclohexyl]urea' passes for the (1R,2R)/(1S,2S) input; review
    2026-11-19). The default tier keeps it (the plain reading it replaced accepted every such name); the best-effort
    offer of a name OPSIN cannot read does not use it."""
    from ..rules.stereochemistry import locate_stereo_blocks, strip_stereo_blocks
    if name and strip_stereo_blocks(name)[0] != reduced and strip_stereo_blocks(name, True)[0] == reduced:
        return _word_block_units(name, smiles, reduced)
    by_block = _cip_descriptor_tokens(strip_stereo_blocks(name)[1]) if name else None
    located_open = _located_swap_open(by_block)
    if not located_open and not _free_token_swap_open(by_block):
        return stereo_block_units(name, smiles, reduced)
    if strip_stereo_blocks(name)[0] != reduced:
        return None

    def unique(reading, red, kept=()):
        # a locant-free token facing its opposite code: the swapped isomer must not pass too
        if reading is None or not _free_token_swap_open([b for i, b in enumerate(by_block) if i not in kept]):
            return reading
        return None if _swapped_reading_passes(name, smiles, red, kept, reading, by_block) else reading

    if located_open and symmetric and _swap_is_symmetric(smiles, reduced, by_block):
        return unique(stereo_block_units(name, smiles, reduced), reduced)
    placed = _opsin_placed_blocks(name, locate_stereo_blocks(name), by_block)
    if placed is not None:
        return unique(stereo_block_units(name, smiles, placed[1], placed[0]), placed[1], placed[0])
    if not located_open:
        return unique(stereo_block_units(name, smiles, reduced), reduced)
    return None


def _word_block_units(name: str, smiles: Optional[str], reduced: str) -> Optional[List[StereoBlockUnits]]:
    """:func:`checked_block_units` for a name whose ``reduced`` form also drops a block at the start of a later word
    (``rules.stereochemistry.strip_stereo_blocks(name, words=True)``: '(2R)-2,3-dihydroxypropyl (1S,2R,3R,4S,5S,6R)-
    2,3,4,5,6-pentahydroxycyclohexyl phosphate'). Locants restart in every word of such a name, so a block read by its
    locants alone could land in another word ('butan-2-yl (2R)-2-methylbutanoate' would pass for an input whose R is the
    butan-2-yl carbon; review 2026-11-19): OPSIN places every block it reads, only the blocks it cannot read are
    searched (on units the parse leaves open), and those must not cite one locant with different codes. ``None`` when
    OPSIN reads no block, or every block."""
    from ..rules.stereochemistry import locate_stereo_blocks, strip_stereo_blocks
    by_block = _cip_descriptor_tokens(strip_stereo_blocks(name, True)[1])
    if not by_block:
        return None
    placed = _opsin_placed_blocks(name, locate_stereo_blocks(name, True), by_block)
    if placed is None:
        return None
    kept, red = placed
    reading = stereo_block_units(name, smiles, red, kept, True)
    if reading is None or not _free_token_swap_open([b for i, b in enumerate(by_block) if i not in kept]):
        return reading
    return None if _swapped_reading_passes(name, smiles, red, kept, reading, by_block, True) else reading


def carve_out_reduced(name: str, parses=None, smiles: Optional[str] = None) -> str:
    """The stereo-free form of ``name`` that the final gate's stereo-layer carve-out reads with OPSIN: the old stripper's
    (``rules.stereochemistry.strip_stereo``), or, when OPSIN cannot read that one and a later word of the name starts
    with a block, the form without that block too (``words=True``). A block that starts a later word is the second
    organyl group of an ester:
    '(2R)-2,3-dihydroxypropyl (1S,2R,3R,4S,5S,6R)-2,3,4,5,6-pentahydroxycyclohexyl phosphate'; the descriptor check
    then has OPSIN place every block it reads (:func:`_word_block_units`). ``parses`` says whether OPSIN reads a name
    (namer._final_opsin_validity_gate passes its own gate parse; default: an OPSIN SMILES exists). With ``smiles``
    (the final gate), the wider form also needs the descriptor check to confirm every block: a block the check cannot
    place stays in the stripped name, so OPSIN refuses it as before ('methyl (6R)-4-[(2R)-...]-3-hydroxybenzoate'
    cites a ring carbon that is no stereocentre; read without '(6R)', the gate's descriptor repair would build a name
    from it)."""
    from ..rules.stereochemistry import strip_stereo
    if parses is None:
        from .opsin_roundtrip import _extended_smiles
        parses = lambda n: bool(_extended_smiles(n))   # noqa: E731
    old, wide = strip_stereo(name), strip_stereo(name, words=True)
    if wide != old and not parses(old) and (smiles is None or checked_block_units(name, smiles, wide) is not None):
        return wide
    return old


def stereo_descriptors_verified(name: str, smiles: Optional[str],
                                 reduced: str) -> bool:
    """Is every stereodescriptor of ``name`` right for ``smiles``, ``reduced`` being
    the name with its descriptor blocks stripped? True iff :func:`checked_block_units`
    finds a reading; the conditions are stated at :func:`stereo_block_units`."""
    return checked_block_units(name, smiles, reduced) is not None
