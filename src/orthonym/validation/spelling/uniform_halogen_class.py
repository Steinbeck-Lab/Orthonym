"""The class of a ring completely substituted by one halogen, read from the structure with RDKit alone.

Heading "Omission of locants", the Blue Book: "All locants are omitted in compounds or substituent groups
in which all substitutable positions are completely substituted or modified ... in the same way. Except for hydrogen
atoms attached to chalcogen atoms, such as in acids, alcohols, and to the carbon atoms of formyl groups (aldehydes), all
hydrogen atoms are considered substitutable"; 'heptafluorobutanoic acid (PIN)'.

This is the spelling package's own reading (the checks import no naming code): ``checks_perhalo_ring_locant`` reads a
name against it, and the top-level exit of ``name()`` builds the locant-free form with :func:`locant_free_spelling`
for the class its own predicate decides (``assembly.locant_omission.uniformly_halogenated_ring``); the two predicates
are tested to agree.
"""
from __future__ import annotations

import re
from typing import Optional, Tuple

from rdkit import Chem, rdBase

_HALOGEN_PREFIXES = {9: "fluoro", 17: "chloro", 35: "bromo", 53: "iodo"}
#: the suffix groups of the parent compound, one kind only; an -OH or -SH only on a ring carbon (an oxime's -OH is on
#: N and needs its 'N' locant)
_SUFFIX_GROUPS = {kind: Chem.MolFromSmarts(smarts) for kind, smarts in (
    ("ol", "[OX2H1][#6;R;!$([#6]=O)]"), ("thiol", "[SX2H1][#6;R]"), ("peroxol", "[OX2H1][OX2][#6;R]"),
    ("carboxylic acid", "[CX3](=O)[OX2H1]"), ("al", "[CX3H1]=O"), ("nitrile", "[CX2]#N"),
    ("sulfonic acid", "[SX4](=O)(=O)[OX2H1]"), ("one", "[R]=[O;!R]"), ("thione", "[R]=[S;!R]"))}
#: a formyl carbon whose hydrogen is not substitutable ("the carbon atoms of formyl groups (aldehydes)"): an
#: aldehyde's, not that of an N-, O- or S-formyl group ('1-formyl-2,3,4-trimethyltetrazetidine'), as the assembly reads it
_FORMYL = Chem.MolFromSmarts("[CX3H1;!$(C-[#7,#8,#16])]=O")
_CHALCOGENS = {8, 16, 34, 52}
#: the nonmetals and the metalloids B, Si, As, Te: a lone cation of one of them with unpaired electrons is a radical
#: ('[NH2+]', azanylium), not a metal ion that RDKit gives unpaired electrons ('[Cu+2]')
_NONMETALS = {1, 2, 5, 6, 7, 8, 9, 10, 14, 15, 16, 17, 18, 33, 34, 35, 36, 52, 53, 54, 85, 86}

_LOCANT = r"\d+[a-z]?'*"
#: one suffix locant between the parent and its suffix ('benzene-1-thiol', 'cyclobutan-1-one', 'oxiran-2-one')
_LONE_SUFFIX_LOCANT = re.compile(r"-(\d+)-(?=[a-z])")
#: a letter locant left in the name ('N-hydroxy', 'N,N-', 'O2-'): a locant the structure needs
_LETTER_LOCANT = re.compile(r"(?:^|[-,(\[\s])[A-Z][a-z]?\d*'*(?:,[A-Z][a-z]?\d*'*)*-")
_UNITS = {1: "hen", 2: "do", 3: "tri", 4: "tetra", 5: "penta", 6: "hexa", 7: "hepta", 8: "octa", 9: "nona"}
_TENS = {1: "deca", 2: "cosa", 3: "triaconta", 4: "tetraconta", 5: "pentaconta", 6: "hexaconta", 7: "heptaconta",
         8: "octaconta", 9: "nonaconta"}


def _multiplier(n: int) -> Optional[str]:
    """The simple multiplying prefix of ``n`` (2-99): 'di', 'undeca', 'icosa', 'henicosa', 'hexatriaconta'."""
    if 2 <= n <= 9:
        return "di" if n == 2 else _UNITS[n]
    if not 10 <= n <= 99:
        return None
    tens, unit = divmod(n, 10)
    if n == 11:
        return "undeca"
    if tens == 2:
        return "icosa" if unit == 0 else _UNITS[unit] + ("icosa" if unit == 1 else "cosa")
    return (_UNITS[unit] if unit else "") + _TENS[tens]


def _one_ring_system(mol) -> bool:
    ring_atoms = {a.GetIdx() for a in mol.GetAtoms() if a.IsInRing()}
    if not ring_atoms:
        return False
    seen, stack = set(), [min(ring_atoms)]
    while stack:
        i = stack.pop()
        if i not in seen:
            seen.add(i)
            stack.extend(b.GetOtherAtomIdx(i) for b in mol.GetAtomWithIdx(i).GetBonds() if b.IsInRing())
    return seen == ring_atoms


def _has_substitutable_h(mol) -> bool:
    formyl = {hit[0] for hit in mol.GetSubstructMatches(_FORMYL)}
    return any(a.GetTotalNumHs() and a.GetAtomicNum() not in _CHALCOGENS and a.GetIdx() not in formyl
               for a in mol.GetAtoms())


def _parent_takes_back_one_hydrogen_each(mol, halogens) -> bool:
    """The parent compound (halogens taken off) holds, on each ring atom, one hydrogen for each halogen it lost, and
    nothing else there: the halogens replace substitutable hydrogen atoms of a parent RDKit can read ('pentachloro-1H-
    pyrrole' and the phosphazenes give none back on N or P)."""
    lost = {}
    for a in halogens:
        ring_atom = a.GetNeighbors()[0].GetIdx()
        lost[ring_atom] = lost.get(ring_atom, 0) + 1
    drop = sorted((a.GetIdx() for a in halogens), reverse=True)
    rw = Chem.RWMol(mol)
    for idx in drop:
        rw.RemoveAtom(idx)
    parent = rw.GetMol()
    try:
        Chem.SanitizeMol(parent)
    except Exception:  # noqa: BLE001 - a parent that cannot be read gives no licence
        return False
    for old, n in lost.items():
        atom = parent.GetAtomWithIdx(old - sum(1 for d in drop if d < old))
        if atom.GetAtomicNum() in _CHALCOGENS or atom.GetTotalNumHs() != n:
            return False
    return True


def uniform_halogen_class(mol) -> Optional[Tuple[str, int, bool]]:
    """``(prefix, count, lone_suffix_locant)`` when ``mol`` is one neutral ring system, with at most one kind of suffix
    group, whose every substitutable hydrogen is replaced by one halogen; else None. ``lone_suffix_locant``: one suffix
    group on a ring whose substitutable atoms are all of one kind ('pyrazinecarboxylic acid (PIN)', the Blue Book)."""
    if not isinstance(mol, Chem.Mol):
        return None
    halogens = [a for a in mol.GetAtoms() if a.GetAtomicNum() in _HALOGEN_PREFIXES]
    if len(halogens) < 2 or len({a.GetAtomicNum() for a in halogens}) != 1:
        return None
    if len(Chem.GetMolFrags(mol)) != 1 or not _one_ring_system(mol):
        return None
    if any(a.GetFormalCharge() or a.GetIsotope() or a.GetNumRadicalElectrons()
           or a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED for a in mol.GetAtoms()):
        return None
    if any(b.GetStereo() != Chem.BondStereo.STEREONONE for b in mol.GetBonds()):
        return None
    if any(a.GetDegree() != 1 or not a.GetNeighbors()[0].IsInRing() for a in halogens):
        return None
    if _has_substitutable_h(mol):
        return None
    groups = {kind: hits for kind, patt in _SUFFIX_GROUPS.items() if (hits := mol.GetSubstructMatches(patt))}
    if len(groups) > 1:
        return None
    covered = {i for hits in groups.values() for hit in hits for i in hit}
    halogen_idx = {a.GetIdx() for a in halogens}
    if any(not a.IsInRing() and a.GetIdx() not in halogen_idx | covered for a in mol.GetAtoms()):
        return None
    if not _parent_takes_back_one_hydrogen_each(mol, halogens):
        return None
    lone = False
    hits = next(iter(groups.values()), ())
    if len(hits) == 1:
        drop = halogen_idx | {i for i in hits[0] if not mol.GetAtomWithIdx(i).IsInRing()}
        rw = Chem.RWMol(mol)
        for idx in sorted(drop, reverse=True):
            rw.RemoveAtom(idx)
        bare = rw.GetMol()
        try:
            Chem.SanitizeMol(bare)
        except Exception:  # noqa: BLE001 - a ring that cannot be read gives no licence
            bare = None
        if bare is not None:
            ranks = list(Chem.CanonicalRankAtoms(bare, breakTies=False))
            kinds = {ranks[a.GetIdx()] for a in bare.GetAtoms() if a.GetTotalNumHs()}
            lone = len(kinds) == 1
    return _HALOGEN_PREFIXES[halogens[0].GetAtomicNum()], len(halogens), lone


#: a group that could be cited as a suffix itself ('hydroxymethyl', 'acetyl', 'methylamino'): not in the class
_SUFFIX_ABLE = Chem.MolFromSmarts("[$([O,S,Se,Te;X2;H1]),$([#7;!H0]),$([#6]=[O,S,Se,Te,#7]),$([#6]#[#7])]")
#: the atom of a suffix group of the suffix class: those of ``_SUFFIX_ABLE`` and a sulfonyl or sulfinyl halide (which
#: stays a prefix beside a senior suffix: 'pentakis(chlorosulfonyl)benzoic acid')
_SUFFIX_ATOM = Chem.MolFromSmarts("[$([O,S,Se,Te;X2;H1]),$([#7;!H0]),$([#6]=[O,S,Se,Te,#7]),$([#6]#[#7]),"
                                  "$([SX4](=O)(=O)[F,Cl,Br,I]),$([SX3](=O)[F,Cl,Br,I])]")
#: the largest n the group-count check reads from an elided multiplier ('icosol'): no class above it
_MOST_GROUPS = 20


def uniform_substituent_class(mol) -> Optional[Tuple[None, int, bool]]:
    """``(None, count, lone_suffix_locant)`` when ``mol`` is in the class of :func:`uniform_halogen_class` with any one
    kind of acyclic group in place of the halogen atom ('2,3,5,6-tetramethylpyrazine'; the rule names no kind of
    substituent: 'tetramethyldiboroxane (PIN)', the Blue Book); else None. One halogen atom stays with
    :func:`uniform_halogen_class`. A suffix group sits on the ring; each group is bonded by one single bond, or each by
    one double bond (a ylidene group: 'trimethylidenecyclopropane')."""
    if not isinstance(mol, Chem.Mol) or len(Chem.GetMolFrags(mol)) != 1 or not _one_ring_system(mol):
        return None
    if any(a.GetFormalCharge() or a.GetIsotope() or a.GetNumRadicalElectrons()
           or a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED for a in mol.GetAtoms()):
        return None
    if any(b.GetStereo() != Chem.BondStereo.STEREONONE for b in mol.GetBonds()):
        return None
    ring = {a.GetIdx() for a in mol.GetAtoms() if a.IsInRing()}
    formyl = {hit[0] for hit in mol.GetSubstructMatches(_FORMYL)}
    if any(mol.GetAtomWithIdx(i).GetTotalNumHs() and mol.GetAtomWithIdx(i).GetAtomicNum() not in _CHALCOGENS
           and i not in formyl for i in ring):
        return None
    groups = {kind: hits for kind, patt in _SUFFIX_GROUPS.items() if (hits := mol.GetSubstructMatches(patt))}
    if len(groups) > 1:
        return None
    covered = {i for hits in groups.values() for hit in hits for i in hit if i not in ring}
    if any(not any(mol.GetBondBetweenAtoms(i, r) for i in hit if i not in ring for r in ring)
           for hits in groups.values() for hit in hits if set(hit) - ring):
        return None
    links = [b for b in mol.GetBonds() if (b.GetBeginAtomIdx() in ring) != (b.GetEndAtomIdx() in ring)
             and ({b.GetBeginAtomIdx(), b.GetEndAtomIdx()} - ring).isdisjoint(covered)]
    # one kind of link: single bonds, or double bonds ('trimethylidenecyclopropane', each takes two hydrogen atoms)
    if len(links) < 2 or {b.GetBondType() for b in links} not in ({Chem.BondType.SINGLE}, {Chem.BondType.DOUBLE}):
        return None
    pieces = Chem.FragmentOnBonds(mol, [b.GetIdx() for b in links], addDummies=True)
    kinds, taken = set(), set()
    for frag in Chem.GetMolFrags(pieces):
        atoms = [i for i in frag if i < mol.GetNumAtoms()]
        if ring & set(atoms):
            continue
        if covered & set(atoms) or len(frag) - len(atoms) != 1:
            return None
        if any(hit[0] in atoms for hit in mol.GetSubstructMatches(_SUFFIX_ABLE)):
            return None
        taken.update(atoms)
        kinds.add(Chem.MolFragmentToSmiles(pieces, atomsToUse=list(frag), isomericSmiles=False))
    if len(kinds) != 1 or next(iter(kinds)).replace("*", "") in ("F", "Cl", "Br", "I"):
        return None
    lost = {}
    for b in links:
        r = b.GetBeginAtomIdx() if b.GetBeginAtomIdx() in ring else b.GetEndAtomIdx()
        lost[r] = lost.get(r, 0) + (2 if b.GetBondType() == Chem.BondType.DOUBLE else 1)
    rw = Chem.RWMol(mol)
    try:
        Chem.Kekulize(rw, clearAromaticFlags=True)
        for r in lost:
            rw.GetAtomWithIdx(r).SetNoImplicit(False)
        for idx in sorted(taken, reverse=True):
            rw.RemoveAtom(idx)
        parent = rw.GetMol()
        Chem.SanitizeMol(parent)
    except Exception:  # noqa: BLE001 - a parent that cannot be read gives no licence
        return None
    index = {old: old - sum(1 for t in taken if t < old) for old in range(mol.GetNumAtoms()) if old not in taken}
    # every substitutable hydrogen of the parent compound is one a group replaced, one hydrogen for each group
    parent_formyl = {hit[0] for hit in parent.GetSubstructMatches(_FORMYL)}
    held = {a.GetIdx(): a.GetTotalNumHs() for a in parent.GetAtoms()
            if a.GetTotalNumHs() and a.GetAtomicNum() not in _CHALCOGENS and a.GetIdx() not in parent_formyl}
    if held != {index[r]: n for r, n in lost.items()}:
        return None
    lone = False
    hits = next(iter(groups.values()), ())
    if len(hits) == 1:
        rw = Chem.RWMol(parent)
        for idx in sorted((index[i] for i in hits[0] if i not in ring), reverse=True):
            rw.RemoveAtom(idx)
        bare = rw.GetMol()
        try:
            with rdBase.BlockLogs():
                Chem.SanitizeMol(bare)
            ranks = list(Chem.CanonicalRankAtoms(bare, breakTies=False))
            lone = len({ranks[a.GetIdx()] for a in bare.GetAtoms() if a.GetTotalNumHs()}) == 1
        except Exception:  # noqa: BLE001 - a ring that cannot be read gives no licence
            lone = False
    return None, len(links), lone


#: the class tuple's word for a group cited as the suffix, in place of a prefix word (the same string as
#: ``assembly.locant_omission.SUFFIX_CLASS``; a test holds the two equal)
SUFFIX_CLASS = "(suffix)"


def uniform_suffix_class(mol) -> Optional[Tuple[str, int, bool]]:
    """``(SUFFIX_CLASS, n, False)`` when ``mol`` is one neutral ring system whose every substitutable hydrogen is
    replaced or modified by 2 to 20 identical groups, each a '=O'/'=S' or a group that holds a suffix atom
    (``_SUFFIX_ATOM``), so that no substitutable hydrogen is left ('benzenehexacarboxylic acid', 'cyclopropanetrione';
    'benzenehexol (PIN)', the Blue Book); else None. The class is a reading of the structure: the producer's name
    decides the spelling, and a group the producer cites otherwise ('pentaphosphonophenyl') gives no twin. A
    substitutable hydrogen anywhere (an amide's N-H), two kinds of group, a group with no suffix atom or with carbon
    past the ring atom, a charge, an isotope, a radical or a stereo element give None."""
    if not isinstance(mol, Chem.Mol) or len(Chem.GetMolFrags(mol)) != 1 or not _one_ring_system(mol):
        return None
    if any(a.GetFormalCharge() or a.GetIsotope() or a.GetNumRadicalElectrons()
           or a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED for a in mol.GetAtoms()):
        return None
    if any(b.GetStereo() != Chem.BondStereo.STEREONONE for b in mol.GetBonds()):
        return None
    formyl = {hit[0] for hit in mol.GetSubstructMatches(_FORMYL)}
    if any(a.GetTotalNumHs() and a.GetAtomicNum() not in _CHALCOGENS and a.GetIdx() not in formyl
           for a in mol.GetAtoms()):
        return None
    ring = {a.GetIdx() for a in mol.GetAtoms() if a.IsInRing()}
    links = [b for b in mol.GetBonds() if (b.GetBeginAtomIdx() in ring) != (b.GetEndAtomIdx() in ring)]
    if not 2 <= len(links) <= _MOST_GROUPS:
        return None
    able = {hit[0] for hit in mol.GetSubstructMatches(_SUFFIX_ATOM)}
    pieces = Chem.FragmentOnBonds(mol, [b.GetIdx() for b in links], addDummies=True)
    kinds = set()
    for frag in Chem.GetMolFrags(pieces):
        atoms = [i for i in frag if i < mol.GetNumAtoms()]
        if ring & set(atoms):
            continue
        if len(frag) - len(atoms) != 1:
            return None
        # '=O', '=S' on the ring (a ketone, a thioketone), else a group holding a suffix atom ('-C(=O)OH', '-C#N')
        double = len(atoms) == 1 and mol.GetAtomWithIdx(atoms[0]).GetAtomicNum() in _CHALCOGENS and any(
            b.GetBondType() == Chem.BondType.DOUBLE for b in mol.GetAtomWithIdx(atoms[0]).GetBonds())
        if not (double or able & set(atoms)):
            return None
        # no carbon past the atom bonded to the ring (an ester's alkyl group, a chain): no suffix group of this ring
        if any(mol.GetAtomWithIdx(i).GetAtomicNum() == 6 and not any(mol.GetBondBetweenAtoms(i, r) for r in ring)
               for i in atoms):
            return None
        kinds.add(Chem.MolFragmentToSmiles(pieces, atomsToUse=list(frag), isomericSmiles=False))
    return (SUFFIX_CLASS, len(links), False) if len(kinds) == 1 else None


def _suffix_spelling(word: str, count: int) -> Optional[str]:
    """``word`` without its one locant set of n entries between the parent and the multiplied suffix
    ('benzene-1,2,3,4,5,6-hexacarboxylic acid' -> 'benzenehexacarboxylic acid', 'cyclobutane-1,1,2,2,3,3,4,4-octol'
    as 'cyclobutan-...-octol' -> 'cyclobutanoctol'), or None: the multiplier must be the one for n (its final 'a' may be
    elided: 'hexol', 'tetrone'), and nothing else may hold a locant (a parent locant, indicated hydrogen, a fusion or
    von Baeyer descriptor, a letter locant: a locant left is essential, so all are cited)."""
    sets = list(re.finditer(rf"-({_LOCANT}(?:,{_LOCANT})*)-", word))
    if len(sets) != 1 or len(sets[0].group(1).split(",")) != count:
        return None
    head, tail = word[:sets[0].start()], word[sets[0].end():]
    multiplier = _multiplier(count)
    if not head or not tail.startswith(multiplier[:-1] if multiplier.endswith("a") else multiplier):
        return None
    joined = head + tail
    if re.search(r"[\d\[\]]", joined) or _LETTER_LOCANT.search(joined):
        return None
    return joined


def _closing(text: str) -> Optional[int]:
    """The index of the mark that closes the enclosing mark ``text`` starts with."""
    depth = 0
    for i, ch in enumerate(text):
        depth += ch in "([{"
        depth -= ch in ")]}"
        if depth == 0:
            return i
    return None


def _any_prefix_spelling(name: str, count: int, lone: bool) -> Optional[str]:
    """``name`` without the leading locant set of n entries of its one multiplied group prefix ('2,3,5,6-tetramethyl
    pyrazine', '2,3,4,5-tetrakis(trifluoromethyl)furan'), or None: the multiplier must be the one for n ('tetra',
    'tetrakis'), a 'kis' or 'bis' form encloses its group, a hydro prefix is no group, and nothing after the group may
    keep a locant (a digit, a bracket or a letter locant: a locant left is essential, so all are cited)."""
    head = re.match(rf"({_LOCANT}(?:,{_LOCANT})*)-", name)
    if head is None or len(head.group(1).split(",")) != count:
        return None
    rest = name[head.end():]
    simple = _multiplier(count)
    enclosing = {2: "bis", 3: "tris"}.get(count, simple + "kis")
    mult = enclosing if rest.startswith(enclosing) else simple if rest.startswith(simple) else None
    if mult is None:
        return None
    after = rest[len(mult):]
    if after.startswith(("hydro", "dehydro")):
        return None
    group = ""
    if after[:1] in ("(", "[", "{"):
        close = _closing(after)
        if close is None:
            return None
        group, after = after[:close + 1], after[close + 1:]
    elif mult == enclosing:
        return None
    if lone and len(_LONE_SUFFIX_LOCANT.findall(after)) == 1:
        after = _LONE_SUFFIX_LOCANT.sub("", after, count=1)
    if re.search(r"[\d\[\]]", after) or _LETTER_LOCANT.search(after):
        return None
    return mult + group + after


def locant_free_spelling(name: str, found: Tuple[str, int, bool], *, ion_word: bool = False) -> Optional[str]:
    """``name`` without the locants of its uniform halogen prefix, or None when the name is not in the forced form.

    ``found`` is the class of the structure. The name must hold one locant set of exactly n entries before the
    multiplied prefix of n ('2,3,4,5,6-pentafluoro...', at the start, or after a space or '(' in the anion word of a
    salt: 'sodium 2,3,4,5,6-pentafluorophenoxide', 'zinc bis(...)'); when the compound has one suffix locant that no isomer needs,
    that one locant between the parent and the suffix goes too ('-1-', '-2-': the ring has one kind of position). The
    result holds no digit, no letter locant and no fusion descriptor, else None (a locant left is essential, so all are
    cited). ``ion_word``: the name is a salt or an anion, and all of this is decided inside the one word that holds the
    locant set (the anion's name, 'bis(...)' included): each ion is its own structural unit, so a cation keeps its own
    locants ('propan-2-aminium', 'pyridin-1-ium') and they do not keep the anion's ("all locants must be cited for the
    parent structure or that structural unit", the Blue Book)."""
    if not isinstance(name, str) or not name:
        return None
    prefix, count, lone = found
    multiplier = _multiplier(count)
    if multiplier is None:
        return None
    if prefix is None:
        # any one kind of group (``uniform_substituent_class``): the producer spells its prefix
        return None if ion_word else _any_prefix_spelling(name, count, lone)
    if prefix == SUFFIX_CLASS:
        # the suffix group (``uniform_suffix_class``), in the anion's own word for a salt or an anion
        if not ion_word:
            return _suffix_spelling(name, count)
        # each ion is its own unit: the one anion word ('...ate', '...ide') that spells this way; a cation keeps its
        # own locants ('tetrakis(pyridin-1-ium)', 'piperazine-1,4-diium')
        words = name.split(" ")
        spelt = [(i, w) for i, w in ((i, _suffix_spelling(w, count)) for i, w in enumerate(words)
                                     if words[i].rstrip(")]}").endswith(("ate", "ide"))) if w]
        if len(spelt) != 1:
            return None
        return " ".join(words[:spelt[0][0]] + [spelt[0][1]] + words[spelt[0][0] + 1:])
    sets = [m for m in re.finditer(rf"(?:^|(?<=[\s(]))({_LOCANT}(?:,{_LOCANT})*)-(?={re.escape(multiplier + prefix)})",
                                   name) if len(m.group(1).split(",")) == count]
    if len(sets) != 1:
        return None
    start, end = 0, len(name)
    if ion_word:
        start = max(name.rfind(" ", 0, sets[0].start()), name.rfind("\t", 0, sets[0].start())) + 1
        space = re.search(r"\s", name[sets[0].end():])
        end = sets[0].end() + space.start() if space else len(name)
    word = name[start:sets[0].start()] + name[sets[0].end():end]
    if lone and len(_LONE_SUFFIX_LOCANT.findall(word)) == 1:
        word = _LONE_SUFFIX_LOCANT.sub("", word, count=1)
    if re.search(r"[\d\[\]]", word) or _LETTER_LOCANT.search(word) or word.count(prefix) != 1:
        return None
    return name[:start] + word + name[end:]


def _salt_split(mol):
    """``(anion parents, neutral fragments)`` of a salt or anion, or None when ``mol`` is no such input: no anion, a
    fragment with charges of both signs, an anion that is no anion parent, an isotope, a stereo element or a radical
    anywhere. An anion parent is an anion fragment whose negative atoms are all -O- / -S- on one neighbour, made neutral
    ('phenoxide' -> phenol, 'sulfonate' -> sulfonic acid); an anion with any other negative atom (a halide, a hydride, a
    carbanion) makes the input no salt of one anion parent."""
    if not isinstance(mol, Chem.Mol):
        return None
    # RDKit gives a lone metal cation ('[Cu+2]', '[Fe+3]') unpaired electrons: no radical of the salt
    if any(a.GetIsotope() or a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED
           or (a.GetNumRadicalElectrons() and not (a.GetDegree() == 0 and a.GetFormalCharge() > 0
                                                   and a.GetAtomicNum() not in _NONMETALS))
           for a in mol.GetAtoms()) or any(b.GetStereo() != Chem.BondStereo.STEREONONE for b in mol.GetBonds()):
        return None
    if not any(a.GetFormalCharge() < 0 for a in mol.GetAtoms()):
        return None
    anions, neutrals = [], []
    for frag in Chem.GetMolFrags(mol, asMols=True):
        charges = [a.GetFormalCharge() for a in frag.GetAtoms()]
        if any(c > 0 for c in charges) and any(c < 0 for c in charges):
            return None
        if not any(charges):
            neutrals.append(frag)
            continue
        negative = [a for a in frag.GetAtoms() if a.GetFormalCharge() < 0]
        if not negative:
            continue
        if any(a.GetFormalCharge() != -1 or a.GetAtomicNum() not in (8, 16) or a.GetDegree() != 1 for a in negative):
            return None
        rw = Chem.RWMol(frag)
        for a in negative:
            atom = rw.GetAtomWithIdx(a.GetIdx())
            atom.SetFormalCharge(0)
            atom.SetNumExplicitHs(atom.GetNumExplicitHs() + 1)
        parent = rw.GetMol()
        try:
            Chem.SanitizeMol(parent)
        except Exception:  # noqa: BLE001 - a parent that cannot be read is no anion parent
            return None
        anions.append(parent)
    return anions, neutrals


def salt_class(mol, decide=None) -> Optional[Tuple[str, int, bool]]:
    """The class of the one anion parent of a salt or anion ('sodium 2,3,4,5,6-pentafluorophenoxide': phenoxide is
    "substituted in the same way as the corresponding alcohols", the Blue Book), decided by ``decide`` (this
    module's :func:`uniform_halogen_class` by default; the namer passes its own predicate); None when the input is no
    salt, a neutral fragment is in the class (an adduct), or the anions are not all of one parent in the class. A salt
    with a second kind of anion ('calcium 2,3,4,5,6-pentafluorobenzoate chloride') keeps its name: the producers order
    the anion words with their locants, so the locant-free words would stand out of alphanumerical order."""
    decide = decide or uniform_halogen_class
    split = _salt_split(mol)
    if split is None:
        return None
    anions, neutrals = split
    if any(decide(frag) for frag in neutrals):
        return None
    found = {}
    for parent in anions:
        cls = decide(parent)
        if not cls:
            return None
        found[Chem.MolToSmiles(parent)] = cls
    if len(found) != 1:
        return None
    cls = next(iter(found.values()))
    # a suffix class needs every group ionised: a part-ionised anion ('2,4,6-tricarboxybenzene-1,3,5-tricarboxylate')
    # is no anion of the completely substituted parent
    if cls[0] == SUFFIX_CLASS and sum(a.GetFormalCharge() < 0 for a in mol.GetAtoms()) != cls[1] * len(anions):
        return None
    return cls
