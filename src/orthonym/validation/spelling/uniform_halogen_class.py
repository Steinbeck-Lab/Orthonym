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

from rdkit import Chem

_HALOGEN_PREFIXES = {9: "fluoro", 17: "chloro", 35: "bromo", 53: "iodo"}
#: the suffix groups of the parent compound, one kind only; an -OH or -SH only on a ring carbon (an oxime's -OH is on
#: N and needs its 'N' locant)
_SUFFIX_GROUPS = {kind: Chem.MolFromSmarts(smarts) for kind, smarts in (
    ("ol", "[OX2H1][#6;R;!$([#6]=O)]"), ("thiol", "[SX2H1][#6;R]"), ("peroxol", "[OX2H1][OX2][#6;R]"),
    ("carboxylic acid", "[CX3](=O)[OX2H1]"), ("al", "[CX3H1]=O"), ("nitrile", "[CX2]#N"),
    ("sulfonic acid", "[SX4](=O)(=O)[OX2H1]"), ("one", "[R]=[O;!R]"), ("thione", "[R]=[S;!R]"))}
_FORMYL = Chem.MolFromSmarts("[CX3H1]=O")
_CHALCOGENS = {8, 16, 34, 52}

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


def locant_free_spelling(name: str, found: Tuple[str, int, bool]) -> Optional[str]:
    """``name`` without the locants of its uniform halogen prefix, or None when the name is not in the forced form.

    ``found`` is the class of the structure. The name must start with one locant set of exactly n entries before the
    multiplied prefix of n ('2,3,4,5,6-pentafluoro...'); when the compound has one suffix locant that no isomer needs,
    that one locant between the parent and the suffix goes too ('-1-', '-2-': the ring has one kind of position). The
    result holds no digit, no letter locant and no fusion descriptor, else None (a locant left is essential, so all are
    cited)."""
    if not isinstance(name, str) or not name:
        return None
    prefix, count, lone = found
    multiplier = _multiplier(count)
    if multiplier is None:
        return None
    head = re.match(rf"({_LOCANT}(?:,{_LOCANT})*)-{re.escape(multiplier + prefix)}", name)
    if head is None or len(head.group(1).split(",")) != count:
        return None
    rest = name[len(head.group(1)) + 1:]
    if lone and len(_LONE_SUFFIX_LOCANT.findall(rest)) == 1:
        rest = _LONE_SUFFIX_LOCANT.sub("", rest, count=1)
    if re.search(r"[\d\[\]]", rest) or _LETTER_LOCANT.search(rest) or rest.count(prefix) != 1:
        return None
    return rest
