"""The parent ring among benzene rings of one molecule, by the Blue Book's criteria in their order.

the maximum number of principal characteristic groups (the Blue Book); "The senior ring, ring
system, or principal chain has the lower locants for characteristic groups cited as a suffix"; the
maximum number of substituents cited as prefixes; lower locants for the prefixes
lower locants for the prefixes in their order of citation in the name; the name earlier in
alphanumerical order and 'R' before 'S'. The book's own examples: '2-(4-bromo-2-carboxyphenoxy)-5-
fluorobenzoic acid (PIN) [not 5-bromo-2-(2-carboxy-4-fluorophenoxy)benzoic acid; '2,5' is preferred to '5,2']'
and '1-bromo-3-[(3-chlorophenyl)methyl]benzene (PIN) [not 1-[(3-bromophenyl)methyl]-3-chlorobenzene]'.

Each candidate ring is numbered as the namer numbers it (``benzene.orient_benzene``); the locants are read off that
numbering and the prefix names the collector gives (``benzene.get_benzene_substituents``), never parsed out of a name.
A ring whose substituents cannot all be named, or a molecule with an isotope label (decides before
), leaves the choice undecided (None): the caller keeps its own.
"""
from __future__ import annotations

from typing import Callable, Optional, Sequence, Tuple


import contextvars
import re

# the letter of a letter locant ('N-', 'N1-', 'N,N-', "N'-", 'O-', 'S-') is a locant, not a Roman letter of the name
# (the Blue Book): the alphanumerical key leaves it out; its superscript digit stays among the locants. A
# letter locant never follows a digit or a prime: the 'S' of a stereo block '(1R,2S,3aS)' stays
LETTER_LOCANT_RE = re.compile(r"(?<![A-Za-z0-9′'])(?:N|O|S|P|Se|Te)(?=[0-9′']*[,-])")

_LETTER, _NUMBER = 0, 1          # 'Italic capital and lower-case letter locants are lower than ... numerals'


def _suffix_substituent_prefixes(mol, sub_atoms, group_atoms):
    """The substituents on a suffix group ('N-(4-chlorophenyl)' of '...aniline', 'N-methyl' of '...amide'): each is a
    prefix cited with the letter locant of its atom. ``[(name or None, locant)]``."""
    from ..assembly.substituent_naming import name_substituent_fragment
    extra = set(sub_atoms) - group_atoms
    out, seen = [], set()
    for start in sorted(extra):
        if start in seen:
            continue
        comp, stack = {start}, [start]
        while stack:
            for nbr in mol.GetAtomWithIdx(stack.pop()).GetNeighbors():
                j = nbr.GetIdx()
                if j in extra and j not in comp:
                    comp.add(j)
                    stack.append(j)
        seen |= comp
        attach = next((a for a in comp if any(n.GetIdx() in group_atoms for n in mol.GetAtomWithIdx(a).GetNeighbors())),
                      None)
        anchor = next((n for n in mol.GetAtomWithIdx(attach).GetNeighbors() if n.GetIdx() in group_atoms), None) \
            if attach is not None else None
        if anchor is None:
            out.append((None, (_LETTER, '?')))
            continue
        try:
            name = name_substituent_fragment(mol, sorted(comp), attach, [a.GetIdx() for a in mol.GetAtoms()
                                                                          if a.GetIdx() not in comp])
        except Exception:  # noqa: BLE001 - no name: the citation order is undecided
            name = None
        out.append((name or None, (_LETTER, anchor.GetSymbol())))
    return out


def ring_rule_key(oriented: Sequence[int], substituents: dict, suffix_positions, mol=None,
                  group_atoms=None) -> Optional[tuple]:
    """``((-suffix count, suffix locants, -prefix count, prefix locant set), prefix locants in order of citation)`` of one
    candidate ring numbered ``oriented``. A substituent on the suffix group ('N-(4-chlorophenyl)aniline') is a prefix
    with the letter locant of its atom, lower than every numeral. The first part reads positions only; the
    citation order needs every prefix name and is None when one is missing. None when a substituent sits off the ring
    numbering."""
    from ..assembly.naming_utils import alpha_sort_key
    locant = {atom: i + 1 for i, atom in enumerate(oriented)}
    suffix_positions = set(suffix_positions or ())
    if mol is not None and group_atoms:
        # the principal-group instances of THIS ring's suffix groups (they share atoms with the group at a suffix
        # position): their non-ring atoms are the suffix, the rest of that group is a prefix on it ('N-methyl'); the
        # instance on another ring belongs to this ring's prefix ('N4-(4-amino-3-chlorophenyl)'); a ring atom of a match
        # is a parent ring atom
        at_suffix = {a for pos in suffix_positions for sub in substituents.get(pos, ()) for a in sub.get('atoms') or ()}
        group_atoms = {a for inst in group_atoms for a in ([inst] if isinstance(inst, int) else inst)
                       if not mol.GetAtomWithIdx(a).IsInRing()
                       and at_suffix & set([inst] if isinstance(inst, int) else inst)}
    else:
        group_atoms = set()
    suffix, prefixes, unnamed = [], [], False
    for atom, subs in substituents.items():
        if atom not in locant:
            return None
        for sub in subs:
            name = sub.get('name') or ''
            if atom in suffix_positions and atom not in suffix:
                suffix.append(atom)
                if len(sub.get('atoms') or ()) > 1 and not group_atoms:
                    if mol is None:
                        return None
                    continue
                if mol is not None and group_atoms:
                    for n_name, loc in _suffix_substituent_prefixes(mol, sub.get('atoms') or (), group_atoms):
                        unnamed = unnamed or n_name is None
                        prefixes.append((alpha_sort_key(n_name) if n_name else None, loc))
                continue
            if sub.get('unnameable') or not name or name == 'unknown':
                unnamed = True
                prefixes.append((None, (_NUMBER, locant[atom])))
            else:
                prefixes.append((alpha_sort_key(name), (_NUMBER, locant[atom])))
    positional = (-len(suffix), tuple(sorted(locant[a] for a in suffix)), -len(prefixes),
                  tuple(sorted(loc for _, loc in prefixes)))
    cited = None if unnamed else tuple(loc for _, loc in sorted(prefixes, key=lambda p: (p[0], p[1])))
    return (positional, cited)


def choose(candidates: Sequence[Tuple[tuple, Optional[tuple]]], mol, name_of: Callable[[tuple], Optional[str]],
           alnum_key: Callable[[str], tuple]) -> Optional[tuple]:
    """The ring of ``candidates`` -- ``(ring, ring_rule_key)`` pairs -- that the criteria put first, or None when the
    choice is undecided: a ring off the numbering, an isotope label, a missing prefix name or ring name where the tie
    reaches or or a full tie. ``name_of`` names a ring; it is called only for the rings still tied
    after."""
    if len(candidates) < 2 or any(key is None for _, key in candidates) or isotope_scope():
        return None
    best = min(key[0] for _, key in candidates)
    tied = [(ring, key[1]) for ring, key in candidates if key[0] == best]
    if len(tied) == 1:
        return tied[0][0]
    if any(cited is None for _, cited in tied):
        return None
    first = min(cited for _, cited in tied)
    tied = [ring for ring, cited in tied if cited == first]
    if len(tied) == 1:
        return tied[0]
    names = [(ring, name_of(ring)) for ring in tied]
    if any(not name for _, name in names):
        return None
    keys = [(alnum_key(name), ring) for ring, name in names]
    first_name = min(k for k, _ in keys)
    winners = [ring for k, ring in keys if k == first_name]
    return winners[0] if len(winners) == 1 else None


def isotope_scope() -> bool:
    """True while an isotopically labelled molecule is named (its skeleton has no labels): "isotopically
    modified" decides before which these keys do not read, so the choice stays the one made before (lead
    L-ISOPARENT) and no new label is recorded."""
    from ..assembly.locant_omission import isotopic_scope_reason
    return isotopic_scope_reason() is not None


def legacy(mol, principal_group=None) -> bool:
    """True where these keys do not decide and the choice made before stands (no new label): a labelled molecule
    (:func:`isotope_scope`), or an amine whose nitrogen joins two aromatic rings ('N-methyl-N-phenylaniline') where
    :func:`amine_tie` does not decide."""
    if isotope_scope():
        return True
    if principal_group is None:
        from .benzene import _molecule_principal_group
        principal_group = _molecule_principal_group(mol)
    if not ((principal_group or '').endswith('amine') and amine_joins_aromatic_rings(mol)):
        return False
    return amine_tie(mol, principal_group)[0] != DECIDED


DECIDED, UNDECIDED, ASSEMBLY = 'decided', 'undecided', 'assembly'
ASSEMBLY_RIVAL = ("P-44.2", "a benzene ring that ties for the parent is in a ring assembly, the senior parent")
_MAX_NAMED_TIES = 4        # more rings still tied after the positional criteria: the choice made before (cost)
_MAX_TIED_RINGS = 8        # more rings tied on the number of amine suffixes (an oligo-arylamine): the same
# ContextVars, so a timeout's restore (``wallclock``) never leaves the flag set
_TIE_MEMO: contextvars.ContextVar = contextvars.ContextVar("orthonym_amine_tie_memo", default=None)  # (mol, pg, verdict)
_IN_TIE: contextvars.ContextVar = contextvars.ContextVar("orthonym_amine_tie_running", default=False)


def amine_tie(mol, principal_group) -> Tuple[str, Optional[tuple]]:
    """``(verdict, ring)`` for the benzene rings that an amine nitrogen joins, the one verdict every reader of
    :func:`legacy` sees for this molecule: DECIDED with the parent ring, ASSEMBLY when a ring that ties on the number of
    amine suffixes is in a ring assembly (the assembly is the senior parent: the Blue Book; the name
    built on a single ring is no PIN), or UNDECIDED (the choice made before stands). The suffix positions come from the
    structure (a ring atom bonded to an amine nitrogen of the principal group), not from the names the collector gives,
    so a ring whose nitrogen group has no name in the collector still counts its suffix ('N-(4-chlorophenyl)-N,4-
    dimethylaniline'). Every ring prefix of every tied ring must have a name, else UNDECIDED; the groups on the nitrogen
    are named only for the rings still tied after the positional criteria (at most ``_MAX_NAMED_TIES``)."""
    memo = _TIE_MEMO.get()
    if memo is not None and memo[0] is mol and memo[1] == principal_group:
        return memo[2]
    if _IN_TIE.get():
        return UNDECIDED, None                  # asked again while the verdict is made: the choice made before
    token = _IN_TIE.set(True)
    try:
        verdict = _amine_tie(mol, principal_group)
    except Exception:  # noqa: BLE001 - no verdict: the choice made before
        verdict = (UNDECIDED, None)
    finally:
        _IN_TIE.reset(token)
    _TIE_MEMO.set((mol, principal_group, verdict))
    return verdict


def _tied_on_count(mol, rings, principal_group, instances):
    """The rings with the most principal-group instances, and the count of each ring."""
    from .parent_selection import is_principal_group_on_ring
    counts = {tuple(r): sum(1 for m in instances or () if is_principal_group_on_ring(mol, set(r), [m], principal_group))
              for r in rings}
    most = max(counts.values()) if counts else 0
    return [r for r in counts if counts[r] == most], counts


def _amine_tie(mol, principal_group):
    from .benzene import _alphanumerical_name_key, is_benzene_ring, name_substituted_benzene
    from .ring_assembly_screen import ring_is_in_biphenyl_assembly
    from .seniority import get_principal_group
    from ..metrics.provenance import isolated_provenance
    from ..perception.functional_groups import detect_functional_groups
    instances = get_principal_group(mol, detect_functional_groups(mol))[1] or []
    amine_ns = {a for m in instances for a in ([m] if isinstance(m, int) else m)
                if mol.GetAtomWithIdx(a).GetSymbol() == 'N' and not mol.GetAtomWithIdx(a).IsInRing()}
    rings = [tuple(r) for r in mol.GetRingInfo().AtomRings() if is_benzene_ring(mol, r)]
    benzene_atoms = {a for r in rings for a in r}
    if not amine_ns or any(nb.GetIsAromatic() and nb.GetIdx() not in benzene_atoms
                           for n in amine_ns for nb in mol.GetAtomWithIdx(n).GetNeighbors()):
        return UNDECIDED, None                  # a heteroaromatic ring on the nitrogen: not a benzene choice
    tied, counts = _tied_on_count(mol, rings, principal_group, instances)
    if len(tied) < 2:
        return UNDECIDED, None
    if any(ring_is_in_biphenyl_assembly(mol, r) for r in tied):
        return ASSEMBLY, None
    if len(tied) > _MAX_TIED_RINGS:
        return UNDECIDED, None
    parts = {}
    for ring in tied:
        got = _amine_ring_key(mol, ring, amine_ns, principal_group)
        if got is None or -got[0][0] != counts[ring]:
            return UNDECIDED, None
        parts[ring] = got
    best = min(got[0] for got in parts.values())
    still = [ring for ring in tied if parts[ring][0] == best]
    if len(still) == 1:
        return DECIDED, still[0]
    if len(still) > _MAX_NAMED_TIES:
        return UNDECIDED, None
    candidates = []
    for ring in still:                          # on: the groups on the nitrogen need their names
        named = _nitrogen_group_prefixes(mol, parts[ring][2])
        if named is None:
            return UNDECIDED, None
        prefixes = parts[ring][1] + named
        candidates.append((ring, (best, tuple(loc for _, loc in sorted(prefixes, key=lambda p: (p[0], p[1]))))))

    def name_of(ring):
        oriented, subs = parts[ring][3], parts[ring][4]
        with isolated_provenance():
            return name_substituted_benzene(mol, ring, oriented, subs, assembly_label=False)
    pick = choose(candidates, mol, name_of, _alphanumerical_name_key)
    return (DECIDED, pick) if pick is not None else (UNDECIDED, None)


def _amine_ring_key(mol, ring, amine_ns, principal_group):
    """``(positional key, ring prefixes, nitrogen groups, numbering, substituents)`` of one benzene ring: each ring atom
    bonded to an amine nitrogen of ``amine_ns`` is a suffix position, every other group on that nitrogen a prefix with
    the letter locant 'N' (``nitrogen groups``: ``(atoms, first atom)``, named by :func:`_nitrogen_group_prefixes` only
    where the positional key ties), the collector's groups on the other ring atoms prefixes with their numbers (``ring
    prefixes``: ``(alpha_sort_key, locant)``). None for a group off the numbering or a ring prefix without a name."""
    from .benzene import get_benzene_substituents, orient_benzene
    from ..assembly.naming_utils import alpha_sort_key
    subs = get_benzene_substituents(mol, ring, principal_group)
    on_ring = {a: nb.GetIdx() for a in ring for nb in mol.GetAtomWithIdx(a).GetNeighbors() if nb.GetIdx() in amine_ns}
    oriented = orient_benzene(mol, ring, subs, principal_group_positions=set(on_ring) or None)
    locant = {atom: i + 1 for i, atom in enumerate(oriented)}
    groups = []
    for a, n in on_ring.items():
        for x in mol.GetAtomWithIdx(n).GetNeighbors():
            if x.GetIdx() == a or x.GetAtomicNum() == 1:
                continue
            comp, stack = {x.GetIdx()}, [x.GetIdx()]
            while stack:                        # the nitrogen is acyclic: this side never reaches the ring again
                for nbr in mol.GetAtomWithIdx(stack.pop()).GetNeighbors():
                    j = nbr.GetIdx()
                    if j != n and j not in comp:
                        comp.add(j)
                        stack.append(j)
            groups.append((comp, x.GetIdx()))
    prefixes = []
    for atom, group in subs.items():
        if atom in on_ring:
            continue
        if atom not in locant:
            return None
        for sub in group:
            name = sub.get('name') or ''
            if sub.get('unnameable') or not name or name == 'unknown':
                return None
            prefixes.append((alpha_sort_key(name), (_NUMBER, locant[atom])))
    positional = (-len(on_ring), tuple(sorted(locant[a] for a in on_ring)), -(len(prefixes) + len(groups)),
                  tuple(sorted([loc for _, loc in prefixes] + [(_LETTER, 'N')] * len(groups))))
    return positional, prefixes, groups, oriented, subs


def _nitrogen_group_prefixes(mol, groups):
    """``[(alpha_sort_key, (letter, 'N'))]`` of the groups on the amine nitrogens of one ring, each named whole by the
    shared substituent namer (the other ring with its own groups: '(4-amino-3-chlorophenyl)'); None when one has no
    name."""
    from ..assembly.naming_utils import alpha_sort_key
    from ..assembly.substituent_naming import name_substituent_fragment
    out = []
    for comp, start in groups:
        try:
            name = name_substituent_fragment(mol, sorted(comp), start,
                                             [i for i in range(mol.GetNumAtoms()) if i not in comp])
        except Exception:  # noqa: BLE001 - no name: the citation order is undecided
            name = None
        if not name:
            return None
        out.append((alpha_sort_key(name), (_LETTER, 'N')))
    return out


def amine_joins_aromatic_rings(mol) -> bool:
    """An acyclic nitrogen bonded to two aromatic atoms (a diarylamine): the parent between those rings stays the choice
    made before these rules (:func:`legacy`, lead L-AMINETIE)."""
    return any(a.GetSymbol() == 'N' and not a.IsInRing() and sum(1 for nb in a.GetNeighbors() if nb.GetIsAromatic()) >= 2
               for a in mol.GetAtoms())


def keep_main(mol) -> bool:
    """True where the naming must stay as it was before these rules (a labelled molecule, or an amine nitrogen that joins
    two aromatic rings): :func:`legacy` keeps the old choice there, and the wider naming of aryl groups is off too, so
    the old choice sees the names it saw before."""
    return isotope_scope() or amine_joins_aromatic_rings(mol)


def carbon_linked(mol, ring) -> bool:
    """A ring atom has a non-ring carbon neighbour: the pre-filter the choice used before, kept where it stands
    (:func:`legacy`) only."""
    ring_set = set(ring)
    return any(nbr.GetIdx() not in ring_set and nbr.GetSymbol() == 'C'
               for a in ring for nbr in mol.GetAtomWithIdx(a).GetNeighbors())


def unnamed_rival(candidates, chosen) -> bool:
    """True when a ring that ties with ``chosen`` on the positional criteria (to) has a prefix without
    a name: the comparison it needs (or) cannot be made."""
    keys = dict(candidates)
    if any(key is None for key in keys.values()):
        return True
    mine = keys.get(tuple(chosen)) if chosen is not None else None
    if mine is None:
        best = min(key[0] for key in keys.values())
        return any(key[0] == best and key[1] is None for key in keys.values())
    return any(ring != tuple(chosen) and (key is None or (key[0] == mine[0] and (key[1] is None or mine[1] is None)))
               for ring, key in candidates)


UNNAMED_RIVAL = ("P-45.2", "a benzene ring that ties for the parent has no name to compare")


def suffix_path_parent(mol, rings, principal_group, principal_group_atoms, alnum_key) -> Tuple[Optional[tuple], bool]:
    """``(parent ring or None, unnamed rival)`` among the benzene ``rings`` of a molecule whose principal characteristic
    group (a suffix) sits on two or more of them: the rings that tie on are compared by :func:`choose`.
    ``unnamed rival`` (:func:`unnamed_rival`) tells the caller that the name built on its own choice is no certified
    PIN."""
    from .benzene import get_benzene_substituents, name_substituted_benzene, orient_benzene, principal_group_ring_atoms
    from .parent_selection import is_principal_group_on_ring
    from ..metrics.provenance import isolated_provenance

    def pg_count(ring):
        return sum(1 for m in principal_group_atoms or ()
                   if is_principal_group_on_ring(mol, set(ring), [m], principal_group))
    if isotope_scope():
        return None, False
    if (principal_group or '').endswith('amine') and amine_joins_aromatic_rings(mol):
        verdict, ring = amine_tie(mol, principal_group)
        return (ring, False) if verdict == DECIDED else (None, verdict == ASSEMBLY)
    counts = {tuple(r): pg_count(r) for r in rings}
    most = max(counts.values()) if counts else 0
    tied = [r for r in counts if counts[r] == most]
    if len(tied) < 2:
        return (tied[0] if tied else None), False
    from .ring_assembly_screen import ring_is_in_biphenyl_assembly
    # a tied ring in a ring assembly: the assembly is the senior parent, so no single ring's name is the PIN (a label
    # only; the choice among the single rings stands)
    assembly = any(ring_is_in_biphenyl_assembly(mol, r) for r in tied)
    built, candidates = {}, []
    for ring in tied:
        subs = get_benzene_substituents(mol, ring, principal_group)
        positions = principal_group_ring_atoms(mol, ring, subs, principal_group=principal_group)
        oriented = orient_benzene(mol, ring, subs, principal_group_positions=positions or None)
        built[ring] = (oriented, subs)
        candidates.append((ring, ring_rule_key(oriented, subs, positions, mol, principal_group_atoms)))

    def name_of(ring):
        oriented, subs = built[ring]
        with isolated_provenance():           # a candidate's records never reach the name that ships
            return name_substituted_benzene(mol, ring, oriented, subs, assembly_label=False)
    pick = choose(candidates, mol, name_of, alnum_key)
    return pick, assembly or (pick is None and unnamed_rival(candidates, None))


def prefer(mol, scored, built, principal_group, alnum_key):
    """``(ring, name)`` of the benzene parent among the candidates of ``benzene._preferred_benzene_parent_ring``:
    ``scored`` the named ``(ring, name)`` pairs, ``built`` ``(ring, (numbering, substituents, suffix positions))`` for
    every candidate. The criteria decide (:func:`choose`); undecided, the earliest name, as before. The name is labelled
    below the PIN when the preferred ring has no name (another ring is shipped) or a tied ring has none (no comparison)."""
    group_atoms = None
    if principal_group is not None:
        # the atoms of the principal group, so the substituents on it count as prefixes ('N-(4-chlorophenyl)')
        from ..perception.functional_groups import detect_functional_groups
        from .seniority import get_principal_group
        group_atoms = get_principal_group(mol, detect_functional_groups(mol))[1]
    from ..metrics.provenance import record_non_pin_label
    joined = (principal_group or '').endswith('amine') and amine_joins_aromatic_rings(mol) and not isotope_scope()
    verdict, decided = amine_tie(mol, principal_group) if joined else (None, None)
    if legacy(mol, principal_group):
        chosen = min(scored, key=lambda rn: alnum_key(rn[1]))
        if verdict == ASSEMBLY:
            record_non_pin_label(chosen[1], rule=ASSEMBLY_RIVAL[0], detail=ASSEMBLY_RIVAL[1])
        return chosen
    names = {tuple(r): nm for r, nm in scored}
    if verdict == DECIDED:
        keys, pick = None, decided
    else:
        keys = [(ring, ring_rule_key(o, subs, pos, mol, group_atoms)) for ring, (o, subs, pos) in built]
        pick = choose(keys, mol, names.get, alnum_key)
    chosen = (pick, names[pick]) if pick in names else min(scored, key=lambda rn: alnum_key(rn[1]))
    if (pick is not None and pick not in names) or (pick is None and unnamed_rival(keys, chosen[0])):
        # the preferred ring has no name (another ring's name ships) or a tied ring has none (no comparison)
        record_non_pin_label(chosen[1], rule=UNNAMED_RIVAL[0], detail=UNNAMED_RIVAL[1])
    elif principal_group is None and _assembly_in(mol):
        record_non_pin_label(chosen[1], rule=ASSEMBLY_RIVAL[0], detail=ASSEMBLY_RIVAL[1])
    return chosen


def _assembly_in(mol) -> bool:
    """A benzene ring of ``mol`` is in a ring assembly: with no principal group every ring ties on and the
    assembly, which has more rings, is the senior parent."""
    from .benzene import is_benzene_ring
    from .ring_assembly_screen import ring_is_in_biphenyl_assembly
    return any(ring_is_in_biphenyl_assembly(mol, r) for r in mol.GetRingInfo().AtomRings() if is_benzene_ring(mol, r))


def labelled(features, name):
    """``name``, the composer's benzene name; recorded below the PIN when ``classify_parts`` found a tied benzene ring it
    could not name (``suffix_path_parent``)."""
    if name and getattr(features, 'benzene_parent_unnamed_rival', False):
        from ..metrics.provenance import record_non_pin_label
        record_non_pin_label(name, rule=UNNAMED_RIVAL[0], detail=UNNAMED_RIVAL[1])
    return name


def aralkyl_chalcogen_prefix(mol, sub_atoms, e_idx: int, c_idx: int, ring_atoms: set) -> Optional[dict]:
    """'{R}oxy' / '{R}sulfanyl' / '{R}selanyl' / '{R}tellanyl' for an aryl or aralkyl R of the chalcogen ``e_idx`` on a benzene ring (a decorated ring:
    '(4-chlorophenyl)methoxy', '{[(4-chlorophenyl)methyl]sulfanyl}'): every ring atom of R in one benzene ring, no C=O
    (``ring_nitrogen_yl._benzene_rings_without_carbonyl``). R is named whole by the shared substituent namer
    (the Blue Book; method (1)). Two benzene rings that tie for the parent are
    compared by their names (``benzene_parent_choice``), so the ring that carries this group must be nameable. None
    when R is not such a group or has no name."""
    from .ring_nitrogen_yl import _benzene_rings_without_carbonyl
    if keep_main(mol):
        return None
    r_side, blocked, element = [a for a in sub_atoms if a != e_idx], set(ring_atoms) | {e_idx}, \
        mol.GetAtomWithIdx(e_idx).GetSymbol()
    if not r_side or not any(mol.GetAtomWithIdx(a).IsInRing() for a in r_side):
        return None
    if not _benzene_rings_without_carbonyl(mol, r_side):
        return None
    from ..assembly.substituent_naming import name_substituent_fragment
    try:
        r_name = name_substituent_fragment(mol, r_side, c_idx, list(blocked))
    except Exception:  # noqa: BLE001 - no name: no claim
        return None
    if not r_name or ' ' in r_name or not r_name.endswith('yl'):
        return None
    if element == 'O':
        from ..assembly.naming_utils import apply_enclosing_marks
        from ..assembly.substituent_enumerator import alkoxy_prefix_from_substituent
        r_oxy = alkoxy_prefix_from_substituent(r_name)
        return {'name': apply_enclosing_marks(r_oxy, -1), 'atoms': sub_atoms, 'is_complex': True} if r_oxy else None
    linker = {'S': 'sulfanyl', 'Se': 'selanyl', 'Te': 'tellanyl'}.get(element)
    if linker is None:
        return None
    from ..assembly.naming_utils import enclose_if_compound
    return {'name': f'{enclose_if_compound(r_name)}{linker}', 'atoms': sub_atoms, 'is_complex': True}
