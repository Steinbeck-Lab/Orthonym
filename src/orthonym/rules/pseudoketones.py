"""Pseudoketone routing for acyl-on-ring-nitrogen "hidden amides" (DD1 Fix 3,
Blue Book / /).

An acyl group on a *ring-system* nitrogen (or any skeletal heteroatom that is not
an acyclic amine N) is NOT named as an amide: the ring N is a skeletal atom of a
ring parent hydride, so the C=O carbon becomes the principal group as a KETONE
(pseudoketone) and the ring fragment is cited as an N-yl substituent on the
carbonyl carbon::

    CC(=O)N1CCCCC1 -> 1-(piperidin-1-yl)ethan-1-one
    CCC(=O)N1CCCCC1  -> 1-(piperidin-1-yl)propan-1-one
    CC(=S)N1CCCC1 -> 1-(pyrrolidin-1-yl)ethane-1-thione

A formyl group (-CHO, -CHS) on the ring heteroatom is an aldehyde group, not a ketone: the name
is the ring parent hydride with the suffix 'carbaldehyde', 'carbothialdehyde' ...::

    O=CN1CCCC1       -> pyrrolidine-1-carbaldehyde

Detection is on the original graph: the amide N must be a RING member and the
carbonyl carbon must be EXOCYCLIC to that ring (so a lactam, whose C=O is itself
in the ring, is excluded and stays a cyclic amide/one). An ordinary acyclic
amide (acetamide, N,N-dimethylacetamide, benzamide) has a non-ring amide N and is
never a pseudoketone.

Scope (returns ``None`` to fall through otherwise — never a wrong name): a single
amide group whose acyl side is a clean carbon chain (no further substituents /
heteroatoms / unsaturation on the acyl carbons). The ring fragment is named via
the existing ring-substituent namer, so substituents ON the ring are handled.
"""
from __future__ import annotations

from typing import Any, Optional, Tuple

from ..assembly.naming_utils import apply_vowel_elision
from ..data.chain_names import get_chain_prefix
from ..data.multipliers import multiplier_table
from ..perception.chains import find_longest_carbon_chain
from ..perception.molcache import atoms_of  # audit 2026-09-03 (S2): per-call atom/bond tuples
from .ring_substituents import name_ring_system_substituent

# Amide-family principal groups that can be a hidden amide (the N is bonded to
# the acyl C). A primary amide N (2 H) cannot be a ring member, so only the
# secondary/tertiary and chalcogen variants ever qualify, but we accept the whole
# family and let the ring-membership test decide.
_AMIDE_FGS = (
    "primary_amide", "secondary_amide", "tertiary_amide",
    "thioamide", "selenoamide", "telluroamide",
)

# carbonyl chalcogen symbol -> ketone (pseudoketone) suffix per /.
_CHALCOGEN_KETONE_SUFFIX = {"O": "one", "S": "thione", "Se": "selone", "Te": "tellone"}
_CHALCOGENS = ("O", "S", "Se", "Te")

# carbonyl chalcogen symbol -> suffix of the -CHX group on a ring.
_CHALCOGEN_CARBALDEHYDE_SUFFIX = {
    "O": "carbaldehyde", "S": "carbothialdehyde", "Se": "carboselenaldehyde",
    "Te": "carbotelluraldehyde",
}


def _ring_system_atoms(mol, seed_idx: int) -> Tuple[int, ...]:
    """All atoms of the fused ring system reachable from ``seed_idx`` via ring
    bonds (a single ring for piperidine/pyrrolidine/morpholine)."""
    ri = mol.GetRingInfo()
    rings = [set(r) for r in ri.AtomRings()]
    system = set()
    frontier = [r for r in rings if seed_idx in r]
    seen_rings = []
    while frontier:
        r = frontier.pop()
        if r in seen_rings:
            continue
        seen_rings.append(r)
        system |= r
        for other in rings:
            if other not in seen_rings and (other & system):
                frontier.append(other)
    return tuple(sorted(system))


def is_hidden_amide(mol, amide_match) -> Optional[Tuple[int, int, str]]:
    """Return ``(carbonyl_C_idx, ring_N_idx, chalcogen_symbol)`` if ``amide_match``
    is an acyl-on-ring-N hidden amide, else ``None``.

    Criteria: the amide N is a ring member; the carbonyl carbon is bonded to that
    N and double-bonded to a chalcogen (O/S/Se/Te) and is itself NOT in a ring
    (exocyclic acyl — excludes lactams)."""
    n_idx = None
    for idx in amide_match:
        atom = mol.GetAtomWithIdx(idx)
        if atom.GetSymbol() == "N":
            n_idx = idx
            break
    if n_idx is None:
        return None
    n_atom = mol.GetAtomWithIdx(n_idx)
    if not n_atom.IsInRing():
        return None

    # carbonyl carbon = a carbon neighbour of N that is double-bonded to a chalcogen
    from rdkit import Chem

    for nbr in n_atom.GetNeighbors():
        if nbr.GetSymbol() != "C":
            continue
        c_idx = nbr.GetIdx()
        chalcogen = None
        for cn in nbr.GetNeighbors():
            if cn.GetSymbol() in _CHALCOGENS:
                bond = mol.GetBondBetweenAtoms(c_idx, cn.GetIdx())
                if bond and bond.GetBondType() == Chem.BondType.DOUBLE:
                    chalcogen = cn.GetSymbol()
                    break
        if chalcogen is None:
            continue
        if mol.GetAtomWithIdx(c_idx).IsInRing():
            return None  # lactam: carbonyl C in the ring -> not a pseudoketone
        return (c_idx, n_idx, chalcogen)
    return None


def _ring_n_ketone(mol, match) -> Optional[tuple]:
    """``(carbonyl carbon, ring nitrogen, chalcogen)`` of a ketone-class match ``(Cα, C, =X, N)`` whose fourth atom is a
    ring nitrogen (``perception.hidden_amides``), else None."""
    if len(match) != 4:
        return None
    _alpha, carbon, chalcogen, nitrogen = match
    n_atom = mol.GetAtomWithIdx(nitrogen)
    if n_atom.GetSymbol() != "N" or not n_atom.IsInRing() or mol.GetAtomWithIdx(carbon).IsInRing():
        return None
    return (carbon, nitrogen, mol.GetAtomWithIdx(chalcogen).GetSymbol())


def _ring_aldehyde_name(mol, ring_atoms, ring_n: int, chalcogen: str) -> Optional[str]:
    """The name of a -CHX group on the heteroatom ``ring_n`` of a single ring that carries
    nothing else, as the ring parent hydride with the suffix of the group: 'pyrrolidine-1-
    carbaldehyde', 'aziridine-1-carbothialdehyde' (the Blue Book
    Table 6.4). The parent and the locant are those of ``monocycle_form``, the numbering
    of with the free valence on ``ring_n``. ``None`` for a ring system that is not a
    heteromonocycle, or whose free valence sits on a hydro-prefix atom."""
    suffix = _CHALCOGEN_CARBALDEHYDE_SUFFIX.get(chalcogen)
    if suffix is None:
        return None
    from .monocycle_forms import monocycle_form
    form = monocycle_form(mol, ring_atoms, ring_n)
    if form is None or form.kind != "heteromonocycle":
        return None
    loc = form.numbering.get(ring_n)
    if loc is None or loc == form.fv_hydro_locant:
        return None
    return f"{form.parent}-{loc}-{suffix}"


def name_pseudoketone(features: Any, style: str = "pin") -> Optional[str]:
    """Name an acyl-on-ring-N hidden amide as a pseudoketone, or ``None`` to fall
    through when the structure is outside the clean-acyl-chain class."""
    mol = features.mol
    pg = features.principal_group
    matches = features.principal_group_atoms
    if not matches or len(matches) != 1:
        return None  # several groups -> not the simple pseudoketone case
    if pg in ("ketone", "thioketone"):
        parsed = _ring_n_ketone(mol, matches[0])    # perception reads the hidden amide as a ketone (hidden_amides)
    elif pg in _AMIDE_FGS:
        parsed = is_hidden_amide(mol, matches[0])
    else:
        return None
    if parsed is None:
        return None
    carbonyl_c, ring_n, chalcogen = parsed
    ketone_suffix = _CHALCOGEN_KETONE_SUFFIX.get(chalcogen)
    if ketone_suffix is None or _senior_to_the_pseudoketone(features, carbonyl_c):
        return None

    ring_atoms = _ring_system_atoms(mol, ring_n)
    if not ring_atoms:
        return None

    # The N-side fragment = the whole connected component on the nitrogen side
    # after cutting the N->carbonyl bond (ring system + any substituents on it).
    from collections import deque

    frag_seen = {carbonyl_c}
    frag = []
    queue = deque([ring_n])
    while queue:
        a = queue.popleft()
        if a in frag_seen:
            continue
        frag_seen.add(a)
        frag.append(a)
        for nb in mol.GetAtomWithIdx(a).GetNeighbors():
            if nb.GetIdx() not in frag_seen:
                queue.append(nb.GetIdx())

    # Deterministic constitutional safety guard (no external tool): only emit when
    # the N-side fragment is the BARE ring system (no exocyclic substituents on the
    # ring). For an unsubstituted ring, name_ring_system_substituent reliably yields
    # a constitutionally-correct N-yl name (piperidin-1-yl / pyrrolidin-1-yl /
    # morpholin-4-yl). On a SUBSTITUTED symmetric ring it can drop the attachment
    # locant (e.g. '1-methylpiperazinyl', which denotes a DIFFERENT molecule), so a
    # decorated ring falls through to the legacy path rather than risk a wrong name.
    # (Substituted-ring pseudoketones are a follow-on, gated on the ring-substituent
    # namer gaining correct attachment numbering for symmetric N-heterocycles.)
    if set(frag) != set(ring_atoms):
        # a decorated ring is named by the substituent namer, which cites its attachment locant
        # ('4-phenylpiperazin-1-yl'); the name is read back before it ships
        from ..assembly.substituent_enumerator import name_substituent
        ringyl = name_substituent(mol, sorted(frag), ring_n)
        if not ringyl or " " in ringyl or ringyl == "substituent":
            return None
    else:
        ringyl = None
    methanone = _ring_acyl_methanone(mol, carbonyl_c, ring_n, set(frag), chalcogen, ringyl)
    if methanone is not None:
        return methanone

    # Acyl parent chain: longest carbon chain that excludes the entire N-side
    # fragment (ring + its substituents); the carbonyl carbon (the ketone, locant
    # 1) must be one terminus of it.
    frag_set = set(frag)
    acyl_chain = find_longest_carbon_chain(mol, exclude_atoms=frag_set)
    if not acyl_chain or carbonyl_c not in acyl_chain:
        return None
    if acyl_chain[0] != carbonyl_c and acyl_chain[-1] != carbonyl_c:
        return None  # carbonyl C must be a chain terminus to be position 1
    chain = acyl_chain if acyl_chain[0] == carbonyl_c else list(reversed(acyl_chain))
    chain_set = set(chain)

    # Clean-acyl guard: the only non-chain heavy neighbours allowed are the
    # carbonyl chalcogen and the ring N (both on the carbonyl carbon). Any other
    # substituent / heteroatom on an acyl carbon -> fall through (not our scope).
    for i, c in enumerate(chain):
        catom = mol.GetAtomWithIdx(c)
        if catom.IsInRing() or (i and mol.GetBondBetweenAtoms(chain[i - 1], c).GetBondTypeAsDouble() != 1.0):
            return None     # a ring carbon or a multiple bond in the acyl chain: the chain namers spell it
        for nbr in catom.GetNeighbors():
            ni = nbr.GetIdx()
            if ni in chain_set:
                continue
            if nbr.GetSymbol() == "H":
                continue
            if c == carbonyl_c and (ni == ring_n or nbr.GetSymbol() in _CHALCOGENS):
                continue
            return None

    if ringyl is None:
        ringyl = name_ring_system_substituent(mol, frag, ring_n)
    if not ringyl or " " in ringyl:
        return None

    length = len(chain)
    base = f"{get_chain_prefix(length)}ane"  # 'methane', 'ethane', 'propane', ...
    joined = apply_vowel_elision(base, ketone_suffix)  # 'methanone' / 'ethanethione'
    if length == 1:
        # The carbonyl carbon carries a hydrogen: the group is -CHO (-CHS, ...) on a ring
        # heteroatom, an aldehyde group and not a ketone. "Names based on
        # suffixes" (the Blue Book): "The suffix 'carbaldehyde' is used when the -CHO
        # group is attached to a carbon atom of a ring or ring system, or to a heteroatom";
        # the chalcogen analogues take the suffixes of.
        aldehyde = _ring_aldehyde_name(mol, ring_atoms, ring_n, chalcogen)
        if aldehyde is not None:
            return aldehyde
        # No book parent for this ring system here: the methanone name is valid and is
        # kept for the wider tiers, recorded as not the preferred name.
        from ..metrics.provenance import record_non_pin_label
        name = f"({ringyl}){joined}"
        record_non_pin_label(name, rule="P-66.6.1.1.3",
                             detail="a -CHO group on a ring heteroatom is named as a carbaldehyde")
        return name
    stem_part = joined[: len(joined) - len(ketone_suffix)]  # 'ethan' / 'ethane'
    parent = f"{stem_part}-1-{ketone_suffix}"  # 'ethan-1-one' / 'ethane-1-thione'

    from ..assembly.naming_utils import apply_enclosing_marks
    return f"1-{apply_enclosing_marks(ringyl, -1)}{parent}"   # nesting: '1-[(2R)-2-methylpyrrolidin-1-yl]...'



def _senior_to_the_pseudoketone(features: Any, carbonyl_c: int) -> bool:
    """True when the molecule has a group senior to a ketone, or a second ketone, other than this hidden amide: the pseudoketone is a
    ketone, so a nitrile or an aldehyde is the principal group and the acyl group on the ring
    nitrogen its prefix ('4-(piperidine-1-carbonyl)benzonitrile'),."""
    from .seniority import seniority_index
    mol = features.mol
    for match in mol.GetSubstructMatches(_ACYL_N):
        if match[1] != carbonyl_c:
            return True         # a second acylated nitrogen (an amide, urea, carbamate or a second hidden amide)
    try:
        ketone = seniority_index('ketone')
    except ValueError:
        return True
    for name, found in (getattr(features, 'functional_groups', None) or {}).items():
        if not [m for m in (found or ()) if carbonyl_c not in m]:
            continue        # only this hidden amide's own match (a second amide of the same kind still counts)
        if name in _PREFIX_ONLY_GROUPS:
            continue
        try:
            if seniority_index(name) <= ketone:
                return True     # a second ketone: the ring or chain parent of decides ('1-acetylpiperidin-4-one')
        except ValueError:
            return True         # a class the order does not hold (a carbamate, a urea, an ion): not decided here
    return False


#: an acylated nitrogen N-C(=O|S|Se|Te)
from rdkit import Chem as _Chem  # noqa: E402
_ACYL_N = _Chem.MolFromSmarts("[#7]-[#6]=[O,S,Se,Te]")

#: groups cited only as prefixes (/), never a principal group beside a ketone
_PREFIX_ONLY_GROUPS = frozenset({
    'B', 'Br', 'C', 'Cl', 'F', 'I', 'N', 'O', 'P', 'S', 'bromo', 'chloro', 'fluoro', 'iodo', 'alkene', 'alkyne',
    'ether', 'aromatic_ether', 'vinyl_ether', 'nitro', 'nitroso', 'isocyanate', 'isothiocyanate',
    'n_oxide_aliphatic', 'n_oxide_aromatic', 'n_oxide_imine'})


def _ring_acyl_methanone(mol, carbonyl_c: int, ring_n: int, n_side: set, chalcogen: str, ringyl) -> Optional[str]:
    """The pseudoketone of a ring acyl group on a ring nitrogen, '{R}({ring-N-yl})methanone': "'Hidden'
    amides" (the Blue Book) "An N-acyl group attached to a nitrogen atom of a heterocyclic system is now
    preferably named as a pseudoketone ", the methanone carrying both groups as a mononuclear
    parent ('phenyl(tetrasulfanyl)methanone (PIN)'). Only when the carbonyl carbon's
    other neighbour is a ring atom: a chain acyl keeps its chain ('1-(piperidin-1-yl)ethan-1-one (PIN)'), a
    substituted one too. None otherwise or when a part has no name."""
    from ..assembly.prefix_marks import mononuclear_substituent_block
    from ..assembly.substituent_enumerator import name_substituent
    catom = mol.GetAtomWithIdx(carbonyl_c)
    others = [nb for nb in catom.GetNeighbors() if nb.GetIdx() != ring_n and nb.GetSymbol() not in _CHALCOGENS]
    if len(others) != 1 or not others[0].IsInRing() or others[0].GetIdx() in n_side:
        return None
    r_start = others[0].GetIdx()
    r_side, stack = set(), [r_start]
    while stack:
        x = stack.pop()
        if x in r_side or x == carbonyl_c:
            continue
        r_side.add(x)
        stack.extend(nb.GetIdx() for nb in mol.GetAtomWithIdx(x).GetNeighbors())
    if r_side & n_side:
        return None                      # the acyl and the ring nitrogen are one ring system: a lactam, not this name
    r_name = name_substituent(mol, sorted(r_side), r_start)
    if ringyl is None:
        ringyl = name_ring_system_substituent(mol, sorted(n_side), ring_n)
    if not r_name or not ringyl or r_name == "substituent" or " " in r_name + ringyl:
        return None
    suffix = _CHALCOGEN_KETONE_SUFFIX.get(chalcogen)
    block = mononuclear_substituent_block([r_name, ringyl])
    return f"{block}{apply_vowel_elision('methane', suffix)}" if block and suffix else None


__all__ = ["is_hidden_amide", "name_pseudoketone"]


# Hub elements of an acyl pseudoketone: Group 14 and 15 (named with the prefix of their
# hydride) and the Group 16 elements below oxygen.
_HUBS = frozenset({'Si', 'Ge', 'P', 'As'})
_CHALCOGEN_HUBS = frozenset({'S', 'Se', 'Te'})


def _acyl_hub_parts(mol, carbon: Optional[int] = None, hubs: Optional[frozenset] = None):
    """The acyl group of ``mol`` that sits on an acyclic hub atom, as
    ``(carbonyl carbon, hub, hub fragment, acyl chain)``, or None. ``carbon`` reads only that carbonyl carbon,
    ``hubs`` widens the hub elements (the oxygen end of a diacyl chalcogen chain).

    Fail-closed graph classifier (mirrors name_pseudoketone): one neutral fragment with
    exactly one non-ring carbonyl C whose heavy neighbours are {terminal =O, one chain C, one
    acyclic hub in Si/Ge/P/As/S/Se/Te}; the acyl chain is a clean unbranched all-C chain with
    no ring atom in it (the acyl group of a ring is not this class). The hub fragment is the
    hub and everything on its far side of the carbonyl carbon."""
    from rdkit import Chem
    if mol is None:
        return None
    if len(Chem.GetMolFrags(mol)) != 1:
        return None
    for atom in atoms_of(mol):
        if atom.GetFormalCharge() != 0 or atom.GetNumRadicalElectrons() != 0:
            return None
    all_hubs = hubs or (_HUBS | _CHALCOGEN_HUBS)

    carbonyls = []
    for atom in atoms_of(mol):
        if atom.GetSymbol() != 'C' or atom.IsInRing() or (carbon is not None and atom.GetIdx() != carbon):
            continue
        oxo = hub = chain_c = None
        extra = False
        for b in atom.GetBonds():
            other = b.GetOtherAtom(atom)
            if (other.GetSymbol() == 'O' and other.GetDegree() == 1
                    and b.GetBondType() == Chem.BondType.DOUBLE):
                oxo = other
            elif (other.GetSymbol() in all_hubs
                    and b.GetBondType() == Chem.BondType.SINGLE
                    and not other.GetIsAromatic() and not other.IsInRing()):
                hub = other
            elif (other.GetSymbol() == 'C'
                    and b.GetBondType() == Chem.BondType.SINGLE):
                chain_c = other
            else:
                extra = True
        if oxo is not None and hub is not None and chain_c is not None \
                and not extra and atom.GetTotalNumHs() == 0:
            carbonyls.append((atom, oxo, hub, chain_c))
    if len(carbonyls) != 1:
        return None
    catom, oxo, hub, chain_c = carbonyls[0]

    # Hub fragment: the hub + everything on its far side.
    from collections import deque
    hub_frag = []
    seen = {catom.GetIdx()}
    queue = deque([hub.GetIdx()])
    while queue:
        a = queue.popleft()
        if a in seen:
            continue
        seen.add(a)
        hub_frag.append(a)
        for nb in mol.GetAtomWithIdx(a).GetNeighbors():
            if nb.GetIdx() not in seen:
                queue.append(nb.GetIdx())

    # Acyl chain: longest all-C chain excluding the hub side; carbonyl C at
    # a terminus; clean (no other substituents/heteroatoms).
    chain = find_longest_carbon_chain(mol, exclude_atoms=set(hub_frag))
    if not chain or catom.GetIdx() not in chain:
        return None
    if chain[0] != catom.GetIdx() and chain[-1] != catom.GetIdx():
        return None
    # A ring is never an acyclic chain. The longest path runs through ring atoms (benzoyl gives
    # a chain of seven carbons, cyclopropanecarbonyl one of four), and the acyl group of a ring
    # is named from the ring: Acyl groups derived from systematically named
    # carboxylic acids (the Blue Book, example), 'cyclohexanecarbonyl'.
    ring_info = mol.GetRingInfo()
    if any(ring_info.NumAtomRings(c) for c in chain):
        return None
    if chain[0] != catom.GetIdx():
        chain = list(reversed(chain))
    chain_set = set(chain)
    for c in chain:
        for nbr in mol.GetAtomWithIdx(c).GetNeighbors():
            ni = nbr.GetIdx()
            if ni in chain_set:
                continue
            if c == catom.GetIdx() and ni in (oxo.GetIdx(), hub.GetIdx()):
                continue
            return None
    return catom, hub, hub_frag, chain


def _acyl_carbon(atom) -> bool:
    """True when ``atom`` is a carbon with a double bond to a Group 16 atom (an acyl carbon)."""
    from rdkit import Chem
    return atom.GetSymbol() == 'C' and any(
        b.GetBondType() == Chem.BondType.DOUBLE
        and b.GetOtherAtom(atom).GetSymbol() in ('O', 'S', 'Se', 'Te')
        for b in atom.GetBonds())


def _peroxy_pseudoester(catom, hub) -> bool:
    """The class of the pseudoester example of Pseudoesters (the Blue Book,
    example): an acyl group on S, Se or Te whose other bond goes to a peroxy chain
    -O-O-R' that ends in an organyl carbon, R-CO-E-O-O-R' with R' not an acyl group.

    Its diacyl analogue (R' acyl) is and a chalcogen chain that does not start
    with a peroxy group is; the book spells both with the locant in front of the
    marks."""
    others = [nb for nb in hub.GetNeighbors()
              if nb.GetIdx() != catom.GetIdx() and nb.GetAtomicNum() > 1]
    if len(others) != 1 or others[0].GetSymbol() != 'O':
        return False
    o_far = [nb for nb in others[0].GetNeighbors() if nb.GetIdx() != hub.GetIdx()
             and nb.GetAtomicNum() > 1]
    if len(o_far) != 1 or o_far[0].GetSymbol() != 'O':
        return False
    r_end = [nb for nb in o_far[0].GetNeighbors() if nb.GetIdx() != others[0].GetIdx()
             and nb.GetAtomicNum() > 1]
    return len(r_end) == 1 and r_end[0].GetSymbol() == 'C' and not _acyl_carbon(r_end[0])


def _group16_pseudoketone_name(mol, catom, hub, hub_frag, chain) -> Optional[str]:
    """Group-16 (chalcogen) hub: acyl-hetero pseudoketone. The
    hub's non-acyl neighbour must be a HETEROATOM (a compound substituent such
    as the -OO-CH3 peroxy chain); a PLAIN-CARBON non-acyl neighbour makes this
    an ordinary thioester (R-CO-S-C, senior) which must NOT be swallowed here —
    decline so the cascade reaches the thioester handler. A bare -SH / -SeH
    (thioic S-acid) has no heteroatom substituent and also declines."""
    non_acyl = [nb for nb in hub.GetNeighbors() if nb.GetIdx() != catom.GetIdx()]
    if any(nb.GetAtomicNum() == 6 for nb in non_acyl):
        return None  # thioester (plain carbon on the chalcogen) -> decline
    if not any(nb.GetAtomicNum() not in (1, 6) for nb in non_acyl):
        return None  # no compound-heteroatom substituent -> not this class
    from ..assembly.substituent_enumerator import name_substituent
    hubyl = name_substituent(mol, sorted(hub_frag), hub.GetIdx())
    if not hubyl or 'substituent' in hubyl:
        return None  # unnameable hub substituent (or its placeholder word) -> fail closed
    base_name = f"{get_chain_prefix(len(chain))}an"
    from ..assembly.naming_utils import _is_fully_enclosed, apply_enclosing_marks
    if _peroxy_pseudoester(catom, hub):
        # Pseudoesters (the Blue Book, "When 'E' is an element belonging to
        # Group 16, the pseudoester is named as a pseudoketone") prints its example with the locant
        # inside the marks of the prefix: '[1-(methylperoxy)sulfanyl]butan-1-one (PIN)'.
        # OPSIN reads that spelling as ambiguous, so the validity gate licenses this class
        # (validation.opsin_ambiguity.licensed_ambiguity).
        return f"{apply_enclosing_marks('1-' + hubyl, -1)}{base_name}-1-one"
    # The hub substituent is a prefix of the ketone, cited with the locant of the carbonyl
    # carbon in front of its enclosing marks: (the Blue Book) '1-{[(methylsulfanyl)
    # oxy]selanyl}propan-1-one (PIN)', '1-[(acetylperoxy)sulfanyl]ethan-1-one
    # (PIN)', '1-[(dimethylamino)oxy]ethan-1-one (PIN)' and
    # '1-(methoxydisulfanyl)ethan-1-one (PIN)'. The marks of the prefix follow
    # the nesting order of, so a prefix that has marks of its own takes the next
    # level. Citation of locants: the locant stands in front of the marks, and
    # OPSIN reads the name once.
    marked = hubyl if _is_fully_enclosed(hubyl) else apply_enclosing_marks(hubyl, -1)
    return f"1-{marked}{base_name}-1-one"


def pseudoester_book_name(mol) -> Optional[str]:
    """The name of ``mol`` when it belongs to the class of the pseudoester example of
    (:func:`_peroxy_pseudoester`), as the Blue Book prints it, else None. The class predicate of
    the validity gate's licence (``validation.opsin_ambiguity.licensed_ambiguity``)."""
    parts = _acyl_hub_parts(mol)
    if parts is None:
        return None
    catom, hub, hub_frag, chain = parts
    if hub.GetSymbol() not in _CHALCOGEN_HUBS or not _peroxy_pseudoester(catom, hub):
        return None
    return _group16_pseudoketone_name(mol, catom, hub, hub_frag, chain)


def _below_pin_if_other_acyl_is_longer(mol, name: Optional[str], catom, chain_length: int) -> Optional[str]:
    """``name`` of a diacyl chalcogen chain, recorded as not the PIN when its parent is not the senior acyl chain.

    Diacyl derivatives of trioxidane and chalcogen analogues (the Blue Book): the compound is
    "named substitutively as a pseudoketone", and each acyl group is a candidate parent: the parent is the senior
    chain (SENIORITY OF ACYCLIC CHAINS (THE PRINCIPAL CHAIN), "(b) has the greater number of
    skeletal atoms"), so 'CH3-CH2-CO-OO-S-CO-CH3' is '1-[(acetylsulfanyl)peroxy]propan-1-one (PIN)' (
    under) and not the name on the acetyl group, whose hub (the sulfur) is the only one this producer
    names. Where the two chains are equally long the book decides by alphanumerical order, which the
    name built keeps."""
    if not name:
        return name
    for other in atoms_of(mol):
        if other.GetIdx() == catom.GetIdx() or not _acyl_carbon(other) or other.IsInRing():
            continue
        # the acyl carbon of the other end: the carbons that hang on it, counted as its chain
        seen = {other.GetIdx()}
        stack = [other.GetIdx()]
        while stack:
            for nb in mol.GetAtomWithIdx(stack.pop()).GetNeighbors():
                if nb.GetSymbol() == 'C' and nb.GetIdx() not in seen:
                    seen.add(nb.GetIdx())
                    stack.append(nb.GetIdx())
        if len(seen) > chain_length:
            from ..metrics.provenance import record_non_pin_label
            record_non_pin_label(name, rule="P-44.3", detail="the parent of a diacyl chalcogen chain is its longer acyl chain")
    return name


def _longer_acyl_on_the_oxygen_end(mol, catom, hub, chain_length: int):
    """The parts of the acyl group at the far end of the chalcogen chain from ``hub`` when it is bonded to an oxygen
    and its carbon chain is longer: (the Blue Book) names a diacyl chalcogen chain as a pseudoketone
    on the senior acyl chain (the greater number of skeletal atoms), 'CH3-CH2-CO-OO-S-CO-CH3
    1-[(acetylsulfanyl)peroxy]propan-1-one (PIN)'. Else None."""
    prev, cur, prev_symbol = catom.GetIdx(), hub, None
    for _ in range(8):
        nxt = [nb for nb in cur.GetNeighbors() if nb.GetIdx() != prev and nb.GetAtomicNum() > 1]
        if len(nxt) != 1:
            return None
        if nxt[0].GetSymbol() == 'C':
            if cur.GetSymbol() != 'O' or prev_symbol != 'O' or not _acyl_carbon(nxt[0]):
                return None                   # the acyl oxygen starts a peroxy group ('[(acetylsulfanyl)peroxy]')
            parts = _acyl_hub_parts(mol, carbon=nxt[0].GetIdx(), hubs=frozenset({'O'}))
            return parts if parts is not None and len(parts[3]) > chain_length else None
        if nxt[0].GetSymbol() not in ('O', 'S', 'Se', 'Te'):
            return None
        prev_symbol = cur.GetSymbol()
        prev, cur = cur.GetIdx(), nxt[0]
    return None


def name_acyl_hetero_pseudoketone(mol) -> Optional[str]:
    """/ acyl on Si/Ge/P/As (Wave-2 completion C):
    CC(=O)[SiH3] -> 1-silylethan-1-one, [PH2]C(=O)CCC -> 1-phosphanylbutan-1-one
    (both BB verbatim). The ketone SMARTS requires C on both flanks, so these
    molecules previously perceived NO functional group and died unnamed.

    Fail-closed graph classifier (mirrors name_pseudoketone): exactly one
    non-ring carbonyl C whose heavy neighbours are {terminal =O, one chain C,
    one acyclic hub in Si/Ge/P/As}; the acyl chain is clean unbranched all-C;
    the hub carries only H (silyl/phosphanyl) or pure organyls
    (trimethylsilyl/dimethylphosphanyl); nothing else in the molecule.

    An acyl group on S, Se or Te whose other bond goes to a heteroatom is named by
    :func:`_group16_pseudoketone_name`."""
    parts = _acyl_hub_parts(mol)
    if parts is None:
        return None
    catom, hub, hub_frag, chain = parts
    if hub.GetSymbol() in _CHALCOGEN_HUBS:
        from .chalcogen_peroxyanhydrides import name_chalcogen_peroxy_anhydride
        if name_chalcogen_peroxy_anhydride(mol):
            return None     # an acyl-S-S-acyl molecule is an anhydride (class 8), senior to a pseudoketone
        longer = _longer_acyl_on_the_oxygen_end(mol, catom, hub, len(chain))
        if longer is not None:
            return _group16_pseudoketone_name(mol, *longer)
        return _below_pin_if_other_acyl_is_longer(
            mol, _group16_pseudoketone_name(mol, catom, hub, hub_frag, chain), catom, len(chain))

    # Hub scope (fail-closed): the hub carries only H or pure ORGANYL
    # substituents — a heteroatom on the hub (Si-OH: silanol territory,
    # suffix seniority interplay) is not built here.
    if any(mol.GetAtomWithIdx(a).GetAtomicNum() != 6
           for a in hub_frag if a != hub.GetIdx()):
        return None

    # Hub substituent name.
    hubyl = None
    if hub.GetSymbol() in ('Si', 'Ge'):
        from ..assembly.substituent_naming import _name_group14_substituent
        hubyl = _name_group14_substituent(mol, hub_frag, hub.GetIdx())
    else:
        organyls = [n for n in mol.GetAtomWithIdx(hub.GetIdx()).GetNeighbors()
                    if n.GetIdx() != catom.GetIdx() and n.GetAtomicNum() > 1]
        base = 'phosphanyl' if hub.GetSymbol() == 'P' else 'arsanyl'
        if not organyls:
            if len(hub_frag) == 1:
                hubyl = base
        else:
            # the organyl guard is the shared chokepoint, so a hub organyl
            # may now be cyclic, branched, unsaturated or long — and its prefix may
            # carry locants, a retained italicized prefix, or its own marks.  The
            # hub is a MONONUCLEAR skeleton, so composition follows
            # (the Blue Book, verbatim): "the first cited substituent never has enclosing
            # marks unless it includes a locant.  The second and further
            # substituents are each enclosed with parentheses even for simple
            # substituents.  When the simple substituent groups are accompanied by
            # multiplicative prefixes such as 'di' and 'tri', the multiplicative
            # prefixes are not included in the parentheses." the Blue Book
            # `4-[ethyl(methyl)phosphanyl]-1H-imidazole` (PIN) shows the rule
            # holding for this SUBSTITUENT-PREFIX shape (silyl analogue: the Blue Book
            # `3-[amino(methyl)silyl]...` (PIN)), which is why the bare-concatenated
            # `ethylmethylphosphanyl` this block used to emit was non-PIN.
            #
            # The block is the shared primitive (``prefix_marks.mononuclear_substituent_block``):
            # citation order, the compound test, the italicized carve-out and the mark escalation
            # are its decisions, the arity bound (three groups on a hub) this site's.
            from ..assembly.prefix_marks import mononuclear_substituent_block
            from .substituent_purity import organyl_prefix_name
            names = []
            for n in organyls:
                nm = organyl_prefix_name(mol, n.GetIdx(), hub.GetIdx())
                if nm is None:
                    return None
                names.append(nm)
            block = mononuclear_substituent_block(names, max_count=3)
            if block is None:
                return None
            hubyl = block + base
    if not hubyl:
        return None
    # Compound hub names take enclosing marks (1-(trimethylsilyl)propan-2-one
    # engine precedent); the bare silyl/phosphanyl forms stay unmarked.  The marks
    # ESCALATE (-> [ over an inner pair, which a raw f"({hubyl})"
    # could not do: the Blue Book writes `[ethyl(methyl)phosphanyl]`, never
    # `(ethyl(methyl)phosphanyl)`.
    from ..assembly.naming_utils import apply_enclosing_marks as _marks
    token = hubyl if hubyl in ('silyl', 'germyl', 'phosphanyl', 'arsanyl') \
        else _marks(hubyl, -1)

    length = len(chain)
    base_name = f"{get_chain_prefix(length)}an"
    return f"1-{token}{base_name}-1-one"


# Chalcogen-chain parent-hydride stems for the trioxidanyl substituent.
_CHALCOGENCHAIN_STEMS = {"O": "oxidane", "S": "sulfane", "Se": "selane",
                         "Te": "tellane"}
_CHALCOGENCHAIN_MULT = multiplier_table(6)


def name_acyl_chalcogenchain_pseudoketone(mol) -> Optional[str]:
    """(the Blue Book): an acyl group terminating a HOMOGENEOUS chain of
    >=3 identical chalcogens (``-O-O-OH`` = trioxidane) is named as a pseudoketone
    whose carbonyl component is the parent (``-one``) and the chalcogen chain is
    the ``-yl`` substituent::

        CH3-CH2-CO-O-O-OH -> 1-trioxidanylpropan-1-one (PIN)

    GUARD (w3p08 lesson): must NOT swallow ordinary esters/thioesters — an
    ``R-CO-O-C`` ester or ``R-CO-S-C`` thioester has a CARBON on the acyl
    chalcogen, so its "chain" is length 1 (< 3) and is declined; a carboxylic
    acid (-CO-OH, chain length 1) and a peroxy acid (-CO-O-OH, chain length 2)
    likewise decline. Fires only on a pure homogeneous >=3-chalcogen chain
    terminated by -H (the -OH/-SH).

    Fail-closed graph classifier (mirrors name_acyl_hetero_pseudoketone): exactly
    one non-ring carbonyl C whose heavy neighbours are {terminal =O, one chain C,
    one chalcogen hub}; the hub begins a homogeneous n>=3 chalcogen chain (all one
    element, unbranched, H-terminated); the acyl chain is a clean unbranched all-C
    chain; nothing else in the molecule. Pure: no mol mutation.
    """
    from rdkit import Chem
    if mol is None or len(Chem.GetMolFrags(mol)) != 1:
        return None
    for atom in atoms_of(mol):
        if atom.GetFormalCharge() != 0 or atom.GetNumRadicalElectrons() != 0:
            return None

    carbonyls = []
    for atom in atoms_of(mol):
        if atom.GetSymbol() != "C" or atom.IsInRing():
            continue
        oxo = hub = chain_c = None
        extra = False
        for b in atom.GetBonds():
            other = b.GetOtherAtom(atom)
            if (other.GetSymbol() == "O" and other.GetDegree() == 1
                    and other.GetTotalNumHs() == 0
                    and b.GetBondType() == Chem.BondType.DOUBLE):
                oxo = other
            elif (other.GetSymbol() in _CHALCOGENCHAIN_STEMS
                    and b.GetBondType() == Chem.BondType.SINGLE
                    and not other.IsInRing()):
                hub = other
            elif (other.GetSymbol() == "C"
                    and b.GetBondType() == Chem.BondType.SINGLE):
                chain_c = other
            else:
                extra = True
        if (oxo is not None and hub is not None and chain_c is not None
                and not extra and atom.GetTotalNumHs() == 0):
            carbonyls.append((atom, oxo, hub, chain_c))
    if len(carbonyls) != 1:
        return None
    catom, oxo, hub, chain_c = carbonyls[0]

    # Hub begins a homogeneous chalcogen chain of >=3 identical chalcogens
    # (unbranched) terminated by H, walking away from the carbonyl C.
    element = hub.GetSymbol()
    chain_idxs = []
    prev, cur = catom.GetIdx(), hub.GetIdx()
    while True:
        a = mol.GetAtomWithIdx(cur)
        if a.GetSymbol() != element or a.GetFormalCharge() != 0:
            return None
        chain_idxs.append(cur)
        nxt = []
        for n in a.GetNeighbors():
            if n.GetIdx() == prev or n.GetAtomicNum() <= 1:
                continue
            if n.GetSymbol() != element:
                return None                       # organyl/heteroatom -> ester guard
            bond = mol.GetBondBetweenAtoms(cur, n.GetIdx())
            if bond.GetBondType() != Chem.BondType.SINGLE:
                return None
            nxt.append(n.GetIdx())
        if len(nxt) == 0:
            break
        if len(nxt) > 1:
            return None                           # branch
        prev, cur = cur, nxt[0]
    if len(chain_idxs) < 3:
        return None                               # ester / peroxy-acid territory
    if mol.GetAtomWithIdx(chain_idxs[-1]).GetTotalNumHs() < 1:
        return None                               # far terminus must be -XH

    # Acyl parent chain: longest all-C chain excluding the chalcogen side; the
    # carbonyl C is a terminus (locant 1); clean (no other substituents).
    hub_frag = set(chain_idxs)
    chain = find_longest_carbon_chain(mol, exclude_atoms=hub_frag)
    if not chain or catom.GetIdx() not in chain:
        return None
    if chain[0] != catom.GetIdx() and chain[-1] != catom.GetIdx():
        return None
    if chain[0] != catom.GetIdx():
        chain = list(reversed(chain))
    chain_set = set(chain)
    for c in chain:
        for nbr in mol.GetAtomWithIdx(c).GetNeighbors():
            ni = nbr.GetIdx()
            if ni in chain_set or nbr.GetSymbol() == "H":
                continue
            if c == catom.GetIdx() and ni in (oxo.GetIdx(), hub.GetIdx()):
                continue
            return None

    # Whole molecule = acyl chain + oxo + chalcogen chain (+H).
    covered = chain_set | {oxo.GetIdx()} | hub_frag
    if any(a.GetIdx() not in covered
           for a in atoms_of(mol) if a.GetAtomicNum() > 1):
        return None

    n = len(chain_idxs)
    stem = _CHALCOGENCHAIN_STEMS[element]
    mult = _CHALCOGENCHAIN_MULT.get(n)
    if mult is None:
        return None
    subst = f"{mult}{stem}"[:-1] + "yl"           # trioxidane -> trioxidanyl
    base = f"{get_chain_prefix(len(chain))}an"
    return f"1-{subst}{base}-1-one"
