"""Spelling check an acyclic chain of four or more heterounits has a skeletal replacement ('a') PIN
(registered with :func:`orthonym.validation.pin_spelling.register`).

``## Skeletal replacement ('a') nomenclature in acyclic chains`` (the Blue Book)
: "Skeletal replacement ('a') nomenclature rather than substitutive or multiplicative names must be used to
generate preferred IUPAC names for acyclic structures when four or more heterounits are present in a unbranched
chain containing at least one carbon atom and when none of the heteroatoms constitute all or part of the principal
characteristic group of the compound." The paragraph that follows defines the unit: "A heterounit is a set
of heteroatoms having a name of its own such as, -SS-, disulfanediyl; -SiH2-O-SiH2-, disiloxane-1,3-diyl;
-SOS-, dithioxanediyl (not -OSiH2O- nor -OSO- that correspond to three consecutive units 'oxysilanediyloxy' and
'oxysulfanediyloxy', respectively).": "The same number of characteristic groups that would be
expressed as suffixes in substitutive names must be present in skeletal replacement ('a') names." An ester is named
by functional class nomenclature in a PIN, so the 'a' group stands in its alkyl word
('dimethyl 2,4,6,8-tetrasilanonan-1-yl phosphate (PIN)'): the reading below looks for the 'a' block
anywhere in the name, enclosures included.

The structure decides whether the rule applies (:func:`a_chain_applies`) and the name decides whether it is met
(:func:`names_an_a_chain`); a name that does not meet it for a molecule the rule applies to is a systematic name,
not the PIN. The reading is conservative on purpose: it applies only to a shape it can read with certainty, so a
molecule it cannot read (a branch that carries nitrogen, a ring atom, a double bond or an ortho ester carbon, a principal
group that may sit off the chain, a heteroatom with a double bond, a ring, an ion, several fragments) is never a
failure. It reads the RDKit
structure and the name only: no naming code, no OPSIN.

The chain (S1 of the lane): a simple path of neutral carbons and plain heteroatoms whose ends are carbon or one of
B, Si, P, Ge; a heterounit counts per run of consecutive heteroatoms; at least four units. Every other part of the
molecule must hang on the path in one of the few ways that leave the chain the one would choose; and a
nitrogen in the chain is a skeletal atom only when it is not the principal amine (S2: classes 17
and 19; Polyamines, '3,6,9,12-tetraazatetradecane-1,14-diamine (PIN)').
"""
from __future__ import annotations

import itertools
import re
from typing import Optional

from rdkit import Chem

from ..pin_spelling import SpellingFailure, register
from .units import STEM_RE

RULE = "P-51.4.1.1"

#: the cap on a molecule without a group senior to amides (heavy atoms): every pair of chain ends is then a path to
#: read (a polyamine of 300 atoms took 3 s). With such a group a chain end must hold it, which bounds the pairs.
_MAX_HEAVY_ATOMS = 120
#: elements of a plain heteroatom of a chain, and the ones that may end it
_HETERO = frozenset({"B", "N", "O", "Si", "P", "S", "Ge", "Se", "Te"})
_END_HETERO = frozenset({"B", "Si", "P", "Ge"})
_CHALCOGEN = frozenset({"O", "S", "Se", "Te"})
_HALOGEN = frozenset({"F", "Cl", "Br", "I"})
#: the seniority order of the alternating parent hydrides X-Y-X, "terminated by two identical atoms of the element
#: coming later in the seniority order" (heading "Heterogeneous parent hydrides composed of alternating
#: heteroatoms", the Blue Book): such a chain has a name of its own ('disilathiane', 'diphosphaselenane';
#: 'digermoxane'), so it is one heterounit ('disiloxane-1,3-diyl', 'dithioxanediyl'); nitrogen takes
#: amine names instead and stays out
_ALTERNATING_ORDER = ("O", "S", "Se", "Te", "P", "As", "Sb", "Bi", "Si", "Ge", "Sn", "Pb", "B", "Al", "Ga", "In", "Tl")
#: the groups that stand as a suffix in front of the amines (Table 4.1, classes 17 and 19; the acyl and oxo
#: groups, the acids and their derivatives, are senior to all three)
_SENIOR = frozenset({"OH", "=O", "SH", "acyl"})

_SINGLE = Chem.BondType.SINGLE
_DOUBLE = Chem.BondType.DOUBLE
_TRIPLE = Chem.BondType.TRIPLE


# --- the name -------------------------------------------------------------------------------------------------

#: The block of replacement ('a') prefixes of an acyclic parent: locants (with an optional lambda convention), an
#: optional multiplier, the prefix of a skeletal heteroatom; then an acyclic stem and the beginning of an ending
#: ('ane', 'a-' of 'hexadeca-3,5-diene', '-2-ene', 'en', 'yn', 'yl'). The reader keeps its own copy of the pattern the
#: writer's vocabulary uses (``rules/pin_vocabulary.py::_ACYCLIC_A_NAME``): a check must not import the writer. The
#: copy is never narrower than the original (a test holds it so on every name of the Blue Book) and reads what the
#: original does not: the multiplying prefixes of eleven and more (and the Blue Book,
#:: 'undeca', 'icosa', 'docosa', 'triaconta'; "The letter 'i' in 'icosa' is elided after a vowel") and the
#: stems of forty-one carbon atoms and more ('hexahexacontane', 'triheptacontan-73-oic acid'), which an 'a' name of a
#: long polyether has. A name the pattern does not read would be a failure, so it errs toward reading more.
_A_PREFIX = r"(?:oxa|thia|selena|tellura|aza|phospha|arsa|stiba|bisma|sila|germa|stanna|plumba|bora)"
_UNIT_TERM = r"(?:hen|do|tri|tetra|penta|hexa|hepta|octa|nona)"
_TEN_TERM = r"(?:tetra|penta|hexa|hepta|octa|nona)"
_MULTIPLIER = (r"(?:di|tri|tetra|penta|hexa|hepta|octa|nona|deca|undeca|dodeca|trideca|tetradeca|pentadeca|hexadeca"
               r"|heptadeca|octadeca|nonadeca|(?:hen)?icosa|(?:do|tri|tetra|penta|hexa|hepta|octa|nona)cosa"
               r"|" + _UNIT_TERM + r"?(?:tria|" + _TEN_TERM + r")conta)?")
_A_SEGMENT = r"\d+(?:λ\d+)?(?:,\d+(?:λ\d+)?)*-" + _MULTIPLIER + _A_PREFIX + r"-?"
_HIGH_STEM = (r"(?:" + _UNIT_TERM + r"?" + _TEN_TERM + r"cont|(?:" + _UNIT_TERM
              + r"|deca|undeca|dodeca|trideca|tetradeca|pentadeca|hexadeca|heptadeca|octadeca|nonadeca|(?:hen|do)?icosa"
              + r"|" + _UNIT_TERM + r"?(?:tria|" + _TEN_TERM + r")conta)?hect)")   # 'henpentacontahectane' (151)
_A_NAME = re.compile(
    r"(?<![A-Za-z])(?:" + _A_SEGMENT + r")+(?:" + STEM_RE + r"|" + _HIGH_STEM + r")"
    r"(?=a?n|a-|a\d|-\d|en|yn|yl|a,)")


def names_an_a_chain(name: str) -> bool:
    """True when ``name`` has a block of skeletal replacement ('a') prefixes on an acyclic stem anywhere in it
    ('2,5,8,11-tetraoxadodecane', '3,6,9,12-tetraoxatetradecanedioic acid', 'dimethyl 2,4,6,8-tetrasilanonan-1-yl
    phosphate'); a name of a ring ('1,4,7,10-tetraoxacyclopentadecane') has none."""
    return bool(name) and _A_NAME.search(name) is not None


# --- the structure --------------------------------------------------------------------------------------------

def _oxo_like(atom) -> bool:
    """An atom with a double bond to N, O, S or Se, or a triple bond to N."""
    for bond in atom.GetBonds():
        other = bond.GetOtherAtom(atom).GetSymbol()
        kind = bond.GetBondType()
        if (kind == _DOUBLE and other in ("N", "O", "S", "Se")) or (kind == _TRIPLE and other == "N"):
            return True
    return False


def _plain(atom) -> bool:
    """A heteroatom that is a skeletal atom of an acyclic chain: neutral, saturated, without a radical, with
    two bonds when it is a chalcogen, and neither it nor a neighbour carries an oxo-like double or triple bond
    (so no amide or ester atom, no sulfone, no imine)."""
    symbol = atom.GetSymbol()
    if symbol not in _HETERO or atom.GetFormalCharge() or atom.GetIsAromatic() or atom.GetNumRadicalElectrons():
        return False
    if any(b.GetBondType() != _SINGLE for b in atom.GetBonds()):
        return False
    if symbol in _CHALCOGEN and atom.GetDegree() != 2:
        return False
    if _silicic_ester(atom):
        return False
    return not _oxo_like(atom) and not any(_oxo_like(n) for n in atom.GetNeighbors())


def _silicic_ester(atom) -> bool:
    """An Si atom with four chalcogen neighbours: an ester of silicic acid or a chalcogen analogue (heading "
    Silicic acid as functional parent compound", the Blue Book, "Names of salts, esters, and anhydrides are
    derived from the retained name silicic acid"; '*O*-ethyl *S*,*S*,*S*-trimethyl trithiosilicate (PIN)').
    Such an acid is no unit "when representing the parent compound or the principal group"; with a group senior
    to the ester it would count as units, and this reading leaves that case unread (a missed flag, never a wrong one).
    A Ge atom with four is a substituted germane, no ester: the book names no germanium acid and names germanium
    compounds substitutively (the Blue Book)."""
    return atom.GetSymbol() == "Si" and sum(1 for n in atom.GetNeighbors() if n.GetSymbol() in _CHALCOGEN) >= 4


def _alkoxy_on_silicon(mol, host, comp) -> bool:
    """A branch on a chain Si or Ge atom of saturated acyclic carbon, plain chalcogen atoms and halogens (an alkoxy or
    alkylsulfanyl group, or an ether chain bonded by a carbon). An alkoxysilane is a substituted silane, no ester:
    "all silicon compounds and a large number of germanium, tin, and lead compounds are named in accordance with the
    principles, rules and conventions of substitutive nomenclature" except silicic acid (the Blue Book),
    and '3-(trimethoxysilyl)propane-1-thiol (PIN)'. So its O and Si atoms are units of an 'a' chain,
    -O-SiH2-O- three of them; a substituted chain Si is a unit ("only two heterounits are present:
    -OO- and -Si-"); an O next to an Si is a unit of its own ('2-oxa-7-thia-3,6-disilaoctane (PIN)', under the
    entry "Heterogeneous parent hydrides formed by skeletal replacement ('a') nomenclature"); and the
    branch is a prefix, as an ethoxy group on a chain P is ('4-ethoxy-N,N,N-trimethyl-3,5,8-trioxa-4-phosphadecan-10-
    aminium (PIN)'). ASSUMED by these analogies: the book prints no alkoxy branch on a chain Si in an 'a'
    name."""
    if mol.GetAtomWithIdx(host).GetSymbol() not in ("Si", "Ge"):
        return False
    for i in comp:
        atom = mol.GetAtomWithIdx(i)
        symbol = atom.GetSymbol()
        if atom.IsInRing() or not _clean(atom) or _ortho_or_unsaturated(atom):
            return False
        if (symbol in _CHALCOGEN and not _plain(atom)) or (symbol not in _CHALCOGEN and symbol != "C"
                                                             and symbol not in _HALOGEN):
            return False
    return True


#: a carboxylic acid, its noncyclic ester, acid halide or anhydride: a group senior to an amide (
#:), so no amide group is the principal characteristic group; a lactone or cyclic anhydride is a pseudoketone,
#: below the amides (class 9 "lactones and other cyclic esters are named as heterocycles; see 16 below")
_ACYL_CARBON = Chem.MolFromSmarts("[CX3;!R](=O)!@[OX2,F,Cl,Br,I]")


def _senior_carbons(mol) -> frozenset:
    """The acyclic C(=O)-O/halogen carbons bonded to a carbon (an acid, anhydride, ester or acyl halide carbon). The
    carbon neighbour is tested here, not in a recursive SMARTS, whose inner matches RDKit bounds: on a peptide of 800
    atoms the acid was found or not by the order of the atoms."""
    return frozenset(m[0] for m in mol.GetSubstructMatches(_ACYL_CARBON, maxMatches=1000000)
                     if any(n.GetSymbol() == "C" for n in mol.GetAtomWithIdx(m[0]).GetNeighbors()))


#: (the Blue Book), classes 7 to 10: acids, anhydrides, esters, acid halides (F before Cl, Br, I)
_HALIDE_CLASS = {"F": 3, "Cl": 4, "Br": 5, "I": 6}


def _senior_class(mol, carbon: int) -> int:
    """0 an acid (a peroxy acid too), 1 an anhydride, 2 an ester, 3-6 an acyl fluoride to iodide."""
    for nb in mol.GetAtomWithIdx(carbon).GetNeighbors():
        if nb.GetSymbol() == "C" or mol.GetBondBetweenAtoms(carbon, nb.GetIdx()).GetBondType() != _SINGLE:
            continue
        if nb.GetSymbol() in _HALIDE_CLASS:
            return _HALIDE_CLASS[nb.GetSymbol()]
        other = [x for x in nb.GetNeighbors() if x.GetIdx() != carbon]
        if not other:
            return 0
        if other[0].GetSymbol() == "O":
            return 0 if other[0].GetTotalNumHs() else 2
        if other[0].GetSymbol() == "C" and any(b.GetBondType() == _DOUBLE and b.GetOtherAtom(other[0]).GetSymbol() == "O"
                                               for b in other[0].GetBonds()):
            return 1
        return 2
    return 9


def _principal_carbons(mol, senior) -> frozenset:
    """The carbons of the most senior class among ``senior``: (the Blue Book) puts the principal
    characteristic group on the parent; a group of a lower class (an ester beside an acid) is a prefix
    ('3-chloro-3-oxopropanoic acid (PIN)')."""
    if not senior:
        return frozenset()
    rank = {c: _senior_class(mol, c) for c in senior}
    top = min(rank.values())
    return frozenset(c for c, k in rank.items() if k == top)


def _ion_or_radical(mol) -> bool:
    """A radical, or a charged atom whose charge is not paired (:func:`_unpaired_charges`)."""
    return any(a.GetNumRadicalElectrons() for a in mol.GetAtoms()) or bool(_unpaired_charges(mol))


def _unpaired_charges(mol) -> frozenset:
    """The signs (+1, -1) of the charged atoms that are no part of a charge-separated neutral group (no
    :func:`_charge_partners`). A sulfonium ylide drawn S+ C- reads as paired (its S), a nitronate as neutral."""
    return frozenset(1 if atom.GetFormalCharge() > 0 else -1 for atom in mol.GetAtoms()
                     if atom.GetFormalCharge() and not _charge_partners(atom))


def _charge_partners(atom) -> list:
    """The neighbours whose opposite charge pairs the charge of ``atom`` into a neutral group: an oxygen or sulfur on
    either side (nitro, N-oxide, sulfoxide), or a double or triple bond (azide, diazo, isocyanide). An aminimide (single
    bond, N partner) is an ion pair, named '-ium-ide'."""
    charge = atom.GetFormalCharge()
    return [bond.GetOtherAtom(atom) for bond in atom.GetBonds()
            if bond.GetOtherAtom(atom).GetFormalCharge() * charge < 0
            and ({atom.GetSymbol(), bond.GetOtherAtom(atom).GetSymbol()} & {"O", "S"}
                 or bond.GetBondType() in (_DOUBLE, _TRIPLE))]


def _amide_nitrogen(atom) -> bool:
    """The nitrogen of a plain amide: neutral, acyclic, every bond single, every neighbour a
    carbon, and exactly one of them a C=O carbon whose other heavy neighbour is one carbon (no urea, carbamate,
    imide, hydrazide or hydroxamic acid)."""
    if (atom.GetSymbol() != "N" or atom.GetFormalCharge() or atom.GetIsAromatic() or atom.IsInRing()
            or atom.GetNumRadicalElectrons() or any(b.GetBondType() != _SINGLE for b in atom.GetBonds())
            or any(n.GetSymbol() != "C" for n in atom.GetNeighbors())):
        return False
    acyl = []
    for n in atom.GetNeighbors():
        oxo = [b for b in n.GetBonds() if b.GetBondType() == _DOUBLE and b.GetOtherAtom(n).GetSymbol() == "O"]
        if oxo:
            others = [x for x in n.GetNeighbors() if x.GetIdx() != atom.GetIdx()
                      and x.GetIdx() != oxo[0].GetOtherAtom(n).GetIdx()]
            if len(others) != 1 or others[0].GetSymbol() != "C" or n.GetDegree() != 3:
                return False
            acyl.append(n)
        elif _oxo_like(n):
            return False
    return len(acyl) == 1


def _run_units(run) -> Optional[int]:
    """The heterounits of a run of consecutive heteroatoms (the element symbols), or None for a run that is not
    read: one atom is one unit; two are one when they are the same element ('disulfanediyl') and two when not;
    three X-Y-X are one when Y comes earlier than X in ``_ALTERNATING_ORDER`` (Si-O-Si, S-O-S, Si-S-Si) and
    three when not ('oxysilanediyloxy'); the others are not read."""
    if len(run) == 1:
        return 1
    if len(run) == 2:
        return 1 if run[0] == run[1] else 2
    if len(run) == 3:
        x, y = run[0], run[1]
        if (run[2] == x != y and x in _ALTERNATING_ORDER and y in _ALTERNATING_ORDER
                and _ALTERNATING_ORDER.index(y) < _ALTERNATING_ORDER.index(x)):
            return 1
        return 3 if run[0] == run[2] and run[1] != run[0] else None
    return None


def _heterounits(mol, path) -> Optional[int]:
    """The number of heterounits of ``path``, or None when a run of it is not read."""
    total, run = 0, []
    for idx in list(path) + [None]:
        symbol = mol.GetAtomWithIdx(idx).GetSymbol() if idx is not None else "C"
        if symbol != "C":
            run.append(symbol)
            continue
        if run:
            units = _run_units(run)
            if units is None:
                return None
            total += units
            run = []
    return total


def _paths(mol, allowed, ends):
    """Every simple path of the acyclic molecule between two of ``ends`` through ``allowed`` atoms, as lists of
    atom indices (the acyclic atoms form a forest: one path per pair)."""
    for start in ends:
        parent = {start: None}
        stack = [start]
        while stack:
            here = stack.pop()
            for nb in mol.GetAtomWithIdx(here).GetNeighbors():
                j = nb.GetIdx()
                if j in allowed and j not in parent:
                    parent[j] = here
                    stack.append(j)
        for end in ends:
            if end > start and end in parent:
                path, at = [], end
                while at is not None:
                    path.append(at)
                    at = parent[at]
                yield path


def _anchored_paths(mol, allowed, ends, principal):
    """The paths of :func:`_paths` whose two ends hold the ``principal`` carbons as :func:`_senior_groups_at_ends`
    reads them (each on an end or in an acyl group hanging from it, one at most per end), every path once: only an end
    that holds one starts a path, so a long peptide gives some hundred paths, not every pair of its carbons."""
    memo = {"hops": {c: _hops(mol, c) for c in principal}}

    def held(end, nxt):
        return _held(mol, end, nxt, principal, memo)
    starts = [e for e in ends if any(held(e, n.GetIdx()) for n in mol.GetAtomWithIdx(e).GetNeighbors()
                                     if n.GetIdx() in allowed)]
    starting = set(starts)
    for start in starts:
        parent = {start: None}
        stack = [start]
        while stack:
            here = stack.pop()
            for nb in mol.GetAtomWithIdx(here).GetNeighbors():
                j = nb.GetIdx()
                if j in allowed and j not in parent:
                    parent[j] = here
                    stack.append(j)
        for end in ends:
            if end == start or end not in parent or (end in starting and end < start):
                continue
            path, at = [], end
            while at is not None:
                path.append(at)
                at = parent[at]
            first, last = held(path[0], path[1]), held(path[-1], path[-2])
            if first is not None and last is not None and len(first) <= 1 and len(last) <= 1 \
                    and (first | last) == principal:
                yield path


def _hops(mol, carbon):
    """For each atom, its neighbour on the way to ``carbon`` (a breadth-first tree): the bonds of an acyclic atom are
    bridges, so every route from it leaves through that neighbour."""
    parent, queue = {carbon: None}, [carbon]
    for at in queue:
        for nb in mol.GetAtomWithIdx(at).GetNeighbors():
            if nb.GetIdx() not in parent:
                parent[nb.GetIdx()] = at
                queue.append(nb.GetIdx())
    return parent


def _held(mol, end, nxt, principal, memo):
    """The principal carbons the path end ``end`` holds when the path goes on to ``nxt``: the end itself, or in a
    branch off it that is an acyclic acyl group; None when a branch holds one and is no such group."""
    key = (end, nxt)
    if key not in memo:
        held = set()
        for carbon in principal:
            if carbon == end:
                held.add(carbon)
                continue
            nb = memo["hops"][carbon].get(end)
            if nb is None or nb == nxt:
                continue
            if not _acyl_branch(mol, end, nb, memo):
                held = None
                break
            held.add(carbon)
        memo[key] = None if held is None else frozenset(held)
    return memo[key]


def _acyl_branch(mol, end, root, memo) -> bool:
    """:func:`_acyl_group` of the branch off ``end`` through ``root``, with no ring atom; the walk stops at the first
    atom such a group cannot hold (a ring atom, another element, a second C=O)."""
    key = ("acyl", end, root)
    if key not in memo:
        seen, stack, oxo, ok = {root}, [root], 0, True
        while stack and ok:
            atom = mol.GetAtomWithIdx(stack.pop())
            if atom.IsInRing() or not _clean(atom) or atom.GetSymbol() not in ({"C", "N", "O"} | _HALOGEN):
                ok = False
            elif atom.GetSymbol() == "C" and _oxo_like(atom):
                oxo += 1
                ok = oxo == 1
            for nb in atom.GetNeighbors():
                if ok and nb.GetIdx() != end and nb.GetIdx() not in seen:
                    seen.add(nb.GetIdx())
                    stack.append(nb.GetIdx())
        memo[key] = ok and _acyl_group(mol, seen)
    return memo[key]


def _component(mol, root, path_set):
    """The atom indices of the part of the molecule that hangs from ``root`` once the path is removed."""
    seen, stack = {root}, [root]
    while stack:
        for nb in mol.GetAtomWithIdx(stack.pop()).GetNeighbors():
            j = nb.GetIdx()
            if j not in seen and j not in path_set:
                seen.add(j)
                stack.append(j)
    return seen


def _clean(atom) -> bool:
    return atom.GetFormalCharge() == 0 and atom.GetNumRadicalElectrons() == 0 and not atom.GetIsAromatic()


def _acyl_group(mol, comp) -> bool:
    """A component that is an acyl group: only C, N, O and halogens; exactly one oxo-like carbon; every N and O
    of the group is bonded to that carbon, which has at most two of them (an acid, an ester, an acid halide, an
    amide, a nitrile, an acylamino or acyloxy group; not a carbonate, a carbamate, a urea or a nitro group)."""
    atoms = [mol.GetAtomWithIdx(i) for i in comp]
    if not all(_clean(a) and a.GetSymbol() in ({"C", "N", "O"} | _HALOGEN) for a in atoms):
        return False
    oxo_carbons = [a for a in atoms if a.GetSymbol() == "C" and _oxo_like(a)]
    if len(oxo_carbons) != 1:
        return False
    carbon = oxo_carbons[0]
    near = {n.GetIdx() for n in carbon.GetNeighbors() if n.GetSymbol() in ("N", "O")}
    return len(near) <= 2 and all(a.GetIdx() in near for a in atoms if a.GetSymbol() in ("N", "O"))


def _guanidine_nitrogen(atom) -> bool:
    """The N of an Arg-like side chain between a carbon and a guanidine carbon (a neutral acyclic carbon with three
    nitrogen neighbours and one C=N bond), in either tautomer. With a group senior to amides it is a skeletal atom:
    (the Blue Book) '9-imino-2,8,10,16-tetraazaheptadecanediimidamide (PIN)' puts the nitrogens beside
    a C=NH carbon in the chain, so a chain through an Arg side chain counts it."""
    if (atom.GetSymbol() != "N" or atom.GetDegree() != 2 or atom.IsInRing() or atom.GetFormalCharge()
            or atom.GetNumRadicalElectrons()):
        return False
    for n in atom.GetNeighbors():
        if (n.GetSymbol() == "C" and n.GetDegree() == 3 and not n.IsInRing() and not n.GetFormalCharge()
                and all(x.GetSymbol() == "N" for x in n.GetNeighbors())
                and any(b.GetBondType() == _DOUBLE for b in n.GetBonds())):
            return True
    return False


def _ortho_or_unsaturated(atom) -> bool:
    """An atom with three or more chalcogen neighbours (an ortho ester carbon) or with a multiple bond (a ketene acetal
    carbon)."""
    return (sum(1 for n in atom.GetNeighbors() if n.GetSymbol() in _CHALCOGEN) >= 3
            or any(b.GetBondType() != _SINGLE for b in atom.GetBonds()))


def _ether_branch(mol, host, comp) -> bool:
    """A branch that is a prefix of the 'a' chain: saturated, acyclic, of carbon, plain chalcogen atoms (two single
    bonds each) and halogens (one without a chalcogen is the 'alkyl' kind, read first); no free OH or SH (a principal
    group off the chain is not read) and no nitrogen. Branches like it stand as prefixes of an 'a' PIN: '7,7-bis[(2-butoxyethoxy)methyl]-3,6,10,13-
    tetrathiapentadecane-1,15-dioic acid (PIN)' (the Blue Book, an example of the rule "The senior parent
    structure has the maximum number of substituents corresponding to the principal characteristic group");
    '5-{[(methoxymethyl)sulfanyl]methyl}-4,9-dioxa-2,7λ4-dithiadecan-1-yl (preferred prefix)' (heading "The
    principal substituent chain"). An ortho ester or ketene acetal carbon, on the host or in the branch, is left
    unread: the book prints none on an 'a' chain."""
    if _ortho_or_unsaturated(mol.GetAtomWithIdx(host)):
        return False
    for i in comp:
        atom = mol.GetAtomWithIdx(i)
        symbol = atom.GetSymbol()
        if atom.IsInRing() or not _clean(atom) or _ortho_or_unsaturated(atom):
            return False
        if (symbol in _CHALCOGEN and not _plain(atom)) or (symbol not in _CHALCOGEN and symbol != "C"
                                                             and symbol not in _HALOGEN):
            return False
    return True


def _kind(mol, path, host, root, amides_skeletal: bool = False):
    """What hangs from the path atom ``host`` at ``root`` (the neighbour that is not on the path): one of
    'halogen', 'OH', '=O', 'SH', 'NH2', 'alkyl' (carbon and halogen atoms only), 'NHR' (an NHR or NR2 amine with
    saturated carbon parts), 'acyl', 'ether' (:func:`_ether_branch`), or None for anything else. The leaves stand on a path carbon, an acyl group on an end atom of the path."""
    path_set = set(path)
    comp = _component(mol, root, path_set)
    bond = mol.GetBondBetweenAtoms(host, root)
    first = mol.GetAtomWithIdx(root)
    on_carbon = mol.GetAtomWithIdx(host).GetSymbol() == "C"
    symbol, kind = first.GetSymbol(), bond.GetBondType()
    if len(comp) == 1 and _clean(first) and on_carbon:
        if symbol in _HALOGEN and kind == _SINGLE:
            return "halogen"
        if symbol == "O" and kind in (_SINGLE, _DOUBLE):
            return "OH" if kind == _SINGLE else "=O"
        if symbol == "S" and kind == _SINGLE:
            return "SH"
        if symbol == "N" and kind == _SINGLE:
            return "NH2"
        if symbol == "N" and kind == _DOUBLE and amides_skeletal and host in (path[0], path[-1]):
            return "=NH"                # the guanidine carbon that ends a chain through an Arg side chain
    if kind != _SINGLE:
        return None
    atoms = [mol.GetAtomWithIdx(i) for i in comp]
    if all(_clean(a) and a.GetSymbol() in ({"C"} | _HALOGEN) for a in atoms):
        return "alkyl"
    # the principal amine NHR or NR2 on a path carbon: the nitrogen and saturated carbons only, every bond of the
    # nitrogen single to a carbon ('4-ethoxy-N,N,N-trimethyl-3,5,8-trioxa-4-phosphadecan-10-aminium (PIN)')
    if (on_carbon and symbol == "N" and _clean(first)
            and all(n.GetSymbol() == "C" for n in first.GetNeighbors())
            and all(b.GetBondType() == _SINGLE for b in first.GetBonds())
            and all(_clean(a) and a.GetSymbol() == "C" for a in atoms if a.GetIdx() != root)
            and all(b.GetBondType() == _SINGLE for i in comp for b in mol.GetAtomWithIdx(i).GetBonds())):
        return "NHR"
    if host in (path[0], path[-1]) and _acyl_group(mol, comp):
        return "acyl"
    # an acylamino group on a path carbon when an amide is no principal group ('7,14,21,28-tetraacetamido')
    if amides_skeletal and on_carbon and _amide_nitrogen(first) and _acyl_group(mol, comp - {root}):
        return "acylamino"
    if on_carbon and _ether_branch(mol, host, comp):
        return "ether"
    if _alkoxy_on_silicon(mol, host, comp):
        return "ether"
    if amides_skeletal:
        # any other branch of a chain whose amide nitrogens are skeletal (a side chain of a peptide, a ring): it
        # holds no group of the principal class (``_senior_groups_at_ends``), so it is a prefix of the chain, and a
        # ring as a prefix leaves the 'a' PIN of the chain ('4-cyclohexyl-8-methyl-4-oxo-3,5-dioxa-8-thia-
        # 4λ5-phosphatetradecan-8-ium iodide (PIN)', the Blue Book)
        return "other"
    return None


def _n_policy_ok(mol, path, hung) -> bool:
    """S2: a nitrogen in the chain is a skeletal atom only when the principal group is another one (a senior
    group hangs on the chain), or, for a polyamine, when the two NH2 groups sit one on each end atom and no
    chain nitrogen carries a substituent."""
    nitrogens = [i for i in path if mol.GetAtomWithIdx(i).GetSymbol() == "N"]
    if any(kind == "NHR" for _host, kind in hung):
        # the substituted amine is the principal group only without a senior group or another amine
        return not nitrogens and all(kind not in _SENIOR and kind not in ("NH2", "NHR")
                                     for _host, kind in hung if kind != "NHR") and \
            sum(1 for _host, kind in hung if kind == "NHR") == 1
    if not nitrogens or any(kind in _SENIOR for _host, kind in hung):
        return True
    amino_hosts = sorted(host for host, kind in hung if kind == "NH2")
    return (amino_hosts == sorted((path[0], path[-1]))
            and all(mol.GetAtomWithIdx(i).GetDegree() == 2 for i in nitrogens))


def _senior_groups_at_ends(mol, path, senior) -> bool:
    """Every group senior to amides (the carbonyl carbons ``senior``) stands at an end of ``path``, one at most per
    end: on the end atom itself or in an acyl group hanging from it. A second one at an end, or one elsewhere, makes
    a parent with more principal groups senior (the Blue Book, 'The senior parent structure has the
    maximum number of substituents corresponding to the principal characteristic group (suffix)'): the diacid of an
    N-acyl aspartic acid, whose junction nitrogen or oxygen is no chain atom. When no parent
    holds two of them (``_principal_apart``), ``senior`` holds the one the path is read for."""
    covered = 0
    path_set = set(path)
    for end in {path[0], path[-1]}:
        here = 1 if end in senior else 0
        for nb in mol.GetAtomWithIdx(end).GetNeighbors():
            if nb.GetIdx() not in path_set:
                comp = _component(mol, nb.GetIdx(), path_set)
                if comp & senior:
                    if not _acyl_group(mol, comp) or any(mol.GetAtomWithIdx(i).IsInRing() for i in comp):
                        return False    # a senior group deeper in a branch (on a ring): not read
                    here += len(comp & senior)
        if here > 1:
            return False
        covered += here
    return covered == len(senior)


def _is_a_chain(mol, path, amides_skeletal: bool = False, senior=frozenset(), kinds=None) -> bool:
    """``kinds``: the kinds found for the paths before, by (host, root, host is an end): a path atom is acyclic, so
    the bond to its branch is no ring bond and the branch beyond it is the same for every path."""
    units = _heterounits(mol, path)
    if units is None or units < 4:
        return False
    path_set = set(path)
    ends = (path[0], path[-1])
    kinds = {} if kinds is None else kinds
    hung = []
    for host in path:
        for nb in mol.GetAtomWithIdx(host).GetNeighbors():
            if nb.GetIdx() in path_set:
                continue
            key = (host, nb.GetIdx(), host in ends)
            if key not in kinds:
                kinds[key] = _kind(mol, path, host, nb.GetIdx(), amides_skeletal)
            kind = kinds[key]
            if kind is None:
                return False
            hung.append((host, kind))
    if any(kind == "other" for _host, kind in hung) and not any(_amide_nitrogen(mol.GetAtomWithIdx(i)) for i in path):
        return False            # an unread branch is read only on a chain of skeletal amide nitrogens
    return _senior_groups_at_ends(mol, path, senior) and _n_policy_ok(mol, path, hung)


def a_chain_applies(mol) -> bool:
    """True when gives the acyclic structure ``mol`` a skeletal replacement ('a') PIN, as far as the
    reading above can tell: a single fragment without a ring, in which some chain of four or more heterounits
    carries nothing the reading does not know, and whose heteroatoms are no part of the principal characteristic
    group; of at most 120 heavy atoms (``_MAX_HEAVY_ATOMS``) unless a chain of four or more amide nitrogens stands
    under a principal class (a long peptide). Only the groups of the principal class must stand at the chain ends
    : a peptide acid with ester side chains is read too; beside an ion or a radical every group
    senior to amides must. Two principal groups that no parent holds together (``_principal_apart``) need one
    at a chain end, not both; of three or more, an 'a' chain that holds two at its ends is read when no carbon parent
    holds more (``_many_principal_read``)."""
    if mol is None or len(Chem.GetMolFrags(mol)) != 1:
        return False
    # with a group senior to amides present, an amide nitrogen of the chain is a skeletal atom
    # and its C=O an 'oxo' prefix: 'methyl 7,14,21,28-tetraacetamido-2,9,16,23-tetraoxo-3,10,17,24-
    # tetraazatriacontan-30-oate (PIN; an ester is senior to an amide or a ketone)'
    senior = _senior_carbons(mol)
    amides_skeletal = bool(senior)
    cyclic = mol.GetNumBonds() != mol.GetNumAtoms() - 1
    if cyclic and not amides_skeletal:
        return False            # a ring is read only beside a chain of skeletal amide nitrogens (below)
    plain = {a.GetIdx() for a in mol.GetAtoms() if not a.IsInRing()
             and (_plain(a) or (amides_skeletal and (_amide_nitrogen(a) or _guanidine_nitrogen(a))))}
    if len(plain) < 4 or (cyclic and not any(_amide_nitrogen(mol.GetAtomWithIdx(i)) for i in plain)):
        return False
    # an ion or a radical is senior to the acid class (the Blue Book, classes 1 to 6): there every group
    # senior to amides stands at the chain ends, as before the principal-class reading (a cation
    # alone makes no amide nitrogen a unit: USER ruling 2026-12-18)
    ionic = _ion_or_radical(mol)
    principal = senior if ionic else _principal_carbons(mol, senior)
    many = len(principal) > 2
    if many and (ionic or not _many_principal_read(mol, principal)):
        return False            # one at most per end (_senior_groups_at_ends): no chain holds them all
    # the bound is lifted only for the class of the 2026-11-22 ruling, a chain of amide nitrogens under a principal
    # class: over it, another molecule is not read, as before (a long alkyl acid with a hetero chain costs n^3)
    long_peptide = (bool(principal) and not ionic
                    and sum(1 for i in plain if _amide_nitrogen(mol.GetAtomWithIdx(i))) >= 4)
    if not long_peptide and mol.GetNumHeavyAtoms() > _MAX_HEAVY_ATOMS:
        return False
    carbons = {a.GetIdx() for a in mol.GetAtoms()
               if a.GetSymbol() == "C" and a.GetFormalCharge() == 0 and not a.IsInRing()}
    allowed = carbons | plain
    ends = sorted(i for i in allowed
                  if i in carbons or mol.GetAtomWithIdx(i).GetSymbol() in _END_HETERO)
    kinds = {}
    if not principal:
        return any(_is_a_chain(mol, path, amides_skeletal, principal, kinds) for path in _paths(mol, allowed, ends))
    # two principal groups that no parent holds together tie at one: a chain that holds either one competes
    if many:
        # three or more: an 'a' chain holds two at its ends, as many as any carbon parent can here
        # (``_many_principal_read``), and wins on heteroatoms
        anchors = [frozenset(pair) for pair in itertools.combinations(sorted(principal), 2)]
    elif not ionic and _principal_apart(mol, principal):
        anchors = [frozenset({c}) for c in sorted(principal)]
    else:
        anchors = [principal]
    return any(_is_a_chain(mol, path, amides_skeletal, anchor, kinds)
               for anchor in anchors for path in _anchored_paths(mol, allowed, ends, anchor))


def _principal_apart(mol, principal) -> bool:
    """True when no parent holds both ``principal`` carbons, so (the Blue Book) gives every parent one,
    the senior atom of (N or O over C) and then the principal chain that "contains the greater number
    of heteroatoms of any kind" decide: an 'a'
    chain that holds one of them is senior to the carbon chain of the other ('16-benzyl-14-oxo-2,5,8,11-tetraoxa-15-
    azaheptadecan-17-oic acid' with a glutamic acid on its amide nitrogen). The path between them runs through
    acyclic atoms, holds a heteroatom (no carbon chain holds both) and fewer than four heterounits (no 'a' chain holds
    both); neither carbon is bonded to a ring atom (a ring parent of one of them is not read)."""
    if len(principal) != 2:
        return False
    if any(nb.IsInRing() for c in principal for nb in mol.GetAtomWithIdx(c).GetNeighbors()):
        return False
    first, second = sorted(principal)
    path = list(Chem.GetShortestPath(mol, first, second))
    atoms = [mol.GetAtomWithIdx(i) for i in path]
    if any(a.IsInRing() for a in atoms) or all(a.GetSymbol() == "C" for a in atoms):
        return False
    units = _heterounits(mol, path)
    return units is not None and units < 4


# three or more principal carbons are read up to this count (66 pairs); a poly-gamma-glutamate of eleven acids is read
_MAX_MANY_PRINCIPAL = 12


def _many_principal_read(mol, principal) -> bool:
    """True when three or more principal carbons are read for an 'a' chain that holds two of them: no carbon parent
    holds more than two. (the Blue Book) gives the parent the most principal groups; an 'a' chain holds two
    at its ends, a ring parent is not read (no principal carbon is bonded to a ring atom, as ``_principal_apart``), and a
    carbon chain holds no more than the principal carbons of its framework of acyclic carbons (none may touch three: an
    unbranched chain with three carboxy groups names them all by 'carboxylic acid'). Poly-gamma-
    glutamates and glutathione oligomers are read here (the 2026-11-22 ruling: four or more amide nitrogens under an acid)."""
    if len(principal) > _MAX_MANY_PRINCIPAL:
        return False            # the pairs grow as n squared: over the bound the reading stays as it was (no 'a' name)
    if any(nb.IsInRing() for c in principal for nb in mol.GetAtomWithIdx(c).GetNeighbors()):
        return False
    carbons = {a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == "C" and not a.IsInRing()}
    seen: set = set()
    for start in carbons:
        if start in seen:
            continue
        part, stack = set(), [start]
        while stack:
            here = stack.pop()
            if here in part:
                continue
            part.add(here)
            stack.extend(n.GetIdx() for n in mol.GetAtomWithIdx(here).GetNeighbors()
                         if n.GetIdx() in carbons and n.GetIdx() not in part)
        seen |= part
        if len(part & set(principal)) >= 3:
            return False
    return True


def _hanging_path(mol, ring_atoms, root):
    """The atoms of the part of the molecule that hangs from the ring atom ``root`` by one bond, in order from the atom bonded
    to the ring, when that part is an unbranched path of neutral atoms (no ring, no other attachment); else None."""
    part, previous = [], None
    here = root
    while True:
        part.append(here)
        onward = [n.GetIdx() for n in mol.GetAtomWithIdx(here).GetNeighbors()
                  if n.GetIdx() != previous and n.GetIdx() not in ring_atoms]
        ring_nb = [n.GetIdx() for n in mol.GetAtomWithIdx(here).GetNeighbors() if n.GetIdx() in ring_atoms]
        if len(onward) > 1 or (len(part) > 1 and ring_nb) or len(part) > _MAX_HEAVY_ATOMS:
            return None
        if not onward:
            return part
        previous, here = here, onward[0]


def a_substituent_chain_applies(mol) -> bool:
    """True when a chain that hangs from a ring by one bond has four or more heterounits between its carbon ends.

    (the Blue Book) gives the 'a' name to "four or more heterounits ... in a unbranched chain
    containing at least one carbon atom", ends the chain in carbon, so the atom bonded to the ring is
    outside the chain when it is a heteroatom ('tetraoxatridecan-13-yl' of a '(...)oxy' group), and the substituent
    group of the book's own example, 'N-(14-amino-3,6,9,12-tetraazatetradecan-1-yl)' ("since four heteroatoms are
    also present in the N-substituent group, it must also be named by skeletal replacement ('a') nomenclature"),
    is named the same way. The reading is conservative as the whole-chain one is: one neutral fragment, the hanging part an
    unbranched path of saturated atoms with a carbon at the free end, nothing else."""
    if mol is None or mol.GetNumHeavyAtoms() > _MAX_HEAVY_ATOMS or len(Chem.GetMolFrags(mol)) != 1:
        return False
    ring_atoms = {i for ring in mol.GetRingInfo().AtomRings() for i in ring}
    if not ring_atoms:
        return False
    for root in sorted({n.GetIdx() for i in ring_atoms for n in mol.GetAtomWithIdx(i).GetNeighbors()} - ring_atoms):
        if sum(1 for n in mol.GetAtomWithIdx(root).GetNeighbors() if n.GetIdx() in ring_atoms) != 1:
            continue
        part = _hanging_path(mol, ring_atoms, root)
        if part is None:
            continue
        # a terminal -OH / -SH is a suffix group on the chain's carbon end, not a unit of the chain ('...tetraoxatetradecan-1-ol')
        if (len(part) > 2 and mol.GetAtomWithIdx(part[-1]).GetSymbol() in ("O", "S")
                and mol.GetAtomWithIdx(part[-1]).GetDegree() == 1):
            part = part[:-1]
        atoms = [mol.GetAtomWithIdx(i) for i in part]
        if any(a.GetFormalCharge() or a.GetNumRadicalElectrons() or a.GetIsAromatic() for a in atoms):
            continue
        symbols = [a.GetSymbol() for a in atoms]
        if symbols[-1] != "C" or any(sym != "C" and sym not in _HETERO for sym in symbols):
            continue
        if any(b.GetBondType() != _SINGLE for a in atoms for b in a.GetBonds()):
            continue
        chain = part[1:] if symbols[0] != "C" else part
        # a nitrogen of the chain is read only for a whole chain (``_n_policy_ok``): here the units are carbon and chalcogens
        if chain and all(mol.GetAtomWithIdx(i).GetSymbol() == "C"
                         or (mol.GetAtomWithIdx(i).GetSymbol() in _CHALCOGEN and _plain(mol.GetAtomWithIdx(i)))
                         for i in chain):
            units = _heterounits(mol, chain)
            if units is not None and units >= 4 and mol.GetAtomWithIdx(chain[0]).GetSymbol() == "C":
                return True
    return False


@register(RULE)
def a_substituent_chain_name_check(mol, name) -> Optional[SpellingFailure]:
    """A failure when a chain of four or more heterounits hangs from a ring of ``mol`` and ``name`` has no 'a' block."""
    if not name or not a_substituent_chain_applies(mol) or names_an_a_chain(name):
        return None
    return SpellingFailure(
        RULE, "skeletal replacement 'a' name required: a chain hanging from a ring has four or more heterounits "
              "between its carbon ends (P-51.4.1.1, P-51.4.1.4), and the name has no 'a' prefix block on an acyclic stem")


#: an amide bond outside every ring: the acyl carbon and the nitrogen of a group that may hang from a ring through its N
_ACYCLIC_AMIDE = Chem.MolFromSmarts("[CX3;!R](=O)-!@[NX3]")
#: an amide that can be a principal characteristic group: an acyl on a ring nitrogen is a pseudoketone, a lactam a ring
#: ketone, and a hydrazide ranks below amides (the Blue Book: "11 Amides", "12 Hydrazides")
_CHAIN_AMIDE = Chem.MolFromSmarts("[CX3;!R](=O)-[NX3;!R;!$(N-N)]")


def _acyl_side(mol, carbon: int, nitrogen: int) -> set:
    """The atoms reached from ``carbon`` without crossing its bond to ``nitrogen``: the acyl side of that amide."""
    seen, todo = {carbon}, [carbon]
    while todo:
        at = todo.pop()
        for nb in mol.GetAtomWithIdx(at).GetNeighbors():
            i = nb.GetIdx()
            if i in seen or (at == carbon and i == nitrogen):
                continue
            seen.add(i)
            todo.append(i)
    return seen


def _amide_parents(mol, carbons) -> list:
    """The amide carbons ``carbons`` grouped by the parent that would carry them as suffixes: the acyclic carbons joined
    by bonds between acyclic carbons ('pentanediamide' of a Gln residue holds two), or the ring system of a ring
    carboxamide. Each group is (count, on a ring)."""
    ri = mol.GetRingInfo()
    systems = []
    for ring in ri.AtomRings():
        ring = set(ring)
        joined = [x for x in systems if x & ring]
        for x in joined:
            systems.remove(x)
            ring |= x
        systems.append(ring)
    groups = {}
    for c in carbons:
        ring_nb = [n.GetIdx() for n in mol.GetAtomWithIdx(c).GetNeighbors() if n.IsInRing()]   # 'piperidine-1-carboxamide' too
        if ring_nb:
            key = ("ring", next(i for i, x in enumerate(systems) if ring_nb[0] in x))
        else:
            seen, todo = {c}, [c]
            while todo:
                for nb in mol.GetAtomWithIdx(todo.pop()).GetNeighbors():
                    if nb.GetSymbol() == "C" and not nb.IsInRing() and nb.GetIdx() not in seen:
                        seen.add(nb.GetIdx())
                        todo.append(nb.GetIdx())
            key = ("chain", min(seen))
        groups[key] = groups.get(key, 0) + 1
    return [(n, key[0] == "ring") for key, n in groups.items()]


def _principal_amide_outside(mol, side: set, amide_carbons: set) -> bool:
    """With amides as the senior class, True when the principal amide parent lies outside the acyl side ``side``: it
    holds more amide suffixes than any parent on the side (the maximum number of principal characteristic
    groups), or as many and is a ring (rings are senior to chains). A tie between chains is not read."""
    inside = _amide_parents(mol, amide_carbons & side)
    outside = _amide_parents(mol, amide_carbons - side)
    if not outside:
        return False
    best_in = max((n for n, _ring in inside), default=0)
    best_out = max(n for n, _ring in outside)
    return best_out > best_in or (best_out == best_in and any(ring for n, ring in outside if n == best_out)
                                  and not any(ring for n, ring in inside if n == best_in))


def _acyl_acid_on_ring_nitrogen(mol, carbon: int, nitrogen: int):
    """The acyl side of the amide ``carbon``-``nitrogen`` read as its own acid: the C-N bond cut, an OH put on the acyl
    carbon, each double bond between two carbons outside a ring read as single (the chain, not its ene or ylidene
    terms, decides), stereo left out; None when the part does not sanitize."""
    part = Chem.RWMol(mol)
    part.RemoveBond(carbon, nitrogen)
    part.AddBond(carbon, part.AddAtom(Chem.Atom(8)), _SINGLE)
    for bond in part.GetBonds():
        if (bond.GetBondType() == _DOUBLE and not bond.IsInRing()
                and bond.GetBeginAtom().GetSymbol() == "C" == bond.GetEndAtom().GetSymbol()):
            bond.SetBondType(_SINGLE)
            bond.SetStereo(Chem.BondStereo.STEREONONE)
    try:
        Chem.SanitizeMol(part)
        held = next(ix for ix in Chem.GetMolFrags(part) if carbon in ix)
        return Chem.MolFromSmiles(Chem.MolFragmentToSmiles(part, held, isomericSmiles=False))
    except Exception:  # noqa: BLE001 -- a part the reading cannot build is not read
        return None


def a_acyl_chain_on_ring_applies(mol) -> bool:
    """True when an acyl group bonded through its amide nitrogen to a ring holds an 'a' chain: the acid of the acyl side
    (``_acyl_acid_on_ring_nitrogen``) is one that :func:`a_chain_applies` gives an 'a' PIN.

    (the Blue Book) names a substituent group of four heteroatoms by skeletal replacement ("since four
    heteroatoms are also present in the N-substituent group, it must also be named by skeletal replacement ('a')
    nomenclature"), and an amide nitrogen of the chain is a unit beside a group senior to amides ('methyl
    7,14,21,28-tetraacetamido-2,9,16,23-tetraoxo-3,10,17,24-tetraazatriacontan-30-oate'): an acylamino chain on a
    ring ('...-4,7,10,13-tetraoxo-3,6,9,12-tetraazadocosan-1-amido}benzamido...') is such a group. The whole-molecule
    reading does not see it (a ring stands between the chain and the principal group), and a chain that carries a
    double bond between carbons ('2-[2-(decanamido)but-2-enamido]but-2-enamido') is read as the saturated chain.
    counts the heteroatoms "when none of the heteroatoms constitute all or part of the principal
    characteristic group of the compound": the chain is read beside a group senior to amides (``_senior_carbons``), or
    beside an amide outside the acyl side that is the principal group (``_principal_amide_outside``), which leaves the
    chain an N-substituent ('16-amino-N-(14-amino-3,6,9,12-tetraazatetradecan-1-yl)-2,5,8,11,14-pentaazahexadecanamide',
    ). When the principal amide may be on the acyl side, one of the chain's own nitrogens may belong to it
    ('N-[2-oxo-2-({...piperidin-1-yl...}amino)ethyl]benzamide'; a Gln residue's 'pentanediamide'), and the chain is
    not read."""
    if mol is None or len(Chem.GetMolFrags(mol)) != 1 or not mol.GetRingInfo().NumRings():
        return False
    if sum(1 for a in mol.GetAtoms() if not a.IsInRing() and a.GetSymbol() in _HETERO) < 4:
        return False
    senior = bool(_senior_carbons(mol))
    amide_carbons = {m[0] for m in mol.GetSubstructMatches(_CHAIN_AMIDE)}
    for carbon, _oxygen, nitrogen in mol.GetSubstructMatches(_ACYCLIC_AMIDE):
        if not any(n.IsInRing() for n in mol.GetAtomWithIdx(nitrogen).GetNeighbors() if n.GetIdx() != carbon):
            continue
        if not senior and not _principal_amide_outside(mol, _acyl_side(mol, carbon, nitrogen), amide_carbons):
            continue
        acid = _acyl_acid_on_ring_nitrogen(mol, carbon, nitrogen)
        if acid is not None and a_chain_applies(acid):
            return True
    return False


@register(RULE)
def a_acyl_chain_on_ring_name_check(mol, name) -> Optional[SpellingFailure]:
    """A failure when an acyl group on a ring nitrogen of ``mol`` holds an 'a' chain and ``name`` has no 'a' block."""
    if not name or names_an_a_chain(name) or not a_acyl_chain_on_ring_applies(mol):
        return None
    return SpellingFailure(
        RULE, "skeletal replacement 'a' name required: an acyl group bonded to a ring through its amide nitrogen holds "
              "a chain of four or more heterounits (P-51.4.1.1, P-51.4.1.3), and the name has no 'a' prefix block on "
              "an acyclic stem")


#: the end of the word after an 'a' stem when the 'a' chain is a parent: the suffix of an acid, ester, acyl halide,
#: anhydride or peroxy acid ('...tetraazatriacontan-30-oate', the Blue Book; '...pentadec-2-enoic
#: acid'), or the alcohol word of an ester ('3,6,9,12,15,18,21,24,27-nonaoxahentriacontan-1-yl acetate', '...-1,14-diyl
#: diacetate'). The word runs to a space or the end without an enclosing mark: a prefix ('...-1-amido}',
#: '...-1-yl)amino') never matches.
_ACID_SUFFIX_AFTER_STEM = re.compile(r"[a-z0-9,\-]*?(?:o(?:ic acid|ate|yl |ic anhydride|peroxoic acid)|yl )")


def names_an_a_acid_parent(name: str) -> bool:
    """True when an 'a' block of ``name`` carries the acid (ester, acyl halide) suffix itself, or is the alcohol word of
    an ester: the 'a' chain is a parent, not a prefix ('...-tetraazapentadecan-1-amido}...propanoic acid' has the block on a prefix only)."""
    return bool(name) and any(_ACID_SUFFIX_AFTER_STEM.match(name, m.end()) for m in _A_NAME.finditer(name))


@register(RULE)
def a_chain_name_check(mol, name) -> Optional[SpellingFailure]:
    """A failure when ``mol`` is a chain that gives an 'a' PIN and ``name`` has no 'a' block; None when
    the rule does not apply (or is not read) or the name has the block. With a group senior to amides (an acid, its
    ester or acyl halide) the block must carry that group's suffix: puts the principal group on the
    parent, so an 'a' block on a prefix leaves the chain of the structure unnamed as the 'a' parent."""
    if not name or not a_chain_applies(mol):
        return None
    if _senior_carbons(mol):
        if names_an_a_acid_parent(name):
            return None
    elif names_an_a_chain(name):
        return None
    return SpellingFailure(
        RULE, "skeletal replacement 'a' name required: the acyclic chain has four or more heterounits, none "
              "of them part of the principal characteristic group (P-51.4.1.1), and the name has no 'a' prefix "
              "block on an acyclic stem")


@register('P-41')
def a_chain_cation_parent_check(mol, name) -> Optional[SpellingFailure]:
    """A failure when ``name`` gives an 'a' block the acid or ester suffix (:func:`names_an_a_acid_parent`) of a cation:
    one fragment with a group senior to amides, an unpaired positive charge and no unpaired negative one. Cations are
    senior to acids (classes 6 and 7), so the cation is the parent and the acid or ester a
    prefix ('3-ethoxy-N,N,N-trimethyl-3-oxopropan-1-aminium bromide (PIN)', under "Esters cited
    as prefixes"; '4-carboxy-1-methylpyridin-1-ium chloride (PIN)', the 'carboxy' prefix of)."""
    if (not name or mol is None or len(Chem.GetMolFrags(mol)) != 1 or not names_an_a_acid_parent(name)
            or Chem.GetFormalCharge(mol) <= 0 or not _senior_carbons(mol) or _unpaired_charges(mol) != {1}):
        return None
    return SpellingFailure('P-41', "beside a cation the acid or ester is a prefix: an 'a' name with the acid or ester "
                                   "as its parent is not the PIN")


def _principal_amine_with_a_branch(mol) -> bool:
    """A neutral acyclic amine whose one nitrogen (single bonds to carbons only, no OH or SH in the molecule) carries
    a branch that is an 'a' chain: four or more separate O or S atoms on a carbon path from the nitrogen's carbon."""
    if mol is None or mol.GetRingInfo().NumRings() or len(Chem.GetMolFrags(mol)) != 1:
        return False
    if any(a.GetFormalCharge() or a.GetNumRadicalElectrons() for a in mol.GetAtoms()):
        return False
    nitrogens = [a for a in mol.GetAtoms() if a.GetSymbol() == "N"]
    if len(nitrogens) != 1 or any(n.GetSymbol() != "C" for n in nitrogens[0].GetNeighbors()):
        return False
    if any(a.GetSymbol() in ("O", "S") and a.GetDegree() == 1 for a in mol.GetAtoms()):
        return False
    n_idx = nitrogens[0].GetIdx()
    for nb in nitrogens[0].GetNeighbors():
        branch, stack = set(), [nb.GetIdx()]
        while stack:
            a = stack.pop()
            if a in branch or a == n_idx:
                continue
            branch.add(a)
            stack.extend(x.GetIdx() for x in mol.GetAtomWithIdx(a).GetNeighbors())
        if sum(1 for i in branch if mol.GetAtomWithIdx(i).GetSymbol() in ("O", "S")) >= 4:
            return True
    return False


_A_AMINE_PARENT = re.compile(_A_NAME.pattern + r"an-\d+-amine$")


@register(RULE)
def a_chain_amine_parent_check(mol, name) -> Optional[SpellingFailure]:
    """A failure when the principal amine of ``mol`` has an 'a' chain on its nitrogen and the parent of ``name`` is
    not an 'a' chain: makes the 'a' chain the parent ('N-methyl-N-(2,5,8,11-tetraoxatridecan-13-yl)-
    2,5,8,11-tetraoxatridecan-13-amine'); an 'a' block only inside a prefix of a substitutive parent is not the PIN."""
    if not name or not _principal_amine_with_a_branch(mol) or _A_AMINE_PARENT.search(name):
        return None
    return SpellingFailure(
        RULE, "the parent of a principal amine with an 'a' chain on its nitrogen is that 'a' chain (P-51.4.1.1)")


# --- cations ------------------------------------------------------------------------------------------

#: an onium centre that counts as one skeletal heteroatom: element -> its number of carbon neighbours
_ONIUM_CENTRES = {"S": 3, "Se": 3, "Te": 3, "P": 4, "As": 4}


def _onium_centre(atom) -> bool:
    return (atom.GetFormalCharge() == 1 and _ONIUM_CENTRES.get(atom.GetSymbol()) == atom.GetDegree()
            and all(n.GetSymbol() == "C" for n in atom.GetNeighbors()))


#: the chain ends of ("terminated by C or one of the following heteroatoms: P, As, Sb, Bi, Si, Ge,
#: Sn, Pb, B, ...") that this reading knows
_ONIUM_ENDS = frozenset({"C", "As"}) | _END_HETERO
#: the onium centres in the seniority order of classes ((c), "N > P > As > ... > O > S > Se > Te")
_CENTRE_ORDER = ("P", "As", "S", "Se", "Te")
#: the cations this reading reads (base value: a larger one costs a path search per candidate name)
_ONIUM_MAX_HEAVY_ATOMS = 60


def onium_a_chain_applies(mol) -> bool:
    """True when the cation of ``mol`` (the whole molecule, or the one cationic part of a salt whose other parts are
    anions) has an 'a' PIN by method (1) (``### SKELETAL REPLACEMENT ('a') NOMENCLATURE FOR
    CATIONS``, the Blue Book): no radical, no charged atom but onium centres and the charge-separated neutral
    groups off them (nitro, N-oxide: :func:`_charge_partners`; an aminium nitrogen is the principal group), and
    an 'a' path (:func:`_onium_a_path`) that is the parent ('3,12-dimethyl-6,9-dioxa-3,12-dithiatetradecane-3,12-diium
    (PIN)'). The parent is chosen by ``## CHOICE OF A PARENT STRUCTURE`` "in order": (a)
    the most cationic centres, then (c) the most senior centres, "N > P > As > ... > O > S > Se > Te" ('[6-(dimethyl-
    sulfaniumyl)hexyl]tri(methyl)phosphanium (PIN) ... P > S'), then (d) the general criteria, where the 'a'
    chain beats a lone centre (the longer chain) and a ring beats the chain (:func:`_onium_rank`). What lies off the
    path is a prefix, a ring too ('4-cyclohexyl-8-methyl-4-oxo-3,5-dioxa-8-thia-4λ5-phosphatetradecan-8-ium iodide
    (PIN)'); beside the cation an acid is one ('carboxy')."""
    if mol is None:
        return False
    parts = Chem.GetMolFrags(mol, asMols=True)
    cations = [p for p in parts if Chem.GetFormalCharge(p) > 0]
    if len(cations) != 1 or any(Chem.GetFormalCharge(p) >= 0 for p in parts if p is not cations[0]):
        return False
    cation = cations[0]
    if cation.GetNumHeavyAtoms() > _ONIUM_MAX_HEAVY_ATOMS:
        return False
    centres = {a.GetIdx() for a in cation.GetAtoms() if _onium_centre(a)}
    if not centres or any(a.GetNumRadicalElectrons() or (a.GetFormalCharge() and a.GetIdx() not in centres and not (
            _charge_partners(a) and all(p.GetIdx() not in centres for p in _charge_partners(a))))
            for a in cation.GetAtoms()):
        return False
    ends = [a.GetIdx() for a in cation.GetAtoms() if a.GetSymbol() in _ONIUM_ENDS and not a.IsInRing()]
    paths = [Chem.GetShortestPath(cation, start, end) for i, start in enumerate(ends) for end in ends[i + 1:]]
    paths = [path for path in paths if _onium_a_path(cation, path, centres)]
    if not paths:
        return False
    best = max(_onium_rank(cation, centres & set(path)) for path in paths)
    lone = [_onium_rank(cation, {i}) for i in centres if not cation.GetAtomWithIdx(i).IsInRing()]
    rings = [_onium_rank(cation, held) for held in _ring_system_centres(cation, centres)]
    return all(best >= other for other in lone) and all(best > other for other in rings)


def _onium_rank(cation, held) -> tuple:
    """The rank of a parent that holds the onium centres ``held``: (a) their number, then (c) their
    number per element in the order of classes."""
    symbols = [cation.GetAtomWithIdx(i).GetSymbol() for i in held]
    return (len(symbols),) + tuple(symbols.count(e) for e in _CENTRE_ORDER)


def _ring_system_centres(cation, centres) -> list:
    """The onium centres of each ring system (rings joined by a shared atom) that holds any."""
    systems = []
    for ring in cation.GetRingInfo().AtomRings():
        system = set(ring)
        for other in [s for s in systems if s & system]:
            systems.remove(other)
            system |= other
        systems.append(system)
    return [centres & system for system in systems if centres & system]


def _onium_a_path(cation, path, centres) -> bool:
    """A path of acyclic atoms (an acyclic path between two atoms is the only one) with four or more units, no two
    adjacent; a unit is an onium centre, a plain skeletal heteroatom (:func:`_plain`, an amine nitrogen too) or a
    neutral As with single bonds ('arsa'). An amide nitrogen or an ester oxygen is no unit beside a cation (USER ruling
    2026-12-18); an -O-P-O- run (three units by) is not read here."""
    atoms = [cation.GetAtomWithIdx(i) for i in path]
    if any(a.IsInRing() for a in atoms):
        return False
    hetero = [k for k, a in enumerate(atoms) if a.GetSymbol() != "C"]
    if any(atoms[k].GetIdx() not in centres and not _plain(atoms[k]) and not _neutral_arsenic(atoms[k])
           for k in hetero):
        return False
    return len(hetero) >= 4 and all(b - a > 1 for a, b in zip(hetero, hetero[1:]))


def _neutral_arsenic(atom) -> bool:
    return (atom.GetSymbol() == "As" and not atom.GetFormalCharge() and not atom.GetIsAromatic()
            and not atom.GetNumRadicalElectrons() and all(b.GetBondType() == _SINGLE for b in atom.GetBonds()))


@register("P-73.4")
def onium_a_chain_name_check(mol, name) -> Optional[SpellingFailure]:
    """A failure when the cation of ``mol`` has an 'a' PIN (:func:`onium_a_chain_applies`) and ``name`` has no 'a'
    block: the substitutive '{2-[2-(2-methoxyethoxy)ethoxy]ethyl}di(methyl)sulfanium iodide' is not the PIN."""
    if not name:
        return None
    # the 'a' block must stand in the cation word: an anion word ('... 3,6,9,12-tetraoxatridecanoate') carries its own
    cation_words = " ".join(word for word in name.split() if "ium" in word) or name
    if names_an_a_chain(cation_words) or not onium_a_chain_applies(mol):
        return None
    return SpellingFailure(
        "P-73.4", "skeletal replacement 'a' name required: the cation has four heteroatoms on a chain with an onium "
                  "centre among them (P-73.4 method (1)), and the name has no 'a' prefix block")


# --- an unbranched ether run anywhere in the molecule --------------------------------------------------------------

def _ether_atom(atom) -> bool:
    """An O or S of an ether: two single bonds to saturated acyclic carbons, neutral, not in a ring."""
    if atom.GetSymbol() not in ("O", "S") or atom.GetDegree() != 2 or atom.IsInRing() or atom.GetFormalCharge():
        return False
    return all(b.GetBondType() == _SINGLE for b in atom.GetBonds()) and all(
        nb.GetSymbol() == "C" and not nb.IsInRing() and nb.GetFormalCharge() == 0
        and all(b.GetBondType() == _SINGLE for b in nb.GetBonds()) for nb in atom.GetNeighbors())


def _plain_ch2(atom) -> bool:
    return (atom.GetSymbol() == "C" and atom.GetDegree() == 2 and not atom.IsInRing() and atom.GetFormalCharge() == 0
            and atom.GetTotalNumHs() == 2 and not atom.GetIsotope())


#: an atom of a group cited as a suffix (an acid and its derivatives, an aldehyde or ketone, an OH or SH, an amine, a
#: nitrile, an imine)
_SUFFIX_ATOM = Chem.MolFromSmarts(
    '[$([#6]=[O,S,N]),$([OX2H1]),$([SX2H1]),$([NX3;!$(N-[#6,#16,#15]=[O,S,N]);!$(N-[#7,#8])]),$([#6]#[NX1])]')


def _end_counts(mol, carbon, outer_x, suffix_atoms) -> bool:
    """Whether the ether atom ``outer_x`` at an end of a run counts as a unit of an 'a' chain: not when its carbon
    ``carbon`` carries groups cited as suffixes on two or more branches besides the run. No unbranched chain through
    the run can then hold every suffix (the Blue Book), so the parent lies elsewhere, and the run is
    a substituent whose chain ends at the carbon after ``outer_x``:
    '2-{2-[2-(2-methoxyethoxy)ethoxy]ethoxy}propane-1,3-diol' keeps three units. Only the plain reader
    ``ether_run_units`` uses it: ``branched_ether_run`` keeps such a parent out by its carbon branches instead."""
    branches = 0
    for nb in mol.GetAtomWithIdx(carbon).GetNeighbors():
        if nb.GetIdx() == outer_x:
            continue
        seen, stack = {carbon, nb.GetIdx()}, [nb.GetIdx()]
        while stack:
            here = stack.pop()
            for n2 in mol.GetAtomWithIdx(here).GetNeighbors():
                if n2.GetIdx() not in seen:
                    seen.add(n2.GetIdx())
                    stack.append(n2.GetIdx())
        if (seen - {carbon}) & suffix_atoms:
            branches += 1
    return branches < 2


def ether_run_units(mol) -> int:
    """The largest number of ether O/S units in one run C-X-(CH2)n-X-...-X-C of ``mol``, where every carbon between
    two ether atoms is a plain CH2 (no branch, no ring, no charge) and the end carbons are saturated and acyclic: a
    run of this kind is an unbranched chain of heterounits ending in carbon, which an 'a' name expresses wherever it
    stands in the molecule (the Blue Book; "since four heteroatoms are also present in the
    N-substituent group, it must also be named by skeletal replacement ('a') nomenclature"; the alkyl word of
    an ester)."""
    ethers = [a.GetIdx() for a in mol.GetAtoms() if _ether_atom(a)]
    suffix_atoms = {m[0] for m in mol.GetSubstructMatches(_SUFFIX_ATOM)}
    best = 0
    seen = set()
    for start in ethers:
        if start in seen:
            continue
        # walk the run both ways from ``start`` over plain CH2 bridges to the next ether atom
        run = {start}
        frontier = [start]
        while frontier:
            here = frontier.pop()
            for nb in mol.GetAtomWithIdx(here).GetNeighbors():
                prev, bridge = here, nb.GetIdx()
                path = []
                while _plain_ch2(mol.GetAtomWithIdx(bridge)):
                    path.append(bridge)
                    onward = [n.GetIdx() for n in mol.GetAtomWithIdx(bridge).GetNeighbors() if n.GetIdx() != prev]
                    prev, bridge = bridge, onward[0]
                if path and bridge in ethers and bridge not in run:
                    run.add(bridge)
                    frontier.append(bridge)
        seen |= run
        units = len(run)
        for x in run:              # the end atoms of the run: an ether atom with a neighbour that is no bridge
            for nb in mol.GetAtomWithIdx(x).GetNeighbors():
                if not _plain_ch2(nb) or not any(
                        y in run and y != x for y in _run_partner(mol, x, nb.GetIdx(), ethers)):
                    if not _end_counts(mol, nb.GetIdx(), x, suffix_atoms):
                        units -= 1
                        break
        best = max(best, units)
    return best


def _run_partner(mol, x, first, ethers):
    """The ether atom reached from ``x`` over the plain CH2 bridge that starts at ``first`` (empty when none)."""
    prev, here = x, first
    while _plain_ch2(mol.GetAtomWithIdx(here)):
        onward = [n.GetIdx() for n in mol.GetAtomWithIdx(here).GetNeighbors() if n.GetIdx() != prev]
        prev, here = here, onward[0]
    return [here] if here in ethers else []


# --- an ether run over branched carbons ---------------------------------------------------------------------------

#: the centre of an acid other than a carboxylic acid (sulfonic, sulfinic, phosphonic, boronic ...), of its salt or of
#: a derivative (an ester, amide or halide: a sulfonamide, a sulfonate or phosphonate ester, a sulfonyl chloride), and
#: a cationic centre (an onium; not the N of a nitro group, an N-oxide, an azide or a diazonium group): groups a chain
#: must hold to be the parent, beside the suffix groups of ``_SUFFIX_ATOM``
_ACID_OR_ONIUM = Chem.MolFromSmarts(
    "[$([S,Se,Te,P,As,Sb,B]-[OX2H1,OX1-,SX2H1]),"
    "$([S,Se,Te,P,As,Sb;$(*=[O,S,N]);$(*-[O,N,F,Cl,Br,I])]),"
    "$([#7+,#15+,#33+,#51+,#16+,#34+,#52+,#8+;!$(*~[#8-]);!$(*=[#7,#8]);!$(*#*);!$(*-[#7-])])]")


def _run_carbon(atom) -> bool:
    """A carbon of a branched ether run: saturated, acyclic, neutral and unlabelled, with fewer than three heteroatom
    neighbours (an ortho carbon stays out, as on the whole-chain reading)."""
    return (atom.GetSymbol() == "C" and not atom.IsInRing() and atom.GetFormalCharge() == 0 and not atom.GetIsotope()
            and all(b.GetBondType() == _SINGLE for b in atom.GetBonds())
            and sum(1 for n in atom.GetNeighbors() if n.GetSymbol() not in ("C", "H")) < 3)


def _tree_flag(memo, mol, host, first, leaf, through):
    """A flag of the branch that starts at ``first`` off ``host``, built over its atoms from the leaves: ``leaf(atom)``
    is True, False or None (look further), and the walk passes only ``through(atom)`` atoms, which are acyclic, so
    the branches of one atom are disjoint and each (host, first) pair is read once."""
    stack = [(host, first, False)]
    while stack:
        h, f, expanded = stack.pop()
        if (h, f) in memo:
            continue
        atom = mol.GetAtomWithIdx(f)
        value = leaf(atom)
        if value is not None or not through(atom):
            memo[(h, f)] = bool(value)
            continue
        kids = [n.GetIdx() for n in atom.GetNeighbors() if n.GetIdx() != h]
        if expanded:
            memo[(h, f)] = any(memo[(f, c)] for c in kids)
        else:
            stack.append((h, f, True))
            stack.extend((f, c, False) for c in kids if (f, c) not in memo)
    return memo[(host, first)]


class _BranchedRun:
    """The paths of ether atoms and run carbons of ``mol`` (a forest: the path between two atoms is unique, and a
    branch off a path hangs from one path atom)."""

    def __init__(self, mol):
        self.mol = mol
        self.ether = {a.GetIdx() for a in mol.GetAtoms() if _ether_atom(a)}
        self.carbon = {a.GetIdx() for a in mol.GetAtoms() if _run_carbon(a)}
        nodes = self.ether | self.carbon
        self.adj = {i: [n.GetIdx() for n in mol.GetAtomWithIdx(i).GetNeighbors() if n.GetIdx() in nodes]
                    for i in nodes}
        # one principal atom per group: the OH or SH of an acid of ``_ACID_OR_ONIUM`` counts with its centre
        centres = {m[0] for m in mol.GetSubstructMatches(_ACID_OR_ONIUM)}
        self.principal = centres | {
            m[0] for m in mol.GetSubstructMatches(_SUFFIX_ATOM)
            if mol.GetAtomWithIdx(m[0]).GetSymbol() not in ("O", "S")
            or not any(n.GetIdx() in centres for n in mol.GetAtomWithIdx(m[0]).GetNeighbors())}
        # per fragment: the principal atoms a path can hold (a heteroatom next to it), or None when one is a carbon
        self.groups = {}
        for k, frag in enumerate(Chem.GetMolFrags(mol)):
            found = [i for i in frag if i in self.principal]
            count = None if any(mol.GetAtomWithIdx(i).GetSymbol() == "C" for i in found) else len(found)
            self.groups.update((i, count) for i in frag)
        self.held = {i: sum(1 for n in mol.GetAtomWithIdx(i).GetNeighbors() if n.GetIdx() in self.principal)
                     for i in nodes}
        self._group, self._unplain = {}, {}

    def group_branch(self, host, first) -> bool:
        """Whether the acyclic carbon branch that starts at ``first`` off ``host`` holds a principal atom (next to one
        of its carbons)."""
        def leaf(atom):
            if atom.GetIdx() in self.principal:
                return True
            return None if atom.GetSymbol() == "C" and not atom.IsInRing() else False
        return _tree_flag(self._group, self.mol, host, first, leaf, lambda atom: True)

    def clean(self, host, *on_path) -> bool:
        """No carbon branch of ``host`` besides the path atoms ``on_path`` holds a principal atom: the chain could
        not hold every suffix group, and a carbon branch stays a branch however the path goes on."""
        return not any(nb.GetSymbol() == "C" and not nb.IsInRing() and nb.GetIdx() not in on_path
                       and self.group_branch(host, nb.GetIdx()) for nb in self.mol.GetAtomWithIdx(host).GetNeighbors())

    def _plain_atom(self, atom) -> bool:
        """An atom of an alkyl or alkoxy prefix of the chain."""
        if atom.IsInRing() or atom.GetFormalCharge() or atom.GetIdx() in self.principal:
            return False
        symbol = atom.GetSymbol()
        if symbol in _HALOGEN or symbol == "H":
            return True
        if symbol in ("O", "S"):
            return atom.GetIdx() in self.ether
        if symbol != "C":
            return False
        # an ortho carbon stays out; a chalcogen on an unsaturated carbon is no ether unit, so its branch is not plain
        return sum(1 for n in atom.GetNeighbors() if n.GetSymbol() in _CHALCOGEN) < 3

    def other(self, host, *on_path) -> bool:
        """Whether a branch of ``host`` besides ``on_path`` is neither an alkyl or alkoxy prefix nor a branch whose
        first atom is a ring atom or a heteroatom that is no ether unit."""
        for nb in self.mol.GetAtomWithIdx(host).GetNeighbors():
            first = nb.GetIdx()
            if first in on_path or nb.IsInRing() or (nb.GetSymbol() != "C" and first not in self.ether):
                continue
            if _tree_flag(self._unplain, self.mol, host, first,
                          lambda atom: None if self._plain_atom(atom) else True, lambda atom: True):
                return True
        return False


def branched_ether_run(mol) -> bool:
    """Whether ``mol`` holds a chain of four or more ether units between carbon ends whose carbons are saturated and
    acyclic but may carry branches (the methyl of a propylene glycol unit, an acetal CH(CH3), a glycerol CH). Such a
    chain takes an 'a' name wherever it stands (the N-substituent group; the alkyl word of an ester,
    ; a branch on the chain, '7,7-bis[(2-butoxyethoxy)methyl]-3,6,10,13-tetrathiapentadecane-1,15-dioic acid
    (PIN)') when no principal group sits on a carbon branch off it, and when it is the parent chain (it holds
    every principal group of its fragment) or the chain of a substituent that holds its free valence (every
    branch that is no alkyl or alkoxy prefix hangs from it directly, through a ring atom or a heteroatom that is no
    ether unit): the principal chain of a substituent holds the free valence ('10-(1,3,5,7-tetrasilanonan-1-yl)-
    2,5,7,9-tetrasilaundecan-11-yl (preferred prefix)'; the N-substituent group of three heteroatoms "must be
    named substitutively"). Every ether atom of such a chain is a unit of it. Left unread (no flag): a
    nitrogen unit; a ring atom, a multiple bond, a 13C-labelled carbon or a carbon with three heteroatoms (an ortho
    ester or perhalo carbon) on the chain; a principal group at a chain end that the run carbons cannot hold (an acid,
    aldehyde, ketone or nitrile carbon); a principal group on a carbon branch off the chain.

    One walk from each path end: an end is a carbon next to an atom that is no run carbon (a longer tail of run
    carbons only moves prefix atoms onto the path); the branches of an inner atom are final, so a walk stops when one
    of them holds a principal group on a carbon branch, or fails the substituent reading in a fragment the path
    cannot be the parent of."""
    run = _BranchedRun(mol)
    if len(run.ether) < 4:
        return False
    ends = {i for i in run.carbon if any(n.GetIdx() not in run.carbon for n in mol.GetAtomWithIdx(i).GetNeighbors())}
    for start in sorted(ends):
        groups = run.groups[start]
        # here, prev, ether atoms, principal atoms held, a branch that fails the substituent reading
        stack = [(start, -1, 0, run.held[start], False)]
        while stack:
            here, prev, units, held, other = stack.pop()
            if (here in ends and start < here and units >= 4 and run.clean(here, prev)
                    and ((groups and held == groups) or not (other or run.other(here, prev)))):
                return True
            for nxt in run.adj[here]:
                if nxt == prev or not run.clean(here, prev, nxt):
                    continue
                fails = other or run.other(here, prev, nxt)
                if fails and not groups:
                    continue                    # neither the parent chain nor a chain that holds its free valence
                stack.append((nxt, here, units + (nxt in run.ether), held + run.held[nxt], fails))
    return False


@register(RULE)
def a_ether_run_name_check(mol, name) -> Optional[SpellingFailure]:
    """A failure when ``mol`` holds an unbranched run of four or more ether units (``ether_run_units``) or a run over
    branched carbons (``branched_ether_run``) and ``name`` has no 'a' block."""
    if not name or mol is None or names_an_a_chain(name):
        return None
    if re.search(r"(?<!phos)phane", name) or (ether_run_units(mol) < 4 and not branched_ether_run(mol)):
        return None
    if a_chain_applies(mol) or a_substituent_chain_applies(mol):
        return None                     # read by the whole-chain and hanging-chain checks above
    return SpellingFailure(
        RULE, "skeletal replacement 'a' name required: an unbranched chain has four or more ether units between carbon "
              "ends, and the name has no 'a' prefix block on an acyclic stem")
