"""Carbohydrates and their derivatives, which carry no PIN label (decision 2026-12-17, a review and the Blue Book).

``is_carbohydrate_derivative(mol)`` is True when the molecule holds a carbohydrate unit by the Blue Book's own
definitions and is not exempt; ``no_pin_carbohydrate(structure)`` is the namer's label step's test (a SMILES string or
an RDKit molecule). The name of such a compound is a verified systematic name at most, as for the other no-PIN-status
classes of ``namer.Orthonym._tier_row_and_pin_form``. Line numbers are the Blue Book. Record:
internal notes

WHY THE CLASS HAS NO PIN
  "INTRODUCTION" "Preferred IUPAC names (PINs) are not identified for the compounds in this Chapter."
  "SCOPE OF NOMENCLATURE FOR ORGANIC COMPOUNDS" "IUPAC preferred names for Natural Products and related
  compounds are outside the scope of this book."

WHAT A CARBOHYDRATE IS
  "Carbohydrates" "The generic term 'carbohydrates' includes monosaccharides, oligosaccharides, and
  polysaccharides as well as substances derived from monosaccharides by reduction of the carbonyl group (alditols), by
  oxidation of one or more terminal groups to carboxylic acids, or by replacement of one or more hydroxy group(s) by a
  hydrogen atom, an amino group, a thiol group, or similar heteroatomic groups. It also includes derivatives of these
  compounds."

RULE C (the chain; every unit)
  C1 an unbranched carbon chain, branches being C-substituents: "Monosaccharides" "polyhydroxy
     aldehydes H-[CHOH]n-CHO or polyhydroxy ketones H-[CHOH]m-CO-[CHOH]n-H"; "" "The carbon atoms of
     a monosaccharide are numbered consecutively"; "" "The compound is named as a C-substituted
     monosaccharide" ('2-C-phenyl-beta-D-glucopyranose').
  C2 four or more chain carbons: "" "A 'systematic carbohydrate nomenclature' has been developed that
     is applicable to compounds with four or more carbon atoms".  The three-carbon compounds carry printed marks
     ('propane-1,2,3-triol (PIN)', '2,3-dihydroxypropanoic acid (PIN)', the glyceraldehyde name,
     'propane-1,2,3-triyl triacetate (PIN)'). NO upper bound: the book gives none ("Names of aldoses
     having more than six carbon atoms are formed in two ways"; stems to 'decose').
  C3 no chain carbon lies on a ring made of carbon atoms only: the chain is the acyclic one of and
     "" "the structures of the parent monosaccharides in their acyclic form"; ""
     "Cyclitols are generally not regarded as carbohydrates."
  C4 a hydroxy-derived position is a chain carbon bonded to O, N, or divalent S or Se: :52683 above ("an amino group,
     a thiol group, or similar heteroatomic groups"; "" 'thio', 'seleno'); a lambda-sulfur atom is no
     thiol (the preferred prefixes of stay out); a halogen makes a deoxy position ("" "The compound
     is named as a substituted derivative of a deoxy sugar", '2-bromo-2-deoxy-alpha-D-glucopyranose').

  C5 no ring closes through a C-substituent: in every ring that holds a chain carbon, no carbon-carbon bond joins a
     chain carbon to a carbon outside the chain. The chain is acyclic ("in their acyclic form"); the book
     closes rings on it through oxygen only: "" "Most monosaccharides exist as cyclic hemiacetals or
     hemiketals"; "" "An intramolecular ether ... formally arising by elimination of water from
     two hydroxy groups"; "" "bridging substitution for example, 2,3-O-methylene"; and its C-substituted
     examples carry open or aryl groups only (phenyl, bromo, acetamido, cyclohexyl).
     The book names such fused skeletons by fusion nomenclature and marks them: ""
     'hexahydro-2H,5H-pyrano[2,3-b]pyran (PIN)', "" 'hexahydro-2H-[1,4]dithiepino[2,3-c]furan (PIN)'.
     C3 is the all-carbon case of the same rule.

RULE R (ring unit with an anomeric carbon: aldoses, ketoses, glycosides, glycosyl compounds)
  R1 a five- or six-membered ring with one ring oxygen (or S/Se), the other ring atoms saturated carbons:
     "Ring size" "those with five and six members, including an oxygen atom, prevail and are
     discussed in this Section"; "" "Cyclic hemiacetals or hemiketals of sugars with a five-membered
     ring (oxolane or tetrahydrofuran) ring are called 'furanoses', those with a six-membered ring (oxane or
     tetrahydropyran) ring 'pyranoses'"; ring S/Se "" "Replacement of the ring oxygen atom of the
     cyclic form of an aldose or ketose by sulfur, selenium, or tellurium is indicated in the same way".
  R2 the anomeric carbon: a ring carbon next to the ring heteroatom with a second, exocyclic, single-bonded O, N, S,
     Se or halogen: "" "The term 'potential aldehydic group' refers to the hemiacetal group arising
     from ring closure"; "" "Glycosides are mixed acetals (ketals) derived from cyclic forms of
     monosaccharides"; "" "N-Glycosyl derivatives are named as glycosylamines"; ""
     "Glycosyl halides and pseudohalides".
  R3 'polyhydroxy': besides the anomeric carbon at least TWO chain carbons are hydroxy-derived positions; the
     ring-heteroatom carbon is one ("a long bond joining the original aldehydic or ketonic group to the oxygen
     atom included in the ring"). Deoxy positions are otherwise free ("one or more hydroxy group(s) by a
     hydrogen atom"; '3,4,6-trideoxy-3-(dimethylamino)-D-xylo-hexose'). [The count 'two' reads 'poly'.]
  R4 at least one of the single-bonded O/N/S/Se atoms on the chain is not a ring atom: the book prints (PIN)
     on four ring skeletons whose only heteroatoms are ring atoms, each a formal anhydride or acetal of a sugar chain:
     '(1S,2R,4R,5S)-3,6,8-trioxatricyclo[3.2.1.02,4]octane (PIN)', the hexaoxadispiroter[bicyclo[3.2.1]octane]
     , the dioxadispiro pyran, 'hexahydro-2H-[1,4]dithiepino[2,3-c]furan'.
     [Backed by those marks; "" otherwise counts anhydrides as derivatives.]
  D1 NO SENTENCE BACKS THIS ONE.  At most three chain carbons are deoxy positions, the chain being the ring carbons
     and the carbon chain that leaves each of the two ring carbons next to the ring heteroatom: the longest path of
     saturated or C=O carbons, read to a depth of six; an aromatic or C=C carbon or a carbocycle is a C-substituent. The book sets no limit (
     "one or more"); three is the most its examples show ('3,4,6-trideoxy-3-(dimethylamino)-D-xylo-hexose',
     '3,6,10-trideoxy-L-threo-L-talo-decose'). Without it every hemiketal and spiroketal ring of a polyketide
     with one more oxygen is a 'polydeoxy ulose'.  It replaces the sketch's 'half of the carbons' and '12 carbons'.

RULE A (ring unit without an anomeric carbon: anhydroalditols, C-glycosyl compounds, aldonolactones)
  the ring of R1 (a ring C(=O) next to the ring O allowed), and EVERY chain carbon a hydroxy-derived position, R4 too:
  "" "An intramolecular ether (commonly called an intramolecular anhydride), formally arising by
  elimination of water from two hydroxy groups of a single molecule of a monosaccharide (aldose, ketose) or
  monosaccharide derivative" ('1,5-anhydro-D-galactitol (2R,3R,4R,5S)-2-(hydroxymethyl)oxane-3,4,5-triol');
  "C-Glycosyl compounds"; "" lactones ('D-glucono-1,5-lactone').
  'Every' is the formula of as written; deoxy members of this rule are NOT caught (a stated limit).

RULE O (open-chain unit: aldoses, ketoses, alditols, aldonic, ketoaldonic, uronic and aldaric acids and their
        acid derivatives)
  O1 an acyclic chain (C1, C2 >= 4) in which EVERY carbon is a hydroxy-derived position or a C=O / C#N carbon:
     (formula); alditols and ""; acids ""; acid
     derivatives "" "They can form salts, esters, anhydrides, acyl groups and acid halides and
     pseudohalides, amides, hydrazides, nitriles and chalcogen analogues" ('L-xylonamide').
     A branch on a middle carbon is a C-substituent; a saturated acyclic carbon on an END carbon continues
     the chain as a deoxy position, and the unit is then not counted.
     NO deoxy position: the book prints a (PIN) on a name with 2,3-dihydroxybutyl groups, so a chain with a
     deoxy end is not withheld; deoxy open-chain sugars are NOT caught (a stated limit).
  O2 'polyhydroxy': at least two chain carbons are saturated carbons with a single-bonded O/N/S/Se.
  O3 not the four-carbon chain with an acid carbon at both ends: "" '2,3-dihydroxybutanedioic acid
     (PIN)' (tartaric acid, the aldaric acid of erythrose and threose).
  O4 not a chain with an acid carbon at an end and an N on the next chain carbon (an alpha-amino acid, its esters,
     amides and peptides): amino acids are named in "AMINO ACIDS AND PEPTIDES", "Systematic
     substitutive names" "When not denoted by a retained name, amino acids receive systematic substitutive names
     constructed by applying the principles, rules and conventions of substitutive nomenclature", and the decision of
     2026-12-17 leaves amino acids and peptides as they were (SUGAR-PIN-REVIEW.md: "cyclitols/amino acids untouched").
     The book reads such a chain both ways ("an amino group"; '2-amino-2-deoxy' aldonic acids); the amino-acid
     reading is kept.

EXEMPT (USER decision 2026-12-17, lane K: nucleosides and nucleotides keep the label)
  N1 a furanose unit (ring O) whose anomeric carbon is single-bonded to a ring nitrogen of another ring is not counted.
     This is the core that lane K's producer perceives (rules/nucleosides._iter_cores: "one ring C (the anomeric C1')
     is bonded to a ring nitrogen of an N-heterocycle"). The book's own list is narrower: "RETAINED NAMES OF
     NUCLEOSIDES" (adenosine, guanosine, inosine, xanthosine, cytidine, thymidine, uridine), ""
     "Nucleosides having retained names can be fully substituted on the purine or pyrimidine ring ... The
     ribofuranosyl component may be modified as prescribed for carbohydrates"; NUCLEOSIDE_BASE = 'purine_pyrimidine'
     gives that reading. A pyranosyl-N compound is an N-glycosyl compound, not exempt. Phosphates need no
     clause: an ester on the unit does not change the unit (""). A second, non-nucleoside unit in the
     molecule (a nucleotide sugar, NAD's second ribose under 'purine_pyrimidine') still counts.

LIMITS (stated, not hidden)
  false-PIN direction (not caught): rings with a C=C (glycals, ascorbic acid), septanoses, lactams, deoxy members of
    rules A and O, a sugar whose every oxygen is a ring atom (a full acetonide without C=O), a C-alkyl glycoside.
  lost-PIN direction (caught, arguable): R3 fires on a 2-alkoxyoxane with two more oxygenated carbons; rule O counts N
    as hydroxy-derived, so an all-heteroatom chain inside a peptide-like molecule fires.
  an alkene end: a C=C carbon on an end carbon is a C-substituent, as in D1, so 'dec-9-ene-1,2,3,4,5,6,7,8-octol' (an
    8-C-ethenyl octitol) is counted and its saturated homologue 'decane-1,2,3,4,5,6,7,8-octol' (a 9,10-dideoxy decitol)
    is not (O1).
  the drawing: a tie of two longest chains (open_chain_units.far) or of two tails (_tail) is read in atom order, so the
    verdict can differ between two drawings of one molecule (3 of 18,111 ChEBI molecules in five drawings each, none a
    PIN in either drawing; review rv10, 2026-12-17).
  0 hits on the book's marked examples is partly by construction: R4, O1 (no deoxy), O3, C2 and the divalent-S clause
    of C4 were each written after a marked example hit an earlier version.

NUMBERS WITHOUT A SENTENCE: MAX_DEOXY (D1), 'two' in R3 and O2 (a reading of 'poly'), _TAIL_CAP (search depth only).
"""
import contextvars
from contextlib import contextmanager

from rdkit import Chem

_HYDROXY_LIKE = (8, 7, 16, 34)            # O, N, S, Se (C4)
_RING_HET = (8, 16, 34)                   # ring O, or S/Se (R1)
_ANOMERIC_X = (8, 7, 16, 34, 9, 17, 35, 53)   # R2
_PURINE = Chem.MolFromSmarts('[#7]1~[#6]~[#7]~[#6]2~[#7:9]~[#6]~[#7]~[#6]2~[#6]~1')
_PYRIMIDINE = Chem.MolFromSmarts('[#7:1]1~[#6]~[#7]~[#6]~[#6]~[#6]~1')


def _carbocyclic_atoms(mol):
    """Atoms on a ring made of carbon atoms only (C3): ring perception on the carbon-carbon bonds alone."""
    rw = Chem.RWMol(mol)
    for b in list(rw.GetBonds()):
        if b.GetBeginAtom().GetAtomicNum() != 6 or b.GetEndAtom().GetAtomicNum() != 6:
            rw.RemoveBond(b.GetBeginAtomIdx(), b.GetEndAtomIdx())
    Chem.FastFindRings(rw)
    return {a.GetIdx() for a in rw.GetAtoms() if a.IsInRing()}


def _bond(mol, a, b):
    return mol.GetBondBetweenAtoms(a, b).GetBondTypeAsDouble()


def _hydroxy_like(mol, c, exclude=()):
    """The O/N/S/Se atoms single-bonded to carbon ``c`` (C4)."""
    return [n.GetIdx() for n in mol.GetAtomWithIdx(c).GetNeighbors()
            if n.GetAtomicNum() in _HYDROXY_LIKE and n.GetIdx() not in exclude and _bond(mol, c, n.GetIdx()) == 1.0
            and not (n.GetAtomicNum() in (16, 34) and n.GetTotalValence() != 2)]


def _oxidised(mol, c):
    """A C=O / C=N / C=S / C#N carbon (carbonyl, acid derivative, nitrile)."""
    return any(n.GetAtomicNum() in (8, 7, 16) and _bond(mol, c, n.GetIdx()) >= 2.0
               for n in mol.GetAtomWithIdx(c).GetNeighbors())


def _chain_carbon(mol, c):
    """A possible chain member outside the ring: an acyclic, non-aromatic carbon that is a hydroxy-derived position
    or an oxidised carbon."""
    a = mol.GetAtomWithIdx(c)
    return (a.GetAtomicNum() == 6 and not a.IsInRing() and not a.GetIsAromatic()
            and all(_bond(mol, c, n.GetIdx()) == 1.0 for n in a.GetNeighbors() if n.GetAtomicNum() == 6)
            and bool(_hydroxy_like(mol, c) or _oxidised(mol, c)))


MAX_DEOXY = 3          # D1: no book sentence (decided 2026-12-17: kept; without it macrolide hemiketals count)
_TAIL_CAP = 6          # search depth only: a tail this long already has more deoxy positions than D1 allows


def _tail(mol, start, blocked, carbocyclic, depth=0):
    """The carbon chain leaving ring carbon ``start`` (the C5-C6 end of a pyranose, the C1 end of a ketose): the
    longest path of saturated or C=O carbons outside the ring, the one with more hydroxy-derived positions on a tie.
    An aromatic carbon, a C=C carbon or a carbon of a carbocycle is a C-substituent, not chain."""
    best = []
    if depth >= _TAIL_CAP:
        return best
    for n in mol.GetAtomWithIdx(start).GetNeighbors():
        i = n.GetIdx()
        if i in blocked or n.GetAtomicNum() != 6 or n.GetIsAromatic() or i in carbocyclic:
            continue
        if any(_bond(mol, i, m.GetIdx()) != 1.0 for m in n.GetNeighbors() if m.GetAtomicNum() == 6):
            continue
        cand = [i] + _tail(mol, i, blocked | {i}, carbocyclic, depth + 1)
        key = lambda p: (len(p), sum(1 for c in p if _hydroxy_like(mol, c) or _oxidised(mol, c)))
        if key(cand) > key(best):
            best = cand
    return best


NUCLEOSIDE_BASE = 'ring_n'      # N1: 'ring_n' (lane K's own core finder) or 'purine_pyrimidine' (the book's list)


def _nucleoside_unit(mol, ring, anomeric):
    """N1: a furanose whose anomeric carbon is single-bonded to a ring nitrogen of another ring ('ring_n'), or only to
    purine N9 / pyrimidine N1 ('purine_pyrimidine')."""
    if len(ring) != 5 or mol.GetAtomWithIdx([a for a in ring if mol.GetAtomWithIdx(a).GetAtomicNum() != 6][0]).GetAtomicNum() != 8:
        return False
    ns = [n for n in mol.GetAtomWithIdx(anomeric).GetNeighbors()
          if n.GetAtomicNum() == 7 and n.IsInRing() and n.GetIdx() not in ring]
    if NUCLEOSIDE_BASE == 'ring_n':
        return bool(ns)
    glyc = {m[q.GetIdx()] for patt in (_PURINE, _PYRIMIDINE) for m in mol.GetSubstructMatches(patt, uniquify=False)
            for q in patt.GetAtoms() if q.GetAtomMapNum()}
    return any(n.GetIdx() in glyc for n in ns)


def _ring_through_c_substituent(mol, chain):
    """C5: a ring that holds a chain carbon and a carbon-carbon bond from a chain carbon to a carbon outside the chain."""
    for ring in mol.GetRingInfo().AtomRings():
        if not chain.intersection(ring):
            continue
        for i, a in enumerate(ring):
            b = ring[(i + 1) % len(ring)]
            if (mol.GetAtomWithIdx(a).GetAtomicNum() == 6 and mol.GetAtomWithIdx(b).GetAtomicNum() == 6
                    and (a in chain) != (b in chain)):
                return True
    return False


def ring_units(mol, carbocyclic=None):
    """``(ring, kind)`` for every ring unit, kind 'R' (anomeric), 'A' (no anomeric carbon) or 'N' (nucleoside, exempt)."""
    carbocyclic = _carbocyclic_atoms(mol) if carbocyclic is None else carbocyclic
    out = []
    for ring in mol.GetRingInfo().AtomRings():
        if len(ring) not in (5, 6):
            continue
        rs = set(ring)
        het = [a for a in ring if mol.GetAtomWithIdx(a).GetAtomicNum() != 6]
        if len(het) != 1 or mol.GetAtomWithIdx(het[0]).GetAtomicNum() not in _RING_HET:
            continue
        x = het[0]
        carbons = [a for a in ring if a != x]
        alpha = [n.GetIdx() for n in mol.GetAtomWithIdx(x).GetNeighbors() if n.GetIdx() in rs]
        if any(mol.GetAtomWithIdx(a).GetIsAromatic() for a in ring):
            continue
        if any(b.GetBondTypeAsDouble() != 1.0 for b in mol.GetBonds()
               if b.GetBeginAtomIdx() in rs and b.GetEndAtomIdx() in rs):
            continue
        lactone = [c for c in alpha if any(n.GetAtomicNum() == 8 and n.GetIdx() not in rs and
                                           _bond(mol, c, n.GetIdx()) == 2.0 for n in mol.GetAtomWithIdx(c).GetNeighbors())]
        if any(mol.GetAtomWithIdx(c).GetHybridization() != Chem.HybridizationType.SP3 for c in carbons if c not in lactone):
            continue
        anomeric = [c for c in alpha if c not in lactone and any(
            n.GetAtomicNum() in _ANOMERIC_X and n.GetIdx() not in rs and _bond(mol, c, n.GetIdx()) == 1.0
            for n in mol.GetAtomWithIdx(c).GetNeighbors())]
        chain = list(carbons)
        for c in alpha:
            chain += _tail(mol, c, rs, carbocyclic)
        if set(chain) & carbocyclic:                                   # C3
            continue
        if _ring_through_c_substituent(mol, set(chain)):               # C5
            continue
        carriers = {c: _hydroxy_like(mol, c) or ([c] if _oxidised(mol, c) else []) for c in chain}
        if lactone:
            carriers[lactone[0]] = carriers[lactone[0]] or [x]
        free = any(h != c and not mol.GetAtomWithIdx(h).IsInRing() for c, hs in carriers.items() for h in hs)     # R4
        if not free:
            continue
        if anomeric and not lactone:
            # R3: at least two hydroxy-derived positions besides one anomeric carbon
            if not any(sum(1 for c in chain if c != a and carriers[c]) >= 2 for a in anomeric):
                continue
            if MAX_DEOXY is not None and sum(1 for c in chain if not carriers[c]) > MAX_DEOXY:      # D1
                continue
            kind = 'N' if any(_nucleoside_unit(mol, ring, a) for a in anomeric) else 'R'
        else:
            # rule A: every chain carbon (a closing CH3 included: no deoxy position)
            if not all(carriers[c] for c in chain):
                continue
            kind = 'A'
        out.append((tuple(ring), kind))
    return out


def open_chain_units(mol):
    """Every open-chain unit (rule O), as the sorted atom indices of its chain."""
    members = [a.GetIdx() for a in mol.GetAtoms() if _chain_carbon(mol, a.GetIdx())]
    mset, seen, out = set(members), set(), []
    for s in members:
        if s in seen:
            continue
        comp, todo = {s}, [s]
        while todo:
            for n in mol.GetAtomWithIdx(todo.pop()).GetNeighbors():
                if n.GetIdx() in mset and n.GetIdx() not in comp:
                    comp.add(n.GetIdx()); todo.append(n.GetIdx())
        seen |= comp

        def far(start):                       # the component is a tree (acyclic carbons): two sweeps give its longest chain
            prev, order = {start: None}, [start]
            for c in order:
                for n in mol.GetAtomWithIdx(c).GetNeighbors():
                    if n.GetIdx() in comp and n.GetIdx() not in prev:
                        prev[n.GetIdx()] = c; order.append(n.GetIdx())
            path, c = [], order[-1]
            while c is not None:
                path.append(c); c = prev[c]
            return path
        chain = far(far(s)[0])
        if len(chain) < 4:                                                          # C2
            continue
        if sum(1 for c in chain if _hydroxy_like(mol, c) and not _oxidised(mol, c)) < 2:   # O2
            continue
        cs = set(chain)                   # O1: a saturated acyclic carbon on an end carbon continues the chain (a deoxy position)
        if any(n.GetAtomicNum() == 6 and n.GetIdx() not in cs and not n.GetIsAromatic() and not n.IsInRing()
               and n.GetHybridization() == Chem.HybridizationType.SP3
               for e in (chain[0], chain[-1]) for n in mol.GetAtomWithIdx(e).GetNeighbors()):
            continue
        acid = [c for c in (chain[0], chain[-1]) if _oxidised(mol, c) and _hydroxy_like(mol, c)]
        if len(chain) == 4 and len(acid) == 2:                                      # O3: the tartaric acid skeleton
            continue
        if any(any(mol.GetAtomWithIdx(h).GetAtomicNum() == 7 for h in _hydroxy_like(mol, nxt))
               for end, nxt in ((chain[0], chain[1]), (chain[-1], chain[-2])) if end in acid):
            continue                                                                # O4: an alpha-amino acid
        out.append(tuple(sorted(chain)))
    return out


def carbohydrate_units(mol):
    """``[(atoms, kind)]``: every unit found, kind 'R', 'A', 'O' or 'N' (the exempt nucleoside unit)."""
    carbocyclic = _carbocyclic_atoms(mol)
    return ring_units(mol, carbocyclic) + [(c, 'O') for c in open_chain_units(mol)]


def is_carbohydrate_derivative(mol) -> bool:
    """True when ``mol`` holds a carbohydrate unit (rules R, A, O of the module docstring) other than a nucleoside
    unit (N1). The Blue Book identifies no PIN for such a compound ("INTRODUCTION", the Blue Book)."""
    return any(kind != 'N' for _atoms, kind in carbohydrate_units(mol))


_CACHE: dict = {}

#: True inside the PIN tier's naming that a wider tier asks for (``assembly.pin_first._pin_tier_row``): the step is
#: a label step only, so the name the wider tier takes from that naming is the one it took before the step existed.
_LABEL_STEP_OFF: contextvars.ContextVar = contextvars.ContextVar("orthonym_carbohydrate_label_step_off", default=False)


@contextmanager
def label_step_off():
    """Run a naming without the carbohydrate label step (:data:`_LABEL_STEP_OFF`)."""
    token = _LABEL_STEP_OFF.set(True)
    try:
        yield
    finally:
        _LABEL_STEP_OFF.reset(token)


def no_pin_carbohydrate(structure) -> bool:
    """True when ``structure`` (a SMILES string or an RDKit molecule) is a carbohydrate or a carbohydrate derivative
    (:func:`is_carbohydrate_derivative`): its name is no PIN. False for anything that cannot be read, and inside
    :func:`label_step_off`."""
    if _LABEL_STEP_OFF.get():
        return False
    try:
        if isinstance(structure, str):
            hit = _CACHE.get(structure)
            if hit is None:
                mol = Chem.MolFromSmiles(structure)
                hit = bool(mol is not None and is_carbohydrate_derivative(mol))
                if len(_CACHE) > 4096:
                    _CACHE.clear()
                _CACHE[structure] = hit
            return hit
        return bool(structure is not None and is_carbohydrate_derivative(structure))
    except Exception:  # noqa: BLE001 - a molecule the test cannot read keeps its label
        return False

