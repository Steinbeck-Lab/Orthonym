"""Indicated and added hydrogen of a ring system whose atoms carry a double bond to an atom
outside the ring (a ketone, thione or imine suffix, or an oxo, imino or ylidene prefix).

One rule for every producer that writes a fused or Hantzsch-Widman parent with such a group.
The hydrogen of the name is that of the MANCUDE PARENT of the ring skeleton, with the groups
accommodated afterwards:

- (the Blue Book) "After the maximum number of noncumulative double bonds has
  been assigned to the ring structure, any ring atom with a bonding number of three or higher
  connected to adjacent ring atoms by single bonds only, and carrying one or more hydrogen
  atoms, is designated by indicated hydrogen"; the same for fused systems.
- "in a preferred IUPAC name a locant and the symbol 'H' must be cited";
  "In preferred IUPAC names, all indicated hydrogen atoms must be cited".
- "Indicated hydrogen is cited at any position of a ring system in order to
  accommodate principal characteristic groups ... provided that there are an equal or greater
  number of indicated hydrogen atoms available"; the indicated hydrogen
  atoms "are placed at peripheral atoms that will accommodate these principal characteristic
  groups" ('7H-1-benzopyran-7-one (PIN)', '2H,7H-pyrano[2,3-b]pyran-2,7-dione (PIN)'
  ); the others go "to the lowest nonfusion peripheral atom";
  when there are fewer.
- 'added indicated hydrogen' for the groups no indicated
  hydrogen accommodates, "cited in parentheses after the locant of the structural feature",
  "preferred over the use of nondetachable hydro prefixes"; none for a
  pair of groups that "simply removes a double bond".
- "Ketones derived from mancude parent hydrides having indicated hydrogen
  atoms are named by direct substitution of a >CH2 group ... When no indicated hydrogen is
  present, the methodology of 'added indicated hydrogen' is applied": '4H-pyran-4-one (PIN)
  pyran-4-one', '1H-inden-1-one (PIN) inden-1-one', 'naphthalen-1(2H)-one
  (PIN)'.
- Note: indicated hydrogen placed after the group is introduced (so that no
  added hydrogen is needed) "is not recommended for use in constructing IUPAC names".

The placement itself is the bridged fused builder's (``bridged_fused_pin.hydro``: ``hydro_state``
reads the mancude parent as a maximum matching over the atoms that keep a free valence after
their ring bonds -- so a neutral ring nitrogen with three ring bonds, which can carry neither
kind of hydrogen, is never a position -- and ``accommodate`` applies -.4 and
). A ring system without bridges is the same computation with no bridge atoms.
"""
import re
from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, Iterable, Optional, Tuple

from rdkit import Chem


@dataclass(frozen=True)
class RingHydrogen:
    """Where the name of one ring system puts its hydrogen, as ring atom indices."""
    indicated: FrozenSet[int]     # cited in front of the parent: '2H,5H-'
    added: FrozenSet[int]         # cited after the suffix locants: '-4(3H)-one'
    hydro: FrozenSet[int]         # 'hydro' prefixes, cited before the indicated hydrogen
    groups: FrozenSet[int]        # the suffix atoms that lack hydrogen in the mancude parent
    state: Any = None             # bridged_fused_pin.hydro.HydroState (for the hydro text)


def exocyclic_double_atoms(mol, ring_atoms: Iterable[int]) -> FrozenSet[int]:
    """Ring atoms with a double bond to an atom outside ``ring_atoms`` (=O, =S, =NH, =CH2 ...),
    read from a Kekule form (an aromatic-flagged C=O ring carbon counts)."""
    ring = set(ring_atoms)
    out = set()
    for a in ring:
        for b in mol.GetAtomWithIdx(a).GetBonds():
            if (b.GetBondType() == Chem.BondType.DOUBLE
                    and b.GetOtherAtomIdx(a) not in ring):
                out.add(a)
    return frozenset(out)


def _outside_bonds(mol, a, ring) -> int:
    """The bond orders from ring atom ``a`` to atoms outside ``ring``, hydrogen excluded."""
    return int(sum(b.GetBondTypeAsDouble() for b in mol.GetAtomWithIdx(a).GetBonds()
                   if b.GetOtherAtomIdx(a) not in ring))


def _kekule(mol):
    km = Chem.Mol(mol)
    try:
        Chem.Kekulize(km, clearAromaticFlags=True)
    except Exception:
        return None
    return km


def ring_hydrogen(mol, ring_atoms: Iterable[int], suffix_atoms: Iterable[int],
                  atom_to_locant: Dict[int, Any]) -> Optional[RingHydrogen]:
    """The indicated, added and hydro positions of ring system ``ring_atoms`` under the
    numbering ``atom_to_locant``, with the =X groups of ``suffix_atoms`` expressed as suffixes
    (the other =X atoms of the system are prefixes, "After the introduction
    of indicated and 'added indicated hydrogen' atoms, all substituent groups not expressed as
    suffixes are cited as prefixes", so they are ordinary saturated positions here). None when the rule
    cannot be applied (a charged or radical ring atom, a parent with more than three indicated
    hydrogen atoms, a structure that is no hydro derivative of the mancude parent)."""
    from .bridged_fused_pin import hydro
    from .bridged_fused_pin.selection import Split
    ring = frozenset(ring_atoms)
    if not ring or any(a not in atom_to_locant for a in ring):
        return None
    km = _kekule(mol)
    if km is None:
        return None
    unsat, n_double = set(), 0
    for b in km.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if i in ring and j in ring and b.GetBondType() == Chem.BondType.DOUBLE:
            unsat.update((i, j))
            n_double += 1
    state = hydro.hydro_state(km, Split(ring, (), (), None, n_double, frozenset(unsat)))
    if state is None:
        return None
    # a =X suffix takes two hydrogen atoms of the parent; a lambda atom gives one for each further bond outside the
    # ring as well ('1-hydroxy-1λ5,2-benziodoxole-1,3-dione': the =O and the hydroxy on the iodine)
    groups = frozenset(a for a in suffix_atoms if a in ring
                       and hydro.lacks_hydrogen(state, a, max(2, _outside_bonds(km, a, ring))))
    got = hydro.accommodate(state, atom_to_locant, groups)
    if got is None:
        return None
    ih, added, hydro_atoms = got
    return RingHydrogen(frozenset(ih), frozenset(added), frozenset(hydro_atoms), groups, state)


def indicated_text(rh: RingHydrogen, atom_to_locant: Dict[int, Any]) -> str:
    """'' or '6H' or '2H,5H'."""
    from .bridged_fused_pin import hydro
    return hydro.ih_text(rh.indicated, atom_to_locant)


def added_text(rh: RingHydrogen, atom_to_locant: Dict[int, Any]) -> str:
    """'' or '3H' or '1H,5H' (the text inside the parentheses after the suffix locants)."""
    from .bridged_fused_pin import hydro
    return hydro.ih_text(rh.added, atom_to_locant)


def hydro_text(rh: RingHydrogen, atom_to_locant: Dict[int, Any]) -> Optional[str]:
    """ '' or '7,8-dihydro' (None: a count with no multiplying prefix).:
    "If indicated hydrogen atoms are present in a name, the 'hydro' prefixes precede them"."""
    from .bridged_fused_pin import hydro
    return hydro.hydro_text(rh.state, rh.hydro, atom_to_locant, rh.indicated, rh.groups)


def parent_prefix(rh: RingHydrogen, atom_to_locant: Dict[int, Any]) -> Optional[str]:
    """The text written in front of the parent stem: '7,8-dihydro-2H,5H-', '6H-',
    '3,4-dihydro', '' (None when the hydro count has no multiplying prefix). A hyphen ends
    the text when the stem must follow a locant ('2H-' + 'pyran'); a bare hydro prefix joins
    a stem that starts with a letter directly ('3,4-dihydro' + 'quinolin...'), the caller
    adds the hyphen before a stem that starts with a locant or a bracket."""
    ht = hydro_text(rh, atom_to_locant)
    if ht is None:
        return None
    it = indicated_text(rh, atom_to_locant)
    if it:
        return f"{ht}-{it}-" if ht else f"{it}-"
    return ht


def numbering_key(rh: RingHydrogen, atom_to_locant: Dict[int, Any],
                  suffix_atoms: Iterable[int]) -> Tuple:
    """() (c) indicated hydrogen, (d) principal group as
    suffix, (e) added indicated hydrogen, (f) hydro prefixes: the part of the lowest-locants
    comparison this rule decides (the producer appends its prefix locants, (g))."""
    from .bridged_fused_pin.numbering import locant_tuple
    return (locant_tuple(atom_to_locant[a] for a in rh.indicated),
            locant_tuple(atom_to_locant[a] for a in suffix_atoms),
            locant_tuple(atom_to_locant[a] for a in rh.added),
            locant_tuple(atom_to_locant[a] for a in rh.hydro))


# Ring hydrogen accounting: a name built on a mancude parent hydride ('quinoxaline', 'naphthalene', 'triazine')
# describes the molecule only when each ring atom with no ring double bond is accounted for, by a hydro prefix,
# indicated hydrogen, added hydrogen or a suffix. 'Hydro' prefixes "are used to indicate addition and subtraction,
# respectively, of hydrogen atoms to or from mancude compounds" (the Blue Book). OPSIN reads a name that leaves
# one out back to the right molecule (it adds the missing hydrogen), so the read-back cannot see the defect.

def valence_at_fusion_atom(sub, attach) -> bool:
    """True when the free valence of the ring-only fragment ``sub`` sits on a fusion atom (three ring bonds). Such a
    valence needs added hydrogen, which the hydro-prefix substituent namer does not spell: "When one free valence of
    the 'yl' type is present at a fusion atom, added hydrogen must also be cited in names" (the Blue Book),
    'naphthalen-4a(2H)-yl (preferred prefix)'. The fused builder that runs after it names the group
    ('octahydronaphthalen-4a(2H)-yl', not 'decahydronaphthalen-4a-yl')."""
    return sub.GetAtomWithIdx(attach).GetDegree() >= 3


def aromatic_without_double_bond(mol, ring_atoms) -> bool:
    """True when RDKit perceives the ring as aromatic but no ring bond is double in the Kekule structure: every ring
    carbon carries an exocyclic double bond ('O=c1n(C)c(=O)n(C)c(=O)n1C'). The aromatic ring SMILES then matches the
    mancude retained name ('triazine') although the ring is the saturated parent with ketone suffixes:
    '1,3,5-triazinane-2,4,6-trione (PIN)', not '1,3,5-triazine-2,4,6(1H,3H,5H)-trione' (the Blue Book)."""
    ring = set(ring_atoms)
    if not any(mol.GetAtomWithIdx(a).GetIsAromatic() for a in ring):
        return False
    kek = Chem.Mol(mol)
    try:
        Chem.Kekulize(kek, clearAromaticFlags=True)
    except Exception:  # noqa: BLE001 - a ring RDKit cannot kekulize keeps the retained lookup
        return False
    return not any(b.GetBondType() == Chem.BondType.DOUBLE for b in kek.GetBonds()
                   if b.GetBeginAtomIdx() in ring and b.GetEndAtomIdx() in ring)


_LOCS = r'\d+[a-z]?(?:,\d+[a-z]?)*'
_HYDRO = r'(?:(?P<hy>' + _LOCS + r')-)?(?P<hym>di|tetra|hexa|octa|deca|dodeca|tetradeca|hexadeca|octadeca)hydro-?'
_IH = r'(?P<ih>\d+[a-z]?H(?:,\d+[a-z]?H)*)-'


def unaccounted_ring_saturation(mol, core, core_atoms, name, core_name):
    """The end of ``name`` from the character in front of the parent ('lquinoxaline-2,3-dione') when a ring atom of
    the core has no ring double bond and the name gives it no hydro prefix, indicated hydrogen, added hydrogen or
    suffix: the name then describes the mancude parent, not the molecule ('1-methylquinoxaline-2,3-dione' for the
    1,4-dihydro compound; OPSIN adds the missing hydrogen on read-back). 'Hydro' prefixes "indicate addition ... of
    hydrogen atoms to ... mancude compounds" (the Blue Book); a pair of suffixes needs none only when it "simply
    removes a double bond", as in '2,3-dihydronaphthalene-1,4-dione (PIN)'. Ring O, S, Se, Te and a
    ring-fusion N bear no double bond in the mancude parent and need none. A hydro prefix with no locants modifies
    every position ('hexahydro-1H-isoindole-1,3(2H)-dione (PIN)'). The returned part keeps the character in
    front of the parent (and the one before a '-'), so the name with the hydro prefixes ('1-methyl-1,4-dihydro
    quinoxaline-2,3-dione') does not contain it, and a later rewrite of the prefixes (isotope labels, stereo
    descriptors) keeps it. With nothing in front of the parent it is the whole name. None when the name or the core
    does not parse here."""
    bare = re.sub(r'^(?:' + _HYDRO + r')?(?:' + _IH + r')?', '', core_name or '')
    if not bare or not bare.endswith('e'):
        return None
    form = re.search(r'(?:' + _HYDRO + r')?(?:' + _IH + r')?' + re.escape(bare[:-1]) + r'e?-(?P<suf>' + _LOCS
                     + r')(?:\((?P<add>\d+[a-z]?H(?:,\d+[a-z]?H)*)\))?-(?:di|tri|tetra)?one$', name)
    if not form or (form.group('hym') and not form.group('hy')) or any(
            mol.GetAtomWithIdx(a).GetFormalCharge() for a in core):
        return None
    cited = set(form.group('suf').split(','))
    cited |= set((form.group('hy') or '').split(','))
    cited |= {x[:-1] for x in (form.group('ih') or '').split(',') + (form.group('add') or '').split(',') if x}
    kek = Chem.Mol(mol)
    try:
        Chem.Kekulize(kek, clearAromaticFlags=True)
    except Exception:  # noqa: BLE001 - no Kekule structure: not judged here
        return None
    for a in core:
        at = kek.GetAtomWithIdx(a)
        if at.GetSymbol() in ('O', 'S', 'Se', 'Te') or (at.GetSymbol() == 'N' and sum(
                1 for n in at.GetNeighbors() if n.GetIdx() in core) == 3):
            continue
        if any(b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtom(at).GetIdx() in core for b in at.GetBonds()):
            continue
        if str(core_atoms[a]) not in cited:
            k = form.start() - 1 if form.start() else 0
            return name[k - 1 if k > 0 and name[k] == '-' else k:]
    return None
