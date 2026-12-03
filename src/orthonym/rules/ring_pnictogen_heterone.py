"""Ring phosphorus, arsenic and antimony heterones named with the suffix.

"Phosphine oxides and chalcogen analogues" (the Blue Book) gives three methods for R3P=O and its
chalcogen analogues; "(3) substitutively, as heterones, by using the suffix '-one' and λ5-phosphane as the parent
hydride. Method (3) leads to preferred IUPAC names", and "These methods are also applied to arsine and stibine oxides,
sulfides, etc." The ring forms are named on the heterocycle: "Other cyclic esters derived from different
hydroxy acids or from polybasic acids and polyhydroxy compounds are named as heterocycles",
'1,3,2λ5-dioxaphosphepan-2-one (PIN)'; "Substitutive nomenclature, suffix mode",
'2,4,6-triethoxy-1,3,5,2λ5,4λ5,6λ5-triazatriphosphinane-2,4,6-trione (PIN)', and for the other chalcogens
'phenylarsanethione (PIN) [not phenyl(sulfanylidene)arsane]', 'trimethyl-λ5-arsanetellone (PIN)'.

    CP1(=O)CCCCC1                 -> 1-methyl-1λ5-phosphinan-1-one
    ClC(Cl)P1(=O)OCCCCO1          -> 2-(dichloromethyl)-1,3,2λ5-dioxaphosphepan-2-one
    CCOP1(=O)NP(=O)(OCC)NP(=O)(OCC)N1 -> 2,4,6-triethoxy-1,3,5,2λ5,4λ5,6λ5-triazatriphosphinane-2,4,6-trione

Scope (fail-closed): one neutral fragment; one saturated Hantzsch-Widman monocycle (3-10 atoms, no fusion, bridge or
spiro atom) that holds every P, As and Sb atom of the molecule, each of them a heterone site (λ5, one terminal =O, =S,
=Se or =Te; one chalcogen for all sites); no class senior to the ketones and no double bond other than C=C outside the
sites (a ring or chain ketone, an acyl, an imine compete for the suffix or are senior); a site's other exocyclic
neighbours are carbon, hydrogen, nitrogen, halogen, or an oxygen or sulfur whose other neighbour is carbon or
hydrogen; no other ring atom with a nonstandard bonding number; stereo on ring atoms only, no double-bond stereo.

The PIN label is kept only where the book prints the class: a site whose exocyclic neighbours are carbon, hydrogen or
an O-carbon ester ligand, the latter in a ring that also holds a ring oxygen or nitrogen (the two printed rings). A
nitrogen, halogen, hydroxy, sulfanyl or S-carbon ligand on a site (the amide, acid halide, acid and thioester readings
of the same atom), and an O-carbon ligand on a ring with no ring oxygen or nitrogen, are named the same way below the
PIN (an open ruling: the book prints no such ring).

The von Baeyer cage helper :func:`cage_heterone_fg` also cites the ring -SO- and -SO2- groups of a cage with the suffix
('9λ6-thiabicyclo[3.3.1]nonane-9,9-dione'), with the sites of ``ring_chalcogen_oxide.cage_sulfur_sites``.
"""

import contextlib
import contextvars
from typing import Dict, List, Optional, Tuple

from rdkit import Chem

from ..data.locant_text import render_locants
from ..perception.molcache import atoms_of, bonds_of

_PNICTOGENS = frozenset({'P', 'As', 'Sb'})
#: the suffix of a heterone by its chalcogen ('arsanethione', 'arsanetellone')
_SUFFIX = {'O': 'one', 'S': 'thione', 'Se': 'selone', 'Te': 'tellone'}
_MULTIPLIER = {1: '', 2: 'di', 3: 'tri', 4: 'tetra', 5: 'penta'}
_HW_RING_SIZES = frozenset(range(3, 11))
_HALOGENS = frozenset({'F', 'Cl', 'Br', 'I'})
#: the ligand classes of a site whose ring form the book prints as a PIN (carbon, hydrogen, an O-carbon ester ligand)
_PIN_LIGANDS = frozenset({'C', 'H', 'OC'})


def pnictogen_heterone_site(mol, idx: int) -> Optional[int]:
    """The index of the terminal =O/=S/=Se/=Te of a neutral ring P, As or Sb atom ``idx`` with bonding number 5 and one
    such chalcogen, else None."""
    atom = mol.GetAtomWithIdx(idx)
    if atom.GetSymbol() not in _PNICTOGENS or not atom.IsInRing() or atom.GetFormalCharge() != 0:
        return None
    exo = [b.GetOtherAtom(atom) for b in atom.GetBonds()
           if not b.IsInRing() and b.GetBondType() == Chem.BondType.DOUBLE]
    if len(exo) != 1:
        return None
    x = exo[0]
    if x.GetSymbol() not in _SUFFIX or x.GetDegree() != 1 or x.GetTotalNumHs() != 0 or x.GetFormalCharge() != 0:
        return None
    if atom.GetTotalValence() != 5:
        return None
    return x.GetIdx()


def has_ring_pnictogen_heterone(mol) -> bool:
    """True when a ring atom of ``mol`` is a heterone site (:func:`pnictogen_heterone_site`)."""
    return mol is not None and any(pnictogen_heterone_site(mol, a.GetIdx()) is not None
                                   for a in atoms_of(mol) if a.GetSymbol() in _PNICTOGENS)


def _ligand_class(mol, site: int, nb) -> Optional[str]:
    """The class of an exocyclic neighbour ``nb`` of a site: 'C', 'N', 'X' (halogen), 'OC'/'SC' (an ester or thioester
    ligand, its other neighbour carbon), 'OH'/'SH'; None for any other (an O-P, O-Si, O-acyl link is another class)."""
    s = nb.GetSymbol()
    if mol.GetBondBetweenAtoms(site, nb.GetIdx()).GetBondType() != Chem.BondType.SINGLE:
        return None
    if s == 'C':
        return 'C'
    if s == 'N':
        return 'N'
    if s in _HALOGENS:
        return 'X'
    if s in ('O', 'S'):
        others = [o for o in nb.GetNeighbors() if o.GetIdx() != site]
        if not others:
            return s + 'H' if nb.GetTotalNumHs() == 1 else None
        if len(others) == 1 and others[0].GetSymbol() == 'C':
            return s + 'C'
    return None


#: True while the neutral parent of a compound whose class outranks the heterone is named (a ring N-oxide: "amine and
#: imine oxides are placed with zwitterions in the order of compound classes", the Blue Book): the heterone is then
#: a prefix of that parent ('3,8-dimethyl-8-oxo-3-aza-8λ5-phosphabicyclo[3.2.1]octane 3-oxide'), so no producer here
#: gives it the suffix
_AS_PREFIX: "contextvars.ContextVar[bool]" = contextvars.ContextVar("orthonym_heterone_as_prefix", default=False)


@contextlib.contextmanager
def heterone_as_prefix():
    """While this block runs, the ring P/As/Sb heterone producers of this module name nothing."""
    token = _AS_PREFIX.set(True)
    try:
        yield
    finally:
        _AS_PREFIX.reset(token)


def heterone_as_prefix_active() -> bool:
    """True inside :func:`heterone_as_prefix`."""
    return _AS_PREFIX.get()


def _plain_fragment(mol) -> bool:
    """True when ``mol`` is one neutral fragment with carbon, no radical and no double-bond stereo, outside the neutral
    ring of an ion (``memo.ion_parent_var``) and outside :func:`heterone_as_prefix`."""
    from ..assembly.memo import ion_parent_var
    if mol is None or len(Chem.GetMolFrags(mol)) != 1 or ion_parent_var.get() or _AS_PREFIX.get():
        return False             # the neutral ring of an ion or radical, or of a senior class, keeps the 'oxo' form
    if not any(a.GetSymbol() == 'C' for a in atoms_of(mol)):
        return False             # a compound without carbon has a preselected name at most, from the inorganic namers
    if any(a.GetFormalCharge() != 0 or a.GetNumRadicalElectrons() != 0 for a in atoms_of(mol)):
        return False
    return all(b.GetStereo() == Chem.BondStereo.STEREONONE for b in bonds_of(mol))


def _heterone_sites(mol, pnictogens=_PNICTOGENS, chalcogens=None) -> Optional[Dict[int, int]]:
    """{site: its terminal chalcogen} when ``mol`` is a plain fragment (:func:`_plain_fragment`) and every P, As and Sb
    atom is a heterone site (:func:`pnictogen_heterone_site`) of an element in ``pnictogens``, all with one chalcogen (of
    ``chalcogens`` when given); else None."""
    if not _plain_fragment(mol):
        return None
    all_pn = [a.GetIdx() for a in atoms_of(mol) if a.GetSymbol() in _PNICTOGENS]
    if not all_pn:
        return None
    exo_of = {}
    for i in all_pn:
        x = pnictogen_heterone_site(mol, i)
        if x is None or mol.GetAtomWithIdx(i).GetSymbol() not in pnictogens:
            return None          # a P, As or Sb atom that is no heterone site (an acyclic phosphate, a ring P(III))
        exo_of[i] = x
    kinds = {mol.GetAtomWithIdx(x).GetSymbol() for x in exo_of.values()}
    if len(kinds) != 1 or (chalcogens is not None and not kinds <= chalcogens):
        return None              # '-one' and '-thione' together: not built here
    return exo_of


def _other_double_bond(mol, owned) -> bool:
    """True when a double or triple bond other than C=C lies outside the ``owned`` site atoms: a carbonyl, imine,
    nitrile or S=O elsewhere is a competing or senior class."""
    for b in bonds_of(mol):
        a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
        if (b.GetBondTypeAsDouble() >= 2.0 and not b.GetIsAromatic() and not owned & {a1.GetIdx(), a2.GetIdx()}
                and (a1.GetSymbol() != 'C' or a2.GetSymbol() != 'C')):
            return True
    return False


def _other_principal_group(mol, owned) -> Tuple[bool, Optional[str]]:
    """(perceived, the principal group of ``mol`` with the ``owned`` site atoms left out, or None)."""
    from .benzene import molecule_principal_group_and_fgs
    from .seniority import get_principal_group
    _pg, fgs = molecule_principal_group_and_fgs(mol)
    if fgs is None:
        return False, None
    others = {key: [m for m in matches if not owned & set(m)] for key, matches in fgs.items()}
    return True, get_principal_group(mol, others)[0]


#: the cage sites: phosphorus and arsenic heterones with =O, =S or =Se (no Sb, no Te in a cage: no book or probe base)
_CAGE_PNICTOGENS = frozenset({'P', 'As'})
_CAGE_CHALCOGENS = frozenset({'O', 'S', 'Se'})
_PREFIX = {'O': 'oxo', 'S': 'sulfanylidene', 'Se': 'selanylidene'}


def cage_heterone_fg(mol, ring_atoms, numbering, fg_atoms, seniority: int) -> Optional[dict]:
    """The suffix of the ring P/As heterone sites, or of the ring -SO-/-SO2- groups, of a von Baeyer ring system, as one
    detected group of ``polycyclic._detect_ring_functional_groups`` ({'type': 'heterone', 'suffix': 'one'/'thione'/'selone',
    'locants', 'seniority' = the ketone's, ...}), with each site's chalcogen added to ``fg_atoms``; else None and the
    system keeps the 'oxo' prefix.

    A cyclic ester of a phosphorus acid is "named as a heterocycle" (cyclic esters, the Blue Book,
    '1,3,2λ5-dioxaphosphepan-2-one (PIN)'), and the heterone takes the suffix (phosphine oxides, "Method (3) leads
    to preferred IUPAC names"; the suffix mode of phosphorus compounds); the cage is the heterocycle's
    von Baeyer form ('2,6-dioxa-7-aza-1-phosphabicyclo[2.2.2]octane (PIN)'). The book prints no phosphorus cage
    with the suffix: that label rests on those rules. A ring sulfur oxide has its own rule: "When a group -SO- or -SO2- is
    part of a ring system, oxygen atom(s) are expressed substitutively by the suffix '-one'" (thioketone oxides);
    its sites come from ``ring_chalcogen_oxide.cage_sulfur_sites``, and one -SO2- cites its locant twice
    ('9λ6-thiabicyclo[3.3.1]nonane-9,9-dione'). The site, charge, double-bond and principal-group guards are the
    monocycles' (:func:`name_ring_pnictogen_heterone`; its saturated-ring and ring-size guards do not apply to a von Baeyer
    system), stricter where the cage numbering asks for it: every site lies in ``ring_atoms``; no other atom of the system
    has a nonstandard bonding number; no double bond other than C=C outside the sites; NO other principal group at all
    (the cage numbering reads the perceived principal group, so an amine, thiol or alcohol would number the system for
    itself); no stereocentre outside the system; each P/As site's other ligands are carbon, hydrogen, or an O-carbon
    whose site has a ring oxygen or nitrogen as a neighbour (the printed rings). Any other ligand (a halogen, OH, SH, N)
    leaves today's prefix name."""
    ring_set = set(ring_atoms)
    exo_of = _heterone_sites(mol, _CAGE_PNICTOGENS, _CAGE_CHALCOGENS)
    if exo_of is not None:
        sites = {i: [x] for i, x in exo_of.items()}
    else:
        from .ring_chalcogen_oxide import cage_sulfur_sites
        sites = cage_sulfur_sites(mol, ring_set) if _plain_fragment(mol) else None
    if not sites or not set(sites) <= ring_set:
        return None
    from .lambda_convention import nonstandard_bonding_number
    if any(i not in sites and nonstandard_bonding_number(mol, i) is not None for i in ring_set):
        return None
    exo = {x for xs in sites.values() for x in xs}
    owned = set(sites) | exo
    if _other_double_bond(mol, owned):
        return None
    found, pg = _other_principal_group(mol, owned)
    if not found or pg is not None:
        return None
    if any(a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED and a.GetIdx() not in ring_set for a in atoms_of(mol)):
        return None
    for i, xs in sites.items():
        atom = mol.GetAtomWithIdx(i)
        if atom.GetSymbol() not in _CAGE_PNICTOGENS:
            continue             # a ring sulfur site carries its oxygen atoms only
        ring_o_or_n = any(nb.GetIdx() in ring_set and nb.GetSymbol() in ('O', 'N') for nb in atom.GetNeighbors())
        for nb in atom.GetNeighbors():
            if nb.GetIdx() in ring_set or nb.GetIdx() in xs:
                continue
            k = _ligand_class(mol, i, nb)
            if k not in _PIN_LIGANDS or (k == 'OC' and not ring_o_or_n):
                return None
    # one locant per terminal chalcogen: a -SO2- group is '-9,9-dione'
    locants = sorted(numbering.get(i, 0) for i, xs in sites.items() for _x in xs)
    if not locants or locants[0] <= 0:
        return None
    chalcogen = mol.GetAtomWithIdx(next(iter(exo))).GetSymbol()
    fg_atoms.update(exo)
    return {'seniority': seniority, 'type': 'heterone', 'locants': locants, 'suffix': _SUFFIX[chalcogen],
            'suffix_type': 'inline', 'prefix_name': _PREFIX[chalcogen]}


def name_ring_pnictogen_heterone(mol) -> Optional[str]:
    """The suffix name of a ring P/As/Sb heterone (module docstring), or None."""
    from ..assembly.naming_utils import alpha_sort_key, format_substituent_prefix
    from .heterocycles import _monocycle_numberings, build_hw_name
    from .lambda_convention import nonstandard_bonding_number
    from .ring_chalcogen_oxide import _CIP_RANK, _ring_cip_codes, _ring_heterone_substituents

    exo_of = _heterone_sites(mol)
    if exo_of is None:
        return None
    ri = mol.GetRingInfo()
    rings = [list(r) for r in ri.AtomRings() if any(i in r for i in exo_of)]
    if len(rings) != 1 or not set(exo_of) <= set(rings[0]):
        return None
    ring = rings[0]
    n, ring_set = len(ring), set(ring)
    if n not in _HW_RING_SIZES or any(ri.NumAtomRings(i) != 1 for i in ring):
        return None
    for b in bonds_of(mol):
        if b.GetBeginAtomIdx() in ring_set and b.GetEndAtomIdx() in ring_set:
            if b.GetIsAromatic() or b.GetBondType() != Chem.BondType.SINGLE:
                return None      # a saturated ring: the hydro prefixes of an unsaturated one are not built here
    for i in ring:
        if i not in exo_of and nonstandard_bonding_number(mol, i) is not None:
            return None          # another λ ring atom: its λ would be lost from the locant set built below
    owned = set(exo_of) | set(exo_of.values())
    if _other_double_bond(mol, owned):
        return None
    ligands: Dict[int, set] = {}
    for i, x in exo_of.items():
        atom = mol.GetAtomWithIdx(i)
        kinds = set()
        for nb in atom.GetNeighbors():
            if nb.GetIdx() in ring_set or nb.GetIdx() == x:
                continue
            k = _ligand_class(mol, i, nb)
            if k is None:
                return None
            kinds.add(k)
        if atom.GetTotalNumHs():
            kinds.add('H')
        ligands[i] = kinds
    if any(a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED and a.GetIdx() not in ring_set for a in atoms_of(mol)):
        return None              # a centre in a substituent: its prefix would have to cite it
    from .seniority import SENIORITY_ORDER
    found, pg = _other_principal_group(mol, owned)
    if not found or (pg is not None and (pg not in SENIORITY_ORDER
                                         or SENIORITY_ORDER.index(pg) <= SENIORITY_ORDER.index('ketone'))):
        return None
    cip = _ring_cip_codes(mol, ring)
    if cip is None:
        return None
    subs = _ring_heterone_substituents(mol, ring_set, set(exo_of.values()))
    if subs is None:
        return None

    # the numbering: the heteroatom cascade, then the suffix, then the prefixes together, then the one cited first
    best: Optional[Tuple[tuple, List[int]]] = None
    for het_key, loc in _monocycle_numberings(mol, ring):
        locants = sorted((loc[ring.index(a)], nm) for a, names in subs.items() for nm in names)
        cited = tuple(sorted((alpha_sort_key(nm), lc) for lc, nm in locants))
        stereo = tuple(_CIP_RANK[code] for _lc, code in sorted((loc[ring.index(a)], code) for a, code in cip.items()))
        key = (het_key, tuple(sorted(loc[ring.index(s)] for s in exo_of)), tuple(lc for lc, _nm in locants), cited,
               stereo)
        if best is None or key < best[0]:
            best = (key, loc)
    loc = best[1]
    site_locs = sorted(loc[ring.index(s)] for s in exo_of)
    heteroatoms = sorted((loc[p], mol.GetAtomWithIdx(a).GetSymbol())
                         for p, a in enumerate(ring) if mol.GetAtomWithIdx(a).GetSymbol() != 'C')
    parent = build_hw_name(heteroatoms=heteroatoms, ring_size=n, is_saturated=True, is_aromatic=False,
                           lambda_by_locant={lc: 5 for lc in site_locs})
    if not parent:
        return None
    count = len(site_locs)
    if count not in _MULTIPLIER:
        return None
    chalcogen = mol.GetAtomWithIdx(next(iter(exo_of.values()))).GetSymbol()
    multiplier = _MULTIPLIER[count]
    if multiplier.endswith('a') and _SUFFIX[chalcogen].startswith('o'):
        # (the Blue Book): the terminal 'a' of a multiplying prefix is elided before a suffix
        # beginning with 'o' ('...disulfane-1,1,2,2-tetrone (PIN)')
        multiplier = multiplier[:-1]
    suffix = multiplier + _SUFFIX[chalcogen]
    # 'one' begins with a vowel: the final 'e' of the parent is elided; the multiplied and thio forms not
    stem = parent[:-1] if suffix == 'one' and parent.endswith('e') else parent
    core = f"{stem}-{render_locants([str(lc) for lc in site_locs])}-{suffix}"

    groups: Dict[str, List[int]] = {}
    for a, names in subs.items():
        for nm in names:
            groups.setdefault(nm, []).append(loc[ring.index(a)])
    prefix = "-".join(format_substituent_prefix(nm, sorted(groups[nm]), len(groups[nm]))
                      for nm in sorted(groups, key=alpha_sort_key))
    name = f"{prefix}-{core}" if prefix else core
    if cip:
        from .stereochemistry import format_stereodescriptor_string
        name = format_stereodescriptor_string(sorted((loc[ring.index(a)], code) for a, code in cip.items())) + name

    ring_o_or_n = any(mol.GetAtomWithIdx(a).GetSymbol() in ('O', 'N') for a in ring)
    pin_class = all(k <= _PIN_LIGANDS and ('OC' not in k or ring_o_or_n) for k in ligands.values())
    if not pin_class:
        from ..metrics.provenance import record_non_pin_label
        record_non_pin_label(name, rule="P-68.3.2.3.1",
                             detail="a ring heterone whose atom also carries a nitrogen, halogen, hydroxy, sulfanyl or "
                                    "S-carbon ligand, or an ester ligand on a ring with no ring oxygen or nitrogen: the "
                                    "book prints no such ring, so the suffix name is given below the PIN")
    return name


__all__ = ["name_ring_pnictogen_heterone", "has_ring_pnictogen_heterone", "pnictogen_heterone_site", "cage_heterone_fg",
           "heterone_as_prefix", "heterone_as_prefix_active"]
