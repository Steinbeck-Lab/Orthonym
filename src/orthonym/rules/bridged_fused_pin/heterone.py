"""The ring sulfur heterone of a fused ring system, built by ``build_fused`` the way it builds a ring ketone.

Heterones "are named in the same way as ketones except when they are expressed as compulsory prefixes" (heterones,
the Blue Book), and "When a group -SO- or -SO2- is part of a ring system, oxygen atom(s) are expressed
substitutively by the suffix '-one' added to the name of the heterocycle in which the sulfur atoms are designated as λ4
or λ6 atoms ... This method generates preferred IUPAC names" (thioketone oxides; '5H-λ6-thianthrene-5,5-dione
(PIN)'). So the fused parent, its numbering, its hydro prefixes and its indicated or added hydrogen come from the
same builder as '7-bromo-3-methyl-3,4-dihydro-1,4-benzoxazepin-5(2H)-one'; the site asks two hydrogen atoms of its λ
parent hydride per =O, and the parent cites the λ token at the site's locant ('1λ4,5-benzodithiepine (PIN)', fused ring
systems with skeletal atoms with nonstandard bonding numbers).

Scope (fail-closed): one ring sulfur site per ring system (neutral, no hydrogen, two ring single bonds, one or two
terminal =O and nothing else), sulfur only (the selenium and tellurium heterones are named by analogy, below the PIN, by
``ring_chalcogen_oxide``), no charged atom in the molecule, and only the ring system of the whole-molecule
``build_fused`` call (``admitted``): a ring system named inside a substituent keeps today's decline.
"""
import contextlib
import contextvars
from collections import Counter
from typing import Dict, List, Optional, Set

from rdkit import Chem

#: (id of the molecule, its ring system, the molecule) while ``build_fused`` names that molecule; nothing else admits a site
_ADMIT: "contextvars.ContextVar[Optional[tuple]]" = contextvars.ContextVar("orthonym_fused_heterone_admit", default=None)


@contextlib.contextmanager
def admitted(mol, system):
    """While this block runs, the ring heterone sites (S, P, As) of ``system`` of ``mol`` are built."""
    token = _ADMIT.set((id(mol), frozenset(system), mol) if mol is not None and system else None)
    try:
        yield
    finally:
        _ADMIT.reset(token)


def heterone_sites(mol, system) -> Optional[Dict[int, List[int]]]:
    """{ring sulfur: [its terminal =O atoms]} of ``system``; {} when there is none; None when a ring S, Se or Te of the
    system carries an exocyclic group that is not such a site (a sulfoximine =N, a ring Se oxide, a charged S)."""
    out: Dict[int, List[int]] = {}
    for a in system:
        atom = mol.GetAtomWithIdx(a)
        if atom.GetSymbol() in ("P", "As"):
            site = _pnictogen_site(mol, system, a)
            if site is False:
                return None
            if site is not None:
                out[a] = [site]
            continue
        if atom.GetSymbol() not in ("S", "Se", "Te"):
            continue
        exo = [b for b in atom.GetBonds() if b.GetOtherAtomIdx(a) not in system]
        if not exo:
            continue
        if atom.GetSymbol() != "S":
            return None
        oxo = []
        for b in exo:
            o = b.GetOtherAtom(atom)
            if not (b.GetBondType() == Chem.BondType.DOUBLE and o.GetSymbol() == "O" and o.GetDegree() == 1
                    and o.GetFormalCharge() == 0):
                return None
            oxo.append(o.GetIdx())
        if (atom.GetFormalCharge() or atom.GetNumRadicalElectrons() or atom.GetTotalNumHs() or len(oxo) > 2
                or atom.GetTotalValence() - 2 * len(oxo) != 2):
            return None
        out[a] = oxo
    return out


#: the charge-separated groups of a neutral compound ('nitro' is a compulsory prefix, not an ionic centre)
_NITRO = Chem.MolFromSmarts("[N+](=O)[O-]")


def _pnictogen_site(mol, system, a):
    """The terminal =O of a ring P or As heterone site of ``system`` (λ5, its other exocyclic ligand carbon, hydrogen,
    or an O-carbon when a ring oxygen or nitrogen stands beside it: the ring classes the cage and monocycle producers
    name with the suffix, ``ring_pnictogen_heterone``); None when the atom has no exocyclic double bond (a ring P(III)
    is no site); False when it has one but is no such site (=S, a halogen or OH ligand: today's name stays)."""
    from ..ring_pnictogen_heterone import _PIN_LIGANDS, _ligand_class, pnictogen_heterone_site
    atom = mol.GetAtomWithIdx(a)
    if not any(b.GetBondTypeAsDouble() >= 2.0 and b.GetOtherAtomIdx(a) not in system for b in atom.GetBonds()):
        return None
    x = pnictogen_heterone_site(mol, a)
    if x is None or mol.GetAtomWithIdx(x).GetSymbol() != "O":
        return False
    ring_o_or_n = any(nb.GetIdx() in system and nb.GetSymbol() in ("O", "N") for nb in atom.GetNeighbors())
    for nb in atom.GetNeighbors():
        if nb.GetIdx() in system or nb.GetIdx() == x:
            continue
        k = _ligand_class(mol, a, nb)
        if k not in _PIN_LIGANDS or (k == "OC" and not ring_o_or_n):
            return False
    return x


def sites(mol, system) -> Optional[Dict[int, List[int]]]:
    """The one heterone site of ``system`` when it is the admitted system (``admitted``) of a molecule with no ionic
    centre (an ion's parent holds its ionic centre, which ranks above the ketone class; a nitro group is no such
    centre), outside the neutral parent of an ion (``memo.ion_parent_var``) or of a class senior to the heterone
    (``ring_pnictogen_heterone.heterone_as_prefix``), else None. Two sites in one system are not built here."""
    adm = _ADMIT.get()
    if adm is None or adm[:2] != (id(mol), frozenset(system)):
        return None
    from ...assembly.memo import ion_parent_var
    from ..ring_pnictogen_heterone import heterone_as_prefix_active
    if ion_parent_var.get() or heterone_as_prefix_active():
        return None
    nitro = {i for m in mol.GetSubstructMatches(_NITRO) for i in m}
    if any((a.GetFormalCharge() and a.GetIdx() not in nitro) or a.GetNumRadicalElectrons() for a in mol.GetAtoms()):
        return None
    found = heterone_sites(mol, set(system))
    if not found or len(found) != 1:
        return None
    if any(mol.GetAtomWithIdx(a).GetSymbol() not in ("C", "N", "O", "S") and a not in found for a in system):
        return None              # a ring Si, Se, a ring P(III) ... beside the site: its hydrogen form is not checked here
    return found


def mixed_hydrogen(parent, added, found, suffix_atoms) -> bool:
    """True when the parent cites an indicated hydrogen away from the site and the name also needs added hydrogen
    ('5,7-dimethyl-1H-3λ4-thieno[3,4-d][1,2]oxathiin-3(4H)-one'). An independent count of the λ parent reads such rows
    another way (indicated hydrogen elsewhere, no added hydrogen), so they are not built here. With a ring C=O beside the
    site the indicated hydrogen goes where -(3) puts it ('1H-cyclopenta[a]naphthalene-1,2(3H)-dione
    (PIN)'), at the site or elsewhere: '5H-5λ6-dibenzo[b,e]thiepine-5,5,11(6H)-trione'."""
    if not added or not parent.indicated_hydrogen or not set(suffix_atoms) <= set(found):
        return False
    site_locants = {str(parent.atom_to_locant[s]) for s in found}
    held = {t[:-1] for t in parent.indicated_hydrogen.split(",") if t.endswith("H")}
    return bool(held - site_locants)


def admits(mol, system) -> bool:
    """True when every ring heteroatom of ``system`` but the heterone site has its standard bonding number (the
    ``selection._standard_bonding`` test for the rest) and the site is admitted."""
    found = sites(mol, system)
    if not found:
        return False
    pt = Chem.GetPeriodicTable()
    for a in system:
        if a in found:
            continue
        atom = mol.GetAtomWithIdx(a)
        if atom.GetAtomicNum() == 6:
            continue
        if (atom.GetFormalCharge() or atom.GetNumRadicalElectrons()
                or atom.GetTotalValence() != pt.GetDefaultValence(atom.GetAtomicNum())):
            return False
    return True


def principal_suffix(mol, system, found):
    """``principal_suffix``'s answer for a system with a heterone site: ('suffix', 'one', {ring atom: =O count},
    exocyclic =O atoms), or None (decline). The perception groups that hold the site (a sulfonamide, sulfonic or
    sulfinic ester, sulfone, sulfoxide) are the heterone itself (the ketone class); the rest is
    ranked as for a ketone: a senior class, or a urea, carbamate or guanidine outside the system, declines; the ring
    C=O carbons of the system join the suffix ('...-1,1,3(2H)-trione'); a fragment outside with more ketone-class =O
    than the system declines (the parent has the maximum number of principal characteristic groups)."""
    from ...perception.functional_groups import detect_functional_groups
    from ..seniority import SENIORITY_ORDER, get_principal_group, ring_skeleton_units_resolved
    from . import _PSEUDOKETONE_CLASSES, _pseudoketone_principal, _unranked_groups_outside
    groups = ring_skeleton_units_resolved(mol, detect_functional_groups(mol), system)
    site_set = set(found)
    rest = {k: [m for m in (v or ()) if not set(m) & site_set] for k, v in groups.items()}
    rest = {k: v for k, v in rest.items() if v}
    if _unranked_groups_outside(mol, rest, system):
        return None
    pg, _ = get_principal_group(mol, rest)
    if pg in _PSEUDOKETONE_CLASSES:
        pg = _pseudoketone_principal(mol, system, rest)
        if pg is None:
            return None
    if pg in _ALDEHYDE_ANALOGUES or pg is not None and pg != "ketone" and (
            pg not in SENIORITY_ORDER or SENIORITY_ORDER.index(pg) < SENIORITY_ORDER.index("ketone")):
        return None
    on_ring: Counter = Counter({s: len(o) for s, o in found.items()})
    exo = {o for v in found.values() for o in v}
    for h, o in mol.GetSubstructMatches(Chem.MolFromSmarts("[#6:1]=[OX1:2]")):
        if h in system and o not in system:
            on_ring[h] += 1
            exo.add(o)
    if _more_outside(mol, system, sum(on_ring.values())):
        return None
    return ("suffix", "one", on_ring, exo)


#: "15 Aldehydes and chalcogen analogues" stand before "16 Ketones ..., pseudoketones ... and heterones" (
#:)``SENIORITY_ORDER`` lists the chalcogen aldehydes after 'ketone', so they are named here
_ALDEHYDE_ANALOGUES = frozenset({"thioaldehyde", "selenoaldehyde", "telluroaldehyde"})


def _fragment_roots(mol, system) -> Dict[int, int]:
    """Each atom outside ``system`` mapped to the lowest-index atom of its fragment (a connected part of ``mol``
    once ``system`` is removed)."""
    frag_of: Dict[int, int] = {}
    seen: Set[int] = set(system)
    for a in mol.GetAtoms():
        start = a.GetIdx()
        if start in seen:
            continue
        stack, comp = [start], set()
        while stack:
            c = stack.pop()
            if c in seen:
                continue
            seen.add(c)
            comp.add(c)
            stack.extend(nb.GetIdx() for nb in mol.GetAtomWithIdx(c).GetNeighbors())
        for c in comp:
            frag_of[c] = start
    return frag_of


def _more_outside(mol, system, n: int) -> bool:
    """True when one fragment outside ``system`` carries more ketone-class =O (on a carbon or a ring atom) than ``n``."""
    frag_of = _fragment_roots(mol, system)
    counts: Counter = Counter()
    for a in mol.GetAtoms():
        i = a.GetIdx()
        if i not in frag_of:
            continue
        for b in a.GetBonds():
            o = b.GetOtherAtom(a)
            if (b.GetBondType() == Chem.BondType.DOUBLE and o.GetSymbol() == "O" and o.GetDegree() == 1
                    and (a.GetAtomicNum() == 6 or a.IsInRing())):
                counts[frag_of[i]] += 1
    return bool(counts) and max(counts.values()) > n


#: True while ``build_fused`` builds the second reading of a P or As site (``one_more_hydrogen``)
_ONE_MORE: "contextvars.ContextVar[bool]" = contextvars.ContextVar("orthonym_fused_heterone_one_more", default=False)


@contextlib.contextmanager
def one_more_hydrogen():
    """While this block runs, a P or As site asks its λ parent for one more hydrogen atom than its =O takes."""
    token = _ONE_MORE.set(True)
    try:
        yield
    finally:
        _ONE_MORE.reset(token)


def pnictogen_sites(mol, system) -> frozenset:
    """The P and As heterone sites of the admitted ``system`` of ``mol`` (``sites``), else an empty set."""
    found = sites(mol, system) or {}
    return frozenset(a for a in found if mol.GetAtomWithIdx(a).GetSymbol() in ("P", "As"))


def lacking(state, atoms, extra=frozenset()) -> frozenset:
    """The suffix atoms without enough hydrogen in the mancude parent: each =O takes two hydrogen atoms of the λ parent
    hydride (the site counts as its λ parent, '1H-1λ4-thiophen-1-one (PIN)'); a site in ``extra`` asks one more
    while ``one_more_hydrogen`` runs (the second reading ``build_fused`` compares)."""
    from . import hydro
    one_more = _ONE_MORE.get()
    return frozenset(a for a in atoms
                     if hydro.lacks_hydrogen(state, a, 2 * atoms[a] + (1 if one_more and a in extra else 0)))


def hydrogen_reading_is_forced(name_with, name_without) -> bool:
    """True when a P or As site's name is the same whether the site asks its λ parent for one more hydrogen atom or not.

    The λ5 site carries a ligand (or keeps a hydrogen) beside its =O. Whether that ligand's hydrogen is a hydro prefix of the
    parent or makes the suffix take added hydrogen is not settled by the book: added hydrogen is "the consequence of the
    addition of a suffix" ('Added indicated hydrogen', the Blue Book), and a λ5 P takes a ring double bond in
    printed mancude parents, while 'naphthalen-1(2H)-one (PIN)' prefers added hydrogen to hydro prefixes.
    Where the two readings give one name, it is the PIN; where they differ, the name stays below the PIN."""
    return name_with is not None and name_without is not None and name_with[0] == name_without[0]


def lambda_parent_text(mol, system, parent_base: str, atom_to_locant) -> Optional[str]:
    """The parent name with the λ token of the site: merged into the heteroatom locants of a benzo name
    ('6,1λ6,2-benzoxathiazocine') or cited in front ('5λ6-dibenzo[b,d]thiophene', fused nomenclature); None
    when the token cannot be placed (a site on a fusion locant)."""
    from ..lambda_convention import fused_lambda_name_and_prefix
    name, prefix = fused_lambda_name_and_prefix(parent_base, mol, set(system), atom_to_locant)
    return None if prefix is None else prefix + name


def no_other_system_has_a_ketone(mol, system) -> bool:
    """True when no other ring system of ``mol`` carries a ketone-class =O (on a ring C or heteroatom): the heterone
    system then holds every principal characteristic group and is the parent before ring seniority is asked (the
    maximum number of principal characteristic groups)."""
    from . import selection
    for other in selection.ring_systems(mol):
        if set(other) & set(system):
            continue
        for a in other:
            atom = mol.GetAtomWithIdx(a)
            if any(b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtom(atom).GetDegree() == 1
                   and b.GetOtherAtom(atom).GetSymbol() in ("O", "S", "Se", "Te") for b in atom.GetBonds()):
                return False
    return True
