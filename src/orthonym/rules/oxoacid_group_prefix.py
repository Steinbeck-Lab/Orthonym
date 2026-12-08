"""Substituent prefixes for mononuclear P and S oxoacid groups, read from the structure.

A group whose central atom is phosphorus or sulfur and that carries a terminal ``=O``
(``=S`` on phosphorus) is cited as a substituent prefix built from the acyl group of the
acid and the prefixes of its ligands ("Compound and complex substituent
groups", the Blue Book;; "Substituent groups derived
from polyacids"). The central atom is never a skeletal 'a' atom of a chain: a
phosphate or sulfonate written as '2-oxa-1-phosphaethyl' is a valid but unpreferred
spelling (: a chain is not terminated by O).

``oxoacid_group_prefix(mol, frag_atoms, attach_idx, name_r)`` returns the prefix or ``None``
(fail closed: every atom of ``frag_atoms`` must be consumed by the group and the R
subtrees its ligands carry).

Acyl groups built (central atom X, ligands L):

    S(=O)(=O)(OH)   sulfo                    S(=O)(=O)(O-)   sulfonato
    S(=O)(OH)       sulfino                  S(=O)(O-)       sulfinato
    S(=O)(=O)(NH2)  sulfamoyl                S(=O)(=O)(OR)   (alkoxy)sulfonyl
    S(=O)(=O)(hal)  (halo)sulfonyl           S(=O)(OR)       (alkoxy)sulfinyl
    P(=O)(OH)2      phosphono                P(=O)(O-)2      phosphonato
    P(=O)(L)(L')    L(L')phosphoryl          P(=S)(L)(L')    L(L')phosphorothioyl

The nitrogen of a sulfamoyl group carries its substituents "in the normal way" (
the Blue Book; for carbamoyl): carbon groups,
a hydroxy or alkoxy group ('methoxy(methyl)sulfamoyl') or one ylidene group
('[(dimethylamino)methylidene]sulfamoyl'). A nitrogen that carries a second nitrogen is the
hydrazide group, 'hydrazinesulfonyl' and 'hydrazinesulfinyl', with the
locants of its substituents ('2,2-dimethylhydrazine-1-sulfonyl').

The attachment may be the central atom (the acyl prefix itself) or an O or NH that links it
to the parent ('sulfooxy', 'phosphonooxy', '[(methoxysulfonyl)oxy]', 'sulfoamino'). A ligand
that is an -O-P or -O-S group is cited as that group's acyl prefix plus 'oxy' (
method (1)).
"""
from __future__ import annotations

import contextvars
import re
from typing import Callable, List, NamedTuple, Optional, Set, Tuple

from rdkit import Chem

from ..data.multipliers import multiplier_table

#: True while a wider-tier call (complete / best-effort: ``Orthonym(general_fallback=True)``) runs.
#: ``general_fallback_ctx`` is reset inside the isolated naming sessions of the fragment
#: recursion, so the P/S prefixes would stop at the first nested fragment; this variable is
#: published with it (``namer.Orthonym.name``) and is not reset there. A default-tier call
#: and the strict twin publish False, so the PIN path never gives these prefixes.
ps_tier_ctx = contextvars.ContextVar("orthonym_ps_tier", default=False)

_HAL = {9: "fluoro", 17: "chloro", 35: "bromo", 53: "iodo"}
_CONTRACTED = {"sulfo", "sulfino", "sulfonato", "sulfinato", "sulfamoyl",
               "phosphono", "phosphonato"}
_MULT = multiplier_table(4)
_MULT_BIS = multiplier_table(4, kind="complex")
_MAX_DEPTH = 8
_SIMPLE_LIGANDS = frozenset({"hydroxy", "oxido", "amino", "sulfanyl", "fluoro", "chloro",
                            "bromo", "iodo"})
_A_CHAIN = re.compile(r"\d(?:λ\d)?-(?:di|tri|tetra|penta)?(?:oxa|thia|aza|phospha)")


def has_replacement_chain(name: str) -> bool:
    """True if ``name`` carries a skeletal ('a') replacement term with its locant
    ('2-oxa', '1-phospha', '3,5-dioxa')."""
    return bool(_A_CHAIN.search(name or ""))


def _centre_candidate(mol, j: int) -> bool:
    """Phosphorus or sulfur, neutral, acyclic, carrying a terminal ``=O`` (``=S`` on P)
    and at least one ligand that is O, N or a halogen (an acid derivative, not a
    phosphine oxide, sulfoxide or sulfone)."""
    a = mol.GetAtomWithIdx(j)
    sym = a.GetSymbol()
    if sym not in ("P", "S") or a.GetFormalCharge() or a.GetNumRadicalElectrons():
        return False
    if a.IsInRing() or a.GetIsotope():
        return False
    oxo = 0
    hetero_lig = 0
    for nb in a.GetNeighbors():
        b = mol.GetBondBetweenAtoms(j, nb.GetIdx())
        dbl = b.GetBondType() == Chem.BondType.DOUBLE
        if dbl and nb.GetDegree() == 1 and nb.GetFormalCharge() == 0 and (
                nb.GetSymbol() == "O" or (sym == "P" and nb.GetSymbol() == "S")):
            oxo += 1
        elif b.GetBondType() == Chem.BondType.SINGLE and nb.GetSymbol() in (
                "O", "N", "F", "Cl", "Br", "I"):
            hetero_lig += 1
    return oxo >= 1 and hetero_lig >= 1


def _dummy_name_r(atoms, root, order=1):
    return "methylidene" if order == 2 else "methyl"


def group_shape_ok(mol, j: int) -> bool:
    """True if the centre ``j`` has the exact shape ``_acyl`` can name, whichever of its
    single-bonded neighbours is the bond towards the parent: no H, no stereo tag, only
    terminal neutral ``=O`` (``=S`` on P), the oxo and ligand counts of the acid, and ligands
    from the set ``_ligand`` names (an N-N, isocyano or isocyanato ligand is not one). The
    answer is cached on the molecule."""
    cache = getattr(mol, "_oxoacid_shape", None)
    if cache is None:
        cache = {}
        try:
            mol._oxoacid_shape = cache
        except AttributeError:                                  # pragma: no cover
            pass
    if j in cache:
        return cache[j]
    ok = False
    if _centre_candidate(mol, j):
        everything = {a.GetIdx() for a in mol.GetAtoms()}
        for nb in mol.GetAtomWithIdx(j).GetNeighbors():
            if mol.GetBondBetweenAtoms(j, nb.GetIdx()).GetBondType() != Chem.BondType.SINGLE:
                continue
            ctx = _Ctx(mol, everything, _dummy_name_r)
            ctx.shape_only = True
            if _acyl(ctx, j, nb.GetIdx(), 0) is not None:
                ok = True
                break
    cache[j] = ok
    return ok


def is_oxoacid_centre(mol, j: int) -> bool:
    """A P or S oxoacid centre whose group the leaf can name (``group_shape_ok``): the
    one predicate of the spine exclusion and of the namer, so an atom is kept off the chain
    spine only where a prefix names it."""
    return group_shape_ok(mol, j)


def is_oxoacid_linker(mol, j: int) -> bool:
    """A divalent O, S or NH joining an oxoacid centre to one other heavy atom."""
    a = mol.GetAtomWithIdx(j)
    if a.GetSymbol() not in ("O", "N", "S") or a.GetFormalCharge() or a.IsInRing():
        return False
    if a.GetDegree() != 2 or a.GetIsotope():
        return False
    if a.GetSymbol() == "N" and a.GetTotalNumHs() != 1:
        return False
    return any(is_oxoacid_centre(mol, n.GetIdx()) for n in a.GetNeighbors()
               if mol.GetBondBetweenAtoms(j, n.GetIdx()).GetBondType()
               == Chem.BondType.SINGLE)


def _subtree(mol, start: int, block: int, frag: Set[int]) -> Optional[Set[int]]:
    """Atoms reached from ``start`` without crossing ``block``; ``None`` if the walk
    leaves ``frag`` or reaches ``block`` through a ring."""
    seen = {start}
    stack = [start]
    while stack:
        cur = stack.pop()
        for nb in mol.GetAtomWithIdx(cur).GetNeighbors():
            k = nb.GetIdx()
            if k == block and cur != start:
                return None
            if k == block or k in seen:
                continue
            if k not in frag:
                return None
            seen.add(k)
            stack.append(k)
    return seen


def _enclose(tok: str) -> str:
    from ..assembly.naming_utils import apply_enclosing_marks
    return apply_enclosing_marks(tok, -1)


def _alkoxy(yl: Optional[str]) -> Optional[str]:
    if not yl or yl == "substituent" or yl.endswith("ylyl"):
        return None
    from ..assembly.substituent_enumerator import alkoxy_prefix_from_substituent
    return alkoxy_prefix_from_substituent(yl)


class _Lig(NamedTuple):
    """One ligand prefix: its ``token``, whether it is a compound prefix (enclosed and
    multiplied with bis/tris, the Blue Book) and, for an
    N-substituted amino ligand, the ``nsub`` string that goes in front of 'sulfamoyl'. A
    hydrazine ligand carries ``hydrazine``, the hydrazine with its substituents and locants
    ('hydrazine', '2,2-dimethylhydrazine'), the head of the acyl name 'hydrazinesulfonyl'."""
    token: str
    compound: bool
    nsub: Optional[str] = None
    hydrazine: Optional[str] = None
    carbon: Optional[int] = None    # the carbon atom of an R ligand (the acid stem is built on it)


def _simple_word(tok: str) -> bool:
    return tok in _SIMPLE_LIGANDS


def _lig_of(tok: str) -> _Lig:
    """A ligand token with its compound flag: the fixed one-word ligands are simple, any
    other token is compound when the shared predicate says it takes enclosing marks
    ('ethoxycarbonyl', '(dimethylamino)methylidene'; the Blue Book)."""
    from ..assembly.naming_utils import enclose_if_compound
    if _simple_word(tok):
        return _Lig(tok, False)
    return _Lig(tok, enclose_if_compound(tok) != tok)


class _Ctx:
    def __init__(self, mol, frag, name_r, stereo_centre_ok: bool = False):
        self.mol, self.frag, self.name_r = mol, frag, name_r
        #: True for a host that cites the descriptor of a stereogenic centre of the group
        #: itself (the S of a sulfinamide or sulfinate); every other host declines the group
        self.stereo_centre_ok = stereo_centre_ok
        #: True while the shape predicate probes the group: the acid-stem spelling (a naming call
        #: of its own) is not built, the shape does not depend on it
        self.shape_only = False
        #: True once a stereogenic centre of the group was accepted (``stereo_centre_ok``)
        self.chiral_centre = False
        self.used: Set[int] = set()
        #: False once the prefix uses a spelling that is not the preferred one (see
        #: ``oxoacid_group_prefix_ex``)
        self.preferred = True


def _yl(ctx: _Ctx, atoms: Set[int], root: int, order: int = 1) -> Optional[str]:
    """The '-yl' prefix of the R subtree ``atoms`` joined at ``root`` (``order`` 2: the
    '-ylidene' prefix of a subtree joined by a double bond)."""
    yl = ctx.name_r(sorted(atoms), root) if order == 1 else ctx.name_r(sorted(atoms), root, order)
    if not yl or yl == "substituent" or yl.endswith("ylyl"):
        return None
    return yl


def _ylidene_prefix(ctx: _Ctx, n_idx: int, c_idx: int, atoms: Set[int]) -> Optional[str]:
    """The ylidene prefix of the group ``atoms`` joined at ``c_idx`` to the nitrogen ``n_idx``
    by a double bond, with the geometry of that bond at its front when it is defined
    ('(E)-(dimethylamino)methylidene': "When they relate to substituent groups, they are cited
    at the front of the corresponding prefix", the Blue Book). A one-carbon
    group has no locant to cite; the geometry of any other ylidene group is not built."""
    yl = _yl(ctx, atoms, c_idx, 2)
    if yl is None:
        return None
    bond = ctx.mol.GetBondBetweenAtoms(n_idx, c_idx)
    if bond.GetStereo() == Chem.BondStereo.STEREONONE:
        return yl
    from ..perception.stereo import assign_stereochemistry
    assign_stereochemistry(ctx.mol)
    ez = bond.GetProp("_CIPCode") if bond.HasProp("_CIPCode") else None
    if ez not in ("E", "Z") or not yl.endswith(("methylidene", "benzylidene")):
        return None
    return f"({ez})-{yl}"


def _n_substituent(ctx: _Ctx, n_idx: int, k: int, order: int, depth: int
                   ) -> Optional[Tuple[_Lig, Set[int]]]:
    """The prefix of the group on atom ``k`` of the nitrogen ``n_idx`` and the atoms it
    consumes, or ``None``: a carbon group joined by a single bond ('methyl') or by a double
    bond (an ylidene group), a hydroxy group, an alkoxy group ('methoxy') or the acyl group
    of a second P or S centre ('methylsulfonyl'; ``_acyl`` records its atoms itself)."""
    mol = ctx.mol
    atom = mol.GetAtomWithIdx(k)
    if k not in ctx.frag or atom.GetIsotope() or atom.GetNumRadicalElectrons():
        return None
    if atom.GetSymbol() == "C":
        if order == 2 and any(b.GetBondType() != Chem.BondType.SINGLE for b in atom.GetBonds()
                              if b.GetOtherAtomIdx(k) != n_idx):
            return None     # an isocyanate or ketenimine carbon is not an ylidene group
        sub = _subtree(mol, k, n_idx, ctx.frag)
        if sub is None:
            return None
        yl = _yl(ctx, sub, k) if order == 1 else _ylidene_prefix(ctx, n_idx, k, sub)
        return None if yl is None else (_lig_of(yl), sub)
    if atom.GetSymbol() == "O" and order == 1 and atom.GetFormalCharge() == 0 \
            and not atom.IsInRing():
        heavy = [n.GetIdx() for n in atom.GetNeighbors() if n.GetIdx() != n_idx]
        if not heavy:
            return (_lig_of("hydroxy"), {k}) if atom.GetTotalNumHs() == 1 else None
        if len(heavy) != 1 or atom.GetTotalNumHs() or mol.GetAtomWithIdx(
                heavy[0]).GetSymbol() != "C":
            return None
        sub = _subtree(mol, heavy[0], k, ctx.frag)
        if sub is None:
            return None
        alk = _alkoxy(_yl(ctx, sub, heavy[0]))
        return None if alk is None else (_lig_of(alk), sub | {k})
    if atom.GetSymbol() in ("P", "S") and order == 1 and depth < _MAX_DEPTH:
        acyl = _acyl(ctx, k, n_idx, depth + 1)
        return None if acyl is None else (_lig_of(acyl), set())
    return None


def _amino_ligand(ctx: _Ctx, x_idx: int, lig_idx: int, on_p: bool, depth: int
                  ) -> Optional[_Lig]:
    """The nitrogen ligand ``lig_idx`` of the centre ``x_idx``: 'amino', or an N-substituted
    amino ligand whose substituents are cited in alphanumerical order ('methylamino',
    'methoxy(methyl)amino', '[(dimethylamino)methylidene]amino'); a nitrogen that carries a
    second nitrogen is the hydrazine ligand of a sulfonyl or sulfinyl group
    (``_hydrazine_ligand``)."""
    mol = ctx.mol
    a = mol.GetAtomWithIdx(lig_idx)
    order_of = {Chem.BondType.SINGLE: 1, Chem.BondType.DOUBLE: 2}
    bonds = [(n.GetIdx(), order_of.get(mol.GetBondBetweenAtoms(lig_idx, n.GetIdx()).GetBondType(), 9))
             for n in a.GetNeighbors() if n.GetIdx() != x_idx]
    if (len(bonds) > 2 or any(order == 9 for _k, order in bonds)
            or a.GetTotalNumHs() != 2 - sum(order for _k, order in bonds)):
        return None
    if not bonds:
        ctx.used.add(lig_idx)
        return _lig_of("amino")
    if any(mol.GetAtomWithIdx(k).GetSymbol() == "N" for k, _o in bonds):
        return None if on_p else _hydrazine_ligand(ctx, lig_idx, [k for k, _o in bonds], depth)
    if len(bonds) == 2 and any(order != 1 for _k, order in bonds):
        return None
    subs: List[_Lig] = []
    used = {lig_idx}
    for k, order in bonds:
        got = _n_substituent(ctx, lig_idx, k, order, depth)
        if got is None or got[1] & used:
            return None
        subs.append(got[0])
        used |= got[1]
    joined = _join_ligands(subs)
    if joined is None:
        return None
    ctx.used |= used
    return _Lig(joined + "amino", True, joined)


def _hydrazine_ligand(ctx: _Ctx, n1: int, bonds: List[int], depth: int) -> Optional[_Lig]:
    """The hydrazine ligand N1-N2 of a sulfonyl or sulfinyl group, N1 being the atom bonded
    to the centre: ``hydrazine`` and the substituents of its two nitrogen atoms with their
    locants ('2,2-dimethylhydrazine'; the Blue Book). Only single-bonded
    carbon, hydroxy and alkoxy substituents are built."""
    mol = ctx.mol
    n2s = [k for k in bonds if mol.GetAtomWithIdx(k).GetSymbol() == "N"]
    if len(n2s) != 1 or mol.GetBondBetweenAtoms(n1, n2s[0]).GetBondType() != Chem.BondType.SINGLE:
        return None
    n2 = n2s[0]
    a2 = mol.GetAtomWithIdx(n2)
    if (n2 not in ctx.frag or a2.GetFormalCharge() or a2.IsInRing() or a2.GetIsotope()
            or a2.GetNumRadicalElectrons()):
        return None
    on1 = [k for k in bonds if k != n2]
    on2 = [n.GetIdx() for n in a2.GetNeighbors() if n.GetIdx() != n1]
    if len(on2) > 2 or any(mol.GetBondBetweenAtoms(n2, k).GetBondType() != Chem.BondType.SINGLE
                           for k in on2):
        return None
    if (mol.GetAtomWithIdx(n1).GetTotalNumHs() != 1 - len(on1)
            or a2.GetTotalNumHs() != 2 - len(on2)):
        return None
    cited: List[Tuple[int, str]] = []
    used = {n1, n2}
    for locant, host, ks in ((1, n1, on1), (2, n2, on2)):
        for k in ks:
            got = _n_substituent(ctx, host, k, 1, depth)
            if got is None or got[1] & used:
                return None
            cited.append((locant, got[0].token))
            used |= got[1]
    from ..assembly.hetero_group_prefixes import hydrazine_substituents
    head = hydrazine_substituents(cited) + "hydrazine"
    ctx.used |= used
    return _Lig(head, True, hydrazine=head)


def _ligand(ctx: _Ctx, x_idx: int, lig_idx: int, depth: int) -> Optional[_Lig]:
    """The prefix of one single-bonded ligand of the centre ``x_idx``."""
    mol = ctx.mol
    a = mol.GetAtomWithIdx(lig_idx)
    if lig_idx not in ctx.frag or a.GetIsotope() or a.GetNumRadicalElectrons():
        return None
    z = a.GetAtomicNum()
    on_p = mol.GetAtomWithIdx(x_idx).GetSymbol() == "P"
    if z in _HAL and a.GetDegree() == 1 and a.GetFormalCharge() == 0:
        ctx.used.add(lig_idx)
        ctx.preferred = ctx.preferred and not on_p      # phosphorodichloridoyl
        return _lig_of(_HAL[z])
    if a.GetSymbol() == "O":
        heavy = [n.GetIdx() for n in a.GetNeighbors() if n.GetIdx() != x_idx]
        if not heavy:
            if a.GetFormalCharge() == -1 and a.GetTotalNumHs() == 0:
                ctx.used.add(lig_idx)
                return _lig_of("oxido")
            if a.GetFormalCharge() == 0 and a.GetTotalNumHs() == 1:
                ctx.used.add(lig_idx)
                return _lig_of("hydroxy")
            return None
        if a.GetFormalCharge() or a.GetTotalNumHs() or len(heavy) != 1:
            return None
        nxt = mol.GetAtomWithIdx(heavy[0])
        if (nxt.GetSymbol() == "N" and heavy[0] in ctx.frag and nxt.GetDegree() == 1
                and nxt.GetTotalNumHs() == 2 and not nxt.GetFormalCharge()
                and not nxt.GetIsotope() and not nxt.IsInRing()):
            ctx.used.update((lig_idx, heavy[0]))        # H2N-O-: 'aminooxy'
            return _lig_of("aminooxy")
        if nxt.GetSymbol() in ("P", "S") and heavy[0] in ctx.frag:
            if depth >= _MAX_DEPTH:
                return None
            ctx.used.add(lig_idx)
            acyl = _acyl(ctx, heavy[0], lig_idx, depth + 1)
            if acyl is None:
                return None
            if nxt.GetSymbol() == "P":
                ctx.preferred = False                   # method (1) of
            return _Lig(_oxy(acyl), True)
        if nxt.GetSymbol() == "C":
            sub = _subtree(mol, heavy[0], lig_idx, ctx.frag)
            if sub is None:
                return None
            alk = _alkoxy(_yl(ctx, sub, heavy[0]))
            if alk is None:
                return None
            ctx.used |= sub | {lig_idx}
            return _lig_of(alk)
        return None
    if a.GetSymbol() == "N":
        if a.GetFormalCharge() != 0 or a.IsInRing():
            return None
        ctx.preferred = ctx.preferred and not on_p      # phosphoramidoyl forms
        return _amino_ligand(ctx, x_idx, lig_idx, on_p, depth)
    if (a.GetSymbol() == "S" and a.GetDegree() == 2 and a.GetFormalCharge() == 0
            and a.GetTotalNumHs() == 0 and mol.GetAtomWithIdx(x_idx).GetSymbol() == "P"):
        heavy = [n.GetIdx() for n in a.GetNeighbors() if n.GetIdx() != x_idx]
        if len(heavy) == 1 and mol.GetAtomWithIdx(heavy[0]).GetSymbol() == "C":
            sub = _subtree(mol, heavy[0], lig_idx, ctx.frag)
            if sub is None:
                return None
            yl = _yl(ctx, sub, heavy[0])
            if yl is None:
                return None
            ctx.used |= sub | {lig_idx}
            ctx.preferred = False                       # a thio ester of the acid: infix form
            yl_c = _lig_of(yl)
            return _Lig((_enclose(yl) if yl_c.compound else yl) + "sulfanyl", True)
        return None
    if a.GetSymbol() == "S" and a.GetDegree() == 1 and a.GetFormalCharge() == 0 \
            and a.GetTotalNumHs() == 1 and mol.GetAtomWithIdx(x_idx).GetSymbol() == "P":
        ctx.used.add(lig_idx)
        return _lig_of("sulfanyl")
    if a.GetSymbol() == "C":
        # P-C: a phosphonoyl / phosphinoyl group, not the preferred spelling; S-C: an
        # 'R-sulfonyl' prefix (the sulfonamide named from its N side)
        sub = _subtree(mol, lig_idx, x_idx, ctx.frag)
        if sub is None:
            return None
        yl = _yl(ctx, sub, lig_idx)
        if yl is None:
            return None
        ctx.used |= sub
        if mol.GetAtomWithIdx(x_idx).GetSymbol() == "P":
            ctx.preferred = False
        return _lig_of(yl)._replace(carbon=lig_idx)
    return None


def _descriptors(name: str) -> List[str]:
    """The stereodescriptors of ``name`` ('2R', 'E', 'r'), sorted."""
    return sorted(re.findall(r"(?<=[\d(,])\d*[RSEZrs](?=[,)])", name))


def _oxy(acyl: str) -> str:
    if acyl in _CONTRACTED:
        return acyl + "oxy"
    return _enclose(acyl) + "oxy"


def _join_ligands(ligs: List[_Lig]) -> Optional[str]:
    """Ligand prefixes in alphanumerical order, identical ones multiplied: simple ones
    with di/tri/tetra, compound ones with bis/tris/tetrakis and enclosing marks; every
    compound prefix is enclosed, the first one included (the Blue Book:
    'bis(dimethylamino) (preferred prefix)'). A simple prefix after the
    first is enclosed too ('hydroxy(sulfanyl)phosphorothioyl'). ``None`` when a
    multiplicity has no multiplier."""
    from ..assembly.naming_utils import alpha_sort_key
    # A ligand is identified by what its prefix says, not by the atom it was read from: two
    # methyl groups on one phosphorus are the same ligand and are multiplied.
    counts: dict = {}
    first: dict = {}
    for l in ligs:
        key = (l.token, l.compound, l.nsub, l.hydrazine)
        counts[key] = counts.get(key, 0) + 1
        first.setdefault(key, l)
    parts = []
    for key in sorted(counts, key=lambda k: alpha_sort_key(k[0])):
        l = first[key]
        n = counts[key]
        if n == 1:
            parts.append((l.token, l.compound))
        elif l.compound:
            if n not in _MULT_BIS:
                return None
            parts.append((_MULT_BIS[n] + _enclose(l.token), False))
        else:
            if n not in _MULT:
                return None
            parts.append((_MULT[n] + l.token, False))
    out = ""
    for k, (tok, compound) in enumerate(parts):
        out += _enclose(tok) if (compound or k > 0) else tok
    return out


#: Charged atoms that are no ionic centre: the neutral groups drawn with a charge pair, nitro, azido, diazo and isocyano
#: ('nitro' is a compulsory prefix of a neutral compound, the Blue Book)
_CHARGE_PAIRS = tuple(Chem.MolFromSmarts(s) for s in (
    "[N+](=O)[O-]", "[#7]=[N+]=[N-]", "[#6]=[N+]=[N-]", "[C-]#[N+]"))


def _parent_outranks_acids(ctx: "_Ctx") -> bool:
    """True when the rest of the group's molecule (its connected component outside the group's fragment) holds an
    ionic centre and the fragment holds no anionic centre. Anions, zwitterions and cations rank before every acid in
    the seniority of classes (the Blue Book), so an acid function on the group is then cited in its prefix
    (the Blue Book). A charge pair of a neutral group (nitro, azido, diazo, isocyano) is no centre; an anion
    inside the fragment is the senior centre of a zwitterion and makes its own part the parent (the Blue Book);
    a counter-ion in another component is no part of the molecule. Radical electrons are not read: the callers and the
    substituent builders mark a free valence with one, so a radical parent keeps the record (the safe side)."""
    if not ctx.frag:
        return False
    mol = ctx.mol
    paired = {i for patt in _CHARGE_PAIRS for m in mol.GetSubstructMatches(patt) for i in m}
    component = next((set(c) for c in Chem.GetMolFrags(mol) if next(iter(ctx.frag)) in c), set())
    centres = [a for a in mol.GetAtoms() if a.GetIdx() in component and a.GetIdx() not in paired
               and a.GetFormalCharge()]
    if any(a.GetFormalCharge() < 0 and a.GetIdx() in ctx.frag for a in centres):
        return False
    return any(a.GetIdx() not in ctx.frag for a in centres)


def _acyl(ctx: _Ctx, x_idx: int, from_idx: Optional[int], depth: int) -> Optional[str]:
    """The acyl prefix of the centre ``x_idx`` (``from_idx`` = the bond towards the
    parent, left out)."""
    mol = ctx.mol
    if depth > _MAX_DEPTH or not _centre_candidate(mol, x_idx) or x_idx not in ctx.frag:
        return None
    x = mol.GetAtomWithIdx(x_idx)
    if x.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED:
        if not ctx.stereo_centre_ok:
            return None
        ctx.chiral_centre = True
    ctx.used.add(x_idx)
    oxo: List[int] = []
    ligs: List[int] = []
    for nb in x.GetNeighbors():
        k = nb.GetIdx()
        if k == from_idx:
            continue
        b = mol.GetBondBetweenAtoms(x_idx, k)
        if b.GetBondType() == Chem.BondType.DOUBLE:
            if not (nb.GetDegree() == 1 and nb.GetFormalCharge() == 0
                    and nb.GetTotalNumHs() == 0
                    and nb.GetSymbol() in ("O", "S")):
                return None
            oxo.append(k)
        elif b.GetBondType() == Chem.BondType.SINGLE:
            ligs.append(k)
        else:
            return None
    if x.GetTotalNumHs():
        return None
    sym = x.GetSymbol()
    if sym == "S":
        if any(mol.GetAtomWithIdx(k).GetSymbol() != "O" for k in oxo):
            return None
        if len(oxo) not in (1, 2) or len(ligs) != 1:
            return None
        ctx.used.update(oxo)
        lig = _ligand(ctx, x_idx, ligs[0], depth)
        if lig is None:
            return None
        if lig.hydrazine is not None:
            # method (1), the Blue Book: 'hydrazinesulfonyl', 'hydrazinesulfinyl';
            # a substituted hydrazine cites the locant of its free valence
            acid = "sulfonyl" if len(oxo) == 2 else "sulfinyl"
            return lig.hydrazine + (acid if lig.hydrazine == "hydrazine" else "-1-" + acid)
        if lig.carbon is not None and not ctx.shape_only:
            # (the Blue Book): the preferred acyl prefix of a sulfonic or
            # sulfinic acid is formed from the name of the acid ('benzenesulfonyl',
            # 'methanesulfonyl'), not by concatenation ('phenylsulfonyl'): the acid-stem builder
            # of the sulfur prefixes, which declines a group it cannot name
            acid = "sulfonyl" if len(oxo) == 2 else "sulfinyl"
            from ..assembly.substituent_prefix_forms import _acid_stem_oxide_prefix
            try:
                stem = _acid_stem_oxide_prefix(mol, lig.carbon, x_idx, acid)
            except Exception:                                  # noqa: BLE001
                stem = None
            # a stereo group keeps the acid stem when its descriptors are those of the R group named in this
            # molecule ('4-[(2R)-butan-2-yl]benzene-1-sulfonyl'): the acid is named alone, where a CIP rank may differ
            if stem and stem.endswith(acid) and _descriptors(stem) == _descriptors(lig.token):
                from ..assembly.naming_utils import is_substituted_substituent
                from ..assembly.prefix_derivation import built
                # a stem whose R group is substituted ('4-methylbenzene-1-sulfonyl') is a
                # substituted prefix: 'bis' (the Blue Book)
                return built(stem, substituted=is_substituted_substituent(lig.token))
        if len(oxo) == 2:
            if lig.nsub is not None:
                return lig.nsub + "sulfamoyl"
            if lig.token in ("hydroxy", "oxido", "amino"):
                return {"hydroxy": "sulfo", "oxido": "sulfonato",
                        "amino": "sulfamoyl"}[lig.token]
            return (_enclose(lig.token) if lig.compound else lig.token) + "sulfonyl"
        if lig.token in ("hydroxy", "oxido"):
            return {"hydroxy": "sulfino", "oxido": "sulfinato"}[lig.token]
        return (_enclose(lig.token) if lig.compound else lig.token) + "sulfinyl"
    # phosphorus
    if len(oxo) != 1 or len(ligs) != 2:
        return None
    ctx.used.update(oxo)
    thio = mol.GetAtomWithIdx(oxo[0]).GetSymbol() == "S"
    lg = []
    for k in ligs:
        t = _ligand(ctx, x_idx, k, depth)
        if t is None:
            return None
        lg.append(t)
    toks = sorted(l.token for l in lg)
    if not thio and toks == ["hydroxy", "hydroxy"]:
        return "phosphono"
    if not thio and toks == ["oxido", "oxido"]:
        return "phosphonato"
    joined = _join_ligands(lg)
    if joined is None:
        return None
    if thio and toks == ["hydroxy", "hydroxy"]:
        ctx.preferred = False                           # thiophosphono
    if any(l.token in ("hydroxy", "oxido") for l in lg) and not _parent_outranks_acids(ctx):
        # an acid function left on the centre: whether the group may be cited as a prefix
        # depends on the parent's principal group, which this
        # producer does not see -- unless the rest of the molecule holds an ionic centre,
        # which ranks before every acid (see _parent_outranks_acids)
        ctx.preferred = False
    return joined + ("phosphorothioyl" if thio else "phosphoryl")


def oxoacid_group_prefix(mol, frag_atoms, attach_idx: int,
                         name_r: Optional[Callable] = None) -> Optional[str]:
    """The prefix of the group (see ``oxoacid_group_prefix_ex``), or ``None``."""
    return oxoacid_group_prefix_ex(mol, frag_atoms, attach_idx, name_r)[0]


def oxoacid_group_prefix_ex(mol, frag_atoms, attach_idx: int,
                            name_r: Optional[Callable] = None, stereo_ok: bool = False):
    """``(prefix, preferred)``: the prefix of the P/S oxoacid group, or ``(None, True)``.

    A compound prefix that carries no enclosing mark of its own ('methoxysulfonyl',
    'sulfonatooxy') is returned enclosed, as the Blue Book cites it:
    '3-[(dimethoxyphosphoryl)sulfanyl]propanoic acid (PIN)', the Blue Book. The
    retained one-word prefixes stay bare.

    ``preferred`` is False when the spelling is not the preferred one, so the caller
    labels a name that holds it below the PIN (``record_non_pin_label``): a P-C, P-halogen
    or P-N ligand (phosphonoyl, phosphinoyl, phosphorodichloridoyl, phosphoramidoyl
    prefixes, -.5), a thio-ester ligand, '-P(S)(OH)2'
    (thiophosphono), method (1) of where method (2) applies, and an
    acid function left on the centre of a compound prefix (whether such a group may be a
    prefix depends on the parent's principal group).

    ``stereo_ok``: the caller cites the descriptor of a stereogenic centre of the group (the S
    of a sulfinamide) at the front of the prefix, so a group with such a centre is built, and
    its prefix is returned without enclosing marks (the caller puts them round the descriptor
    and the prefix). Without it a group with a stereogenic centre is declined."""
    tok, preferred, chiral = _group_prefix(mol, frag_atoms, attach_idx, name_r, stereo_ok)
    if tok is None:
        return None, True
    if chiral:
        # the caller cites the descriptor of the centre at the front of the prefix
        # (the Blue Book: '[(S)-aminosulfinyl]'); the enclosing marks go around both
        return tok, preferred
    if tok in _CONTRACTED or (tok[0] in "([{" and _fully_enclosed(tok)):
        return tok, preferred
    if any(m in tok for m in "([{"):
        return tok, preferred
    from ..assembly.prefix_derivation import carried
    return carried(_enclose(tok), like=tok), preferred


def _fully_enclosed(tok: str) -> bool:
    from ..assembly.naming_utils import _is_fully_enclosed
    return _is_fully_enclosed(tok)


def _has_anhydride_ligand(mol, centre: int, from_idx: int) -> bool:
    """True if the P centre carries an -O-P ligand."""
    c = mol.GetAtomWithIdx(centre)
    if c.GetSymbol() != "P":
        return False
    for nb in c.GetNeighbors():
        if nb.GetIdx() == from_idx or nb.GetSymbol() != "O":
            continue
        if any(x.GetSymbol() == "P" and x.GetIdx() != centre for x in nb.GetNeighbors()):
            return True
    return False


def _group_prefix(mol, frag_atoms, attach_idx: int,
                  name_r: Optional[Callable] = None, stereo_ok: bool = False):
    """``(prefix, preferred, chiral)``: the prefix of the P/S oxoacid group ``frag_atoms``
    attached at ``attach_idx`` or ``None``, whether its spelling is the preferred one and whether
    the group holds a stereogenic centre (``stereo_ok``). ``name_r(atoms, attach)`` names
    an R subtree as a '-yl' prefix."""
    frag = set(frag_atoms)
    if attach_idx is None or attach_idx not in frag:
        return None, True, False
    if name_r is None:
        def name_r(atoms, att, order=1):                         # noqa: E306,ARG001
            from ..assembly.substituent_enumerator import name_substituent
            return name_substituent(mol, set(atoms), att, True)
    ctx = _Ctx(mol, frag, name_r, stereo_ok)
    a = mol.GetAtomWithIdx(attach_idx)
    outside = [n.GetIdx() for n in a.GetNeighbors() if n.GetIdx() not in frag]
    if len(outside) != 1:
        return None, True, False
    try:
        if is_oxoacid_centre(mol, attach_idx) or (
                stereo_ok and _centre_candidate(mol, attach_idx)):
            bond = mol.GetBondBetweenAtoms(attach_idx, outside[0])
            if bond.GetBondType() != Chem.BondType.SINGLE:
                return None, True, False
            tok = _acyl(ctx, attach_idx, outside[0], 0)
        elif is_oxoacid_linker(mol, attach_idx):
            inner = [n.GetIdx() for n in a.GetNeighbors() if n.GetIdx() in frag]
            if len(inner) != 1:
                return None, True, False
            if a.GetSymbol() == "O" and _has_anhydride_ligand(mol, inner[0], attach_idx):
                # (the Blue Book): method (2), the diphosphoxane parent, is
                # the PIN ('3-[(1,3,3-trihydroxy-1,3-dioxo-1lambda5,3lambda5-
                # diphosphoxan-1-yl)oxy]propanoic acid (PIN)'); method (1) below is the
                # alternative the book prints beside it
                from .phosphorus import name_phosphoxane_oxy_substituent
                pin = name_phosphoxane_oxy_substituent(mol, attach_idx, outside[0])
                if pin is not None:
                    return pin, True, False
            ctx.used.add(attach_idx)
            acyl = _acyl(ctx, inner[0], attach_idx, 0)
            if acyl is None:
                return None, True, False
            if a.GetSymbol() == "O":
                tok = _oxy(acyl)
            else:
                end = "amino" if a.GetSymbol() == "N" else "sulfanyl"
                tok = (acyl + end if acyl in _CONTRACTED else _enclose(acyl) + end)
        else:
            return None, True, False
    except RecursionError:
        return None, True, False
    if tok is None or ctx.used != frag:
        return None, True, False
    return tok, ctx.preferred, ctx.chiral_centre


def note_ps_form(token: str, preferred: bool) -> None:
    """A producer gave this P/S group prefix in place of its 'a' chain: record the book
    form (so the mechanical retry exists) and, when the spelling is not the preferred one,
    the label-only non-PIN record (a name that holds ``token`` is labelled below the PIN).
    The one place the lane reports a form to the retry ladder."""
    from ..assembly.book_prefixes import note_book_form
    note_book_form('ps')
    if not preferred:
        from ..metrics.provenance import record_non_pin_label
        record_non_pin_label(
            token, rule="P-67.1.4.1.1",
            detail="the preferred prefix of an acid group is derived from the preferred "
                   "name of the acid (P-67.1.4.1.1.3, BlueBookV2.md:36058); this spelling "
                   "is a valid systematic one")
