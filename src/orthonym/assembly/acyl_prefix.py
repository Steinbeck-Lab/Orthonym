"""The acyl prefix of a saturated chain substituent that is a carbonyl group and carries another
detachable group: '2-hydroxypropanoyl', not '2-hydroxy-1-oxopropyl'.

``substituent_naming._name_polyfunctional_acyclic_substituent_impl`` numbers a chain from its free
valence and cites every group on it as a detachable prefix, the oxo on the free-valence carbon
included ('1-oxo'). That spelling is the name of the group by substitution on a ``-yl`` prefix; the
Blue Book gives the acyl group the name of the acid and puts the other groups on it.

Acyl groups derived from carboxylic acids with names retained only for general
nomenclature, (the Blue Book): "substitution on acyl groups is identical to that of
acids ... Preferred IUPAC names are systematic substitutive names", with 'propanoyl (preferred prefix)',
'1-oxopropyl' the alternative that is not preferred. Substituted acyl prefixes the book prints as
preferred: '3-chloropropanoyl' (N-acetyl-N-(3-chloropropanoyl)benzamide (PIN)),
'2-methylidenebutanoyl' ([2,3-dichloro-4-(2-methylidenebutanoyl)phenoxy]acetic acid (PIN)),
'oxoacetyl' and, for the two-carbon acyl, 'chloroacetyl' ((chloroacetyl)oxyl (PIN)); the
locant of the one position a substituent can take on an acetyl group is omitted, "All
locants are omitted for parent compounds when all substitutable hydrogen atoms have the same locant".
"""
from typing import Dict, List, Optional

from .acyl_halide_prefix import carbono_acyl_prefix


def is_acyl_prefix(name: str) -> bool:
    """True when ``name`` is an acyl name ``acyl_prefix_text`` spells ('2-oxopropanoyl', 'chloroacetyl'),
    not the '1-oxopropyl' form that cites the oxo of the free-valence carbon as a prefix."""
    return name.endswith(("anoyl", "acetyl"))


def acyl_prefix_text(mol, attach_idx: int, sub_atoms, prefix_on: Dict[int, List[str]],
                     groups: Dict[str, List[int]], backbone) -> Optional[str]:
    """The acyl name of a linear saturated chain (``backbone``, numbered from ``attach_idx``) whose
    free-valence carbon carries an oxo and nothing else, with the other groups of ``groups`` (prefix ->
    locants counted from the free valence) on it; None when the chain is not such a group. A two-carbon
    acyl takes one kind of prefix (acetyl has one position and the locant is omitted); two different
    prefixes on the one carbon need the enclosing marks of and the caller keeps its
    spelling. An acyl group on a nitrogen is the acylamino prefix of an amide: Substituents of the
    types -NH-CO-R and -NH-SO2-R (the Blue Book) names it by the 'amido' prefix (method (1),
    '(4-acetamido-3-methylphenyl)arsonic acid (PIN)') or by 'acylamino' (method (2)); that
    choice is not made here and the caller keeps its spelling."""
    n_carbons = len(backbone)
    if n_carbons < 2 or prefix_on.get(attach_idx) != ["oxo"]:
        return None
    if any(nb.GetAtomicNum() == 7 for nb in mol.GetAtomWithIdx(attach_idx).GetNeighbors()
           if nb.GetIdx() not in sub_atoms):
        return None
    rest = {p: [loc for loc in locs if not (p == "oxo" and loc == 1)] for p, locs in groups.items()}
    rest = {p: locs for p, locs in rest.items() if locs}
    if not rest or (n_carbons == 2 and len(rest) != 1):
        return None
    from ..data.chain_names import get_chain_prefix
    from .naming_utils import alpha_sort_key
    from .substituent_naming import _joined_prefix_parts, _located_prefix_part
    parts = [_located_prefix_part(p, rest[p], cite_locants=n_carbons > 2)
             for p in sorted(rest, key=alpha_sort_key)]
    return "".join(_joined_prefix_parts(parts)) + (
        "acetyl" if n_carbons == 2 else f"{get_chain_prefix(n_carbons)}anoyl")


def is_acylsulfanyl(mol, sub_atoms, attach_idx) -> bool:
    """True for a thioester group -S-CO-R attached at its sulfur, R hydrogen or a carbon-only
    group: (the Blue Book) "an ester group is indicated by preferred prefixes
    [...] such as 'acylsulfanyl' for the group -S-CO-R", '1-[(acetylsulfanyl)peroxy]propan-1-one
    (PIN)'. The fragment holds the sulfur, one oxo oxygen and carbon atoms only, with no
    charge and no radical."""
    from rdkit import Chem
    try:
        sub_set = set(sub_atoms)
        s = mol.GetAtomWithIdx(attach_idx)
        if attach_idx not in sub_set or s.GetSymbol() != 'S' or s.GetTotalNumHs():
            return False
        inner = [x for x in s.GetNeighbors() if x.GetIdx() in sub_set]
        if len(inner) != 1 or inner[0].GetSymbol() != 'C':
            return False
        oxo = [x for x in inner[0].GetNeighbors() if x.GetSymbol() == 'O' and x.GetDegree() == 1
               and mol.GetBondBetweenAtoms(x.GetIdx(), inner[0].GetIdx()).GetBondType()
               == Chem.BondType.DOUBLE]
        if len(oxo) != 1:
            return False
        for idx in sub_set:
            a = mol.GetAtomWithIdx(idx)
            if a.GetFormalCharge() or a.GetNumRadicalElectrons():
                return False
            if idx not in (attach_idx, oxo[0].GetIdx()) and a.GetSymbol() != 'C':
                return False
        return True
    except Exception:
        return False



def is_carbamate_amino_branch(mol, sub_atoms, attach_idx) -> bool:
    """True for a chain branch attached at an acyclic carbon (or at the nitrogen of the group itself) whose only
    heteroatoms are one carbamate ester group -NH-CO-O-R on it (Boc, Cbz, Fmoc, alkoxycarbonyl): the '[(alkoxycarbonyl)amino]' prefix of
    (the Blue Book), '(benzyloxy)carbonyl (preferred prefix)', on an alkyl chain
    ('2-[(tert-butoxycarbonyl)amino]ethyl'). The chain and the nitrogen are acyclic; R may hold rings. No charge, radical
    or isotope."""
    from rdkit import Chem
    try:
        sub_set = set(sub_atoms)
        a0 = mol.GetAtomWithIdx(attach_idx)
        if attach_idx not in sub_set or a0.GetSymbol() not in ('C', 'N') or a0.IsInRing():
            return False      # attached at a chain carbon, or the group itself at its nitrogen
        ns = [i for i in sub_set if mol.GetAtomWithIdx(i).GetSymbol() == 'N']
        if len(ns) != 1:
            return False
        n = mol.GetAtomWithIdx(ns[0])
        if n.IsInRing() or n.GetTotalNumHs() != 1 or n.GetDegree() != 2:
            return False
        carbonyl = [x for x in n.GetNeighbors() if any(
            o.GetSymbol() == 'O' and o.GetDegree() == 1
            and mol.GetBondBetweenAtoms(o.GetIdx(), x.GetIdx()).GetBondType() == Chem.BondType.DOUBLE
            for o in x.GetNeighbors())]
        if len(carbonyl) != 1:
            return False
        c = carbonyl[0]
        ester_o = [o for o in c.GetNeighbors() if o.GetSymbol() == 'O'
                   and mol.GetBondBetweenAtoms(o.GetIdx(), c.GetIdx()).GetBondType() == Chem.BondType.SINGLE]
        if len(ester_o) != 1 or ester_o[0].GetDegree() != 2 or c.IsInRing():
            return False
        oxo = next(o.GetIdx() for o in c.GetNeighbors() if o.GetIdx() != ester_o[0].GetIdx() and o.GetSymbol() == 'O')
        # the chain side: the carbons reached from the attachment without crossing the nitrogen, all acyclic
        chain, stack = set(), [attach_idx]
        while stack:
            x = stack.pop()
            if x in chain or x == ns[0] or x not in sub_set:
                continue
            chain.add(x)
            stack.extend(nb.GetIdx() for nb in mol.GetAtomWithIdx(x).GetNeighbors())
        if any(mol.GetAtomWithIdx(x).IsInRing() or mol.GetAtomWithIdx(x).GetSymbol() != 'C' for x in chain):
            return False
        allowed = {ns[0], c.GetIdx(), oxo, ester_o[0].GetIdx()}
        for idx in sub_set:
            a = mol.GetAtomWithIdx(idx)
            if a.GetFormalCharge() or a.GetNumRadicalElectrons() or a.GetIsotope():
                return False
            if idx not in allowed and a.GetSymbol() != 'C':
                return False
        return True
    except Exception:
        return False


def is_alkoxycarbonyl_branch(mol, sub_atoms, attach_idx) -> bool:
    """True for an ester group -CO-O-R (or -CO-S-R) attached at its carbonyl carbon to a ring atom, R a group of carbon
    atoms only:
    the 'alkoxycarbonyl' ('(alkylsulfanyl)carbonyl') prefix of (the Blue Book), '2-chloro-6-(ethoxycarbonyl)benzoic acid (PIN)'
    . No charge, radical or isotope."""
    from rdkit import Chem
    try:
        sub_set = set(sub_atoms)
        c = mol.GetAtomWithIdx(attach_idx)
        if attach_idx not in sub_set or c.GetSymbol() != 'C' or c.IsInRing():
            return False
        inner = [x for x in c.GetNeighbors() if x.GetIdx() in sub_set]
        oxo = [x for x in inner if x.GetSymbol() == 'O' and x.GetDegree() == 1
               and mol.GetBondBetweenAtoms(x.GetIdx(), attach_idx).GetBondType() == Chem.BondType.DOUBLE]
        ether = [x for x in inner if x.GetSymbol() in ('O', 'S') and x.GetDegree() == 2 and not x.IsInRing()
                 and mol.GetBondBetweenAtoms(x.GetIdx(), attach_idx).GetBondType() == Chem.BondType.SINGLE]
        if len(oxo) != 1 or len(ether) != 1 or len(inner) != 2:
            return False
        # on a ring only: on a chain the decomposition and chain-end routes own the ester ('diethyl
        # 2-methyl-3-oxobutanedioate (PIN)' lost its name when this namer took the chain branch)
        if not any(nb.IsInRing() for nb in c.GetNeighbors() if nb.GetIdx() not in sub_set):
            return False
        from .alkoxy_oxo_branch import acyl_oxo_on_link
        keep = {oxo[0].GetIdx(), ether[0].GetIdx(), acyl_oxo_on_link(mol, ether[0], attach_idx)}
        for idx in sub_set:
            a = mol.GetAtomWithIdx(idx)
            if a.GetFormalCharge() or a.GetNumRadicalElectrons() or a.GetIsotope():
                return False
            if idx not in keep and a.GetSymbol() != 'C':
                return False
        return True
    except Exception:
        return False


def is_pin_fg_branch(mol, sub_atoms, attach_idx) -> bool:
    """The branches the PIN-tier functional-group namer of ``substituent_naming`` takes besides a chain carboxamide:
    'acylsulfanyl', '[(alkoxycarbonyl)amino]', 'alkoxycarbonyl' and 'alkoxy...oxo' (the Blue Book),
    a ring on a branched attachment carbon (``is_ring_on_branched_carbon``) and a ring farther along the carbon group
    of a branched attachment carbon (``is_ring_past_branched_carbon``)."""
    from .alkoxy_oxo_branch import is_alkoxy_oxo_chain_branch
    return (is_acylsulfanyl(mol, sub_atoms, attach_idx) or is_carbamate_amino_branch(mol, sub_atoms, attach_idx)
            or is_alkoxycarbonyl_branch(mol, sub_atoms, attach_idx)
            or is_alkoxy_oxo_chain_branch(mol, sub_atoms, attach_idx)
            or is_ring_on_branched_carbon(mol, sub_atoms, attach_idx)
            or is_ring_past_branched_carbon(mol, sub_atoms, attach_idx))


def is_ring_on_branched_carbon(mol, sub_atoms, attach_idx) -> bool:
    """True when the attachment atom is a saturated carbon outside every ring, with no heteroatom on it, that holds two
    or more carbon branches of the group, one of them a ring atom: 'cyclopropyl(phenyl)methyl',
    'dicyclopropyl(phenyl)methyl', '2-methyl-1-phenylpropyl'. The book names such a group on the acyclic carbon, the
    second and further prefixes enclosed: 'cyclopropyl(phenyl)methanol (PIN)' (the Blue Book), 'bromo(4-methyl
    phenyl)methyl (preferred prefix)', '(4-methylphenyl)di(phenyl)methyl (preferred prefix)'. The
    namer is asked only after the strict steps before it declined the group."""
    inside = _branched_carbon_head(mol, sub_atoms, attach_idx)
    return bool(inside) and any(x.IsInRing() for x in inside)


def is_ring_past_branched_carbon(mol, sub_atoms, attach_idx) -> bool:
    """True when the attachment atom is the branched carbon of ``is_ring_on_branched_carbon`` and the group holds a
    ring that is not bonded to it: '1-phenylpropan-2-yl', '4-phenylbutan-2-yl', '5-cyclohexylhexan-3-yl'. Only the
    attachment carbon is tested; the rest of the group may hold a chain multiple bond or a heteroatom link, which the
    located namer cites as prefixes ('7-phenyl-4-propylhept-1-en-4-yl', '1-anilinopropan-2-yl', '1-(benzenesulfonyl)
    propan-2-yl'), or declines. Such a group is named on its principal substituent chain through the free valence, its
    ring cited as a prefix ("The principal substituent chain", the Blue Book: (b) "the greater number of
    skeletal atoms, i.e., the longest chain", (d) "the greater number of multiple bonds", (k) "the greatest number of
    substituents of any kind", (l) "the lowest locants for substituents"; the free valence of an alkanyl group is
    cited at a position other than 1). The strict steps of the substituent namer give no name for
    it (a ring-bearing group they decline is refused), so the PIN tier gave none for '4-(1-phenylpropan-2-yl)phenol'
    or 'N-(4-phenylbutan-2-yl)acetamide' (an amine-name route of the decomposition engine named a few such groups,
    'N-(5-phenylhexan-2-yl)acetamide'). The namer is asked only after the strict steps before it declined the
    group, and never for a group that may hold a chain of four or more heterounits (``_may_need_a_name``)."""
    inside = _branched_carbon_head(mol, sub_atoms, attach_idx)
    if not inside or any(x.IsInRing() for x in inside):
        return False
    try:
        return any(mol.GetAtomWithIdx(a).IsInRing() for a in sub_atoms) and not _may_need_a_name(mol, sub_atoms)
    except Exception:  # noqa: BLE001 -- deny by default
        return False


def _may_need_a_name(mol, sub_atoms) -> bool:
    """True when the group holds four or more heteroatoms outside every ring that each link two or more atoms. A chain
    of four or more heterounits in a substituent group takes a skeletal replacement ('a') name (
    the Blue Book; "since four heteroatoms are also present in the N-substituent group, it must also be named by
    skeletal replacement ('a') nomenclature"), and the located namer builds none: it named the peptide chain on
    the amide nitrogen of an asparagine residue as nested '...amino}-1-oxopropan-2-yl' prefixes. Every linking
    heteroatom counts, on one chain or not, so the test may refuse a group that a finer reading would name."""
    linking = 0
    for idx in sub_atoms:
        atom = mol.GetAtomWithIdx(idx)
        if atom.GetSymbol() not in ('C', 'H') and not atom.IsInRing() and atom.GetDegree() >= 2:
            linking += 1
    return linking >= 4


def _branched_carbon_head(mol, sub_atoms, attach_idx):
    """The atoms of the group bonded to the attachment atom when that atom is a saturated, uncharged carbon outside
    every ring whose bonds are all single and whose two or more neighbours inside the group are all carbon; else
    ``None``."""
    try:
        sub_set = set(sub_atoms)
        head = mol.GetAtomWithIdx(attach_idx)
        if attach_idx not in sub_set or head.GetSymbol() != 'C' or head.IsInRing() or head.GetFormalCharge():
            return None
        inside = [b.GetOtherAtom(head) for b in head.GetBonds() if b.GetOtherAtomIdx(attach_idx) in sub_set]
        if any(b.GetBondTypeAsDouble() != 1.0 for b in head.GetBonds()):
            return None
        if any(x.GetSymbol() != 'C' for x in inside) or len(inside) < 2:
            return None
        return inside
    except Exception:  # noqa: BLE001 -- deny by default
        return None


def is_carboacyl_head(mol, frag_atoms, attach_idx) -> bool:
    """True when the attachment atom is the carbonyl carbon of a chain carboacyl branch R-CO- (R an acyclic carbon):
    a carbon outside every ring that carries one terminal =O and exactly one other carbon of the fragment, which is
    not a ring atom. A ring carbon there is an aroyl or cycloalkanecarbonyl head, which the located-FG writer
    already spells as the acyl name ('benzoyl', 'cyclohexanecarbonyl')."""
    from rdkit import Chem
    try:
        sub_set = set(frag_atoms)
        head = mol.GetAtomWithIdx(attach_idx)
        if attach_idx not in sub_set or head.GetSymbol() != 'C' or head.IsInRing():
            return False
        oxo = [b for b in head.GetBonds() if b.GetBondType() == Chem.BondType.DOUBLE
               and b.GetOtherAtom(head).GetSymbol() == 'O' and b.GetOtherAtom(head).GetDegree() == 1]
        chain = [x for x in head.GetNeighbors() if x.GetIdx() in sub_set and x.GetSymbol() == 'C']
        return len(oxo) == 1 and len(chain) == 1 and not chain[0].IsInRing()
    except Exception:
        return False


def _head_on_nitrogen(mol, sub_atoms, attach_idx) -> bool:
    """True when the carbonyl carbon at ``attach_idx`` is bound to a nitrogen outside the fragment (an acyl on N)."""
    sub_set = set(sub_atoms)
    return any(nb.GetAtomicNum() == 7 and nb.GetIdx() not in sub_set for nb in mol.GetAtomWithIdx(attach_idx).GetNeighbors())


def tier_fg_engages(mol, sub_atoms, attach_idx, best_effort, pin) -> bool:
    """Whether Tier FG (the located FG assembly) names the fragment: best-effort or the PIN carve-outs, from an
    attachment atom of the fragment. A ring-bearing chain carboacyl branch is not assembled as '2-R-1-oxoethyl': the
    cascade declines it and the caller spells the acyl group ("Definitions and name formation",
    the Blue Book: "Compound substitutive names for acyclic acyl groups, such as '1-oxopropyl' ... are included
    for use in general nomenclature"; the acyl name is the preferred prefix, "CH3-CO– acetyl (preferred
    prefix) ethanoyl 1-oxoethyl"). The head of an acyl on a nitrogen is not declined: that group is the amido
    prefix of (``n_acyl_amido``), which is built before this one is asked; where it cannot name the group
    (the PIN tier's amide handler names no amide of a three-carbon N-substituent beside a ring-bearing acyl) nothing spells the acyl, and it floats as 'N-<acyl>' on a
    parent that has no nitrogen suffix (Position of locants, the Blue Book), so the general '[1-oxo-2-R-ethyl](R')amino' name stands."""
    if not (best_effort or pin) or attach_idx is None or attach_idx not in set(sub_atoms):
        return False
    try:
        return not (best_effort and is_carboacyl_head(mol, sub_atoms, attach_idx)
                    and any(mol.GetAtomWithIdx(a).IsInRing() for a in sub_atoms)
                    and not _head_on_nitrogen(mol, sub_atoms, attach_idx))
    except Exception:
        return True


def one_carbon_acyl_prefix(mol, attach_idx: int, sub_set) -> Optional[str]:
    """Roadmap N5e: a one-carbon chain carrying =O and one more group is an acyl group (
    the Blue Book) -- 'carbamoyl', '(R)carbamoyl', '<ring>-1-carbonyl', 'methoxycarbonyl', 'benzoyl' -- never
    '{[R]amino}(oxo)methyl': "method (2) ['carbamoyl'] for rings and ring systems"
    . The book's prefix (``book_prefixes.acyl_group_prefix``), or None."""
    from .book_prefixes import acyl_group_prefix, book_forms_enabled
    from .substituent_naming import name_substituent_fragment
    if (oxamoyl := oxamoyl_prefix(mol, attach_idx, sub_set)) is not None:
        return oxamoyl                               # -CO-CO-NH2 on a ring
    if (carbono := carbono_acyl_prefix(mol, sub_set, attach_idx)) is not None:
        return carbono                               # 'carbonocyanidoyl'
    if not book_forms_enabled():
        return None
    parents = [nb.GetIdx() for nb in mol.GetAtomWithIdx(attach_idx).GetNeighbors() if nb.GetIdx() not in sub_set]
    if len(parents) != 1:
        return None

    def _part(atoms, root):
        boundary = [nb.GetIdx() for nb in mol.GetAtomWithIdx(root).GetNeighbors() if nb.GetIdx() not in atoms]
        try:
            nm = name_substituent_fragment(mol, sorted(atoms), root, boundary)
        except Exception:  # noqa: BLE001
            return None
        return None if (not nm or nm == 'substituent') else nm
    return acyl_group_prefix(mol, attach_idx, parents[0], set(sub_set), _part)


def oxamoyl_prefix(mol, attach_idx: int, sub_set) -> Optional[str]:
    """'oxamoyl' for the group -CO-CO-NH2 (``sub_set``, attached at the carbonyl carbon ``attach_idx``) on a ring
    atom, else None. (the Blue Book) "the group -CO-CO-NH2 is named using the prefixes 'amino' and
    'oxo' as in method (1) ...; by using the name 'oxamoyl' as in method (2)", and "method (1)
    is preferred for chains and method (2) for rings and ring systems, heterogeneous chains, and on nonterminal atoms
    of carbon chains" (rings only here): '2-oxamoylpyridine-3-carboxylic acid (PIN)'
    , not '2-(2-amino-1,2-dioxoethyl)pyridine-3-carboxylic acid'."""
    from .substituent_naming import oxamoyl_branch_name
    sub = set(sub_set)
    if len(sub) < 5 or any(mol.GetAtomWithIdx(i).GetIsotope() for i in sub):
        return None
    parents = [nb.GetIdx() for nb in mol.GetAtomWithIdx(attach_idx).GetNeighbors() if nb.GetIdx() not in sub]
    if len(parents) != 1 or not mol.GetAtomWithIdx(parents[0]).IsInRing():
        return None
    if len(sub) == 5:
        if _charge_or_label_on(mol, sub):
            return None
        return oxamoyl_branch_name(mol, parents[0], attach_idx)
    return _substituted_oxamoyl(mol, attach_idx, parents[0], sub)


def _charge_or_label_on(mol, atoms) -> bool:
    """A charge, or a nuclide of the labelled molecule being named, on one of the oxamoyl atoms ``atoms``
    (-CO-CO-N<): 'oxamoyl' numbers none of its atoms, so no descriptor can locate the label (
    the Blue Book). A label on an N-substituent is that substituent's own ('[(13C)methyl]'), and a charge
    there is its own ('4-nitrophenyl')."""
    from .locant_omission import skeleton_label_on_atoms
    return (any(mol.GetAtomWithIdx(i).GetFormalCharge() for i in atoms)
            or skeleton_label_on_atoms(mol, atoms, any_drawing=True))


def _double_o(mol, c_idx: int, nb) -> bool:
    return nb.GetSymbol() == 'O' and mol.GetBondBetweenAtoms(c_idx, nb.GetIdx()).GetBondTypeAsDouble() == 2.0


def _substituted_oxamoyl(mol, c1: int, parent: int, sub: set) -> Optional[str]:
    """'methyloxamoyl', '[methyl(phenyl)oxamoyl]' for -CO-CO-N(R)R' (``sub``, attached at ``c1``): 'oxamoyl (preferred
    prefix) (full substitution; see)' (the Blue Book). The -CO-N(R)R' end is named by the book's
    carbamoyl writer (``book_prefixes.acyl_group_prefix``, '[methyl(phenyl)carbamoyl]'), and the
    group is that name with 'oxamoyl' for its final 'carbamoyl' (the same substituents on the same nitrogen). Any other
    end (a ring nitrogen, 'piperidine-1-carbonyl'; a nitrogen bonded to N, O or S) declines."""
    from .book_prefixes import acyl_group_prefix, book_forms_enabled
    from .substituent_naming import name_substituent_fragment
    if not book_forms_enabled():
        return None
    a1 = mol.GetAtomWithIdx(c1)
    nb1 = [nb for nb in a1.GetNeighbors() if nb.GetIdx() != parent]
    o1 = [nb.GetIdx() for nb in nb1 if _double_o(mol, c1, nb)]
    c2 = [nb.GetIdx() for nb in nb1 if nb.GetSymbol() == 'C']
    if len(nb1) != 2 or len(o1) != 1 or len(c2) != 1:
        return None
    nb2 = [nb for nb in mol.GetAtomWithIdx(c2[0]).GetNeighbors() if nb.GetIdx() != c1]
    n2 = [nb for nb in nb2 if nb.GetSymbol() == 'N' and not nb.IsInRing()]
    if (len(nb2) != 2 or sum(_double_o(mol, c2[0], nb) for nb in nb2) != 1 or len(n2) != 1
            or any(x.GetSymbol() != 'C' for x in n2[0].GetNeighbors())):
        return None     # an N-amino or N-hydroxy end ('N-anilino...') is no plain substituted carbamoyl group
    o2 = [nb.GetIdx() for nb in nb2 if _double_o(mol, c2[0], nb)]
    if _charge_or_label_on(mol, {c1, o1[0], c2[0], o2[0], n2[0].GetIdx()}):
        return None

    def _part(atoms, root):
        # The N-substituents are named as the benzamide writer names its N-substituents (rules.benzene
        # ``_detect_n_substituents``): the fragment namer, else the amide N-substituent namer for a ring-bearing
        # branch ('1-methylpiperidin-4-yl', which the fragment namer leaves unnamed on the PIN tier), then the
        # branch's stereodescriptors ('[(1S)-1-phenylethyl]'). A branch whose descriptors
        # are not all written declines.
        from ..rules.amides import _name_n_substituent
        from ..rules.stereochemistry import count_expressed_stereo_descriptors
        from .n_substituent_stereo import _stereo_units, cite_n_substituent_stereo
        boundary = [nb.GetIdx() for nb in mol.GetAtomWithIdx(root).GetNeighbors() if nb.GetIdx() not in atoms]
        try:
            nm = name_substituent_fragment(mol, sorted(atoms), root, boundary)
            if not nm or nm == 'substituent':
                ordered = [root] + sorted(set(atoms) - {root})
                nm = _name_n_substituent(mol, ordered, sum(mol.GetAtomWithIdx(a).GetSymbol() == 'C' for a in atoms),
                                         refusal_as_none=True)
            if not nm or nm == 'substituent' or nm.startswith('substituent'):
                return None
            units = _stereo_units(mol, list(atoms))
            nm = cite_n_substituent_stereo(mol, atoms, root, nm)
        except Exception:  # noqa: BLE001
            return None
        if not nm or (units and count_expressed_stereo_descriptors(nm) < units):
            return None
        return nm
    carbamoyl = acyl_group_prefix(mol, c2[0], c1, sub - {c1, o1[0]}, _part)
    if not carbamoyl or carbamoyl == 'carbamoyl' or not carbamoyl.endswith('carbamoyl'):
        return None
    return carbamoyl[:-len('carbamoyl')] + 'oxamoyl'


def ring_acyl_branch_prefix(mol, sub_atoms, attach_idx: int) -> Optional[str]:
    """The acyl prefix of a branch whose head is an acyclic carbon bearing =O ('benzoyl', '3-(trifluoromethyl)benzoyl',
    'phenylcarbamoyl'; ``strict_ring_prefix.acyl_branch_head``), through :func:`one_carbon_acyl_prefix` (
    ); None for any other branch."""
    from .strict_ring_prefix import acyl_branch_head
    head = acyl_branch_head(mol, sub_atoms, attach_idx)
    return None if head is None else one_carbon_acyl_prefix(mol, head, set(sub_atoms) | {head})


def book_acyl_name(mol, sub_atoms, attach_idx: int) -> Optional[str]:
    """The ring chokepoint's acyl prefix of a branch whose carbonyl carries a ring directly or through one N or O
    ('benzoyl', '2,3-dihydro-1H-indole-1-carbonyl', 'phenylcarbamoyl', 'phenoxycarbonyl'), by
    :func:`ring_acyl_branch_prefix`; None for any other branch (a chain acyl group keeps the chokepoint's own name)
    and for the writer's general form 'R(oxo)methyl'. PIN tier only (``at_pin_tier``): at the wider tiers the
    chokepoint's own name stands, as the parent and spelling choices that follow are tuned to it (the writer's name
    there moved ten best-effort names, some to worse spellings, on the eval sets)."""
    from ..rules.pin_vocabulary import at_pin_tier
    from .strict_ring_prefix import acyl_branch_head
    if not at_pin_tier():
        return None
    sub_set = set(sub_atoms)
    head = acyl_branch_head(mol, sub_set, attach_idx)
    if head is None:
        return None
    nbrs = [n for n in mol.GetAtomWithIdx(head).GetNeighbors() if n.GetIdx() in sub_set and n.GetAtomicNum() != 8
            or n.GetIdx() in sub_set and mol.GetBondBetweenAtoms(head, n.GetIdx()).GetBondTypeAsDouble() == 1]
    if not any(n.IsInRing() or (n.GetAtomicNum() in (7, 8) and any(
            m.IsInRing() for m in n.GetNeighbors() if m.GetIdx() != head)) for n in nbrs):
        return None
    name = ring_acyl_branch_prefix(mol, sub_set, attach_idx)
    return None if name is None or name.rstrip(')]}').endswith('(oxo)methyl') else name


def _free_valence_at_one(mol, attach_idx: int, name: str) -> bool:
    """True when ``name`` is an alkyl-type prefix ('1-carboxy-2-methylpropyl', no free-valence locant) of an acyclic
    group attached at ``attach_idx``: (the Blue Book) the free valence of such a prefix is at
    position 1, so a stereocentre at the attachment has the locant 1, which cites
    ('[(1R)-1-chloropropyl]benzene (PIN)')."""
    import re
    if mol.GetAtomWithIdx(attach_idx).IsInRing() or mol.GetAtomWithIdx(attach_idx).GetSymbol() != 'C':
        return False
    return bool(re.search(r"(?:meth|eth|prop|but|pent|hex|hept|oct|non|dec)yl$", name)) and not re.search(
        r"-\d+-yl$", name) and re.match(r"1-", name.lstrip("([{")) is not None


def demoted_n_carbamoyl(suffix_name, locants, n_substituents, n_hydroxy, prefix_forms):
    """The prefix of a demoted ring carboxamide whose nitrogen carries substituents (or the N-hydroxy of a hydroxamic
    acid), as the benzene handler builds it: (the Blue Book) 'carbamoyl' for rings, the
    N-substituents without the italic N ('5-methyl-2-[methyl(phenyl)carbamoyl]benzoic acid (PIN)'). One
    group only; None for any other N-substituted suffix (the caller declines); a group whose nitrogen carries nothing
    takes its plain prefix form from ``prefix_forms``."""
    if not n_substituents.get(suffix_name) and suffix_name not in n_hydroxy:
        return prefix_forms.get(suffix_name)
    if suffix_name != 'carboxamide' or len(locants) != 1:
        return None
    from ..rules.benzene import _build_n_substituted_sulfamoyl_prefix
    names = list(n_substituents.get(suffix_name) or []) + (['hydroxy'] if suffix_name in n_hydroxy else [])
    return _build_n_substituted_sulfamoyl_prefix(names, 'carbamoyl')
