"""Kinds of substitutable position of a free ring or a parent hydride, for the writers of a
ring prefix and of an ionic or amine suffix."""
from rdkit import Chem, rdBase


def one_kind_of_ring_position(mol, ring_atoms) -> bool:
    """(the Blue Book): "The locant is omitted in monosubstituted symmetrical
    parent hydrides or parent compounds where there is only one kind of substitutable
    hydrogen" -- 'oxiranyl' ('(oxiranylmethoxy)silane (PIN)'), not 'oxiran-2-yl'.
    Read on the ring as its own parent hydride: the ring atoms and ring bonds alone
    (implicit hydrogens recomputed), positions = the ring atoms that carry hydrogen there.
    A ring that cannot be read this way counts as having more than one kind, so the
    caller cites the locant.

    A position that carries an isotope label (a labelled ring atom, or an isotopic hydrogen
    on one) is its own kind of position, so the licence does not apply to a labelled ring:
    Letter and/or numeral locants: "When locants are needed for defining
    the structure of the parent structure or of a unit of structure as defined by its
    appropriate enclosing marks, then all locants must be cited for the parent structure or
    that structural unit" -- the labelled ring cites its free-valence locant. The label is
    read from ``mol`` and from the labelled molecule that the isotope path declares while it
    names the label-free skeleton."""
    from ..assembly.locant_omission import isotope_label_on_atoms

    for idx in ring_atoms:
        atom = mol.GetAtomWithIdx(idx)
        if atom.GetIsotope() or any(n.GetAtomicNum() == 1 and n.GetIsotope()
                                    for n in atom.GetNeighbors()):
            return False
    if isotope_label_on_atoms(mol, ring_atoms):
        return False
    try:
        with rdBase.BlockLogs():
            frag = Chem.MolFromSmiles(Chem.MolFragmentToSmiles(
                mol, atomsToUse=list(ring_atoms), isomericSmiles=False))
    except Exception:  # noqa: BLE001 - an unreadable ring is not shown to be symmetric
        return False
    if frag is None:
        return False
    ranks = list(Chem.CanonicalRankAtoms(frag, breakTies=False))
    kinds = {ranks[a.GetIdx()] for a in frag.GetAtoms() if a.GetTotalNumHs() > 0}
    return len(kinds) == 1


def one_kind_of_substitutable_position(parent) -> bool:
    """(the Blue Book): "The locant is omitted in monosubstituted symmetrical
    parent hydrides or parent compounds where there is only one kind of substitutable
    hydrogen". ``parent`` is the parent hydride or parent compound as one molecule, ring or
    chain: every atom that carries a hydrogen is of one kind (one symmetry class), so a suffix
    cited on it needs no locant ('benzenaminide (PIN)'). A parent that carries other
    groups, or that has two kinds of position, is not, and the caller cites the locant
    ."""
    ranks = list(Chem.CanonicalRankAtoms(parent, breakTies=False, includeChirality=False))
    return len({ranks[a.GetIdx()] for a in parent.GetAtoms() if a.GetTotalNumHs() > 0}) == 1


def unlocanted_ring_yl(mol, ring_atoms, attachment_point):
    """The locant-free 'yl' prefix of a lone heteromonocycle of one kind of position whose name cites no locant
    ('thiiranyl', 'oxiranyl', 'dioxiranyl'), else None.

    (the Blue Book) "The locant is omitted in monosubstituted symmetrical parent hydrides or parent
    compounds where there is only one kind of substitutable hydrogen" -- 'oxiranyl' (
    'tert-butyldi(methyl)(oxiranylmethoxy)silane (PIN)'). Thiirane has one kind of position as oxirane has
    ('phenylthiirane'), so its prefix is 'thiiranyl', not 'thiiran-2-yl'. A ring whose name cites heteroatom locants
    ('1,3,5-trioxane') or indicated hydrogen is left to the caller, which cites every locant. Left to
    the caller too: a name that opens with a multiplying syllable ('dioxirane', 'dithiirane': the alphanumerical
    order would read the bare prefix 'dioxiranyl' as 'di' + 'oxiranyl'), and any isotopically modified scope, where
    "all locants must be specified and none are omitted", read before the label-free skeleton
    reaches this test."""
    try:
        from ..assembly.locant_omission import scope_has_isotopic_modification
        if scope_has_isotopic_modification():
            return None
        ri = mol.GetRingInfo()
        ring = list(ring_atoms)
        if (attachment_point not in ring or not 3 <= len(ring) <= 10
                or any(ri.NumAtomRings(a) != 1 for a in ring)
                or all(mol.GetAtomWithIdx(a).GetSymbol() == "C" for a in ring)
                or not one_kind_of_ring_position(mol, ring)):
            return None
        from .monocycle_forms import monocycle_form
        form = monocycle_form(mol, ring, attachment_point)
        if (form is None or form.kind != "heteromonocycle" or not form.parent.isalpha()
                or form.parent.startswith(("di", "tri", "tetra"))):
            return None
        return (form.parent[:-1] if form.parent.endswith("e") else form.parent) + "yl"
    except Exception:  # noqa: BLE001 -- not derivable: the caller keeps its form
        return None
