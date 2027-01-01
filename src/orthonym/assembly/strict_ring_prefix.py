"""Strict decorated ring-yl prefixes for the PIN tier's promotion re-run (PB lane R).

The default (PIN) tier names a molecule once with the strict producers (the first run). Only when
that run finds no name does ``Orthonym._name_with_pin_promotion`` name it again with the
best-effort ring-substituent producers admitted (``rules.pin_vocabulary.promote_at_pin_tier``),
and a name built that way is labelled ``pin_unverified``: "a name in PIN form that only a breadth
producer built". ``pin_tier_ring_prefix`` puts one producer in front of that promotion: the
existing recursive decoration composer (``substituent_enumerator._recursive_fragment_substituent_name``)
restricted by a policy to the classes whose name is the PIN by construction. A name every piece of
which comes from this producer or from the strict namer is not flagged (``metrics.provenance.
record_breadth_promotion`` is called only by ``promote_at_pin_tier`` when a breadth piece is kept),
so it keeps ``pin_verified``.

Where it runs. Only inside the re-run (``assembly.memo.pin_promotion_var`` set, no breadth context):
a molecule the first run names returns before the re-run, so its name is untouched. In the first run,
and in every best-effort / complete / aromatic-general / strict-twin run, ``pin_tier_ring_prefix``
makes the same ``promote_at_pin_tier`` call as before (it returns None at once outside the re-run).

What it admits (the Blue Book, "NUMBERING", items (b) indicated hydrogen, (c) free valence
(``cyclohex-3-en-1-yl (preferred prefix)``), (e) hydro/ene, (f) prefixes, (g) the prefix cited first):

* ``stem``     a monocycle named by the PIN stem tables (``_monocycle_core_tail``);
* ``book`` a monocycle named by ``rules.monocycle_forms``;
* ``terminal`` an all-carbon monocycle with ene/yne locants (a ring with heteroatoms would be an
  'a'-replacement spelling and is refused);
* ``poly``     a fused core named by ``rules.fused_forms`` / the retained-name catalogues when a fusion
  name exists, or a von Baeyer core when none does and no bridged fused name is
  preferred to it (no ring multiple bond: before (e),
  ``bicyclo[2.2.2]oct-5-en-2-yl (preferred prefix)``);
* ``azine``    a six-membered azine with ring ketones / N-H / a saturated free-valence atom: added
  hydrogen (``pyridin-1(2H)-yl (preferred prefix)``) and hydro prefixes at the
  saturated positions.

What it declines (the breadth path then runs as before and the name stays ``pin_unverified``):
a carbohydrate ring, a ring assembly, a fragment that holds an
instance of the molecule's principal characteristic group, a ring skeleton repeated outside the
fragment when the molecule has no principal group (the parent is then chosen by / not
here), a fragment whose ring system is the parent ring (no functional parent: ``parent_ring_outside``;
an amine: ``amine_parent_ok``), a ring nitrogen on a urea / carbamate carbon
(``acylated_ring_nitrogen``: ``piperidine-1-carboxamide (PIN)``), a sugar ring of unspecified
configuration, an exocyclic =O/=S on the ring unless a group of a class senior to ketones sits outside the
fragment (Table 4.1: cyclic esters and amides are class 16; at the PIN tier a group that
touches the fragment only at its attach atom sits outside it, and an acyclic carbamate, thiocyanate, urea or
thiourea is such a group: ``carbonic_principal``), a charged core,
an attachment that is not a single bond, a ring heteroatom of nonstandard bonding number (S(=O)(=O),
P(=O): the lambda convention, is not written here), an aromatic ring atom with an exocyclic
double bond (the stem tables carry no hydro prefixes: ``2-oxo-1H-imidazol-3-yl`` for ``2-oxo-2,3-dihydro-
1H-imidazol-3-yl``), a name carrying non-PIN vocabulary.
"""
from __future__ import annotations

import logging
import re
from typing import FrozenSet, List, Optional, Set

from rdkit import Chem

logger = logging.getLogger(__name__)

#: core kinds the composer reports that this producer admits (see the module docstring)
_KINDS: FrozenSet[str] = frozenset({"stem", "book", "terminal", "poly", "azine"})

_NAMESPACE = "strict_ring_prefix"
#: heteroatoms of an exocyclic double bond that make a ring atom a would-be 'one' position
_OXO_ATOMS = ("O", "S", "Se", "Te", "N")


# ---------------------------------------------------------------------------
# entry point (called from substituent_enumerator.name_substituent, from
# substituent_naming._name_substituent_fragment_uncached and from the ring-bearing tail of
# rules.fused_rings._identify_fused_substituent: '(6-iodo-2H-1,3-benzodioxol-5-yl)sulfanyl' on an adenine is
# the PIN by construction, strict_linked_branch_name)
# ---------------------------------------------------------------------------

def pin_tier_ring_prefix(mol, frag_atoms, attach_idx, breadth):
    """The promoted prefix of a ring-bearing fragment the strict cascade declined, or None.

    ``breadth`` is the zero-argument breadth producer the caller has always offered to
    ``promote_at_pin_tier``. Outside the promotion re-run this is exactly that one call (plus a
    second call that records this module's producer as a promotion site, so that
    ``promotion_could_change`` previews it: both return None at once)."""
    from ..rules.pin_vocabulary import at_pin_tier, promote_at_pin_tier
    from .memo import pin_promotion_var
    if not (pin_promotion_var.get() and at_pin_tier()):
        if _KINDS:
            promote_at_pin_tier(lambda: strict_ring_substituent_name(mol, frag_atoms, attach_idx))
        return promote_at_pin_tier(breadth)
    name = _cached_strict_name(mol, frag_atoms, attach_idx)
    if name is not None:
        from ..metrics.provenance import record_strict_promotion
        record_strict_promotion(molecule_key(mol), name)
        return name
    return promote_at_pin_tier(breadth, molecule_key(mol))


def molecule_key(mol) -> Optional[str]:
    """The key of the molecule a strict name was built for (``metrics.provenance.record_strict_promotion``): RDKit's
    canonical SMILES, which keeps the drawn tautomer and the stereo. None when it cannot be written."""
    try:
        return Chem.MolToSmiles(mol) if mol is not None else None
    except Exception:  # noqa: BLE001 -- no key is no record
        return None


def general_tier_ring_prefix(mol, frag_atoms, attach_idx, wider):
    """The ring-yl prefix a general tier (``complete``, ``best-effort``) gives a ring the strict cascade declined.

    The default tier names such a ring in its promotion re-run with the strict producer above, and the name is a
    certified PIN ('adamantan-2-yl', the retained 'adamantane'). A general tier called the wider producer
    (``wider``, the call with the composition switch) and labelled the name, which is the same string, as a prefix
    only a general tier builds (``record_general_ring_prefix``): the name came out ``pin_unverified`` where the
    default tier gives ``pin_verified``. The strict producer is asked first; the wider producer, and the label, are for
    a ring it declines."""
    name = _cached_strict_name(mol, frag_atoms, attach_idx)
    if name is None:
        name = wider()
        if name is not None:
            from ..metrics.provenance import record_general_ring_prefix
            record_general_ring_prefix()
    return name


def ring_prefix_after_chokepoint(mol, frag_atoms, attach_idx, mancude, wider):
    """The ring-yl prefix of a ring-bearing fragment the ring chokepoint declined (Step 1c of the substituent namer).

    ``mancude`` is the chokepoint's breadth switch as the caller set it (best-effort only), ``wider`` the call with
    the composition switch. Where the switch was off the default tier's promotion producer is asked first
    (``pin_tier_ring_prefix``). The strict producer is then asked at every wider tier (valid, complete, best-effort),
    as a general-tier ring is in ``composer`` (``general_tier_ring_prefix``). A fused parent keeps its ring-bearing
    branch ('4-methylpiperazin-1-yl', '4-methoxyoxan-4-yl') that way: with no name for the branch the fused assembly
    fails closed and the von Baeyer name wins, where "Five-membered ring requirement" (the Blue Book,
    ) prefers the fusion name when it is allowed. The strict name is the PIN by construction (module docstring),
    so it carries no general-tier label; the wider producer is not asked a second time."""
    from ..rules.pin_vocabulary import at_pin_tier
    name = None if mancude else pin_tier_ring_prefix(mol, frag_atoms, attach_idx, wider)
    if name is None and not at_pin_tier():
        name = general_tier_ring_prefix(mol, frag_atoms, attach_idx, lambda: None)
    return name


def _cached_strict_name(mol, frag_atoms, attach_idx):
    if not _KINDS:
        return None
    from .memo import cache_or_compute
    from .substituent_enumerator import _substituent_memo_key
    try:
        key = _substituent_memo_key(mol, frag_atoms, attach_idx, False, False)
    except Exception:  # noqa: BLE001 -- a key error is a cache skip
        key = None

    def _compute():
        try:
            return strict_ring_substituent_name(mol, frag_atoms, attach_idx)
        except Exception:  # noqa: BLE001 -- a producer bug must never crash naming
            logger.debug("strict ring prefix failed", exc_info=True)
            return None
    if key is None:
        return _compute()
    return cache_or_compute(_NAMESPACE, key, _compute)


def strict_ring_substituent_name(mol, frag_atoms, attach_idx) -> Optional[str]:
    """The decorated ring-yl name of a ring-rooted fragment when it is the PIN by construction, else None."""
    from . import substituent_enumerator as se
    fset = set(frag_atoms)
    ring_info = mol.GetRingInfo()
    if attach_idx in fset and ring_info.NumAtomRings(attach_idx) == 0:
        # the linked writer at the PIN tier only (its promotion re-run): at a wider tier Step 1c of the substituent
        # namer would name such a branch before the chokepoint's other sites and reroute shipped names
        from ..rules.pin_vocabulary import at_pin_tier
        return (strict_acyl_branch_name(mol, fset, attach_idx)
                or (strict_linked_branch_name(mol, fset, attach_idx) if at_pin_tier() else None))
    if attach_idx not in fset or ring_info.NumAtomRings(attach_idx) == 0:
        return None
    if not single_attachment(mol, fset, attach_idx):
        return None
    core = se._ring_system_core_atoms(mol, attach_idx, fset, ring_info)
    if not core or attach_idx not in core:
        return None
    if charged_core(mol, core) or carbohydrate_core(mol, core) or unspecified_carbohydrate(mol):
        return None
    from ..rules.ring_assembly_screen import joins_identical_ring_systems
    if joins_identical_ring_systems(mol):
        return None
    pg, pg_matches = principal_class(mol)
    if principal_group_in_fragment(pg_matches, fset, attach_idx):
        # a ring ketone of the fragment read as the principal class where an acyclic carbonic group outranks it
        pg, pg_matches = carbonic_principal(mol, pg, pg_matches)
        if principal_group_in_fragment(pg_matches, fset, attach_idx):
            return None
    if pg is None:
        classes = functional_group_classes(mol)
        if (classes is None or (skeleton_twin(mol, fset, attach_idx) and not parent_ring_outside(mol, fset))
                or (classes & _PARENT_NAMING and classes <= _SUBSTITUENT_ONLY | _PARENT_NAMING)
                or (classes <= _SUBSTITUENT_ONLY and not parent_ring_outside(mol, fset))):
            return None
    if (not amine_parent_ok(mol, fset, attach_idx, pg, pg_matches) or tied_amine_parent(mol, pg, pg_matches)
            or acylated_ring_nitrogen(mol, fset, attach_idx)):
        return None
    policy = StrictRingPolicy(fset)
    name = se._recursive_fragment_substituent_name(
        mol, fset, attach_idx, allow_mancude=True, policy=policy)
    if name is None:
        return None
    from ..rules.pin_vocabulary import non_pin_vocabulary
    if non_pin_vocabulary(name, label_forms=False) is not None:
        return None
    return name


def strict_acyl_branch_name(mol, fset, attach_idx) -> Optional[str]:
    """The acyl prefix of a ring-bearing branch attached through an acyclic carbonyl carbon ('benzoyl',
    '3-(trifluoromethyl)benzoyl', 'phenylcarbamoyl', 'phenoxycarbonyl'), built by the book's acyl writer
    (``acyl_prefix.ring_acyl_branch_prefix``): names the acyl group of a ring acid by its acid name
    ('benzoyl' from the retained 'benzoic acid', substitution allowed), (method (1),
    ) an amide branch '(R)carbamoyl'. Its ring part is named by the side-group namer, at the PIN tier through
    this module's strict producer, so a part a breadth producer had to build is still recorded and labels the name.
    None when the branch holds an instance of the principal characteristic group, is charged or has another
    attachment."""
    if not single_attachment(mol, fset, attach_idx) or charged_core(mol, fset):
        return None
    pg, pg_matches = principal_class(mol)
    if principal_group_in_fragment(pg_matches, fset, attach_idx):
        return None
    from .acyl_prefix import ring_acyl_branch_prefix
    name = ring_acyl_branch_prefix(mol, fset, attach_idx)
    if name is None:
        return None
    from ..rules.pin_vocabulary import non_pin_vocabulary
    return None if non_pin_vocabulary(name, label_forms=False) is not None else name


#: atomic numbers of the atom that joins a linked branch to its parent: an acyclic N, or a divalent S, Se, Te. Not O:
#: the strict cascade names an -O-R group with a ring R in the first run already (its alkoxy writer recurses into R),
#: and its contraction of a phenyl to 'phenoxy' would hide a breadth-built R from the label step, which finds a
#: breadth piece by its text in the name (``metrics.provenance.record_pin_promotion_rerun``)
_LINK_ATOMS: FrozenSet[int] = frozenset({7, 16, 34, 52})


def strict_linked_branch_name(mol, fset, attach_idx) -> Optional[str]:
    """The prefix of a ring-bearing branch joined to its parent through an acyclic nitrogen or a divalent S, Se or Te
    ('benzylamino', '(pyridin-4-yl)sulfanyl', '(6-iodo-2,3-dihydro-1-benzofuran-5-yl)sulfanyl',
    '4-(4-methylpiperazin-1-yl)anilino'), composed by the writers the strict cascade uses for that atom:
    "Names of chalcogen analogues of ethers" (the Blue Book) method (1), the prefix R'-sulfanyl,
    R'-selanyl, R'-tellanyl ('4-(phenylsulfanyl)piperidine (PIN)'; ``composed_chalcogen_group_prefix``);
    the prefix 'amino' ('(R)amino'``_name_amino_ring_branch``), and for a benzene ring on the
    nitrogen the retained 'anilino', "the preferred prefix for C6H5-NH- with full substitution allowed" (
    ; '3-(N-methylanilino)phenol (PIN)'``anilino_nitrogen.anilino_for_branches``): a benzene ring on the
    nitrogen that writer does not name gives no name here, never '(phenyl)amino'. R is named by the strict namer, at
    the PIN tier through this module's producer, so a part a breadth producer had to build is still recorded and
    labels the name; none of these writers contracts R, so the part stays in the name as recorded.

    None when the branch is charged or has another attachment, when an atom of it, the joining atom included, is an
    instance of the principal characteristic group (the branch then belongs to the parent: two amino groups on a
    purine are the suffixes of a diamine, not an amine and an 'anilino' prefix), and, in a molecule with no
    principal group, unless a ring system outside the branch is strictly senior to the branch's (ring before chain,
    identical rings joined by a chalcogen take a multiplicative name, method (3),
    '1,1'-sulfanediyldibenzene (PIN)'). The principal group is the one of ``mol``, the structure the caller names: the
    amide route names the acid it derives to build a prefix, where an amide in the branch is no principal group, and the
    choice of the parent amide is that route's (``rules.amide_parent``)."""
    root = mol.GetAtomWithIdx(attach_idx)
    if (root.GetAtomicNum() not in _LINK_ATOMS or root.GetIsAromatic()
            or any(b.GetBondType() != Chem.BondType.SINGLE for b in root.GetBonds())):
        return None
    if not single_attachment(mol, fset, attach_idx) or charged_core(mol, fset) or unspecified_carbohydrate(mol):
        return None
    if not any(mol.GetAtomWithIdx(a).IsInRing() for a in fset):
        return None
    pg, pg_matches = principal_class(mol)
    if any(set(m) & fset for m in pg_matches):
        return None
    if pg is None:
        classes = functional_group_classes(mol)
        if (classes is None or not parent_ring_outside(mol, fset)
                or (classes & _PARENT_NAMING and classes <= _SUBSTITUENT_ONLY | _PARENT_NAMING)):
            return None
    if not amine_parent_ok(mol, fset, attach_idx, pg, pg_matches) or tied_amine_parent(mol, pg, pg_matches):
        return None
    from . import substituent_enumerator as se
    parent = {n.GetIdx() for n in root.GetNeighbors() if n.GetIdx() not in fset}
    if root.GetAtomicNum() == 7:
        name = _strict_amino_prefix(mol, fset, attach_idx, parent)
    else:
        name = se.composed_chalcogen_group_prefix(mol, sorted(fset), attach_idx, parent)
    if not name or ' ' in name:
        return None
    from ..errors import is_refusal_sentinel
    from ..rules.pin_vocabulary import non_pin_vocabulary
    if is_refusal_sentinel(name) or non_pin_vocabulary(name, label_forms=False) is not None:
        return None
    return name


def _strict_amino_prefix(mol, fset, n_idx, parent) -> Optional[str]:
    """The amino prefix of the linked branch on the nitrogen ``n_idx`` (``strict_linked_branch_name``): 'anilino' for a
    benzene ring on the nitrogen (``anilino_for_branches``, None when it has no name), else '(R)amino' /
    'R1(R2)amino' with every R named by the strict namer (``_name_amino_ring_branch``)."""
    from ..rules.anilino_nitrogen import anilino_for_branches
    from . import substituent_enumerator as se
    branches = []
    for start in (nb.GetIdx() for nb in mol.GetAtomWithIdx(n_idx).GetNeighbors() if nb.GetIdx() in fset):
        atoms, stack = set(), [start]
        while stack:
            a = stack.pop()
            if a in atoms or a == n_idx or a not in fset:
                continue
            atoms.add(a)
            stack.extend(nb.GetIdx() for nb in mol.GetAtomWithIdx(a).GetNeighbors())
        branches.append((start, atoms))
    if any(_benzene_ring_atom(mol, start) for start, _atoms in branches):
        # every group is named: with two groups the anilino writer cites the other one as the N-substituent
        # ('N-cyclohexylanilino', 'N-phenylanilino')
        named = [(sorted(atoms), se.name_substituent(mol, sorted(atoms), start)) for start, atoms in branches]
        if any(not name or name == 'substituent' or ' ' in name for _atoms, name in named):
            return None
        return anilino_for_branches(mol, n_idx, named)
    return se._name_amino_ring_branch(mol, fset, n_idx, parent, strict=True)


def _benzene_ring_atom(mol, idx) -> bool:
    """True when ``idx`` is an atom of an isolated, uncharged, all-carbon aromatic six-membered ring (a benzene ring)."""
    ring_info = mol.GetRingInfo()
    for ring in ring_info.AtomRings():
        if idx in ring and len(ring) == 6 and all(
                ring_info.NumAtomRings(i) == 1 and mol.GetAtomWithIdx(i).GetIsAromatic()
                and mol.GetAtomWithIdx(i).GetAtomicNum() == 6 and not mol.GetAtomWithIdx(i).GetFormalCharge()
                for i in ring):
            return True
    return False


def acyl_branch_head(mol, frag_atoms, attach_idx) -> Optional[int]:
    """The head of a branch (``attach_idx`` when it is in the branch, else the one branch atom bonded to it) when it
    is an acyclic, uncharged carbon bearing =O: an acyl branch ('benzoyl', 'phenylcarbamoyl'); else None."""
    fset = set(frag_atoms)
    if attach_idx is None:
        return None
    heads = [attach_idx] if attach_idx in fset else [
        nb.GetIdx() for nb in mol.GetAtomWithIdx(attach_idx).GetNeighbors() if nb.GetIdx() in fset]
    if len(heads) != 1:
        return None
    head = mol.GetAtomWithIdx(heads[0])
    if head.GetAtomicNum() != 6 or head.IsInRing() or head.GetFormalCharge() or not any(
            b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtom(head).GetAtomicNum() == 8
            for b in head.GetBonds()):
        return None
    # The carbonyl is bonded to a carbon of the parent: an acyl substituent. On an N or O of the parent it is part
    # of an amide, imide or ester, which can be the principal characteristic group or decide the parent (the
    # sulfonyl carboxamide of class 11 is named on the carboxamide), so it is not named here.
    outside = [nb for nb in head.GetNeighbors() if nb.GetIdx() not in fset]
    if len(outside) != 1 or outside[0].GetAtomicNum() != 6:
        return None
    return heads[0]


def acyl_carbonyl_atoms(mol, sub_infos) -> Set[int]:
    """The carbonyl carbon and =O of every acyl branch of a ring parent (``sub_infos`` of ``extract_ring_substituents``).
    The branch's acyl prefix ('benzoyl') cites its carbonyl, so the ketone match that spans the ring atom and that
    carbon is not cited a second time as an 'oxo' of the ring ('2-benzoyl-2-oxocyclohexane-1-carboxylic acid' for
    '2-benzoylcyclohexane-1-carboxylic acid')."""
    out: Set[int] = set()
    for info in sub_infos:
        head = acyl_branch_head(mol, info.frag_atoms, info.attach_mol_idx)
        if head is None:
            continue
        out.add(head)
        out.update(b.GetOtherAtomIdx(head) for b in mol.GetAtomWithIdx(head).GetBonds()
                   if b.GetBondType() == Chem.BondType.DOUBLE and mol.GetAtomWithIdx(b.GetOtherAtomIdx(head))
                   .GetAtomicNum() == 8)
    return out


def ketone_or_book_acyl_group(mol, start_idx, ring_atoms):
    """``benzene_acid_suffixes.identify_chalcogen_acyl_group`` (-C(=S)-R), then any other ketone-acyl
    branch -C(=O)-R of a benzene ring by the book's acyl writer (``acyl_prefix.ring_acyl_branch_prefix``): the acyl
    name of the acid R-COOH, a substituted 'benzoyl' ('4-[3-(trifluoromethyl)benzoyl]benzoic
    acid'), '<ring>-carbonyl' ('naphthalene-2-carbonyl'). None when the branch holds an instance of the principal
    characteristic group (the multiplicative name is the PIN then: '4,4'-carbonyldibenzoic acid (PIN; multiplicative
    name)', not '4-(4-carboxybenzoyl)benzoic acid', the Blue Book) or the writer has no name."""
    from ..rules.benzene import _bfs_substituent_atoms
    from ..rules.benzene_acid_suffixes import identify_chalcogen_acyl_group
    from .acyl_prefix import ring_acyl_branch_prefix
    found = identify_chalcogen_acyl_group(mol, start_idx, ring_atoms)
    if found:
        return found
    atoms = set(_bfs_substituent_atoms(mol, start_idx, ring_atoms))
    if acyl_branch_head(mol, atoms, start_idx) is None or principal_group_in_fragment(
            principal_class(mol)[1], atoms, start_idx):
        return None
    name = ring_acyl_branch_prefix(mol, atoms, start_idx)
    return {'name': name, 'atoms': sorted(atoms)} if name else None


# ---------------------------------------------------------------------------
# guards (pure functions of the molecule and the fragment)
# ---------------------------------------------------------------------------

def single_attachment(mol, frag_set: Set[int], attach_idx: int) -> bool:
    """True when the attach atom has exactly one neighbour outside the fragment, by a single bond
    (a ``-yl`` prefix; a double bond would be an ``-ylidene``, a second bond a ``-diyl``)."""
    outside = [b for b in mol.GetAtomWithIdx(attach_idx).GetBonds()
               if b.GetOtherAtomIdx(attach_idx) not in frag_set]
    return len(outside) == 1 and outside[0].GetBondTypeAsDouble() == 1.0


def charged_core(mol, core) -> bool:
    """True when a core atom is charged or a radical (ium/ide names are not built here)."""
    return any(mol.GetAtomWithIdx(a).GetFormalCharge() != 0
               or mol.GetAtomWithIdx(a).GetNumRadicalElectrons() for a in core)


def _sugar_rings(mol, within=None):
    """The rings that match the pyranose / furanose pattern: a saturated 5- or 6-ring with one ring
    oxygen and at least two ring carbons that carry a single-bonded O or N (inside ``within`` if given)."""
    for ring in mol.GetRingInfo().AtomRings():
        ring_set = set(ring)
        if (within is not None and not ring_set <= within) or len(ring_set) not in (5, 6):
            continue
        atoms = [mol.GetAtomWithIdx(a) for a in ring]
        if sum(1 for a in atoms if a.GetSymbol() == 'O') != 1:
            continue
        if any(a.GetIsAromatic() or a.GetHybridization() != Chem.HybridizationType.SP3 for a in atoms):
            continue
        carriers = 0
        for a in atoms:
            if a.GetSymbol() != 'C':
                continue
            if any(n.GetIdx() not in ring_set and n.GetSymbol() in ('O', 'N')
                   and mol.GetBondBetweenAtoms(a.GetIdx(), n.GetIdx()).GetBondTypeAsDouble() == 1.0
                   for n in a.GetNeighbors()):
                carriers += 1
        if carriers >= 2:
            yield ring


def carbohydrate_core(mol, core) -> bool:
    """True when the core holds a pyranose / furanose pattern. "Carbohydrates" (the Blue Book)
    identifies no PIN for carbohydrates, systematic names included (rules/carbohydrate_class, 2026-12-17)."""
    return next(_sugar_rings(mol, set(core)), None) is not None


def unspecified_carbohydrate(mol) -> bool:
    """True when the molecule has a pyranose / furanose ring with a stereocentre left unspecified. The
    Blue Book names carbohydrates by their configuration (ff.) and no rule read for this
    producer makes the systematic oxane name of a sugar of unknown configuration the PIN, so no prefix of
    such a molecule is promoted (the molecule stays with the first run)."""
    rings = list(_sugar_rings(mol))
    if not rings:
        return False        # no sugar ring: the CIP pass below (minutes on a large molecule) cannot change the answer
    centres = dict(Chem.FindMolChiralCenters(Chem.Mol(mol), includeUnassigned=True, useLegacyImplementation=False))  # a copy: it relabels
    return any(centres.get(a) == '?' for ring in rings for a in ring)


def principal_group(mol):
    """``(class, instances)`` of the molecule's principal characteristic group, ``(None, ())`` if none."""
    from ..perception.functional_groups import detect_functional_groups
    from ..rules.seniority import get_principal_group
    try:
        pg, matches = get_principal_group(mol, detect_functional_groups(mol))
    except Exception:  # noqa: BLE001
        return None, ()
    return pg, tuple(matches or ())


def principal_class(mol):
    """``principal_group`` with a radical centre ranked first. "SENIORITY ORDER FOR CLASSES", Table 4.1
    (the Blue Book) lists '1 Radicals', '2 Radical anions', '3 Radical cations' before '4 Anions', '7 Acids',
    '9 Esters' and '11 Amides': in a radical the principal class is the radical, its instances are the radical atoms,
    and a fragment that holds none is never the parent, so an ester or an amide in it is a prefix
    ('[4-(acetyloxy)-2,2,6,6-tetramethylpiperidin-1-yl]oxyl'). The guards that choose a parent among the rings of a
    molecule without a principal group, or of an amine (``pg is None``, ``amine_parent_ok``, ``tied_amine_parent``),
    do not apply to a radical either: the parent is the unit that carries the radical centre
    ('(4,4-dimethyl-1,3-oxazolidin-3-yl)oxyl', 'dicyclohexylaminoxyl')."""
    radicals = tuple((a.GetIdx(),) for a in mol.GetAtoms() if a.GetNumRadicalElectrons())
    return ("radical", radicals) if radicals else principal_group(mol)


#: the acyclic esters and amides of carbonic and cyanic acid the class table of ``rules.seniority`` ranks after the
#: ketones (urea and thiourea are not in it; thiocyanate sits in its prefix-only block).
#: (the Blue Book) puts them in classes 9 and 11: "Derivatives of urea ... in accordance with the seniority
#: order of urea that is ranked as an amide of carbonic acid"; 'propan-2-yl thiocyanate (PIN)'
#: '2-hydroxypropyl (2-aminoethyl)carbamate (PIN)'. In the order of the table: esters
#: before amides, a carbonic-acid derivative before a cyanic one.
_CARBONIC = ("carbamate", "thiocyanate", "urea", "thiourea")

#: the classes these outrank (Table 4.1 classes 14-20): nitriles, aldehydes, ketones and their chalcogen
#: analogues, hydroxy compounds and their chalcogen analogues, hydroperoxides, amines, imines
_JUNIOR_TO_CARBONIC: FrozenSet[str] = frozenset({
    "nitrile", "aldehyde", "thioaldehyde", "selenoaldehyde", "telluroaldehyde", "ketone", "thioketone",
    "selenoketone", "telluroketone", "primary_alcohol", "secondary_alcohol", "tertiary_alcohol", "phenol", "enol",
    "alcohol", "thiol", "selenol", "tellurol", "hydroperoxide", "so_thioperoxol", "os_thioperoxol", "dithioperoxol",
    "diselenoperoxol", "ditelluroperoxol", "primary_amine", "secondary_amine", "tertiary_amine", "aromatic_amine",
    "imine"})


def _carbonic_carbon(mol, match):
    """The carbon of a carbamate, thiocyanate, urea or thiourea instance: the match atom with a double or triple bond to
    a heteroatom of the match."""
    for a in match:
        atom = mol.GetAtomWithIdx(a)
        if atom.GetSymbol() == 'C' and any(
                n.GetIdx() in match and n.GetSymbol() != 'C'
                and mol.GetBondBetweenAtoms(a, n.GetIdx()).GetBondTypeAsDouble() >= 2.0 for n in atom.GetNeighbors()):
            return atom
    return None


def _carbonic_instance(mol, cls, match) -> Optional[bool]:
    """True for an instance that ranks in its class, False for one that bars the promotion, None for a ring instance.

    None: the carbon or a heteroatom on it is a ring atom (an imidazolidinone, a thioxo ring, an oxazolidinone, a
    ring-N urea: class 16 heterocycles, or a ring carboxamide``piperidine-1-carboxamide (PIN)``). False: a
    nitrogen on the carbon bonded to N or O outside the instance (a semicarbazide or semicarbazone is a
    hydrazine-1-carboxamide; a hydroxyurea, a carbazate), or a urea / thiourea with one substituent,
    whose spelling the book gives both ways ('methylurea (PIN)', 'N-carbamimidoylurea (PIN)')."""
    carbon = _carbonic_carbon(mol, match)
    if carbon is None or carbon.IsInRing():
        return None
    hetero = [n for n in carbon.GetNeighbors() if n.GetSymbol() != 'C']
    if any(n.IsInRing() for n in hetero):
        return None
    nitrogens = [n for n in hetero if n.GetSymbol() == 'N']
    if any(x.GetIdx() not in match and x.GetSymbol() in ('N', 'O')
           for n in nitrogens for x in n.GetNeighbors() if x.GetIdx() != carbon.GetIdx()):
        return False
    if cls in ('urea', 'thiourea') and sum(
            1 for n in nitrogens for x in n.GetNeighbors() if x.GetIdx() != carbon.GetIdx()) == 1:
        return False
    return True


def carbonic_principal(mol, pg, pg_matches):
    """``(pg, pg_matches)``, or an acyclic carbamate, thiocyanate, urea or thiourea as the principal class when the
    class read from ``rules.seniority`` is one of ``_JUNIOR_TO_CARBONIC``. Asked by ``strict_ring_substituent_name``
    only for a fragment that holds an instance of that class (a ring ketone, read as the principal class because the
    table ranks these groups after the ketones), and only at the PIN tier: the ring ketones of a fragment beside such a
    group are then ``oxo`` prefixes ('N-(1,3-dimethyl-2,6-dioxo-1,2,3,6-tetrahydropyrimidin-4-yl)-N'-ethylurea'), not
    the parent; the fragment is still declined when it holds an instance of the promoted class. At a wider tier the
    strict name would reroute names the wider producers build, as the linked writer would. Ring instances do not count,
    but a carbonyl group on a ring nitrogen that outranks the class (``_ring_n_acyl_outranks``) keeps ``pg``;
    one instance that bars the promotion (``_carbonic_instance`` False) keeps ``pg``, and so does any other group
    outside ``_JUNIOR_TO_CARBONIC`` and the prefix-only classes: the class read from ``rules.seniority`` passes over
    some esters of class 9 (a phosphate or sulfate ester, a nitrate, a cyanate) that outrank a urea."""
    from ..rules.pin_vocabulary import at_pin_tier
    if pg not in _JUNIOR_TO_CARBONIC or not at_pin_tier():
        return pg, pg_matches
    from ..perception.functional_groups import detect_functional_groups
    try:
        groups = detect_functional_groups(mol)
    except Exception:  # noqa: BLE001
        return pg, pg_matches
    others = {cls for cls, found in groups.items() if found and cls not in _CARBONIC}
    if not others <= _JUNIOR_TO_CARBONIC | (_SUBSTITUENT_ONLY - {"cyanate"}):
        return pg, pg_matches
    for cls in _CARBONIC:
        verdicts = [(m, _carbonic_instance(mol, cls, m)) for m in groups.get(cls) or ()]
        if any(v is False for _m, v in verdicts):
            return pg, pg_matches
        found = tuple(m for m, v in verdicts if v)
        if found:
            return (pg, pg_matches) if _ring_n_acyl_outranks(mol, cls) else (cls, found)
    return pg, pg_matches


def _ring_n_acyl_outranks(mol, cls) -> bool:
    """``validation.spelling.ring_n_acyl.ring_n_acyl_outranks``: an acyl group on a ring nitrogen that outranks ``cls``."""
    from ..validation.spelling.ring_n_acyl import ring_n_acyl_outranks
    return ring_n_acyl_outranks(mol, cls)


def _senior_to_ketone(mol, cls, match, carbonic: bool) -> bool:
    if cls in _CARBONIC:
        return carbonic and bool(_carbonic_instance(mol, cls, match)) and not _ring_n_acyl_outranks(mol, cls)
    from ..rules.seniority import compare_seniority
    try:
        return compare_seniority('carboxylic_acid' if cls == 'carboxylate' else cls, 'ketone') < 0
    except Exception:  # noqa: BLE001
        return False


def principal_group_in_fragment(pg_matches, frag_set: Set[int], attach_idx: int) -> bool:
    """True when an instance of the principal group has an atom in the fragment other than the attach
    atom: the fragment could be the parent, not a substituent. An instance that touches the
    fragment only at the attach atom (the acetyl of ``1-(...cyclohexenyl)ethan-1-one``) does not count."""
    return any((set(m) & frag_set) - {attach_idx} for m in pg_matches)


def _ring_systems(mol) -> List[Set[int]]:
    systems: List[Set[int]] = []
    for ring in mol.GetRingInfo().AtomRings():
        merged = set(ring)
        for other in [s for s in systems if s & merged]:
            systems.remove(other)
            merged |= other
        systems.append(merged)
    return systems


def _skeleton(mol, atoms) -> str:
    return Chem.MolFragmentToSmiles(mol, atomsToUse=sorted(atoms), canonical=True, isomericSmiles=False)


def skeleton_twin(mol, frag_set: Set[int], attach_idx: int) -> bool:
    """True when the fragment's ring system has the skeleton of a ring system outside the fragment.

    Called when the molecule has no principal group: the parent is then the senior ring or ring system
    and, for equal skeletons, the substituent namer does not decide that
    (``4-chloro-7-[(3-chloro-4-nitroquinolin-7-yl)sulfanyl]-3-nitroquinoline`` is not the PIN, BB
    ``3-chloro-7-[(4-chloro-3-nitroquinolin-7-yl)sulfanyl]-4-nitroquinoline``)."""
    systems = _ring_systems(mol)
    mine = [s for s in systems if attach_idx in s and s <= frag_set]
    if not mine:
        return False
    key = _skeleton(mol, mine[0])
    return any(s.isdisjoint(frag_set) and _skeleton(mol, s) == key for s in systems)


def _outside_neighbour(mol, frag_set: Set[int], attach_idx: int):
    return next((b.GetOtherAtom(mol.GetAtomWithIdx(attach_idx))
                 for b in mol.GetAtomWithIdx(attach_idx).GetBonds()
                 if b.GetOtherAtomIdx(attach_idx) not in frag_set), None)


#: functional-group classes that are only ever cited as prefixes (or as the ring/chain they sit on): a
#: molecule with no principal group whose groups are all of these has no functional parent, so its parent
#: is the senior ring system (urea, guanidine, carbamate, hydrazine derivatives... name the parent
#: themselves and are not listed)
_SUBSTITUENT_ONLY: FrozenSet[str] = frozenset({
    "alkene", "alkyne", "ether", "aromatic_ether", "vinyl_ether", "thioether", "selenoether",
    "telluroether", "chloro", "fluoro", "bromo", "iodo", "nitro", "nitroso", "diazo", "azido",
    "disulfide", "peroxide", "sulfone", "sulfoxide", "selenone", "selenoxide", "isocyanide", "cyanate",
    "thiocyanate", "isocyanate", "isothiocyanate"})

#: classes that name the PARENT of a molecule without a principal group (the Blue Book:
#: ``{7-[(anthracen-2-yl)diazenyl]naphthalen-2-yl}(phenyl)diazene (PIN)``; phenylhydrazine (PIN)
#: O-substituted hydroxylamines): a ring-yl prefix of such a molecule is not built here unless a
#: class that names a parent of its own (urea, thiourea, guanidine, carbamate...) is present
_PARENT_NAMING: FrozenSet[str] = frozenset({"azo", "diazenyl", "hydrazine_fg", "aminooxy"})


def functional_group_classes(mol) -> Optional[FrozenSet[str]]:
    """The functional-group classes the molecule has, None when perception fails."""
    from ..perception.functional_groups import detect_functional_groups
    try:
        return frozenset(name for name, matches in detect_functional_groups(mol).items() if matches)
    except Exception:  # noqa: BLE001
        return None


def parent_ring_outside(mol, frag_set: Set[int]) -> bool:
    """For a molecule with no functional parent: True when a ring system outside the fragment is strictly
    senior ("... (a) to (g)", the Blue Book) to every ring system the
    fragment holds. The parent is then the senior ring system of the molecule (ring before
    chain), so a fragment that is senior or tied cannot be a prefix of it; the ring-system score is the
    one the namer's own parent choice uses (``rules.ring_selection.ring_system_score``)."""
    from ..rules.ring_selection import ring_system_score
    systems = _ring_systems(mol)
    inside = [ring_system_score(mol, s) for s in systems if s & frag_set]
    outside = [ring_system_score(mol, s) for s in systems if not s & frag_set]
    return bool(inside) and bool(outside) and min(outside) < min(inside)


def amine_parent_ok(mol, frag_set: Set[int], attach_idx: int, pg, pg_matches) -> bool:
    """When the fragment hangs on the nitrogen of the principal amine, True only when another ring system
    bonded to that nitrogen is strictly senior to the fragment's. "Selection of the principal
    chain or senior ring system in secondary and tertiary amines" (the Blue Book): the amine is
    named on "a principal chain and a senior ring system ", the ring before the chain, and
    ranks the rings (``N-(furan-2-yl)-1H-pyrrol-2-amine``). A fragment that is the senior ring
    is the parent, not a prefix; the name that cites it as a prefix names the junior ring as the parent
    (``N-(benzimidazol-5-yl)-N,1-dimethylpiperidin-4-amine`` for a benzimidazole beside a piperidine)."""
    nitrogen = _outside_neighbour(mol, frag_set, attach_idx)
    if (nitrogen is None or nitrogen.GetSymbol() != 'N' or not pg or 'amine' not in pg
            or not any(nitrogen.GetIdx() in m for m in pg_matches)):
        return True
    from ..rules.ring_selection import ring_system_score
    systems = _ring_systems(mol)
    mine = next((s for s in systems if attach_idx in s), None)
    if mine is None:
        return True
    bonded = {n.GetIdx() for n in nitrogen.GetNeighbors()}
    others = [ring_system_score(mol, s) for s in systems if s is not mine and s & bonded]
    return bool(others) and min(others) < ring_system_score(mol, mine)


def tied_amine_parent(mol, pg, pg_matches) -> bool:
    """True when two ring systems bonded to the principal amine nitrogen tie on the ring-system score:
    the parent is then chosen by ("the senior parent structure that has the lower locant or
    set of locants for substituents cited as prefixes", the Blue Book), which the re-run's ring
    selection does not compare ('...-N-(4-methoxypyridin-3-yl)pyridin-3-amine' with locants {N,N,6} where
    the other pyridine gives {N,N,4}); such a molecule keeps the first run's result."""
    if not pg or 'amine' not in pg:
        return False
    from ..rules.ring_selection import ring_system_score
    systems = _ring_systems(mol)
    for nitrogen in {a for m in pg_matches for a in m if mol.GetAtomWithIdx(a).GetSymbol() == 'N'}:
        bonded = {n.GetIdx() for n in mol.GetAtomWithIdx(nitrogen).GetNeighbors()}
        scores = sorted(ring_system_score(mol, s) for s in systems if s & bonded)
        if len(scores) > 1 and scores[0] == scores[1]:
            return True
    return False


_INDICATED_OR_ADDED_H = re.compile(r"\d+[a-z]?H(?:,\d+[a-z]?H)*-|\(\d+[a-z]?H(?:,\d+[a-z]?H)*\)")


def n_yl_without_added_hydrogen(mol, attach_idx: int, core_tail: str) -> bool:
    """True when the free valence sits on a ring nitrogen and the tail is a hydro form that cites neither
    indicated hydrogen nor added hydrogen: a ring nitrogen with no hydrogen in the mancude parent takes
    'added indicated hydrogen' (the Blue Book "When no hydrogen atoms are present ... it is
    necessary to use 'added indicated hydrogen'"; "preferred over the use of nondetachable
    hydro prefixes ... for preferred IUPAC names"): '3,4-dihydroquinolin-1(2H)-yl (PIN)',
    'hexahydropyrrolo[1,2-a]pyrazin-2(1H)-yl', not '1,2,3,4-tetrahydroquinolin-1-yl' or
    'octahydropyrrolo[1,2-a]pyrazin-2-yl'. ('2,3-dihydro-1H-isoindol-2-yl (preferred prefix)', cites
    its indicated hydrogen.)"""
    return (mol.GetAtomWithIdx(attach_idx).GetSymbol() == 'N' and 'hydro' in core_tail
            and _INDICATED_OR_ADDED_H.search(core_tail) is None)


def acylated_ring_nitrogen(mol, frag_set: Set[int], attach_idx: int) -> bool:
    """True when the attach atom is a ring nitrogen bonded to a carbonyl-type carbon that carries a
    further heteroatom (a urea, carbamate or thiocarbamate carbon). The ring is then the parent of a
    carboxamide or carboxylate (``piperidine-1-carboxamide (PIN)``, the Blue Book), not a prefix
    of ``formamide``."""
    atom = mol.GetAtomWithIdx(attach_idx)
    carbon = _outside_neighbour(mol, frag_set, attach_idx)
    if atom.GetSymbol() != 'N' or carbon is None or carbon.GetSymbol() != 'C':
        return False
    others = [(b.GetOtherAtom(carbon), b.GetBondTypeAsDouble()) for b in carbon.GetBonds()
              if b.GetOtherAtomIdx(carbon.GetIdx()) != attach_idx]
    return (any(order >= 2.0 and n.GetSymbol() in ('O', 'S', 'N') for n, order in others)
            and any(order == 1.0 and n.GetSymbol() in ('O', 'S', 'N') for n, order in others))


_STANDARD_VALENCE = {'N': 3, 'O': 2, 'S': 2, 'Se': 2, 'Te': 2, 'P': 3, 'As': 3, 'Sb': 3, 'Bi': 3,
                     'Si': 4, 'Ge': 4, 'Sn': 4, 'Pb': 4, 'B': 3, 'C': 4}


def hypervalent_core(mol, core) -> bool:
    """True when a ring atom has a bonding number other than its standard one (a ring sulfone, a
    phosphine oxide): the name needs the lambda convention (the Blue Book)."""
    for a in core:
        atom = mol.GetAtomWithIdx(a)
        standard = _STANDARD_VALENCE.get(atom.GetSymbol())
        if standard is None or atom.GetTotalValence() != standard:
            return True
    return False


def aromatic_with_exocyclic_double_bond(mol, core) -> bool:
    """True when an aromatic ring atom carries an exocyclic double bond (a ring ketone or thione of
    an azole): its name needs hydro prefixes and indicated hydrogen, which the stem tables do not carry."""
    core = set(core)
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if b.GetBondTypeAsDouble() >= 2.0 and (i in core) != (j in core):
            ring_atom = mol.GetAtomWithIdx(i if i in core else j)
            if ring_atom.GetIsAromatic():
                return True
    return False


def ring_has_multiple_bond(mol, core) -> bool:
    return any((b.GetBondTypeAsDouble() > 1.0 or b.GetIsAromatic())
               and b.GetBeginAtomIdx() in core and b.GetEndAtomIdx() in core for b in mol.GetBonds())


def ortho_fused_pair(mol, core) -> bool:
    """True when two rings of the core, each of five or more members, share exactly one bond: a bridged
    fused name exists and is preferred to the von Baeyer name (the Blue Book;
    ``hexadecahydro-1H-8,12-methanobenzo[13]annulene (PIN)`` against ``tricyclo[12.3.1.0^5,10]octadecane``)."""
    info = mol.GetRingInfo()
    atom_rings, bond_rings = info.AtomRings(), info.BondRings()
    for i in range(len(atom_rings)):
        for j in range(i + 1, len(atom_rings)):
            a, b = set(atom_rings[i]), set(atom_rings[j])
            if (a <= set(core) and b <= set(core) and len(a) >= 5 and len(b) >= 5
                    and len(set(bond_rings[i]) & set(bond_rings[j])) == 1):
                return True
    return False


def cage_core_ok(mol, core) -> bool:
    """A von Baeyer core is admitted only with no ring multiple bond and no bridged fused name."""
    return not ring_has_multiple_bond(mol, core) and not ortho_fused_pair(mol, core)


def oxo_class_ok(mol, frag_set: Set[int], core, attach_idx: Optional[int] = None) -> bool:
    """(the Blue Book; class 9 and class 11 name cyclic esters and amides
    as heterocycles 'see 16', class 16 ketones): a ring-yl with an exocyclic =O/=S/=N on a ring atom
    is a prefix ``oxo`` only when a group of a class senior to class 16 sits outside the fragment (an acyclic
    acid, carboxylate, ester, amide, nitrile, aldehyde; an acyclic carbamate, thiocyanate, urea or thiourea,
    ``_carbonic_instance``). Otherwise the ring ketone competes for the parent and decides, which this
    producer does not. With ``attach_idx`` (the PIN tier, ``StrictRingPolicy.admit_core``) a group whose match holds
    the attach atom and nothing else of the fragment sits outside it (the N-substituent carbon of an amide match, the
    carbon of a boronic acid match), as in ``principal_group_in_fragment``, and the carbonic groups count; without it
    neither does (a wider tier, see ``carbonic_principal``)."""
    ring_info = mol.GetRingInfo()
    if not any(b.GetBondTypeAsDouble() >= 2.0
               and (b.GetBeginAtomIdx() in core) != (b.GetEndAtomIdx() in core)
               and mol.GetAtomWithIdx(b.GetEndAtomIdx() if b.GetBeginAtomIdx() in core
                                      else b.GetBeginAtomIdx()).GetSymbol() in _OXO_ATOMS
               for b in mol.GetBonds() if b.GetBeginAtomIdx() in core or b.GetEndAtomIdx() in core):
        return True
    from ..perception.functional_groups import detect_functional_groups
    for cls, matches in detect_functional_groups(mol).items():
        for m in matches:
            if (set(m) & frag_set) - {attach_idx} or not _senior_to_ketone(mol, cls, m, attach_idx is not None):
                continue
            carbonyls = [a for a in m if mol.GetAtomWithIdx(a).GetSymbol() == 'C' and any(
                n.GetIdx() in m and n.GetSymbol() in ('O', 'S', 'N')
                and mol.GetBondBetweenAtoms(a, n.GetIdx()).GetBondTypeAsDouble() >= 2.0
                for n in mol.GetAtomWithIdx(a).GetNeighbors())]
            if carbonyls and all(ring_info.NumAtomRings(a) > 0 for a in carbonyls):
                continue                      # a lactone / lactam / cyclic imide: class 16
            return True
    return False


def poly_branch(mol, core, attach_idx, carriers, core_tail) -> Optional[str]:
    """Which polycyclic core numberer produced ``core_tail`` ('pah', 'fhet', 'fform', 'cage'), or None.
    The composer reports only the winning tail; the numberers are tried in its order."""
    from ..rules import ring_substituents as rs
    for label, numberer in (("pah", rs._pah_core_numbering),
                            ("fhet", rs._fused_heterocycle_core_numbering),
                            ("fform", rs._fused_form_core_numbering),
                            ("cage", rs._cage_core_numbering)):
        try:
            got = numberer(mol, tuple(sorted(core)), attach_idx, list(carriers))
        except Exception:  # noqa: BLE001
            got = None
        if got is not None and got[1] == core_tail:
            return label
    return None


# ---------------------------------------------------------------------------
# the policy handed to the composer
# ---------------------------------------------------------------------------

class StrictRingPolicy:
    """Admission and numbering rules of ``_recursive_fragment_substituent_name`` for this producer."""

    def __init__(self, frag_set: Set[int]):
        self.frag_set = frag_set

    def admit_core(self, kind, mol, core, attach_idx, carriers, core_tail) -> bool:
        if kind not in _KINDS:
            return False
        hetero = any(mol.GetAtomWithIdx(a).GetSymbol() != 'C' for a in core)
        if kind == 'terminal' and hetero:
            return False
        if hypervalent_core(mol, core) or n_yl_without_added_hydrogen(mol, attach_idx, core_tail):
            return False
        if kind == 'stem' and aromatic_with_exocyclic_double_bond(mol, core):
            return False
        if kind == 'poly':
            from ..rules.fused_forms import is_fusable_system
            branch = poly_branch(mol, core, attach_idx, carriers, core_tail)
            fusable = is_fusable_system(mol, sorted(core))
            if branch == 'cage':
                # a von Baeyer core only where no fusion name exists and no
                # bridged fused name is preferred; no ring multiple bond
                if fusable or not cage_core_ok(mol, core):
                    return False
            elif branch not in ('pah', 'fhet', 'fform') or not fusable:
                return False
            # the retained-name catalogues carry no hydro prefixes: a ring ketone of a mancude core
            # is named by the fusion form (indicated hydrogen, hydro prefixes), not by them
            elif branch != 'fform' and aromatic_with_exocyclic_double_bond(mol, core):
                return False
        from ..rules.pin_vocabulary import at_pin_tier
        return oxo_class_ok(mol, self.frag_set, core, attach_idx if at_pin_tier() else None)

    def renumber(self, mol, core, attach_idx, pos, named):
        """``pos`` resolved by (the Blue Book, "lowest locants for the substituent cited
        first as a prefix in the name") among the numberings that tie on (a)-(f), or None when the tie
        cannot be resolved by it (the descriptors of a stereocentre would take their locants from the
        input atom order)."""
        from .ring_prefix_numbering import g_winners, stereo_atoms
        winners = g_winners(mol, core, attach_idx, pos, named)
        if len(winners) <= 1:
            return winners[0]
        stereo = stereo_atoms(mol, core)
        if len({tuple(numbering[a] for a in stereo) for numbering in winners}) > 1:
            return None
        return winners[0]


def chalcogen_rooted_acyl(mol, acyl_c) -> bool:
    """True when the acyl carbon ``acyl_c`` (an Atom) also carries a single-bonded chalcogen: -NH-CO-O-R or -NH-CO-S-R is
    the carbamate prefix ('[(methylsulfanyl)carbonyl]amino', the Blue Book;
    ``n_acyl_amido.acylated_n_group``), never an amido prefix ('(methylsulfanyl)methanamido')."""
    return any(nb.GetSymbol() in ('O', 'S', 'Se', 'Te')
               and mol.GetBondBetweenAtoms(acyl_c.GetIdx(), nb.GetIdx()).GetBondTypeAsDouble() == 1.0
               for nb in acyl_c.GetNeighbors())


def acid_is_principal(mol) -> bool:
    """True when the principal characteristic group of ``mol`` ranks above the amides (an acid, anhydride, ester or
    acid halide): an amide of the molecule is then a prefix."""
    from ..rules.seniority import SENIORITY_ORDER, seniority_index
    pg = principal_group(mol)[0]
    return pg in SENIORITY_ORDER and seniority_index(pg) < seniority_index('primary_amide')
