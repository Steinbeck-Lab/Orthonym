"""
Monocyclic lactam naming using IUPAC heterocyclic replacement nomenclature.

Lactams are cyclic amides. Monocyclic lactams are named as heterocyclic
ketones: the ring nitrogen gives the heterocyclic parent name (aza-prefix
via Hantzsch-Widman), and the carbonyl is expressed as a -one suffix.

Naming algorithm:
1. Detect lactam: ring contains -N-C(=O)- where both N and C are in the
   same ring, and the exocyclic O is a double-bonded carbonyl.
2. Distinguish lactam from imide: N bonded to exactly 1 ring C=O (lactam)
   vs 2 ring C=O (imide like succinimide).
3. Determine ring size.
4. For ring size 3-10: Get HW heterocyclic parent name (azetidine, pyrrolidine,
   piperidine, azepane, etc.) from build_hw_name().
5. Apply vowel elision if needed and append '-2-one'.

Reference: IUPAC 2013 Blue Book, (Lactams), (Replacement)

Examples:
    C1CC(=O)N1     (beta-lactam)       -> azetidin-2-one
    C1CCC(=O)N1    (gamma-lactam)      -> pyrrolidin-2-one
    C1CCCC(=O)N1   (delta-lactam)      -> piperidin-2-one
    C1CCCCC(=O)N1  (epsilon-lactam)    -> azepan-2-one
"""

from typing import Dict, Optional

from rdkit import Chem

from ..rules.heterocycles import build_hw_name

# ---------------------------------------------------------------------------
# Lactam detection
# ---------------------------------------------------------------------------

# SMARTS: trivalent nitrogen in ring bonded to trigonal carbon in ring with
# double-bonded exocyclic oxygen
LACTAM_SMARTS = Chem.MolFromSmarts("[NX3;R]-[CX3;R](=O)")

# Retained parent names for common saturated monocyclic N-heterocycles.
# These override HW systematic names (azolidine -> pyrrolidine, azinane -> piperidine).
_PARENT_NAMES = {
    3: "aziridine",
    4: "azetidine",
    5: "pyrrolidine",
    6: "piperidine",
    7: "azepane",
    8: "azocane",
    9: "azonane",
    10: "azecane",
}


def is_monocyclic_lactam(mol) -> Optional[Dict]:
    """
    Detect whether a molecule is (or contains) a monocyclic lactam.

    A monocyclic lactam has:
    - A ring containing an amide motif: -N-C(=O)- where both the amide
      nitrogen and the carbonyl carbon are in the same ring.
    - The carbonyl oxygen is exocyclic (double-bonded to the carbonyl C).
    - The nitrogen is bonded to exactly ONE ring C=O (not an imide).
    - The ring is not fused with another ring (monocyclic only).

    Args:
        mol: RDKit Mol object (or None).

    Returns:
        Dict with detection info if lactam found:
            ring_atoms: tuple of atom indices in the lactam ring
            nitrogen_idx: atom index of the ring nitrogen
            carbonyl_idx: atom index of the carbonyl carbon (C=O)
            carbonyl_o_idx: atom index of the exocyclic carbonyl oxygen
            ring_size: number of atoms in the ring
        None if not a monocyclic lactam.
    """
    if mol is None:
        return None

    matches = mol.GetSubstructMatches(LACTAM_SMARTS)
    if not matches:
        return None

    ring_info = mol.GetRingInfo()
    atom_rings = ring_info.AtomRings()

    if not atom_rings:
        return None

    for match in matches:
        n_idx = match[0]      # Ring nitrogen
        co_idx = match[1]     # Ring carbonyl carbon
        # match[2] is the exocyclic =O (from the SMARTS)
        o_idx = match[2]

        # Imide disambiguation: check how many ring C=O groups this N is bonded to.
        # If N is bonded to 2+ ring carbons that each have a C=O, it's an imide.
        n_atom = mol.GetAtomWithIdx(n_idx)
        ring_co_count = 0
        for neighbor in n_atom.GetNeighbors():
            nbr_idx = neighbor.GetIdx()
            if nbr_idx == n_idx:
                continue
            # Check if this neighbor is a ring carbon with an exocyclic C=O
            if neighbor.GetSymbol() == "C" and neighbor.IsInRing():
                for bond in neighbor.GetBonds():
                    other_idx = bond.GetOtherAtomIdx(nbr_idx)
                    other_atom = mol.GetAtomWithIdx(other_idx)
                    if (
                        other_atom.GetSymbol() == "O"
                        and bond.GetBondType() == Chem.BondType.DOUBLE
                        and not other_atom.IsInRing()
                    ):
                        ring_co_count += 1
                        break

        if ring_co_count >= 2:
            # This nitrogen has 2+ ring C=O neighbors -> imide, not lactam
            continue

        # Find the ring containing both N and C
        for ring in atom_rings:
            ring_set = set(ring)
            if n_idx in ring_set and co_idx in ring_set:
                # Exocyclic carbonyl O must NOT be in the ring
                if o_idx in ring_set:
                    continue

                # Monocyclic guard: no ring atom should be shared with another ring
                is_monocyclic = True
                for other_ring in atom_rings:
                    if set(other_ring) == ring_set:
                        continue
                    if ring_set & set(other_ring):
                        is_monocyclic = False
                        break

                if not is_monocyclic:
                    continue

                # Fail closed if the ring carries ANY ring heteroatom besides
                # the single amide N. _PARENT_NAMES keys purely on ring size
                # (azolidine/azinane family), so a second ring heteroatom
                # (S/O/extra N) would be silently DROPPED — a wrong structure
                # (e.g. O=C1CSCN1 mis-named 'pyrrolidin-2-one'). Let such rings
                # fall through to the heterocycle-ketone cascade (tier_a_ring),
                # which produces the correct 1,3-thiazolidin-4-one-family name.
                extra_ring_hetero = any(
                    mol.GetAtomWithIdx(a).GetSymbol() != "C" and a != n_idx
                    for a in ring_set
                )
                if extra_ring_hetero:
                    continue

                # The Hantzsch-Widman / azacycloalkane parent below is keyed on the
                # ring SIZE alone and is the SATURATED one ('piperidin-2-one',
                # 'azecan-2-one'). A ring carrying a double bond or an aromatic
                # bond would be named without it ('O=C1C=CCCN1' -> 'piperidin-2-one',
                # a macrolactam polyene -> '1-azacyclotetracosan-2-one'): leave it
                # to the producers that name the unsaturated ring.
                if any(b.GetBondType() != Chem.BondType.SINGLE
                       for b in mol.GetBonds()
                       if b.GetBeginAtomIdx() in ring_set
                       and b.GetEndAtomIdx() in ring_set):
                    continue

                return {
                    "ring_atoms": ring,
                    "nitrogen_idx": n_idx,
                    "carbonyl_idx": co_idx,
                    "carbonyl_o_idx": o_idx,
                    "ring_size": len(ring),
                }

    return None


# ---------------------------------------------------------------------------
# Lactam ring naming
# ---------------------------------------------------------------------------

# Ring sizes supported via Hantzsch-Widman naming
_HW_RING_SIZES = frozenset(range(3, 11))

# Maximum ring size for macrolactam naming
_MAX_MACROLACTAM_SIZE = 50


def name_lactam_ring(ring_size: int) -> Optional[str]:
    """
    Get the IUPAC name for a monocyclic lactam of a given ring size.

    For ring sizes 3-10: uses retained parent names (pyrrolidine, piperidine)
    where available, falling back to Hantzsch-Widman systematic naming.
    Applies vowel elision and appends '-2-one'.

    Args:
        ring_size: Number of atoms in the lactam ring (3-50 supported).

    Returns:
        IUPAC name string (e.g., 'pyrrolidin-2-one'), or None if ring size
        is not supported.

    Examples:
        >>> name_lactam_ring(4)
        'azetidin-2-one'
        >>> name_lactam_ring(5)
        'pyrrolidin-2-one'
        >>> name_lactam_ring(6)
        'piperidin-2-one'
        >>> name_lactam_ring(7)
        'azepan-2-one'
    """
    if ring_size < 3:
        return None

    # Use retained/common parent names for ring sizes 3-10
    if ring_size in _HW_RING_SIZES:
        parent_name = _PARENT_NAMES.get(ring_size)
        if not parent_name:
            # Fallback to HW systematic for uncommon sizes
            parent_name = build_hw_name(
                heteroatoms=[(1, "N")],
                ring_size=ring_size,
                is_saturated=True,
                is_aromatic=False,
            )
        if not parent_name:
            return None

        # Apply vowel elision: remove terminal 'e' before '-one'
        if parent_name.endswith("e"):
            stem = parent_name[:-1]
        else:
            stem = parent_name

        return f"{stem}-2-one"

    # Large ring lactams (>10): replacement nomenclature
    if ring_size > _MAX_MACROLACTAM_SIZE:
        return None

    from ..data.chain_names import get_chain_prefix

    try:
        chain_prefix = get_chain_prefix(ring_size)
    except ValueError:
        return None

    # Build: 1-azacyclo + {prefix} + an-2-one
    #
    # "Citation of locants" (the Blue Book) is deny-by-default: once any
    # locant in a scope is essential, every locant in that scope is cited. The
    # '-2-one' suffix cites locant 2, so the skeletal-replacement 'aza' locant
    # '1' MUST be cited too -> '1-azacyclotridecan-2-one' (PIN), not
    # 'azacyclotridecan-2-one'. None of the six "Omission of locants"
    # (the Blue Book) licences reaches a heterogeneous replacement ring that bears a
    # numbered suffix. (Contrast the BARE parent 'azacyclotridecane', where the
    # single heteroatom's '1' is omitted because nothing else is numbered; and
    # contrast the Hantzsch-Widman range 3-10 above, where the stem itself fixes
    # the heteroatom at position 1 so no locant is cited -- 'azepan-2-one'.)
    # OPSIN parses both forms to the identical structure: a pure spelling fix.
    return f"1-azacyclo{chain_prefix}an-2-one"


# ---------------------------------------------------------------------------
# Full lactam naming
# ---------------------------------------------------------------------------

def name_monocyclic_lactam(mol) -> Optional[str]:
    """
    Generate the IUPAC name for a monocyclic lactam, including substituents.

    Detects whether the molecule is a monocyclic lactam and returns
    its name using heterocyclic replacement nomenclature with -one suffix.
    Substituents on the ring are included as prefixes with locants.

    Args:
        mol: RDKit Mol object (or None).

    Returns:
        IUPAC name string (e.g., 'pyrrolidin-2-one', '3-methylazetidin-2-one'),
        or None if the molecule is not a monocyclic lactam.

    Examples:
        >>> from rdkit import Chem
        >>> mol = Chem.MolFromSmiles('C1CCC(=O)N1')
        >>> name_monocyclic_lactam(mol)
        'pyrrolidin-2-one'
    """
    info = is_monocyclic_lactam(mol)
    if info is None:
        return None

    parent_name = name_lactam_ring(info["ring_size"])
    if parent_name is None:
        return None

    # Detect substituents on the lactam ring
    ring_atoms = info["ring_atoms"]
    nitrogen_idx = info["nitrogen_idx"]
    carbonyl_idx = info["carbonyl_idx"]
    carbonyl_o_idx = info["carbonyl_o_idx"]

    # Lactam ring locants: N atom = 1, carbonyl C = 2, then on around the ring
    ring_list = list(ring_atoms)
    ring_set = set(ring_list)

    # Find nitrogen position in ring and reorder so N is first
    try:
        n_pos = ring_list.index(nitrogen_idx)
    except ValueError:
        return parent_name

    # Reorder ring starting from N, going toward carbonyl C
    ordered = ring_list[n_pos:] + ring_list[:n_pos]

    # Check direction: next atom should be carbonyl C
    if len(ordered) > 1 and ordered[1] != carbonyl_idx:
        # Reverse direction (keep N first)
        ordered = [ordered[0]] + ordered[1:][::-1]

    # Build atom-to-locant mapping (1-indexed)
    atom_to_locant = {atom_idx: i + 1 for i, atom_idx in enumerate(ordered)}

    # Collect stereodescriptors using lactam ring locant mapping
    from ..perception.stereo import assign_stereochemistry
    from .stereochemistry import collect_stereodescriptors, format_stereodescriptor_string

    assign_stereochemistry(mol)
    stereo_descriptors = collect_stereodescriptors(mol, atom_to_locant)

    # Discover exocyclic substituents via universal pipeline (a phase).
    # Parent atoms = ring atoms; exclude = carbonyl O (=O of the lactam).
    from ..assembly.composer import _find_attach_idx_in_frag
    from ..assembly.substituent_enumerator import discover_substituents, name_substituent

    effective_parent = ring_set | {carbonyl_o_idx}
    try:
        subs = discover_substituents(
            mol, effective_parent,
            parent_type="ring",
            oriented_ring=ordered,
            atom_to_locant=atom_to_locant,
        )
    except Exception:
        subs = []

    if not subs:
        # No substituents but may have stereo
        if stereo_descriptors:
            stereo_prefix = format_stereodescriptor_string(stereo_descriptors)
            return f"{stereo_prefix}{parent_name}"
        return parent_name

    # Name each substituent and track N-substitution
    from collections import defaultdict

    from ..assembly.naming_utils import alpha_sort_key_rs, format_substituent_prefix

    # ------------------------------------------------------------------ #
    # A lactam's ring nitrogen is NUMBERED, so its substituent takes the  #
    # arabic ring locant -- not an italic 'N'. (/.) #
    # ------------------------------------------------------------------ #
    # "Lactams, lactims, sultams, and sultims" -> "Lactams and
    # lactims" (the Blue Book): "Lactams are named in two ways: (1) as
    # heterocyclic pseudoketones; (2) ...". The decisive sentence is the LAST one
    # (the Blue Book): "Method (1) generates preferred IUPAC names." The PIN parent is
    # therefore a HETEROCYCLE carrying ring numbering, not an amide -- and the
    # rule's own examples number the lactam nitrogen '1': the Blue Book
    # `pyrrolidin-2-one (PIN) butano-4-lactam` and the Blue Book
    # `1-azacyclotridecan-2-one (PIN)`, where the '1' of `1-aza` IS that nitrogen.
    #
    # "'Hidden' amides" (the Blue Book) settles the N/C crux head-on: naming a
    # substituent on "a nitrogen atom of a heterocyclic system" as an N-substituted
    # amide "is allowed but only in general nomenclature. Such compounds are now
    # considered as pseudoketones and preferred IUPAC names are
    # constructed accordingly" -- the Blue Book `1-(piperidin-1-yl)ethan-1-one (PIN)`
    # `1-acetylpiperidine`, i.e. the ring nitrogen is cited `-1-`, and the italic-N
    # reading is explicitly DEMOTED out of PIN territory.
    #
    # The Blue Book prints the numeral for a substituted ring amide nitrogen and
    # marks the italic form "not":
    # the Blue Book `pyrrolidine-1,2-diol (PIN) 1-hydroxypyrrolidin-2-ol
    #              N-hydroxypyrrolidin-2-ol`   <- the italic form is the GENERAL name
    # the Blue Book `2,5-dioxopyrrolidin-1-yl (PIN) succinimidyl` (N = locant 1)
    # the Blue Book `3-[(2S)-1-methylpyrrolidin-2-yl]pyridine` (nicotine; no `(PIN)`
    #              marker on that line -- it is an example in the salts list)
    # the Blue Book `1-bromopyrrolidine-2,5-dione (PIN) (not N-bromosuccinimide;
    #              substitution is not allowed on succinimide)`
    # ⚠ Read that last one whole. Its parenthetical was once quoted here truncated at
    # `(not N-bromosuccinimide)`, which reads as the Blue Book rejecting the italic
    # form -- but the reason it actually gives is the RETAINED-NAME restriction on
    # `succinimide`. It is sound as an example of a PIN citing the ring N as `1-`;
    # it is NOT a statement of the rule. The rule is / above.
    #
    # ⚠ Do NOT re-derive this from anywhere in ("di-, tri-, tetra-, and
    # polycarbonic acids"). (the Blue Book) governs SUPERSCRIPTED locants
    # (N^2, N^3) in polycarbonic-acid chains, and reads "nitrogen atoms that are not
    # AMIDE LINKAGES that are part of the chain ..." -- a sibling fix quoted it with
    # "amide linkages" elided, which inverts it (corrected 2026-08-02). Its neighbour
    # (the Blue Book) does state the italic-N convention cleanly -- "italic
    # letter locants N, N', etc. are used to designate substitution on nitrogen atoms
    # that are not amide linkages for which numerical locants are used" -- and this
    # comment called it "the general statement", but its own section heading is
    # "Replacement by NH2 and NHNH2 groups", i.e. the same polycarbonic-acid chapter.
    # It corroborates; it does not govern. The conclusion stands on /.
    #
    # None of the four (the Blue Book) "the locant '1' is omitted" licences
    # reaches here -- (a) mononuclear parent hydrides, (b) two-identical-atom
    # chains, (c) monosubstituted HOMOGENEOUS monocyclic rings, (d) unsubstituted
    # unsaturated systems. A lactam ring is heterogeneous and bears the '-2-one'
    # suffix, so (the Blue Book, deny-by-default) requires the '1' to be cited.
    #
    # Consequence -- (the Blue Book) clause (b) (the Blue Book): multiplicity is a
    # property of the substituent NAME, not of which ring atom carries it. Once the
    # ring-N locant is a numeral, a `methyl` on N and a `methyl` on a ring C are ONE
    # group of two: `1,5-dimethylpyrrolidin-2-one`, not `N-methyl-5-methyl...`.
    #
    # ⚠ The old key was `(sub_name, is_on_nitrogen)` -- and `is_on_nitrogen` is a
    # RING-ATOM test, not a locant-KIND test. That split gave each side its
    # own `count = len(locants)`, which is why the two methyls could never meet. It
    # also made the name INPUT-ORDER DEPENDENT: `CN1C(C)CC1=O` and `CC1CC(=O)N1C`
    # are the same molecule (both an InChIKey) yet gave
    # `N-methyl-4-methyl...` and `4-methyl-N-methyl...` respectively.
    #
    # A ring-N group is merged into the shared numeric bucket only when it actually
    # HAS a numeral. A locant-less ring N keeps the italic-'N' spelling byte for
    # byte -- routing it into `format_substituent_prefix` would render its missing
    # locant, so this fallback is load-bearing, not decorative.
    groups = defaultdict(list)    # sub_name -> [numeric locants]  (N and C alike)
    n_groups = defaultdict(list)  # sub_name -> [locants]  italic-'N' fallback only

    for sub_info in subs:
        attach_idx = _find_attach_idx_in_frag(mol, sub_info, effective_parent)
        sub_name = (ring_n_acyl_prefix(mol, sub_info.frag_atoms, attach_idx, nitrogen_idx)
                    or name_substituent(mol, sub_info.frag_atoms, attach_idx))
        if sub_name and sub_name != "substituent":
            # Determine if substituent is on nitrogen
            attach_parent_atom = mol.GetAtomWithIdx(sub_info.attach_mol_idx)
            is_on_nitrogen = attach_parent_atom.GetSymbol() == "N"
            if is_on_nitrogen and sub_info.locant is None:
                n_groups[sub_name].append(sub_info.locant)
            else:
                groups[sub_name].append(sub_info.locant)
        else:
            # The cascade has no name for this branch ('substituent' is its
            # refusal placeholder). Skipping it names the ring without the branch,
            # a different molecule: a macrolactam lost the amino-sugar glycoside
            # on its C-12 oxygen. Decline, so the next producer names the whole.
            return None

    if not groups and not n_groups:
        if stereo_descriptors:
            stereo_prefix = format_stereodescriptor_string(stereo_descriptors)
            return f"{stereo_prefix}{parent_name}"
        return parent_name

    # Sort locants within each group
    for locants in groups.values():
        locants.sort()

    # Build prefix parts, sorted alphabetically
    formatted = []  # (sub_name, prefix_str)
    for sub_name, locants in groups.items():
        formatted.append(
            (sub_name, format_substituent_prefix(sub_name, locants, len(locants)))
        )
    for sub_name, locants in n_groups.items():
        # N-substitution with no ring numeral: N-methyl, N,N-dimethyl
        formatted.append((sub_name, _format_n_prefix(sub_name, len(locants))))

    prefix_parts = [
        prefix_str
        for _sub_name, prefix_str in sorted(
            formatted, key=lambda x: alpha_sort_key_rs(x[0])  # R before S whatever the locants:
        )
    ]

    if not prefix_parts:
        return parent_name

    # Join prefix parts
    prefix = "-".join(prefix_parts)
    # IUPAC hyphenates a letter-to-locant boundary: when the parent
    # itself begins with a locant ('1-azacyclotridecan-2-one'), a substituent
    # prefix must be separated from it by a hyphen ('4-methyl-1-azacyclo...',
    # not '4-methyl1-azacyclo...').
    sep = "-" if (prefix and parent_name[:1].isdigit()
                  and not prefix.endswith("-")) else ""
    name = f"{prefix}{sep}{parent_name}"

    # Prepend stereo prefix if descriptors exist
    if stereo_descriptors:
        stereo_prefix = format_stereodescriptor_string(stereo_descriptors)
        name = f"{stereo_prefix}{name}"

    return name


def is_carbonyl_carbon(atom) -> bool:
    """A carbon double-bonded to a chalcogen (C=O, C=S, C=Se, C=Te)."""
    return atom.GetAtomicNum() == 6 and any(
        b.GetBondTypeAsDouble() == 2.0 and b.GetOtherAtom(atom).GetAtomicNum() in (8, 16, 34, 52) for b in atom.GetBonds())


def is_heterone_atom(atom) -> bool:
    """An atom other than C, N or O double-bonded to a chalcogen (S=O, P=O, Se=O), or the same bond drawn charge-separated
    ([S+]-[O-]): a heterone counts its doubly bonded oxygen atoms beside the C=O groups ("the maximum number of carbonyl
    groups or doubly bonded oxygen atoms", the Blue Book; '1λ6,2-thiazinane-1,1-dione (PIN)'), so a ring
    sulfone holds two."""
    if atom.GetAtomicNum() in (6, 7, 8):
        return False
    return any((b.GetBondTypeAsDouble() == 2.0 and b.GetOtherAtom(atom).GetAtomicNum() in (8, 16, 34, 52))
               or (atom.GetFormalCharge() > 0 and b.GetOtherAtom(atom).GetAtomicNum() in (8, 16, 34, 52)
                   and b.GetOtherAtom(atom).GetFormalCharge() < 0) for b in atom.GetBonds())


def ring_n_c_acyl(mol, carbon_idx: int, nitrogen_idx: int) -> bool:
    """True when the atom ``carbon_idx`` is the C=X carbon of a C-acyl group R-CO- on the ring nitrogen: bonded to the
    nitrogen and to a carbon (a formyl, carbamoyl or alkoxycarbonyl group is no C-acyl group)."""
    atom = mol.GetAtomWithIdx(carbon_idx)
    return is_carbonyl_carbon(atom) and mol.GetBondBetweenAtoms(carbon_idx, nitrogen_idx) is not None and any(
        nb.GetAtomicNum() == 6 and nb.GetIdx() != nitrogen_idx for nb in atom.GetNeighbors())


def ring_n_acyl_prefix(mol, frag_atoms, attach_idx: int, nitrogen_idx: int):
    """The prefix of a C-acyl group R-CO- on the lactam nitrogen, spelt from its acid ('benzoyl',
    'cyclohexanecarbonyl', 'chloroacetyl', '2,2-dimethylpropanoyl'); None for any other group (the caller's
    substituent namer spells it); the refusal word 'substituent' when the group holds a second C=X or a heterone
    (S=O, P=O), so the parent is in question (the namer then declines).

    The ring N-acyl group is a pseudoketone ("'Hidden' amides", the Blue Book), and so is the lactam
    ; ketones and pseudoketones are one class whose parent is chosen by the number of C=O groups, then ring
    over chain, and the senior atom chooses between a ring and a chain ("N > P > ... > C. This criterion is
    applied ... to choose between rings and chains"): the lactam ring, with its N, is the parent and the other
    C=O a prefix. "In cyclic pseudoketones, the prefix 'oxo' and/or acyl group prefixes are used to denote a carbonyl
    group" ('3-propanoylphosphepan-2-one (PIN)'), and "the traditional way of using acyl groups derived from
    acyclic carboxylic acids to name ketones, pseudoketones, and heterones is maintained". The last sentence of
    the paragraph at, "Acyl prefixes are used to name pseudoketones ('hidden amides') having the structure R-CO-N<
    where the nitrogen atom is part of a ring or ring system; however, this method is recommended only for general
    nomenclature", is about the hidden amide whose acyl C=O is the one suffix candidate ('1-acetylpiperidine',
    the PIN '1-(piperidin-1-yl)ethan-1-one'); here the lactam C=O is the suffix. A hidden-amide C=O stands as an
    acyl prefix in a printed PIN ('1-[4-(3,4-dihydroisoquinoline-2(1H)-carbonyl)piperidin-1-yl]-...octan-1-one (PIN)',
    ). The acyl group is named from its acid ('benzoyl (preferred prefix)'; 'cyclohexanecarbonyl
    (preferred prefix)'). A second C=X in the group can give its chain as many C=O groups as the lactam ring
    ('1-(2-oxopyrrolidin-1-yl)butane-1,3-dione'), which is not decided here. A formyl, carbamoyl or alkoxycarbonyl group
    (the carbonyl carbon bonded to H, N, O or S) is no C-acyl group."""
    if not ring_n_c_acyl(mol, attach_idx, nitrogen_idx):
        return None
    if any(i != attach_idx and (is_carbonyl_carbon(mol.GetAtomWithIdx(i)) or is_heterone_atom(mol.GetAtomWithIdx(i)))
           for i in frag_atoms):
        return "substituent"
    from ..assembly.substituent_naming import acyl_prefix_from_branch
    try:
        acyl = acyl_prefix_from_branch(mol, attach_idx, nitrogen_idx, set(frag_atoms))
    except Exception:  # noqa: BLE001 - no acyl name: the substituent namer is asked
        return None
    if not acyl:
        return None
    return acyl if acyl.isalpha() else f"({acyl})"


def _format_n_prefix(name: str, count: int) -> str:
    """Format an N-substituent prefix for a lactam."""
    from ..assembly.naming_utils import _wrap_n_substituent, get_multiplier_prefix

    wrapped = _wrap_n_substituent(name)
    if count == 1:
        return f"N-{wrapped}"
    n_locants = ",".join(["N"] * count)
    from ..assembly.naming_utils import multiplied_component as _mc
    return f"{n_locants}-{_mc(count, name, wrapped)}"
