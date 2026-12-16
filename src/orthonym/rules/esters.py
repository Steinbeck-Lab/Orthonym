"""
Ester naming following IUPAC two-component format.

Esters are named as "alkyl alkanoate" where:
- alkyl: derived from the alcohol portion (attached to ester oxygen)
- alkanoate: derived from the acid portion (contains C=O)

Example: CH3-COO-CH2-CH3 -> "ethyl acetate"
         (acetate from acetic acid, ethyl from ethanol)

SMARTS: "[CX3](=O)[OX2][#6]"
        - Position 0: carbonyl carbon (acid side)
        - Position 1: carbonyl oxygen (=O)
        - Position 2: ester oxygen (-O-)
        - Position 3: first alkyl carbon (alcohol side)
"""

import logging
import re
from collections import deque
from typing import Dict, List, Optional, Tuple

from rdkit import Chem

from ..assembly.naming_utils import get_alkyl_name; from ..assembly.perhalo_acyl import unlocanted_perhalo_prefix as _unlocanted_perhalo_prefix  # noqa: E702,E501
from ..data.chain_names import get_acid_stem, get_chain_prefix
from ..data.chain_names import get_alkyl_name as _chain_alkyl_name
from ..data.locant_text import render_locants
from ..data.multipliers import multiplier_table
from ..data.trivial_acids import get_acylate_name
from ..perception.smarts_cache import compiled as _compiled_smarts

logger = logging.getLogger(__name__)


def _multiplied_organyl(count: int, organyl: str) -> str:
    """The multiplied organyl word of an ester (``di-tert-butyl``, ``di(propan-2-yl)``,
    ``dimethyl``), formed by the shared primitive.

    The organyl groups of a symmetric ester are one component multiplied by the
    numerical prefix, so the multiplier and its punctuation follow the rules for
    any multiplied component: (the Blue Book, "simple substituent
    prefixes", example ``di-tert-butyl``) with the hyphen
    ("to separate italic letters from Roman letters"``di-*tert*-butyl``
    ); (parentheses for "simple substituent prefixes
    having locants"``di(propan-2-yl)``); (``bis`` for
    "compound or complex (i.e. substituted) prefixes"). The BB's own esters:
    'di(propan-2-yl) disulfite'. A bare ``f"di{organyl}"`` gave
    'ditert-butyl oxalate' and 'dipropan-2-yl oxalate'. The same helper already
    forms the terminal organyls of the functional-class polyester builder below.
    """
    from ..assembly.naming_utils import enclose_if_compound, multiplied_component
    return multiplied_component(count, organyl, enclose_if_compound(organyl))


def parse_ester_fragments(mol, ester_match: tuple) -> Tuple[List[int], List[int]]:
    """
    Split ester into acid and alkyl fragments.

    Args:
        mol: RDKit Mol object
        ester_match: Tuple of atom indices from ester SMARTS match
                     (carbonyl_c, carbonyl_o, ester_o, alkyl_c)

    Returns:
        Tuple of (acid_atoms, alkyl_atoms) where each is a list of atom indices

    The acid fragment includes the carbonyl carbon and everything attached
    to it except via the ester oxygen.
    The alkyl fragment includes everything attached to the ester oxygen
    except the carbonyl carbon.
    """
    # SMARTS "[CX3](=O)[OX2][#6]" gives us:
    # match[0] = carbonyl carbon
    # match[1] = carbonyl oxygen (=O)
    # match[2] = ester oxygen
    # match[3] = first alkyl carbon (may not be present depending on SMARTS)

    carbonyl_c = ester_match[0]
    ester_o = ester_match[2] if len(ester_match) > 2 else None

    if ester_o is None:
        # Handle different SMARTS match structures
        # Look for the ester oxygen by finding O neighbor of carbonyl C that isn't =O
        carbonyl_atom = mol.GetAtomWithIdx(carbonyl_c)
        for neighbor in carbonyl_atom.GetNeighbors():
            if neighbor.GetSymbol() == 'O':
                bond = mol.GetBondBetweenAtoms(carbonyl_c, neighbor.GetIdx())
                if bond.GetBondType() == Chem.BondType.SINGLE:
                    ester_o = neighbor.GetIdx()
                    break

    if ester_o is None:
        return [], []

    # BFS to find acid fragment (from carbonyl_c, excluding ester_o)
    acid_atoms = _bfs_fragment(mol, carbonyl_c, exclude_atom=ester_o)

    # BFS to find alkyl fragment (from ester_o, excluding carbonyl_c)
    # Start from neighbors of ester_o that aren't carbonyl_c
    ester_o_atom = mol.GetAtomWithIdx(ester_o)
    alkyl_start = None
    for neighbor in ester_o_atom.GetNeighbors():
        if neighbor.GetIdx() != carbonyl_c:
            alkyl_start = neighbor.GetIdx()
            break

    if alkyl_start is None:
        return acid_atoms, []

    alkyl_atoms = _bfs_fragment(mol, alkyl_start, exclude_atom=ester_o)

    return acid_atoms, alkyl_atoms


def _bfs_fragment(mol, start_atom: int, exclude_atom: int) -> List[int]:
    """BFS to collect all atoms in a fragment, excluding one connection."""
    visited = {start_atom}
    queue = deque([start_atom])

    while queue:
        current = queue.popleft()
        atom = mol.GetAtomWithIdx(current)
        for neighbor in atom.GetNeighbors():
            nbr_idx = neighbor.GetIdx()
            if nbr_idx not in visited and nbr_idx != exclude_atom:
                visited.add(nbr_idx)
                queue.append(nbr_idx)

    return list(visited)


def acid_fragment_has_ring(mol, acid_atoms: List[int]) -> bool:
    """
    Check if the acid fragment of an ester contains ring atoms.

    When the acid portion contains a ring (e.g., benzoate, indole-carboxylate),
    simple carbon-counting is wrong -- the ring atoms must not be linearized.

    Args:
        mol: RDKit Mol object
        acid_atoms: Atom indices of the acid fragment

    Returns:
        True if any acid atom is in a ring
    """
    return any(mol.GetAtomWithIdx(idx).IsInRing() for idx in acid_atoms)


def acid_is_ring_acid(mol, acid_atoms: List[int]) -> bool:
    """True iff the acid's carbonyl carbon is DIRECTLY bonded to a ring atom.

    task 9: only then do the ring-acid forms apply (benzoic,
    cyclohexanecarboxylic —). An acid fragment that merely CONTAINS
    a ring further down the chain (cyclohexyl-CH2CH2CH2-COO-) is a CHAIN
    acid with a ring substituent ('4-cyclohexylbutanoate'); naming it
    'cyclohexanecarboxylate' described a different molecule.
    """
    acid_set = set(acid_atoms)
    ring_info = mol.GetRingInfo()
    for idx in acid_atoms:
        atom = mol.GetAtomWithIdx(idx)
        if atom.GetSymbol() != 'C':
            continue
        is_carbonyl = any(
            b.GetOtherAtom(atom).GetSymbol() == 'O'
            and b.GetBondTypeAsDouble() == 2.0
            and b.GetOtherAtom(atom).GetIdx() in acid_set
            for b in atom.GetBonds()
        )
        if not is_carbonyl:
            continue
        if ring_info.NumAtomRings(idx) > 0:
            return True  # lactone-like / carbonyl in ring
        return any(
            nbr.GetIdx() in acid_set and nbr.IsInRing()
            for nbr in atom.GetNeighbors()
        )
    return False


def _carbonyl_of_ring_acid_is_labelled(mol, ring, acid_set) -> bool:
    """True inside ``assembly.locant_omission.systematic_names_for_unnumbered_labels`` when a nuclide sits
    on a carbonyl carbon bonded to the ring of the acid portion of the ester. under '
    Location of nuclides on positions not normally denoted by locants' (the Blue Book): "When the
    nuclide is located at a position in a retained name that is not numbered a systematic name that
    identifies separately the relevant atom is used for the IUPAC preferred name"; the retained 'benzoic
    acid' numbers no position of its carboxyl carbon ('benzene(13C)carboxylic acid (PIN)')."""
    from ..assembly.locant_omission import label_on_unnumbered_position, unnumbered_label_scope_active
    if not unnumbered_label_scope_active():
        return False
    ring_set = set(ring)
    carbonyls = []
    for idx in ring:
        for nb in mol.GetAtomWithIdx(idx).GetNeighbors():
            if nb.GetIdx() in ring_set or nb.GetIdx() not in acid_set or nb.GetSymbol() != 'C':
                continue
            if any(mol.GetBondBetweenAtoms(nb.GetIdx(), o.GetIdx()).GetBondTypeAsDouble() == 2.0
                   and o.GetSymbol() == 'O' for o in nb.GetNeighbors()):
                carbonyls.append(nb.GetIdx())
    return label_on_unnumbered_position(mol, carbonyls)


def get_ring_acid_name(mol, acid_atoms: List[int]) -> Optional[str]:
    """
    Name the acid portion of an ester when it contains a ring.

    Handles cases like:
    - Benzene + COOH -> "benzoic" (trivial)
    - Ring + COOH -> "[ring-name]carboxylic" (systematic)

    Args:
        mol: RDKit Mol object
        acid_atoms: Atom indices of the acid fragment

    Returns:
        Acid name stem (e.g., "benzoic"), or None if cannot determine
    """
    acid_set = set(acid_atoms)
    ring_info = mol.GetRingInfo()

    # Find ring atoms within the acid fragment
    ring_atoms_in_acid = set()
    for ring in ring_info.AtomRings():
        ring_set = set(ring)
        if ring_set.issubset(acid_set):
            ring_atoms_in_acid.update(ring_set)

    if not ring_atoms_in_acid:
        return None

    # Count how many complete rings are in the acid fragment
    rings_in_acid = []
    for ring in ring_info.AtomRings():
        if set(ring).issubset(acid_set):
            rings_in_acid.append(ring)

    n_rings = len(rings_in_acid)

    # Single ring: try simple naming (benzene -> benzoic, cycloalkane -> carboxylic)
    if n_rings == 1:
        ring = rings_in_acid[0]
        if len(ring) == 6:
            all_carbon = all(
                mol.GetAtomWithIdx(idx).GetSymbol() == 'C' for idx in ring
            )
            all_aromatic = all(
                mol.GetAtomWithIdx(idx).GetIsAromatic() for idx in ring
            )
            if all_carbon and all_aromatic:
                if _carbonyl_of_ring_acid_is_labelled(mol, ring, acid_set):
                    # 'benzoic' numbers no position of its carboxyl carbon, so a nuclide
                    # there takes the systematic 'benzene(13C)carboxylate'
                    return "benzenecarboxylic"
                return "benzoic"

        # Check for heterocyclic single ring
        has_heteroatom = any(
            mol.GetAtomWithIdx(idx).GetSymbol() not in ('C', 'H')
            for idx in ring
        )
        if has_heteroatom:
            from ..rules.heterocycles import classify_heterocycle
            het_info = classify_heterocycle(mol, tuple(ring))
            if het_info and het_info.get('name'):
                return f"{het_info['name']}-carboxylic"

        # Simple carbocyclic ring + COOH
        all_carbon = all(
            mol.GetAtomWithIdx(idx).GetSymbol() == 'C' for idx in ring
        )
        # The 'cyclo<alk>anecarboxylic' stem names a SATURATED ring ((i),
        # the Blue Book: an 'ene' ending is part of the parent hydride's name and is
        # cited with its own locant). A ring with a double bond has no
        # name here: 'methyl cyclohexanecarboxylate' for 'COC(=O)C1=CCCCC1' dropped the
        # 'ene' and described a different molecule. Return None so the caller names
        # the acid component with the general pipeline ('methyl cyclohex-1-ene-1-
        # carboxylate') -- the same route a ring acid this table cannot spell takes.
        if all_carbon and any(
                mol.GetBondBetweenAtoms(ring[i], ring[(i + 1) % len(ring)]).GetBondType()
                != Chem.BondType.SINGLE
                for i in range(len(ring))):
            return None
        if all_carbon:
            ring_size = len(ring)
            stem = get_chain_prefix(ring_size)
            if stem:
                return f"cyclo{stem}anecarboxylic"

    # For fused/complex ring systems with COOH, try to get the ring system name
    # and append "-carboxylic"
    # Build a sub-molecule from just the ring atoms to identify
    from ..data import ALL_RETAINED_NAMES as RETAINED_NAMES

    # Try identifying as a polycyclic aromatic
    # Create sub-mol from acid fragment
    try:
        atom_map = {}
        rw = Chem.RWMol()
        for i, idx in enumerate(sorted(acid_set)):
            atom = mol.GetAtomWithIdx(idx)
            new_idx = rw.AddAtom(atom)
            atom_map[idx] = new_idx

        for bond in mol.GetBonds():
            a1, a2 = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            if a1 in atom_map and a2 in atom_map:
                rw.AddBond(atom_map[a1], atom_map[a2], bond.GetBondType())

        sub_mol = rw.GetMol()

        # Check retained names for the ring system
        sub_smiles = Chem.MolToSmiles(sub_mol, canonical=True)
        if sub_smiles in RETAINED_NAMES:
            ring_name = RETAINED_NAMES[sub_smiles]
            # If it ends in "-carboxylic acid", extract the stem
            if "carboxylic acid" in ring_name:
                return ring_name.replace(" acid", "").strip()

        # (A polycyclic and a heterocycle lookup on ``sub_mol`` stood here. ``sub_mol`` is never sanitised, so
        # ``identify_polycyclic`` always raised 'RingInfo not initialized' and neither ran; had they run, they gave a
        # stem without the acid locant ('{name}carboxylic'). Removed, so they cannot come alive by accident.)
    except Exception:
        pass

    # Fallback: cannot name ring acid
    return None


def get_acid_fragment_name(mol, acid_atoms: List[int]) -> str:
    """
    Get the acid name from the acid fragment.

    For simple chain acids, determines chain length and returns systematic name.
    For recognized trivial acids, returns trivial name.

    Args:
        mol: RDKit Mol object
        acid_atoms: Atom indices of the acid fragment

    Returns:
        Acid stem name (e.g., "acetic", "propanoic", "benzoic")
    """
    # Check if acid fragment IS a ring acid (carbonyl C bonded to the ring —
    # task 9: a ring merely elsewhere in the fragment is a chain acid
    # with a ring substituent, never 'Xcarboxylic').
    if acid_is_ring_acid(mol, acid_atoms):
        ring_name = get_ring_acid_name(mol, acid_atoms)
        if ring_name:
            return ring_name

    # 2026-09-25 (pre-existing-failures plan, Task 4 continuation): the carbon
    # count below names an acyclic chain acid. It was 'imperfect but safe' only on
    # paper: for a ring acid the ring naming declined (or a chain acid carrying a
    # ring) it named a DIFFERENT acid -- 'nonanoic' for tropisetron's
    # 1H-indole-3-carboxylic acid (9 carbons). names such an acid from its
    # ring or ring-substituted chain, never by a carbon count, so return '' and
    # let the caller decline (every caller treats a falsy name as "cannot name").
    if any(mol.GetAtomWithIdx(idx).IsInRing() for idx in acid_atoms):
        return ""

    # Count carbons in acid fragment
    carbon_count = sum(
        1 for idx in acid_atoms
        if mol.GetAtomWithIdx(idx).GetSymbol() == 'C'
    )

    # Check for common trivial acids by structure
    # 1 carbon = formic (methanoic)
    # 2 carbons = acetic (ethanoic)
    if carbon_count == 1:
        return "formic"  # Trivial name preferred
    elif carbon_count == 2:
        return "acetic"  # Trivial name preferred

    # Detect C=C double and C#C triple bonds and rings in the acid fragment. A triple bond counted as
    # nothing named COC(=O)C#CC 'methyl butanoate', another molecule stopped only by the read-back, and the
    # route that names 'methyl but-2-ynoate' never ran.
    acid_atoms_set = set(acid_atoms)
    has_ring = any(mol.GetAtomWithIdx(idx).IsInRing() for idx in acid_atoms)
    cc_multiple_bond_count = 0
    has_cc_triple_bond = False
    if not has_ring:
        seen_bonds = set()
        for idx in acid_atoms:
            atom = mol.GetAtomWithIdx(idx)
            if atom.GetSymbol() != 'C':
                continue
            for bond in atom.GetBonds():
                nbr = bond.GetOtherAtom(atom)
                if (nbr.GetIdx() in acid_atoms_set
                        and nbr.GetSymbol() == 'C'
                        and bond.GetBondTypeAsDouble() in (2.0, 3.0)
                        and bond.GetIdx() not in seen_bonds):
                    seen_bonds.add(bond.GetIdx())
                    cc_multiple_bond_count += 1
                    has_cc_triple_bond = has_cc_triple_bond or bond.GetBondTypeAsDouble() == 3.0
    has_cc_multiple_bond = cc_multiple_bond_count > 0

    # Fatty acid trivial names by (carbon_count, double_bond_count).
    #
    # "Retained names as preferred IUPAC names" (the Blue Book)
    # -- "Only the following five carboxylic acids retained names and are also
    # preferred IUPAC names": formic, oxalic, acetic, benzoic, oxamic. No fatty
    # acid is among them.
    #
    # "Systematic names" (heading) states the disposal rule at
    # -- "Except for formic acid, acetic acid, oxalic acid (see
    #), and oxamic acid, systematically formed names
    # are preferred IUPAC names; the names given in are retained
    # names for use in general nomenclature."
    #
    # The Blue Book prints the (PIN) marker on the SYSTEMATIC name in every
    # fatty row it lists -- "palmitic acid hexadecanoic acid (PIN)",
    # "stearic acid octadecanoic acid (PIN)".
    #
    # This stem feeds the ester acyl word, and -- "All
    # preferred IUPAC names for esters are named by functional class
    # nomenclature" -- takes that word from the PIN acid, e.g. "ethyl acetate
    # (PIN)" (acetic IS retained) but "ethyl methyl butanedioate (PIN)" (NOT
    # succinate). So the saturated straight-chain rows C12/C14/C16/C18/C20 were
    # REMOVED (Task J2): they made the ester path emit 'ethyl palmitate' while the
    # acid path for the same chain already emitted the PIN 'hexadecanoic acid'.
    # Falling through to get_acid_stem() below yields the PIN stem.
    #
    # Task J3 removed the four remaining (unsaturated) rows -- (18,1) 'oleic',
    # (18,2) 'linoleic', (18,3) 'linolenic', (20,4) 'arachidonic' -- so the whole
    # table is gone. This stem ALSO feeds the acyl PREFIX via
    # get_acyloxy_prefix(), and "Esters cited as prefixes" ()
    # settles that position directly. Its worked examples straddle the boundary:
    # 3-(benzoyloxy)propanoic acid (PIN)
    # -- benzoic IS retained as a PIN, so 'benzoyloxy' is
    #              preferred and MUST survive;
    # 3-[(pyridine-3-carbonyl)oxy]propanoic acid (PIN)
    #             3-(nicotinoyloxy)propanoic acid
    #           -- nicotinic acid is retained for GENERAL nomenclature only
    # (list, 'nicotinic acid pyridine-3-carboxylic acid
    # (PIN)' at), and the trivial-derived acyloxy prefix is
    #              printed as the NON-preferred alternative.
    # 'oleic acid' sits in that same general-only list ('oleic acid
    # (9Z)-octadec-9-enoic acid (PIN)'), so 'oleoyloxy' is non-PIN for the same
    # reason 'nicotinoyloxy' is. Appendix 2 confirms per row -- its legend
    # reads "The symbol * designates the preferred prefix", and it
    # prints '(9Z)-octadec-9-enoyl* = oleoyl', 'hexadecanoyl* =
    # palmitoyl', 'octadecanoyl* = stearoyl'.
    #
    # J2 deferred these four rows fearing that an unsaturated acid falling
    # through would be caught by the SATURATED get_acid_stem() and become a WRONG
    # MOLECULE. Measured: it is not. The unsaturation branch immediately below
    # runs FIRST and returns the full systematic stem with double-bond locants and
    # E/Z descriptors -- '(9Z)-octadec-9-enoic', '(9Z,12Z)-octadeca-9,12-dienoic',
    # '(9Z,12Z,15Z)-octadeca-9,12,15-trienoic',
    # '(5Z,8Z,11Z,14Z)-icosa-5,8,11,14-tetraenoic' -- which are verbatim the Blue
    # Book PINs. get_acid_stem() is reached for an unsaturated acid only if that
    # branch returns falsy, which was already true for every unsaturated chain
    # outside the four deleted rows, so the rows were never the guard.
    # See internal notes

    # For unsaturated acids, extract the
    # fragment and name it via the naming pipeline to get the full systematic
    # name including double bond positions (e.g., "octadeca-9,12-dienoic").
    # This prevents unsaturated acids from being named with saturated stems.
    if has_cc_multiple_bond and not has_ring:
        acid_name = _name_acid_fragment_with_unsaturation(mol, acid_atoms)
        if acid_name:
            return acid_name
        if has_cc_triple_bond:
            return ""   # the stem below spells no triple bond: 'yne' endings, "General methodology" the Blue Book

    # Systematic for others - use centralized chain naming
    return get_acid_stem(carbon_count)


def _extract_fragment_smiles(mol, keep_atoms: set, cap_atom_idx: int,
                             cap_element: int = 8) -> Optional[str]:
    """Extract a fragment from *mol* preserving stereochemistry.

    Works by copying the whole molecule, removing all bonds that cross
    the fragment boundary, extracting the desired fragment, and capping
    the attachment point.  Because we copy the molecule rather than
    building from scratch, all E/Z and R/S stereochemistry is preserved.

    Args:
        mol: Source RDKit Mol.
        keep_atoms: Set of atom indices to keep in the fragment.
        cap_atom_idx: Atom index in *keep_atoms* to cap with a new atom.
        cap_element: Atomic number for the capping atom (8 = oxygen).

    Returns:
        SMILES of the capped fragment, or None on failure.
    """
    rw = Chem.RWMol(mol)

    # Collect bonds that cross the fragment boundary
    bonds_to_remove = []
    for bond in rw.GetBonds():
        a = bond.GetBeginAtomIdx()
        b = bond.GetEndAtomIdx()
        if (a in keep_atoms) != (b in keep_atoms):
            bonds_to_remove.append((a, b))

    # Remove crossing bonds
    for a, b in bonds_to_remove:
        rw.RemoveBond(a, b)

    # Add capping atom (e.g. -OH on carbonyl to make acid)
    cap_idx = rw.AddAtom(Chem.Atom(cap_element))
    rw.AddBond(cap_atom_idx, cap_idx, Chem.BondType.SINGLE)

    try:
        Chem.SanitizeMol(rw)
        # Get fragments with atom-index mapping so we can identify which
        # fragment contains the cap_atom_idx
        frag_atom_lists = Chem.GetMolFrags(rw.GetMol())
        frags = Chem.GetMolFrags(
            rw.GetMol(), asMols=True, sanitizeFrags=True
        )
        # Find the fragment whose atom mapping includes cap_atom_idx
        for frag_atoms, frag_mol in zip(frag_atom_lists, frags):
            if cap_atom_idx in frag_atoms:
                return Chem.MolToSmiles(frag_mol)
    except Exception:
        pass

    return None


def _name_acid_fragment_with_unsaturation(mol, acid_atoms: List[int]) -> Optional[str]:
    """Extract an unsaturated acid fragment and name it via the pipeline.

    Uses RWMol bond-removal to extract the fragment, preserving E/Z
    stereochemistry.  Caps the carbonyl carbon with -OH to form a
    carboxylic acid, then names it to get the full systematic name
    including double bond positions (e.g., "(4E)-octa-4,7-dienoic").

    Args:
        mol: RDKit Mol object (the full molecule).
        acid_atoms: Atom indices of the acid fragment (R-C(=O) without the
                    ester oxygen).

    Returns:
        Acid stem name with unsaturation info (e.g., "(4E)-octa-4,7-dienoic"),
        or None if extraction/naming fails.
    """
    acid_atoms_set = set(acid_atoms)

    # Find the carbonyl carbon: the C with a double-bond to O, and of those the one bonded to the ester oxygen (outside
    # the fragment): an acid that carries an acyloxy group holds a second C=O ('3-[(2-methylprop-2-enoyl)oxy]propanoic'),
    # and capping that one named another acid, so the fragment got no name
    carbonyl_c = None
    for idx in acid_atoms:
        atom = mol.GetAtomWithIdx(idx)
        if atom.GetSymbol() != 'C':
            continue
        if not any(bond.GetOtherAtom(atom).GetSymbol() == 'O' and bond.GetBondTypeAsDouble() == 2.0
                   and bond.GetOtherAtomIdx(idx) in acid_atoms_set for bond in atom.GetBonds()):
            continue
        if carbonyl_c is None or any(nbr.GetSymbol() == 'O' and nbr.GetIdx() not in acid_atoms_set
                                     for nbr in atom.GetNeighbors()):
            carbonyl_c = idx

    if carbonyl_c is None:
        return None

    frag_smi = _extract_fragment_smiles(mol, acid_atoms_set, carbonyl_c)
    if not frag_smi:
        return None

    # Name via the pipeline
    from ..assembly.fragment_naming import name_fragment_recursively
    full_name = name_fragment_recursively(frag_smi)
    if not full_name or full_name == "unknown":
        return None

    # Extract the acid stem: strip " acid" suffix and any leading stereo descriptors
    # e.g., "(9Z,12Z)-octadeca-9,12-dienoic acid" -> "octadeca-9,12-dienoic"
    # We keep the descriptors since get_acyloxy_prefix handles the -oic -> -oyloxy conversion
    stem = full_name.strip()
    if stem.endswith(" acid"):
        stem = stem[:-5].strip()

    # Validate: stem should end in "-oic" or "-ic" for acid conversion to work
    if stem.endswith(("oic", "ic")):
        return stem

    return None


def _name_alkyl_fragment_with_unsaturation(
    mol, alkyl_atoms: List[int], alkyl_set: set
) -> Optional[str]:
    """Extract an unsaturated alkyl fragment and name it via the pipeline.

    Uses RWMol bond-removal to extract the fragment, preserving E/Z
    stereochemistry.  Caps the attachment carbon with -OH to form an
    alcohol, names it, then converts the alcohol name to the alkyl form.

    Args:
        mol: RDKit Mol object (the full molecule).
        alkyl_atoms: Atom indices of the alkyl fragment.
        alkyl_set: Set of alkyl atom indices (for fast membership check).

    Returns:
        Alkyl name with unsaturation (e.g., "(10Z)-pentadec-10-en-1-yl"),
        or None if extraction/naming fails.
    """
    # Find the attachment carbon: the C bonded to the ester oxygen (not in alkyl set)
    attach_c = None
    for idx in alkyl_atoms:
        atom = mol.GetAtomWithIdx(idx)
        if atom.GetSymbol() != 'C':
            continue
        for nbr in atom.GetNeighbors():
            if nbr.GetSymbol() == 'O' and nbr.GetIdx() not in alkyl_set:
                attach_c = idx
                break
        if attach_c is not None:
            break

    if attach_c is None:
        return None

    frag_smi = _extract_fragment_smiles(mol, alkyl_set, attach_c)
    if not frag_smi:
        return None

    # Name via the pipeline
    from ..assembly.fragment_naming import name_fragment_recursively
    full_name = name_fragment_recursively(frag_smi)
    if not full_name or full_name == "unknown":
        return None

    # Convert alcohol name to alkyl form:
    # "pentadec-10-en-1-ol" -> "pentadec-10-en-1-yl"
    # "(10Z)-pentadec-10-en-1-ol" -> "(10Z)-pentadec-10-en-1-yl"
    name = full_name.strip()

    # Strip trailing "-ol" and replace with "-yl"
    # Handle patterns like: "propan-1-ol" -> "propyl", "pentadec-10-en-1-ol" -> "pentadec-10-en-1-yl"
    if name.endswith("-ol"):
        # e.g., "pentadec-10-en-1-ol" -> "pentadec-10-en-1-yl"
        return name[:-2] + "yl"
    elif name.endswith("ol"):
        # e.g., "methanol" -> "methyl" (via -an-ol -> -yl)
        base = name[:-2]
        if base.endswith("an"):
            return base[:-2] + "yl"
        return base + "yl"

    return None


def _ester_attachment_atom(mol, alkyl_set: set) -> Optional[int]:
    """The alkyl-fragment atom bonded to the ester chalcogen.

    `parse_ester_fragments` cuts at the ester O (or S/Se/Te), so the fragment
    has exactly one atom with a neighbour outside it. If that is not true the
    caller was handed something other than a clean alcohol component — return
    None and let the legacy path decide rather than guessing an attachment.
    """
    external = [
        idx for idx in sorted(alkyl_set)
        if any(nbr.GetIdx() not in alkyl_set
               for nbr in mol.GetAtomWithIdx(idx).GetNeighbors())
    ]
    return external[0] if len(external) == 1 else None


def _alkyl_name_via_substituent_primitive(mol, alkyl_set: set) -> Optional[str]:
    """Name the alcohol component with the centralized substituent primitive.

    Returns the raw organyl word (`2-methylpropyl`, `cyclohexyl`,
    `(2S)-butan-2-yl`) or None when the primitive declines — including when it
    declines a ring-bearing fragment, which it does deliberately rather than
    anchoring a free valence it cannot place (see the ring_fragment_declined_by_ring_engine guard in
    assembly/substituent_naming.py).
    """
    attach = _ester_attachment_atom(mol, alkyl_set)
    if attach is None:
        return None
    try:
        from ..assembly.substituent_naming import name_substituent_fragment
        parent = sorted(set(range(mol.GetNumAtoms())) - alkyl_set)
        word = name_substituent_fragment(
            mol, sorted(alkyl_set), attach, parent
        ) or None
        if word:
            return word
    except Exception:
        # The primitive is a large recursive surface; a failure here must
        # degrade to the legacy word, never break ester naming outright.
        word = None

    # breadth: name_substituent_fragment DECLINES a ring-bearing alcohol
    # component (its ring_fragment_declined_by_ring_engine guard). The legacy count path below then LINEARISES
    # the ring -- `CC(=O)O[C@H]1CCCCC[C@@H]1O` came out `(1S,2S)-heptyl acetate`
    # (cycloheptane counted as 7 chain carbons, the -OH silently dropped): a
    # WRONG molecule that suppresses into a silent abstention. The
    # recursive substituent namer (C4 keystone) names a decorated ring correctly
    # (`(1S,2S)-2-hydroxycycloheptyl`). Fail-closed: this only runs after the old
    # primitive already declined, so it can convert a currently-abstaining ester
    # or stay declined -- it can never regress a name the old path emitted.
    # The same holds for an alcohol component that carries a heteroatom group the
    # primitive declines ('2-(nitrooxy)ethyl': the capped name '(nitrooxy)ethane'
    # has no locant to carry over): the recursive namer numbers it from
    # the free valence.
    if any(mol.GetAtomWithIdx(i).IsInRing()
           or mol.GetAtomWithIdx(i).GetSymbol() not in ('C', 'H') for i in alkyl_set):
        try:
            from ..assembly.substituent_enumerator import name_substituent
            ring_word = name_substituent(mol, sorted(alkyl_set), attach)
            if ring_word and ring_word != "substituent":
                return ring_word
        except Exception:
            return None
    return None


def _is_phenyl_on_unbranched_chain(mol, alkyl_set, ring) -> bool:
    """True when ``alkyl_set`` is exactly the ring ``ring`` plus an unbranched,
    acyclic, all-carbon chain (possibly empty) that joins the ring to the ester
    oxygen, and the ring carries nothing else.

    The shape the count-based ester alkyl words ('phenyl', 'benzyl',
    '2-phenylethyl', 'n-phenylalkyl') describe; checked from the graph.
    """
    ring_set = set(ring)
    chain = set(alkyl_set) - ring_set
    for idx in chain:
        atom = mol.GetAtomWithIdx(idx)
        if atom.GetSymbol() != 'C' or atom.IsInRing():
            return False
        if sum(1 for nb in atom.GetNeighbors() if nb.GetIdx() in alkyl_set) > 2:
            return False
    # every fragment neighbour of a ring atom is a ring atom, or the single
    # chain atom that carries the ring
    exo = [nb.GetIdx() for r in ring_set
           for nb in mol.GetAtomWithIdx(r).GetNeighbors()
           if nb.GetIdx() in alkyl_set and nb.GetIdx() not in ring_set]
    if chain:
        if len(exo) != 1:
            return False
    elif exo:
        return False
    return True


def get_alkyl_fragment_name(mol, alkyl_atoms: List[int]) -> str:
    """
    Get the alkyl name from the alkyl fragment.

    For simple chains, returns methyl, ethyl, propyl, etc.
    When the alkyl fragment contains a ring, tries to name it properly
    (e.g., "phenyl" for benzene, "cyclohexyl" for cyclohexane).

    Args:
        mol: RDKit Mol object
        alkyl_atoms: Atom indices of the alkyl fragment

    Returns:
        Alkyl name (e.g., "methyl", "ethyl", "phenyl")
    """
    alkyl_set = set(alkyl_atoms)

    # Check if alkyl fragment contains a ring
    has_ring = any(mol.GetAtomWithIdx(idx).IsInRing() for idx in alkyl_atoms)

    # task 9: the ring-branch shortcuts below ('benzyl',
    # 'n-phenylalkyl') and the carbon-count tail name SATURATED carriers
    # only — an unsaturated non-ring carbon makes every count-based form
    # describe a DIFFERENT molecule ((2E)-prop-2-enyl emitted as 'propyl',
    # canary rt75_0430 RT True->False once the ester path was unlocked).
    # Refuse and let name_ester defer to the general pipeline.
    _has_nonring_unsat = False
    for idx in alkyl_atoms:
        atom = mol.GetAtomWithIdx(idx)
        if atom.GetSymbol() != 'C' or atom.IsInRing():
            continue
        for bond in atom.GetBonds():
            nbr = bond.GetOtherAtom(atom)
            if (nbr.GetIdx() in alkyl_set
                    and not bond.GetIsAromatic()
                    and bond.GetBondTypeAsDouble() != 1.0):
                _has_nonring_unsat = True
                break
        if _has_nonring_unsat:
            break
    if has_ring and _has_nonring_unsat:
        return ""

    # --- a phase: delegate to the centralized substituent primitive -----
    # Everything below this point derives the organyl word from a CARBON COUNT
    # plus a branch check that only looks at the attachment carbon. Branching
    # anywhere else is silently lost, so CC(=O)OCC(C)C (isobutyl) came out
    # 'butyl' and CC(=O)OC1CCCCC1 came out 'hexyl' — different molecules, saved
    # only by suppressing them into an abstention.
    #
    # name_substituent_fragment is the project's documented "centralized entry
    # point for all substituent naming" and handles branching, rings,
    # unsaturation, attachment position and stereo. Measured over 20 acetate
    # esters: 12 words identical, 8 different, and in all 8 the count-based
    # word was the WRONG MOLECULE while the primitive's was right.
    #
    # The legacy path stays as the fallback for fragments the primitive
    # declines, so nothing it already named correctly can regress.
    _primitive = _alkyl_name_via_substituent_primitive(mol, alkyl_set)
    if _primitive:
        return _primitive

    if has_ring:
        # Try to name the ring-containing alkyl fragment
        # Common case: phenyl (benzene ring)
        ring_info = mol.GetRingInfo()
        for ring in ring_info.AtomRings():
            ring_in_fragment = all(r in alkyl_set for r in ring)
            if not ring_in_fragment:
                continue
            # The count-based forms below ('benzyl', 'n-phenylalkyl') describe ONE
            # undecorated phenyl at the end of an unbranched acyclic chain. Any
            # other shape made them name a different molecule -- '12-phenyldodecyl'
            # for a 2-hydroxy-3,6-diphenylcyclohexyl group (canary call 354): the
            # second phenyl and the cyclohexane were counted as 'chain' carbons.
            if not _is_phenyl_on_unbranched_chain(mol, alkyl_set, ring):
                continue
            if len(ring) == 6:
                all_aromatic = all(mol.GetAtomWithIdx(r).GetIsAromatic() for r in ring)
                all_carbon = all(mol.GetAtomWithIdx(r).GetSymbol() == 'C' for r in ring)
                if all_aromatic and all_carbon:
                    # Count chain carbons outside the ring
                    chain_carbons = sum(
                        1 for idx in alkyl_atoms
                        if mol.GetAtomWithIdx(idx).GetSymbol() == 'C' and idx not in set(ring)
                    )
                    if chain_carbons == 0:
                        return "phenyl"
                    # e.g., benzyl = phenyl + CH2
                    if chain_carbons == 1:
                        from ..assembly.prefix_derivation import retained_benzyl
                        if not retained_benzyl(mol, 'phenyl', [
                                idx for idx in alkyl_atoms
                                if mol.GetAtomWithIdx(idx).GetSymbol() == 'C' and idx not in set(ring)]):
                            return "(phenylmethyl)"     # 'benzyl' numbers no position of its methylene
                        return "benzyl"
                    if chain_carbons == 2:
                        return "2-phenylethyl"
                    # For longer chains: name as n-phenylalkyl
                    try:
                        chain_name = _chain_alkyl_name(chain_carbons)
                        return f"{chain_carbons}-phenyl{chain_name}"
                    except ValueError:
                        pass

        # (the Blue Book) / a ring is named as a ring. The
        # carbon count below names an ACYCLIC chain, so for a ring fragment the
        # primitive and the phenyl forms above declined it gives a different
        # molecule ('octyl acetate' for 1-methylbicyclo[2.2.1]heptan-2-yl
        # acetate, 'decyl acetate' for bornyl acetate). Decline: name_ester
        # defers to the general pipeline.
        return ""

    # Simple alkyl chain (no ring)
    carbon_atoms = [
        idx for idx in alkyl_atoms
        if mol.GetAtomWithIdx(idx).GetSymbol() == 'C'
    ]
    carbon_count = len(carbon_atoms)

    if carbon_count == 0:
        return ""

    # Detect C=C double bonds in the alkyl fragment
    has_cc_double_bond = False
    seen_bonds = set()
    for idx in alkyl_atoms:
        atom = mol.GetAtomWithIdx(idx)
        if atom.GetSymbol() != 'C':
            continue
        for bond in atom.GetBonds():
            nbr = bond.GetOtherAtom(atom)
            if (nbr.GetIdx() in alkyl_set
                    and nbr.GetSymbol() == 'C'
                    and bond.GetBondTypeAsDouble() == 2.0
                    and bond.GetIdx() not in seen_bonds):
                seen_bonds.add(bond.GetIdx())
                has_cc_double_bond = True

    # For unsaturated alkyl chains, extract the fragment and name it via the
    # pipeline to get the full name including double bond positions, then
    # convert the alcohol name to the alkyl form.
    if has_cc_double_bond and not has_ring:
        alkyl_name = _name_alkyl_fragment_with_unsaturation(mol, alkyl_atoms, alkyl_set)
        if alkyl_name:
            return alkyl_name

    # A count word ('pentyl', 'propan-2-yl') spells a SATURATED carbon chain
    # (method (1), the Blue Book: recommended "primarily for saturated acyclic
    # ... hydrocarbon substituent groups"). When the primitive and the unsaturated namer
    # declined an alcohol component made of carbon and nitrogen only, with an alkene, an
    # alkyne or a nitrile in it, counting its carbons names a different molecule ('pentyl'
    # for C=C(C)C(C#N)): name_ester defers. A fragment that carries other elements (the
    # phosphate and ester arms of a glycerolipid) is left to its callers, which cite them.
    if (all(mol.GetAtomWithIdx(i).GetSymbol() in ('C', 'N') for i in alkyl_atoms)
            and not _skeleton_is_saturated(mol, carbon_atoms)):
        return ""

    # Detect branching: find the attachment point (C bonded to ester O)
    # and check if it's a branching carbon
    if carbon_count >= 3:
        for idx in carbon_atoms:
            atom = mol.GetAtomWithIdx(idx)
            # Find carbon bonded to ester oxygen (not in alkyl set)
            bonded_to_o = any(
                nbr.GetSymbol() == 'O' and nbr.GetIdx() not in alkyl_set
                for nbr in atom.GetNeighbors()
            )
            if bonded_to_o:
                # Count carbon neighbors (branches)
                c_nbrs = sum(
                    1 for nbr in atom.GetNeighbors()
                    if nbr.GetSymbol() == 'C' and nbr.GetIdx() in alkyl_set
                )
                if c_nbrs >= 2:
                    # Branched at attachment point
                    if carbon_count == 3 and c_nbrs == 2:
                        return "propan-2-yl"
                    elif carbon_count == 4 and c_nbrs == 3:
                        return "2-methylpropan-2-yl"
                    elif carbon_count == 4 and c_nbrs == 2:
                        return "butan-2-yl"
                break

    try:
        return _chain_alkyl_name(carbon_count)
    except ValueError:
        # Fallback for edge cases
        return f"{carbon_count}C-yl"


def _skeleton_is_saturated(mol, carbon_atoms: List[int]) -> bool:
    """True when every carbon of ``carbon_atoms`` is neutral and single-bonded to everything
    around it (no alkene, alkyne, carbonyl or nitrile carbon in the skeleton)."""
    for idx in carbon_atoms:
        atom = mol.GetAtomWithIdx(idx)
        if (atom.GetFormalCharge() != 0 or atom.GetNumRadicalElectrons() != 0
                or any(b.GetBondType() != Chem.BondType.SINGLE for b in atom.GetBonds())):
            return False
    return True


def is_lactone(mol, ester_match: tuple) -> bool:
    """
    Check if the ester is a lactone (cyclic ester).

    Lactones have the carbonyl carbon and an alkyl carbon in the same ring.
    """
    carbonyl_c = ester_match[0]

    # Get ester oxygen and find alkyl carbon
    ester_o = ester_match[2] if len(ester_match) > 2 else None
    if ester_o is None:
        # Find ester oxygen manually
        carbonyl_atom = mol.GetAtomWithIdx(carbonyl_c)
        for neighbor in carbonyl_atom.GetNeighbors():
            if neighbor.GetSymbol() == 'O':
                bond = mol.GetBondBetweenAtoms(carbonyl_c, neighbor.GetIdx())
                if bond.GetBondType() == Chem.BondType.SINGLE:
                    ester_o = neighbor.GetIdx()
                    break

    if ester_o is None:
        return False

    ester_o_atom = mol.GetAtomWithIdx(ester_o)
    alkyl_c = None
    for neighbor in ester_o_atom.GetNeighbors():
        if neighbor.GetIdx() != carbonyl_c:
            alkyl_c = neighbor.GetIdx()
            break

    if alkyl_c is None:
        return False

    # Check if carbonyl_c and alkyl_c are in the same ring
    ring_info = mol.GetRingInfo()
    return any(carbonyl_c in ring and alkyl_c in ring for ring in ring_info.AtomRings())


def _find_acid_principal_chain(mol, acid_atoms: List[int], carbonyl_c: Optional[int] = None) -> Optional[List[int]]:
    """Find the principal (longest) carbon chain in the acid fragment.

    Starts from the carbonyl carbon and finds the longest path through
    carbon atoms in the acid fragment. This correctly identifies the acid
    chain length even when the acid fragment is branched.

    Args:
        mol: RDKit Mol object.
        acid_atoms: Atom indices of the acid fragment.
        carbonyl_c: The carbonyl carbon the chain starts at (the ester's own). Left out, the first carbonyl carbon
            of ``acid_atoms`` in atom order is taken, which is a second carbonyl of the acid side (another ester, an
            amide) when it has the lower index: the chain then runs from the other end and its locants are those of
            the other group.

    Returns:
        List of atom indices forming the principal chain (carbonyl C first),
        or None if carbonyl carbon cannot be found.
    """
    acid_set = set(acid_atoms)

    # Find the carbonyl carbon (C with =O bond in acid set)
    anchor = carbonyl_c
    carbonyl_c = None
    for idx in acid_atoms:
        atom = mol.GetAtomWithIdx(idx)
        if atom.GetSymbol() != 'C' or (anchor is not None and idx != anchor):
            continue
        for bond in atom.GetBonds():
            nbr = bond.GetOtherAtom(atom)
            if (nbr.GetSymbol() == 'O'
                    and bond.GetBondTypeAsDouble() == 2.0
                    and nbr.GetIdx() in acid_set):
                carbonyl_c = idx
                break
        if carbonyl_c is not None:
            break

    if carbonyl_c is None:
        return None

    # BFS/DFS to find the longest carbon chain from carbonyl_c.
    # task 9: a parent CHAIN never runs through ring atoms — rings
    # attach as substituents (the walk previously absorbed a cyclohexyl
    # into the "chain", mis-counting the acid length).
    acid_carbons = {idx for idx in acid_atoms
                    if mol.GetAtomWithIdx(idx).GetSymbol() == 'C'
                    and not mol.GetAtomWithIdx(idx).IsInRing()}
    if carbonyl_c not in acid_carbons:
        return None

    best_path = [carbonyl_c]
    queue = deque([(carbonyl_c, [carbonyl_c])])
    while queue:
        curr, path = queue.popleft()
        atom = mol.GetAtomWithIdx(curr)
        extended = False
        for nbr in atom.GetNeighbors():
            nidx = nbr.GetIdx()
            if (nidx in acid_carbons
                    and nidx not in set(path)
                    and nbr.GetSymbol() == 'C'):
                queue.append((nidx, path + [nidx]))
                extended = True
        if not extended and len(path) > len(best_path):
            best_path = path

    # 'Maximum number of substituents cited as prefixes' (the Blue Book): of two
    # chains of this length the one with the ring branches counted as prefixes is the parent;
    # the first path of the walk above is the input's atom order, not the rule.
    from ..perception.chains import p45_acid_chain
    senior = p45_acid_chain(mol, acid_atoms, carbonyl_c)
    if senior and len(senior) == len(best_path):
        return senior
    return best_path


def _unnumbered_side_chain_atoms(mol, acid_atoms, carbonyl_c: int) -> List[int]:
    """The atoms of the acyclic side chain of the amino acid ``acid_atoms`` that its retained name does
    not number: the branches of the side chain other than its one longest chain. The retained name
    numbers the chain of the systematic name (2-amino-3-methylbutanoic acid for valine: 1 to 4, and the
    methyl of C-3 is a substituent of it), so of the two methyls of valine, or of leucine's C-4, and of
    isoleucine's C-3 methyl, no more than the one on the chain has a number. Where branches tie for the
    chain every one of them counts: a label on two tied branches has no numbering in the retained name.
    A side chain with a ring has none (its ring is numbered as the ring), and neither has a bare one.

    under 'Location of nuclides on positions not normally denoted by locants'
    (the Blue Book): "When the nuclide is located at a position in a retained name that is not
    numbered a systematic name that identifies separately the relevant atom is used for the IUPAC
    preferred name." """
    acid = set(acid_atoms)
    carbonyl = mol.GetAtomWithIdx(carbonyl_c)
    alphas = [n for n in carbonyl.GetNeighbors() if n.GetSymbol() == 'C' and n.GetIdx() in acid]
    if len(alphas) != 1:
        return []
    alpha = alphas[0].GetIdx()
    root = [n.GetIdx() for n in alphas[0].GetNeighbors()
            if n.GetIdx() in acid and n.GetIdx() != carbonyl_c and n.GetSymbol() == 'C']
    if not root:
        return []
    children: Dict[int, List[int]] = {}
    seen = {alpha, carbonyl_c}
    stack = list(root)
    parent = {r: alpha for r in root}
    while stack:
        a = stack.pop()
        if a in seen:
            return []                       # a ring (or a second path): numbered as a ring
        seen.add(a)
        atom = mol.GetAtomWithIdx(a)
        if atom.GetSymbol() != 'C':
            return []
        kids = [n.GetIdx() for n in atom.GetNeighbors()
                if n.GetIdx() in acid and n.GetIdx() != parent[a]]
        children[a] = kids
        for k in kids:
            parent[k] = a
            stack.append(k)
    height: Dict[int, int] = {}

    def h(a: int) -> int:
        if a not in height:
            height[a] = 1 + max((h(k) for k in children[a]), default=0)
        return height[a]

    unnumbered: List[int] = []

    def collect(a: int) -> None:
        unnumbered.append(a)
        for k in children[a]:
            collect(k)

    for a, kids in children.items():
        if len(kids) < 2:
            continue
        tallest = max(h(k) for k in kids)
        chain = [k for k in kids if h(k) == tallest]
        for k in kids:
            if k not in chain or len(chain) > 1:
                collect(k)
    return sorted(set(unnumbered))


def _name_amino_acid_ester(
    mol, acid_atoms: List[int], alkyl_atoms: List[int], ester_match: tuple,
) -> Optional[str]:
    """(the Blue Book): name an amino-acid ester with the retained
    '-ate' stem, e.g. 'methyl L-alaninate' (the Blue Book).

    Scope (accuracy-safe subset): the single-alpha-stereocentre monocarboxylic
    standard amino acids + glycine (``AMINO_ACID_ATE_STEMS``). Returns None
    (falls through to the pre-existing systematic ester name -- no
    regression) for:
      - diacid AAs (aspartic/glutamic -- need positional ester locants like
        '1-methyl L-aspartate', the Blue Book),
      - 2-stereocentre AAs (threonine/isoleucine -- allo descriptor
        entanglement),
      - anything whose acid fragment does not reconstruct to a bare retained
        amino acid.

    Descriptor policy: the ester stem uses an EXPLICIT L-/D- descriptor (BB
    54601 shows 'methyl L-alaninate', unlike the bare AA which suppresses
    implicit L). Glycine (achiral) gets no descriptor.
    """
    # The naming of amino_acids.systematic_amino_acid_name: the systematic ester path names it.
    from .amino_acids import retained_amino_acid_names_off, systematic_amino_acid_name
    if retained_amino_acid_names_off():
        return None
    carbonyl_c = ester_match[0]

    # Reconstruct the acid fragment as a standalone carboxylic acid molecule
    # (restore -OH on the carbonyl carbon) using the existing RWMol fragment
    # helper -- preserves stereo, no hand-rolled SMILES surgery.
    frag_smi = _extract_fragment_smiles(mol, set(acid_atoms), carbonyl_c, cap_element=8)
    if not frag_smi:
        return None

    acid_mol = Chem.MolFromSmiles(frag_smi)
    if acid_mol is None:
        return None

    from ..perception.stereo import assign_stereochemistry
    assign_stereochemistry(acid_mol)

    # Stereo-free canonical match against the retained amino-acid tables.
    try:
        nostereo_smi = Chem.MolToSmiles(acid_mol, isomericSmiles=False, canonical=True)
    except Exception:
        return None

    from ..data.amino_acids import get_amino_acid_ate_stem, get_amino_acid_name
    aa_name = get_amino_acid_name(nostereo_smi, mol=acid_mol, with_descriptor=False)
    if aa_name is None:
        return None  # acid fragment is not a bare retained amino acid

    ate_stem = get_amino_acid_ate_stem(aa_name)
    if ate_stem is None:
        return None  # out of scope (diacid / 2-stereocentre / non-standard AA)

    # a nuclide on a position of the side chain that 'valinate' ('leucinate', ...) does not
    # number takes the systematic ester name, '(2S)-2-amino-3-(2H3)methylbutanoate' (the scope is entered
    # by the isotope decorator only after the retained spelling could not carry the labels).
    from ..assembly.locant_omission import label_on_unnumbered_position, unnumbered_label_scope_active
    if (unnumbered_label_scope_active()
            and label_on_unnumbered_position(mol, _unnumbered_side_chain_atoms(mol, acid_atoms, carbonyl_c))):
        return None

    # a phase (stereo honesty, mirrors L3-2e + the amino_acids.py
    # standalone-AA fix): `_get_stereo_prefix` falls back to "" both for TRUE
    # achirality (glycine) and for a genuine alpha-carbon stereocentre the
    # INPUT never defines (no wedge/parity). Emitting the bare '-ate' stem in
    # that case (e.g. 'methyl alaninate') is NOT the achiral-glycine case this
    # docstring's "" carve-out describes -- it silently asserts the implicit-L
    # convention on a structure that does not define it (`##
    # The stereodescriptors 'D' and 'L'`, the Blue Book: "The
    # stereodescriptor 'xi' ... indicates unknown configuration"). DECLINE
    # (return None) so the caller falls through to the ordinary systematic
    # ester path -- no regression, see `name_ester`'s docstring at.
    from .peptides import _alpha_stereo_undefined, _get_stereo_prefix
    if _alpha_stereo_undefined(acid_mol, aa_name):
        return None
    # Explicit alpha-carbon descriptor. Reuses the peptide stereo-prefix logic
    # (already returns "L-"/"D-"/"" -- "" only for achiral glycine) -- no new
    # CIP code.
    descriptor = _get_stereo_prefix(acid_mol, aa_name)

    r_prime = get_alkyl_fragment_name(mol, alkyl_atoms)
    if not r_prime:
        return None

    # (the Blue Book): 'methyl L-alaninate' is no PIN; the systematic ester name of the molecule
    # ('methyl (2S)-2-aminopropanoate') is offered first,.
    return systematic_amino_acid_name(mol) or f"{r_prime} {descriptor}{ate_stem}"


def _labels_polyacid_monoester(fn):
    """Branch review fixes: a producer that names ONE ester group as the
    functional-class ester (``ester_match``) labels its name below the PIN when
    another ester group shares that ester's acid parent (the molecule is an ester of
    one polyacid, ``record_polyacid_monoester_non_pin``). Structural,
    from the ester's own carbonyl carbon; the name is unchanged."""
    import functools

    @functools.wraps(fn)
    def _wrapped(mol, ester_match, *args, **kwargs):
        name = fn(mol, ester_match, *args, **kwargs)
        if name:
            record_polyacid_monoester_non_pin(mol, ester_match[0], name)
            if len(ester_match) >= 4:
                record_polyol_mixed_anion_non_pin(mol, ester_match[3], ester_match[2], name)
        return name
    return _wrapped


def _alcohol_part_has_another_ester(mol, alkyl_c: int, ester_o: int) -> bool:
    """Does the alcohol component (the subgraph at ``alkyl_c`` not crossing
    ``ester_o``) carry another ester oxygen -- an O between one of its carbons and an
    acyl carbon (C=O / C=S) or an inorganic acid centre (N=O, N+(=O)O-, S(=O)(=O),
    P=O)? Then the molecule is a polyester of one 'alcoholic' component."""
    seen, stack = {ester_o}, [alkyl_c]
    comp = set()
    while stack:
        x = stack.pop()
        if x in seen:
            continue
        seen.add(x)
        comp.add(x)
        stack.extend(n.GetIdx() for n in mol.GetAtomWithIdx(x).GetNeighbors())
    for idx in comp:
        o = mol.GetAtomWithIdx(idx)
        if o.GetSymbol() != 'O' or o.GetDegree() != 2 or o.GetFormalCharge():
            continue
        if o.IsInRing():
            # a ring oxygen is an ester bond of a ring of the alcohol component (a lactone such as a pyranone or
            # a benzopyranone, a cyclic phosphate or sulfate ester): it belongs to that ring system, not another
            # ester cited as an acyloxy prefix
            # ("When anions are different, two methods are used", the Blue Book)
            continue
        nbrs = list(o.GetNeighbors())
        if not any(n.GetSymbol() == 'C' and not _is_acid_centre(mol, n) for n in nbrs):
            continue
        acids = [n.GetIdx() for n in nbrs if _is_acid_centre(mol, n)]
        # the other ester's alcohol carbon is on this component, not reached through its own acyl group (the
        # tert-butyl of a Boc group on the component is the alcohol of the carbamate, not of this polyol)
        if acids and o.GetIdx() in _fragment_atoms(mol, alkyl_c, {frozenset((acids[0], o.GetIdx()))}, {ester_o}):
            return True
    return False


def _is_acid_centre(mol, atom) -> bool:
    sym = atom.GetSymbol()
    dbl = [b.GetOtherAtom(atom).GetSymbol() for b in atom.GetBonds()
           if b.GetBondTypeAsDouble() == 2.0]
    if sym == 'C':
        return any(s in ('O', 'S') for s in dbl)
    if sym == 'N':
        return 'O' in dbl
    if sym == 'S':
        return dbl.count('O') >= 2
    if sym == 'P':
        return 'O' in dbl
    return False


def record_polyol_mixed_anion_non_pin(mol, alkyl_c: int, ester_o: int,
                                      name: Optional[str]) -> None:
    """Label ``name`` below the PIN when it is method (2) of
    (the Blue Book): an ester whose alcohol component carries another ester
    of a different anion, the other ester cited as a prefix ('(acetyloxy)methyl
    formate', '2-(nitrosooxy)ethyl acetate'). "Method (1) generates preferred IUPAC
    names but names formed by using method (2) are acceptable in general
    nomenclature" ('(1) methylene acetate formate (PIN) (2) (formyloxy)methyl
    acetate'); esters of noncarbon acids are named "in the same way"
    . The method (1) names are not read by OPSIN 2.9.0, so they
    are not built; the method (2) name ships below the PIN, unchanged."""
    if not name or alkyl_c is None or ester_o is None:
        return
    try:
        if _alcohol_part_has_another_ester(mol, alkyl_c, ester_o) and polyol_is_one_multivalent_group(
                mol, alkyl_c, ester_o):
            from ..metrics.provenance import record_non_pin_label
            record_non_pin_label(name)
    except Exception:  # a label record must never break naming
        pass


def _ester_bond_atoms(mol, o) -> Optional[tuple]:
    """(acid centre, alkyl carbon) of the ester oxygen ``o`` (an O between an acid centre, ``_is_acid_centre``, and a carbon
    that is none), else None; a ring oxygen (a lactone, a cyclic phosphate) is none."""
    atom = mol.GetAtomWithIdx(o)
    if atom.GetSymbol() != 'O' or atom.GetDegree() != 2 or atom.GetFormalCharge() or atom.IsInRing():
        return None
    nbrs = list(atom.GetNeighbors())
    acid = [n.GetIdx() for n in nbrs if _is_acid_centre(mol, n)]
    alkyl = [n.GetIdx() for n in nbrs if n.GetSymbol() == 'C' and not _is_acid_centre(mol, n)]
    return (acid[0], alkyl[0]) if len(acid) == 1 and len(alkyl) == 1 else None


def _fragment_atoms(mol, start: int, cut: set, barred=frozenset()) -> set:
    """The atoms of the piece of ``mol`` at ``start`` when the bonds ``cut`` (frozensets of two atoms) are cut and the
    atoms ``barred`` are not entered."""
    seen, stack = set(), [start]
    while stack:
        a = stack.pop()
        if a in seen or a in barred:
            continue
        seen.add(a)
        stack.extend(n.GetIdx() for n in mol.GetAtomWithIdx(a).GetNeighbors() if frozenset((a, n.GetIdx())) not in cut)
    return seen


def alcohol_fragment_has_ester_of_another_anion(mol, alkyl_c: int, ester_o: int, named_o=frozenset()) -> bool:
    """Does the alcoholic component of the ester at ``ester_o`` carry another ester oxygen of another anion?

    The molecule is cut at every ester bond (acid centre-O); the alcohol component is the piece at ``alkyl_c``, so the
    acid side of another ester, which a chain of amide links can reach, is no part of it ('methyl' of a far methyl ester is
    another alcohol). Another ester oxygen of that piece is the ester of one polyhydroxylic component (
    "Polyesters formed from a single 'alcoholic' component"); it is of another anion when its acid piece is not that of
    this ester (the same piece when both groups are of one polyacid, the same signature when the acids are alike).
    ``named_o``: the ester oxygens a name built from several ester bonds at once names as ester groups ('ethane-1,2-diyl
    diacetate'), no ester cited as a prefix. Identical anions are not asked here: a name that cites one ester of a
    polyol of identical anions as a prefix is the PIN of where no multivalent organyl group of the polyol
    exists ('2-[2-(acetyloxy)ethyl]phenyl acetate (PIN)'), which this cannot tell from."""
    own = _ester_bond_atoms(mol, ester_o)
    if own is None:
        return False
    esters = {o.GetIdx(): _ester_bond_atoms(mol, o.GetIdx()) for o in mol.GetAtoms() if o.GetSymbol() == 'O'}
    esters = {o: b for o, b in esters.items() if b is not None}
    cut = {frozenset((o, acid)) for o, (acid, _alkyl) in esters.items()}
    alcohol = _fragment_atoms(mol, alkyl_c, cut, barred={ester_o})

    def acid_piece(o):
        return _fragment_atoms(mol, esters[o][0], cut)

    def signature(piece):
        return Chem.MolFragmentToSmiles(mol, atomsToUse=sorted(piece), canonical=True)

    own_piece = acid_piece(ester_o)
    for o, (acid, alkyl) in esters.items():
        if o == ester_o or o in named_o or alkyl not in alcohol:
            continue
        other_piece = acid_piece(o)
        if acid in own_piece or signature(other_piece) == signature(own_piece):
            continue
        return True
    return False


def polyol_is_one_multivalent_group(mol, alkyl_c: int, ester_o: int) -> bool:
    """Is the alcoholic component of the ester at ``ester_o`` one multivalent organyl group, so that methods (1) and (2) of
    are the rules of its esters?

    "Polyesters formed from a single 'alcoholic' component" (the Blue Book): "Esters derived from a
    single 'polyhydroxylic' component are named by placing the name of the 'polyhydroxylic' component denoted by a
    multivalent organyl group (alkyl, aryl, etc.) in front of the name(s) of the acid component", and method (2) of
    is that rule's general-nomenclature name ('4-(acetyloxy)phenyl dichloroacetate' for the PIN
    '1,4-phenylene acetate dichloroacetate'). "Polyesters that cannot be named by functional class multiplicative
    nomenclature as described above, are named by using substitutive nomenclature", whose names
    cite the other ester as an acyloxy prefix and are the PINs ('2-{2-[(acetyloxy)methyl]phenyl}ethyl acetate (PIN)',
    ): a polyol of unequal arms, or of an ester on a ring and one on its side chain, is no multivalent organyl group.

    The molecule is cut at every ester bond; the polyol is the piece at ``alkyl_c``, and the question is that of the
    spelling check of the polyester (``validation.spelling.checks_polyol_ester.polyol_group_kind``): the carbons that carry
    its ester oxygens lie on one parent (``"single"``), or are the arms of one multiplicative organyl group
    (``"linked"``). True when that cannot be told (the label below the PIN is the safe answer)."""
    try:
        from ..validation.spelling.checks_polyol_ester import polyol_group_kind
        bonds = {o.GetIdx(): _ester_bond_atoms(mol, o.GetIdx()) for o in mol.GetAtoms() if o.GetSymbol() == 'O'}
        bonds = {o: b for o, b in bonds.items() if b is not None}
        if ester_o not in bonds:
            return True
        cut = {frozenset((o, acid)) for o, (acid, _alkyl) in bonds.items()}
        polyol = _fragment_atoms(mol, alkyl_c, cut)
        own = [o for o, (_acid, alkyl) in bonds.items() if alkyl in polyol]
        if len(own) < 2:
            return True
        rw = Chem.RWMol(mol)
        for o, (acid, _alkyl) in bonds.items():
            rw.RemoveBond(o, acid)
        anions = {Chem.MolFragmentToSmiles(rw, atomsToUse=sorted(_fragment_atoms(mol, bonds[o][0], cut)),
                                           isomericSmiles=True) for o in own}
        carbons = [bonds[o][1] for o in own]
        return polyol_group_kind(mol, rw, polyol, carbons, own, len(anions) == 1) != "other"
    except Exception:  # noqa: BLE001 -- the question must never break naming
        return True


def record_split_polyol_mixed_anion_non_pin(mol, alkyl_c: int, ester_o: int, name: Optional[str],
                                            named_o=frozenset()) -> None:
    """``record_polyol_mixed_anion_non_pin`` for a name the decomposition builds from the split of the ester bond at
    ``ester_o``: the same label (method (2) of the Blue Book "When anions are different, two methods
    are used"; 'method (1) generates preferred IUPAC names but names formed by using method (2) are acceptable in general
    nomenclature'), asked by ``alcohol_fragment_has_ester_of_another_anion``: the split of a molecule of many parts finds
    the other ester far from the alcohol component, and the polyol of identical anions keeps its label."""
    if not name or alkyl_c is None or ester_o is None:
        return
    try:
        if alcohol_fragment_has_ester_of_another_anion(mol, alkyl_c, ester_o, named_o) and (
                polyol_is_one_multivalent_group(mol, alkyl_c, ester_o)):
            from ..metrics.provenance import record_non_pin_label
            record_non_pin_label(name)
    except Exception:  # a label record must never break naming
        pass


@_labels_polyacid_monoester
def name_ester(mol, ester_match: tuple) -> Optional[str]:
    """
    Generate IUPAC name for an ester.

    Format: "alkyl alkanoate" (e.g., "methyl acetate", "ethyl propanoate")

    For ring-containing acid portions (e.g., methyl benzoate), the ring acid
    naming is used to produce correct names like "methyl benzoate" instead of
    incorrectly linearizing ring atoms ("methyl heptanoate").

    Args:
        mol: RDKit Mol object
        ester_match: Tuple from ester SMARTS match

    Returns:
        Ester name string, or None if cannot be named (e.g., lactone, complex ring)
    """
    # Check for lactone (cyclic ester) - handle differently
    if is_lactone(mol, ester_match):
        # Lactones need special handling - defer to later implementation
        return None  # Signal to use different naming path

    # An anhydride is no ester: its 'alkyl' carbon is itself an acyl carbon (class 7 anhydrides rank above class 9
    # esters, SENIORITY ORDER FOR CLASSES, Table 4.1), and the alcohol component counted by carbons names it
    # without its =O ('hexyl acetate' for the acetic anhydride of ethyl hydrogen succinate)
    if len(ester_match) > 3 and _is_acyl_carbon(mol, ester_match[3]):
        return None

    # Parse into fragments
    acid_atoms, alkyl_atoms = parse_ester_fragments(mol, ester_match)

    if not acid_atoms or not alkyl_atoms:
        return None  # Cannot determine fragments

    # W8 P3 (the Blue Book): amino-acid esters use the
    # retained '-ate' stem (e.g. 'methyl L-alaninate') for the in-scope
    # single-alpha-stereocentre monocarboxylic standard AAs + glycine. Tried
    # BEFORE the normal alkanoate/ring-acid path; declines (returns None,
    # falls through with no regression) for anything out of scope (diacid
    # AAs, 2-stereocentre AAs, non-standard AAs, non-AA esters).
    aa_ester_name = _name_amino_acid_ester(mol, acid_atoms, alkyl_atoms, ester_match)
    if aa_ester_name is not None:
        return aa_ester_name

    # / (the Blue Book, W2E-P1FC Task 7): a mono-ester of carbonic
    # acid whose OTHER acid function is an acyl HALIDE, X-C(=O)-O-R, is named as
    # the functional-class '<R> carbono<halide>idate' (benzyl carbonochloridate).
    # This is perceived as ester+acid_halide on the SAME carbonyl; the acid-side
    # carbonyl bears a halide and NO carbon. Delegate to the carbono-halidate
    # namer BEFORE the ordinary alkanoate path (which would mis-name the -C(=O)Cl
    # as a '1-chloro-1-oxo' substituent). Fail-closed: only fires on that exact
    # skeleton, else falls through to the normal ester logic.
    _acyl_c = ester_match[0]
    _c_at = mol.GetAtomWithIdx(_acyl_c)
    if _c_at.GetSymbol() == 'C':
        _hal = next((nb for nb in _c_at.GetNeighbors()
                     if nb.GetSymbol() in ('Cl', 'Br', 'F', 'I')), None)
        _has_c = any(nb.GetSymbol() == 'C' for nb in _c_at.GetNeighbors())
        if _hal is not None and not _has_c:
            from .acid_halides import (
                HALIDE_WORDS,
                name_carbonic_monoester_acyl_halide,
            )
            _hal_pg = {'Cl': 'acid_chloride', 'Br': 'acid_bromide',
                       'F': 'acid_fluoride', 'I': 'acid_iodide'}[_hal.GetSymbol()]
            _o_dbl = next((nb.GetIdx() for nb in _c_at.GetNeighbors()
                           if nb.GetSymbol() == 'O'
                           and mol.GetBondBetweenAtoms(
                               _acyl_c, nb.GetIdx()).GetBondTypeAsDouble() == 2.0),
                          None)
            if _o_dbl is not None:
                _cc = name_carbonic_monoester_acyl_halide(
                    mol, (_acyl_c, _o_dbl, _hal.GetIdx()),
                    HALIDE_WORDS[_hal_pg],
                )
                if _cc is not None:
                    return _cc

    # Guard: a true RING ACID (carbonyl bonded to the ring) whose ring
    # naming fails defers to complex naming. task 9: an acid that
    # merely CONTAINS a ring down-chain is a chain acid with a ring
    # substituent — it takes the chain path below.
    #
    # a phase (C): anchored on the KNOWN carbonyl carbon
    # (``ester_match[0]``) via ``_carbonyl_is_ring_bonded``, never on a
    # BFS-scanned ``acid_atoms`` set -- see that helper's docstring for why
    # ``acid_is_ring_acid`` can wander into a second ester's atoms and
    # return an order-dependent answer for the SAME molecule.
    if _carbonyl_is_ring_bonded(mol, ester_match[0]):
        ring_acid_name = get_ring_acid_name(mol, acid_atoms)
        if ring_acid_name is None:
            # A ring acid the stem table cannot spell (a fused ring,
            # 'methyl 1H-indole-3-carboxylate'). (the Blue Book:
            # 31663): "All preferred IUPAC names for esters are named by
            # functional class nomenclature"; the 'alkoxycarbonyl' prefix is for
            # an ester beside a senior group. Deferring
            # here handed the molecule to the ring producers, which cite the
            # ester as a prefix ('3-methoxycarbonyl-1H-indole' at the PIN tier).
            # Name the acid analog with the general pipeline instead (the same
            # fail-closed acid-analog route the polyfunctional esters take);
            # None still defers. ONE ester only: with a second ester the acid
            # analog would cite it as a prefix, and a polyester from one acid
            # is 'dimethyl ...dicarboxylate'.
            if len(mol.GetSubstructMatches(
                    _compiled_smarts("[CX3](=O)[OX2][#6]"))) != 1:
                return None
            return name_polyfunctional_ester_via_acid(mol, ester_match,
                                                      verified_acid=True)

    # Ensure CIP labels are assigned (idempotent guard)
    from ..perception.stereo import assign_stereochemistry
    assign_stereochemistry(mol)

    # a phase: the acid-side word (chain-vs-ring selection, acid-side
    # substituent discovery, and R/S stereo citation) is built by the shared
    # primitive so `name_polyfunctional_diester_free_hydroxy` (the
    # diacylglycerol-shape multi-ester path) builds it identically for
    # whichever ester it selects as the principal/senior acid.
    acylate_name = _build_ester_acid_word(mol, ester_match, acid_atoms, alkyl_atoms)
    if acylate_name is None:
        return None

    # Get alkyl name
    alkyl_name = get_alkyl_fragment_name(mol, alkyl_atoms)

    if not alkyl_name:
        return None

    # Collect alkyl-side (alcohol fragment) stereo descriptors.
    # Skip if the alkyl name already contains a stereo prefix.
    import re as _re

    from .stereochemistry import format_stereodescriptor_string as _fmt_stereo
    if (not _re.match(r'^\(\d*[RSrsEZez](,\d*[RSrsEZez])*\)', alkyl_name)
            and not _alkyl_name_cites_rs(alkyl_name)):
        alkyl_stereo = _collect_alkyl_fragment_stereo(mol, alkyl_atoms, ester_match)
        alkyl_stereo = [(loc, cip) for loc, cip in alkyl_stereo if cip in ('R', 'S')]
        if alkyl_stereo:
            alkyl_stereo_prefix = _fmt_stereo(alkyl_stereo)
            alkyl_name = f"{alkyl_stereo_prefix}{alkyl_name}"

    # Combine: "alkyl acylate"
    return f"{alkyl_name} {acylate_name}"


def _chain_carbonyl_oxygens(mol, acid_atoms, chain_set) -> set:
    """The =O atoms of ``acid_atoms`` the acid word accounts for itself (not prefixes): every =O but that of a ring
    ketone off the principal chain ``chain_set``. A ring ketone belongs to its ring's substituent prefix ('7-[2-(3-
    hydroxyoctyl)-5-oxocyclopentyl]heptanoate'): left out of it, the prefix named a different molecule ('7-[2-(3-
    hydroxyoctyl)cyclopentyl]heptanoate'). The =O of a ring ester or acid stays out as before: the chain acid is then no
    parent (a ring is senior to a chain: 'methyl 4-(3-methoxy-3-oxopropyl)benzoate')."""
    found = set()
    for idx in acid_atoms:
        atom = mol.GetAtomWithIdx(idx)
        if atom.GetSymbol() != 'O':
            continue
        for bond in atom.GetBonds():
            if bond.GetBondTypeAsDouble() == 2.0:
                if not _is_ring_ketone_carbon(mol, bond.GetOtherAtomIdx(idx), chain_set):
                    found.add(idx)
                break
    return found


def _ring_substituents_unnamed(mol, ring_atoms, acid_set, exclude) -> bool:
    """True iff heavy atoms of the acid side sit outside the ring, the ester group and the exocyclic esters named
    beside it (``exclude``): when the prefix pipeline named none of them, the ring acid word leaves them out ('methyl
    benzoate' for a benzoate with a 3-methoxy-3-oxopropyl chain at the PIN tier, where an ester is no prefix). The
    chain acid declines in that case; a ring acid word that drops atoms names another molecule (the
    ester group is cited as a prefix only beside a group senior to it, and that prefix is then named whole)."""
    return any(mol.GetAtomWithIdx(a).GetAtomicNum() > 1 and a not in exclude and a not in ring_atoms
               for a in acid_set)


def _own_carbonyl_oxygens(mol, carbonyl_o_set, carbonyl_c: int) -> set:
    """The =O atoms of ``carbonyl_o_set`` that are those of the ester's own carbonyl carbon ``carbonyl_c``. The acid word is
    the suffix of THIS ester (its own =O) and the prefixes of everything else: the =O of another carbon of the chain (a
    ketone, an aldehyde, the amide, thioester or hydroxamic acid at the far end of the chain) is a prefix ('4-amino-4-
    oxobutanoate', / the ester outranks the amide), never left out with the suffix's own, which
    named another molecule ('ethyl 4-aminobutanoate' for ethyl 4-amino-4-oxobutanoate)."""
    return {o for o in carbonyl_o_set if mol.GetBondBetweenAtoms(carbonyl_c, o) is not None}


def _is_acyl_carbon(mol, idx: int) -> bool:
    """True iff the atom ``idx`` is a carbon with a double bond to oxygen or sulfur: an acyl (thioacyl) carbon."""
    atom = mol.GetAtomWithIdx(idx)
    return atom.GetSymbol() == 'C' and any(
        b.GetBondTypeAsDouble() == 2.0 and b.GetOtherAtom(atom).GetSymbol() in ('O', 'S') for b in atom.GetBonds())


def _chain_ends_in_another_ester(mol, carbonyl_c: int, chain_set) -> bool:
    """True iff a carbon of the acid chain ``chain_set`` other than ``carbonyl_c`` is the carbonyl carbon of a second
    ester (or acid) group, C(=O)-O. The chain acid word accounts for the =O of ``carbonyl_c`` only; the =O of a second
    carboxyl-type carbon on the chain is neither the suffix nor an 'oxo' prefix of that word, so the word names the
    second group without it ('ethyl 4-(cyclohexyloxy)butanoate' for ethyl cyclohexyl butanedioate, an ether, another
    molecule). An ester of one polyacid is named from the acid component (the Blue Book "Fully
    esterified acids derived from a single acid are systematically named by placing the name(s) of the hydroxylic
    component ... in front of the name of the acid component"); the 'alkoxy...oxo' prefix of "Esters cited as
    prefixes" is for an ester beside a senior group "or when all ester groups cannot be described by the methods
    prescribed for naming esters", so a mono-ester word with the second group cited in its prefix is no PIN here, and
    a caller that needs a name builds it by the decomposition."""
    for idx in chain_set:
        if idx == carbonyl_c:
            continue
        atom = mol.GetAtomWithIdx(idx)
        if atom.GetSymbol() != 'C':
            continue
        has_dbl_o = any(b.GetBondTypeAsDouble() == 2.0 and b.GetOtherAtom(atom).GetSymbol() == 'O'
                        for b in atom.GetBonds())
        has_sgl_o = any(b.GetBondTypeAsDouble() == 1.0 and b.GetOtherAtom(atom).GetSymbol() == 'O'
                        for b in atom.GetBonds())
        if has_dbl_o and has_sgl_o:
            return True
    return False


def _carbonyl_oxygen_off_chain(mol, carbonyl_o_set, chain_set) -> bool:
    """True iff one =O of ``carbonyl_o_set`` belongs to a carbonyl carbon off the principal chain ``chain_set``: another
    ester, an amide, a ring acid, or a formyl or acyl branch on the acid side. The acid word leaves that =O out, so it
    names another molecule and the prefix pipeline would name the group without it ('4-(methoxymethyl)phenyl' for a
    methyl benzoate group); decline. Where the carbonyl belongs to an ester, Esters cited as prefixes: an
    ester is cited as a prefix only "when another group is present that has priority for citation as the principal
    group", so with a ring ester beside it this chain ester is not the parent (a ring is senior to a
    chain)."""
    for o in carbonyl_o_set:
        oxygen = mol.GetAtomWithIdx(o)
        for bond in oxygen.GetBonds():
            carbon = bond.GetOtherAtom(oxygen)
            if bond.GetBondTypeAsDouble() == 2.0 and carbon.GetSymbol() == 'C' and carbon.GetIdx() not in chain_set:
                return True
    return False


def _is_ring_ketone_carbon(mol, idx, chain_set) -> bool:
    """A ring carbon off ``chain_set`` whose other neighbours are all carbon (a ketone, no acyl group)."""
    atom = mol.GetAtomWithIdx(idx)
    return (idx not in chain_set and atom.GetSymbol() == 'C' and atom.IsInRing()
            and sum(1 for n in atom.GetNeighbors() if n.GetSymbol() != 'C') == 1)


def _build_ester_acid_word(
    mol, ester_match: tuple, acid_atoms: List[int], alkyl_atoms: List[int],
) -> Optional[str]:
    """Build the acid-side word ('<stereo><prefixes><acid>oate') for ONE
    ester match (the ester's suffix half).

    a phase: extracted verbatim from ``name_ester`` (which used to build
    this inline) so it is a SINGLE source of truth, shared by ``name_ester``
    itself and by ``name_polyfunctional_diester_free_hydroxy`` (the
    diacylglycerol-shape path, which builds the acid word for whichever of
    its two esters is selected as the senior/principal acid, then names the
    OTHER ester as an acyloxy prefix on the alkyl side instead of calling
    this function a second time).

    Returns None (fail-closed) when the acid side cannot be named — a
    complex ring acid whose ring-naming fails, or an acid-side substituent
    the universal prefix pipeline cannot discover.
    """
    # Ensure CIP labels are assigned (idempotent guard)
    from ..perception.stereo import assign_stereochemistry
    assign_stereochemistry(mol)

    # --- a phase-02: Acid-side substituent discovery via universal pipeline ---
    # Find the principal chain in the acid fragment to correctly identify
    # chain length (excluding branch carbons) and discover substituents.
    acid_set = set(acid_atoms)
    # task 9: chain-vs-ring acid naming is decided by the CARBONYL
    # bond, not mere ring presence (see acid_is_ring_acid). a phase (C):
    # anchored on the KNOWN carbonyl carbon (``ester_match[0]``), never a
    # BFS-scanned ``acid_atoms`` set -- see ``_carbonyl_is_ring_bonded``.
    acid_has_ring = _carbonyl_is_ring_bonded(mol, ester_match[0])
    acid_principal_chain = None
    acid_prefix_str = ""
    ring_locant_for_suffix = None

    if not acid_has_ring:
        # --- Chain acid path (existing logic, unchanged) ---
        acid_principal_chain = _find_acid_principal_chain(mol, acid_atoms, ester_match[0])

        if acid_principal_chain and len(acid_principal_chain) >= 2:
            # Check if acid fragment has branches (substituents on the acid chain).
            # Branches can be carbon-based (alkyl) OR heteroatom-based (halogens,
            # hydroxy, etc.). Check for ANY non-chain, non-carbonyl-O atom.
            chain_set = set(acid_principal_chain)
            carbonyl_o_set = _chain_carbonyl_oxygens(mol, acid_atoms, chain_set)
            if (_carbonyl_oxygen_off_chain(mol, carbonyl_o_set, chain_set)
                    or _chain_ends_in_another_ester(mol, ester_match[0], chain_set)):
                return None
            carbonyl_o_set = _own_carbonyl_oxygens(mol, carbonyl_o_set, ester_match[0])
            non_chain_atoms = acid_set - chain_set - carbonyl_o_set
            has_acid_branches = bool(non_chain_atoms)

            if has_acid_branches:
                # ``get_acid_stem`` names a SATURATED chain ('propanoic'). A chain
                # with a C=C / C#C needs its 'ene'/'yne' ending, which
                # this branch cannot build: '...yl 3-phenylpropanoate' for a
                # cinnamate is a different molecule. Decline, so the routes that
                # name the unsaturated acid ('(2E)-3-phenylprop-2-enoate') run.
                for _ci, _cj in zip(acid_principal_chain, acid_principal_chain[1:]):
                    _cb = mol.GetBondBetweenAtoms(_ci, _cj)
                    if _cb is not None and _cb.GetBondTypeAsDouble() != 1.0:
                        return None
                # Use principal chain length for the acid name (not total carbon count)
                chain_length = len(acid_principal_chain)
                acid_name = get_acid_stem(chain_length)

                # Exclude atoms: carbonyl O(s), ester O, alkyl fragment
                ester_o = ester_match[2] if len(ester_match) > 2 else None
                exclude = set(carbonyl_o_set)
                if ester_o is not None:
                    exclude.add(ester_o)
                exclude.update(set(alkyl_atoms))

                # Use universal pipeline for acid-side substituents
                _acid_prefix_texts: List[str] = []
                try:
                    from ..assembly.composer import _integrate_universal_prefixes
                    acid_prefix_str = _integrate_universal_prefixes(
                        mol, chain_set,
                        parent_type="chain",
                        principal_chain=acid_principal_chain,
                        exclude_atoms=exclude,
                        prefix_texts_out=_acid_prefix_texts,
                        fail_closed=True,       # a branch it cannot name voids the word (it would be dropped silently)
                    )
                except Exception as exc:
                    logger.debug("Ester acid-side prefix discovery failed: %s", exc)
                    acid_prefix_str = ""
                if not (acid_prefix_str := _unlocanted_perhalo_prefix(mol, acid_principal_chain, acid_prefix_str)) and any(  # noqa: E501 --: 'methyl heptafluorobutanoate'
                        mol.GetAtomWithIdx(a).GetAtomicNum() > 1 for a in non_chain_atoms):
                    # The acid chain carries heavy-atom branches the prefix pipeline
                    # could not name: the bare chain acid would drop them
                    # ('heptan-2-yl ethanoate' for an aryloxyacetate, a different
                    # molecule stopped only by the read-back). Decline.
                    return None
                if (chain_length == 2 and acid_prefix_str and _acid_prefix_texts
                        and not [c for _l, c in _collect_ester_fragment_stereo(
                            mol, acid_atoms, ester_match) if c in ('R', 'S')]):
                    # (the Blue Book, 'acetic acid (PIN)
                    # (substitution allowed ...) ethanoic acid') with the locants
                    # of its single substitutable carbon omitted, as for the acid
                    # itself: 'ethyl diazoacetate (PIN)', 'methyl
                    # [(methylimino)silyl]acetate (PIN)'; never '...yl
                    # 2-X-ethanoate'. Same assembly as the acid
                    # (``retained_acetic_from_prefixes``), with the acylate word.
                    # A stereogenic alpha carbon keeps the systematic spelling
                    # below, which cites its locant.
                    from ..assembly.composition_primitives import (
                        retained_acetic_from_prefixes,
                    )
                    return retained_acetic_from_prefixes(
                        _acid_prefix_texts, parent="acetate",
                        enclose_subsequent=len(_acid_prefix_texts) > 1)
            else:
                # No branches -- use standard acid naming
                acid_name = get_acid_fragment_name(mol, acid_atoms)
        else:
            # Short chain: the standard acid naming, for a formyl group alone ('methyl formate' for methyl carbamate is another molecule)
            acid_name = get_acid_fragment_name(mol, acid_atoms) if len(acid_set) == 2 else None
    else:
        # --- /: Ring acid path (NEW) ---
        # `name_ester`'s own early guard already verified
        # get_ring_acid_name(mol, acid_atoms) is non-None before calling this
        # helper (it returns None outright otherwise); recomputed here so
        # this function is self-contained for any other caller.
        ring_acid_name = get_ring_acid_name(mol, acid_atoms)
        if ring_acid_name is None:
            return None
        acid_name = ring_acid_name

        # Discover substituents on the ring atoms using universal pipeline
        ring_info = mol.GetRingInfo()
        ring_atoms_in_acid = []
        for ring in ring_info.AtomRings():
            ring_set_local = set(ring)
            if ring_set_local.issubset(acid_set):
                ring_atoms_in_acid = list(ring)
                break  # Use first complete ring in acid fragment

        if ring_atoms_in_acid:
            # Orient ring: position 1 = ring atom bonded to carbonyl C
            carbonyl_c = ester_match[0]  # carbonyl carbon index
            start_atom = None
            for idx in ring_atoms_in_acid:
                for nbr in mol.GetAtomWithIdx(idx).GetNeighbors():
                    if nbr.GetIdx() == carbonyl_c:
                        start_atom = idx
                        break
                if start_atom is not None:
                    break

            if start_atom is not None:
                # a phase (C): try BOTH ring-walk directions and pick
                # the one giving lowest locants to the ring's OTHER
                # substituents (/(g)), reusing the SAME
                # pg-aware orientation primitive the free-acid path already
                # gets right (`orient_cycloalkane` /
                # `_orient_cycloalkane_with_pg` in `cycloalkanes.py`). That
                # primitive is order-invariant -- it exhaustively tries all
                # 2n rotations, never just the ONE direction
                # `RingInfo.AtomRings()` happened to return. The OLD code
                # here only rotated `ring_atoms_in_acid` to start at
                # `start_atom` in whatever direction AtomRings() gave it --
                # never tried the reverse -- which was both a lowest-locant
                # violation ('methyl 5-methylcyclopentanecarboxylate'
                # instead of '2-methyl...') AND a determinism defect: the
                # SAME molecule, spelled with a different SMILES atom
                # order, can flip which direction AtomRings() returns.
                from .cycloalkanes import get_ring_substituents, orient_cycloalkane
                _sub_positions = get_ring_substituents(mol, tuple(ring_atoms_in_acid))
                oriented_ring = orient_cycloalkane(
                    mol, tuple(ring_atoms_in_acid), _sub_positions,
                    principal_group_atoms={start_atom},
                )
                ring_locant_for_suffix = oriented_ring.index(start_atom) + 1
            else:
                oriented_ring = ring_atoms_in_acid

            # Build exclude set: carbonyl C, carbonyl O(s), ester O, alkyl atoms
            ester_o = ester_match[2] if len(ester_match) > 2 else None
            # Only THIS ester's carbonyl oxygen is part of the ester group. The
            # carbonyl oxygen of another group on the ring (a carbamoyl, a formyl,
            # an acyl) belongs to that group's substituent: excluding it from the
            # substituent walk named C(N)=O 'aminomethyl' and C=O 'methyl' --
            # 'methyl 2-(aminomethyl)benzoate' for methyl 2-carbamoylbenzoate.
            carbonyl_o_set = {
                nbr.GetIdx()
                for nbr in mol.GetAtomWithIdx(carbonyl_c).GetNeighbors()
                if nbr.GetIdx() in acid_set and nbr.GetSymbol() == 'O'
                and mol.GetBondBetweenAtoms(carbonyl_c, nbr.GetIdx()).GetBondTypeAsDouble() == 2.0
            }
            exclude = set(alkyl_atoms) | carbonyl_o_set | {carbonyl_c}
            if ester_o is not None:
                exclude.add(ester_o)

            # a phase Wave 2 (#6): a SECOND, non-principal ester whose
            # alcohol-side atom sits directly ON this ring (Ar-O-C(=O)R,
            # e.g. an aryl acetate substituent on the same ring that also
            # carries THIS ester's acid) is invisible to the exclude set
            # above -- its atoms belong to a wholly separate ester bond,
            # not to this ester's own acid/alkyl fragments. Left in, the
            # generic substituent walker below mis-reads the whole
            # '-O-C(=O)-CH3' branch (measured: 'hydroxyethyl' for an
            # acetoxy branch -- a WRONG MOLECULE, not just an ugly name).
            # Name any such exocyclic ester with the SAME helper
            # `detect_exocyclic_esters` uses elsewhere, and exclude its
            # atoms from the generic walk so it is not named twice.
            extra_ester_groups: dict = {}
            for exo in detect_exocyclic_esters(mol):
                exo_match = exo['ester_match']
                if exo_match[0] == carbonyl_c:
                    continue  # this ester itself
                exo_ring_atom = exo['ring_attach_atom_idx']
                if exo_ring_atom not in ring_atoms_in_acid or exo_ring_atom not in oriented_ring:
                    continue  # different ring, or numbering unavailable -- leave to the generic walker
                exo_locant = oriented_ring.index(exo_ring_atom) + 1
                extra_ester_groups.setdefault(exo['acyloxy_prefix'], []).append(exo_locant)
                exo_acid_atoms, _ = parse_ester_fragments(mol, exo_match)
                exclude.update(exo_acid_atoms)
                if len(exo_match) > 2:
                    exclude.add(exo_match[2])

            try:
                from ..assembly.composer import _format_prefix_groups, _integrate_universal_prefixes
                acid_prefix_str = _integrate_universal_prefixes(
                    mol, set(ring_atoms_in_acid),
                    parent_type="ring",
                    oriented_ring=oriented_ring,
                    exclude_atoms=exclude,
                )
            except Exception as exc:
                logger.debug("Ester ring-acid prefix discovery failed: %s", exc)
                acid_prefix_str = ""
            if not acid_prefix_str and _ring_substituents_unnamed(mol, ring_atoms_in_acid, acid_set, exclude):
                return None     # the ring acid word would drop them (as for a chain acid, above)

            if extra_ester_groups:
                extra_str = _format_prefix_groups(dict(extra_ester_groups))
                if acid_prefix_str:
                    from ..assembly.naming_utils import alpha_sort_key as _alpha_sort_key
                    parts = sorted(
                        [p for p in (extra_str, acid_prefix_str) if p],
                        key=_alpha_sort_key,
                    )
                    acid_prefix_str = "-".join(parts)
                else:
                    acid_prefix_str = extra_str

    if not acid_name:
        return None  # an acid get_acid_fragment_name cannot name (e.g. ring-bearing)
    acylate_name = get_acylate_name(acid_name)

    # a phase (C), nit-1: "Citation of locants" is
    # deny-by-default -- once the ring bears a substituent prefix (an
    # essential locant), the ring's OWN suffix-attachment locant must also
    # be cited ('methyl 2-methylcyclohexane-1-carboxylate', never
    # '...cyclohexanecarboxylate'). An unsubstituted ring acid keeps the
    # licensed omission -- 'methyl cyclohexanecarboxylate' is
    # unaffected. Mirrors the Wave-2 independent-ester path
    # (`_name_ring_principal_independent_esters`), which already does this.
    if acid_has_ring and acid_prefix_str and ring_locant_for_suffix is not None:
        acylate_name = _insert_ring_ester_locant(acylate_name, ring_locant_for_suffix)

    # Prepend acid-side substituent prefixes to the acylate name.
    # The prefix string from _format_prefix_groups ends without a trailing
    # hyphen; IUPAC joins prefix directly to parent (e.g., "3-methylbutanoate").
    if acid_prefix_str:
        acylate_name = f"{acid_prefix_str}{acylate_name}"

    # Collect R/S stereodescriptors for atoms in the acid fragment.
    # Skip if the acid name already contains stereo (e.g., from the unsaturation
    # path which produces names like "(4E)-octa-4,7-dienoic").
    # Use specific stereo-prefix regex to avoid false matches with parenthesized
    # substituent names like "(oxan-2-yl)oxy" (IUPAC).
    import re

    from .stereochemistry import format_stereodescriptor_string
    acid_stereo = []
    if not re.match(r'^\(\d*[RSrsEZez](,\d*[RSrsEZez])*\)', acylate_name):
        ring = ring_locant_for_suffix and oriented_ring
        acid_stereo = _collect_ester_fragment_stereo(mol, acid_atoms, ester_match, ring, acid_prefix_str)
        acid_stereo = [(loc, cip) for loc, cip in acid_stereo if cip in (('R', 'S', 'r', 's') if ring else ('R', 'S'))]

    # Prepend R/S stereo prefix to the acylate word
    if acid_stereo:
        stereo_prefix = format_stereodescriptor_string(acid_stereo)
        acylate_name = f"{stereo_prefix}{acylate_name}"

    return acylate_name


def _prefixes_cite_side_chain_centres(mol, acid_atoms, ring, ester_match, cited_prefixes: str) -> bool:
    """True when the R/S descriptors in ``cited_prefixes`` (the acid word's substituent prefixes) are at least as many as
    the R/S centres of the acid fragment outside its ring and outside the ester group."""
    skip = set(ring) | set(ester_match)
    centres = sum(1 for a in acid_atoms if a not in skip
                  and mol.GetAtomWithIdx(a).GetPropsAsDict().get('_CIPCode') in ('R', 'S'))
    cited = sum(1 for block in re.findall(r"\(([^()]*)\)-", cited_prefixes) for unit in block.split(',')
                if re.fullmatch(r"\d*'*[RS]", unit.strip()))
    return cited >= centres


def _collect_ester_fragment_stereo(mol, acid_atoms: List[int],
                                   ester_match: tuple, oriented_ring: Optional[list] = None,
                                   cited_prefixes: str = "") -> list:
    """Collect stereodescriptors for the acid fragment of an ester (the caller keeps R/S, and r/s of a ring acid at its
    ring locants: 'methyl (1r,4r)-4-methylcyclohexane-1-carboxylate'; E/Z comes from the unsaturation path).

    Builds an atom_to_locant mapping for the acid chain (carbonyl C = 1,
    then chain outward) and collects R/S descriptors for stereocenters
    within the acid fragment.

    Args:
        mol: RDKit Mol object (CIP labels should already be assigned).
        acid_atoms: Atom indices of the acid fragment.
        ester_match: Ester SMARTS match tuple.

    Returns:
        List of (locant, cip_code) tuples for acid fragment stereocenters.
    """
    from .stereochemistry import collect_stereodescriptors

    if oriented_ring and _prefixes_cite_side_chain_centres(mol, acid_atoms, oriented_ring, ester_match, cited_prefixes):
        # A ring acid cites its ring centres at the ring locants of its word (``oriented_ring``, the ring as
        # _build_ester_acid_word numbers it, passed only when it found the ring atom on the C=O carbon); a centre
        # outside the ring belongs to a substituent and is cited in that prefix's own block. The bond count
        # below gave neither: 'methyl (6R)-4-[(2R)-...heptan-2-yl]-3-hydroxybenzoate' (the side-chain centre again, at
        # a count of 6), '(2S,3R)-...-2,2-dimethylcyclopropane-1-carboxylate' (ring C1 counted as 2). Where the
        # prefixes do not cite every side-chain centre, the bond count stays: the name then lacks a descriptor and
        # the gate withdraws it, as before (review row r0106).
        return collect_stereodescriptors(mol, {a: i + 1 for i, a in enumerate(oriented_ring)})
    acid_set = set(acid_atoms)

    # Find the carbonyl carbon (C with =O in acid fragment)
    carbonyl_c = None
    carbonyl_o_idx = None
    for idx in acid_atoms:
        atom = mol.GetAtomWithIdx(idx)
        if atom.GetSymbol() != 'C':
            continue
        for bond in atom.GetBonds():
            nbr = bond.GetOtherAtom(atom)
            if (nbr.GetSymbol() == 'O'
                    and bond.GetBondTypeAsDouble() == 2.0
                    and nbr.GetIdx() in acid_set):
                carbonyl_c = idx
                carbonyl_o_idx = nbr.GetIdx()
                break
        if carbonyl_c is not None:
            break

    if carbonyl_c is None:
        return []

    # For a CHAIN acid, a ring inside the acid fragment is a ring SUBSTITUENT whose
    # stereo is cited in the substituent's OWN descriptor block -- numbering
    # into it here double-cites those stereocenters at spurious parent locants
    # ('ethyl (5R,5S,6S)-2-[(3S,4S,5R)-...cyclohexylidene]acetate'). Exclude ring
    # atoms so the acid parent cites only its chain stereo. A RING acid (the ring IS
    # the parent) still cites its ring stereo.
    #
    # a phase (C): anchored on the KNOWN carbonyl carbon
    # (``ester_match[0]``), never a BFS-scanned ``acid_atoms`` set -- see
    # ``_carbonyl_is_ring_bonded``.
    _chain_acid = not _carbonyl_is_ring_bonded(mol, ester_match[0])

    # BFS from carbonyl C through the acid fragment to build chain ordering
    # (carbonyl C = locant 1, next C = locant 2, etc.)
    visited = {carbonyl_c}
    queue = deque([(carbonyl_c, 1)])
    atom_to_locant = {carbonyl_c: 1}

    while queue:
        current, locant = queue.popleft()
        atom = mol.GetAtomWithIdx(current)
        for nbr in atom.GetNeighbors():
            nbr_idx = nbr.GetIdx()
            if nbr_idx in visited or nbr_idx not in acid_set:
                continue
            if nbr_idx == carbonyl_o_idx:
                # Skip the carbonyl oxygen (=O), it's not numbered
                continue
            if nbr.GetSymbol() == 'O' and nbr.GetTotalNumHs() >= 1:
                # Skip -OH of the acid/fragment (not numbered)
                continue
            if _chain_acid and nbr.IsInRing():
                # ring substituent on a chain acid -> its stereo is the
                # substituent's, not the parent's; do not number/descend into it.
                continue
            visited.add(nbr_idx)
            next_locant = locant + 1 if nbr.GetSymbol() == 'C' else locant
            atom_to_locant[nbr_idx] = next_locant
            queue.append((nbr_idx, next_locant))

    return collect_stereodescriptors(mol, atom_to_locant)


_RS_SET = re.compile(r"\((?:\d+[a-z]?'*)?[RSrs](?:,(?:\d+[a-z]?'*)?[RSrsEZ])*\)")


def _alkyl_name_cites_rs(alkyl_name: str) -> bool:
    """True when the alcohol-part name already cites R/S descriptors of its own.

    A compound alkyl prefix ('[(1S,3R,4S)-1,7,7-trimethyl-2-oxobicyclo[2.2.1]heptan-
    3-yl]methyl') carries its descriptors at the front of the component they belong
    to (the Blue Book "When they relate to substituent groups, they are
    cited at the front of the corresponding prefix"). Prepending a second set read
    off another numbering gave '(2R,4S,7S)-[(1S,3R,4S)-...]methyl formate', a name
    whose outer set refers to no position and that OPSIN cannot read.
    """
    return bool(_RS_SET.search(alkyl_name))


def _collect_alkyl_fragment_stereo(mol, alkyl_atoms: List[int],
                                   ester_match: tuple) -> list:
    """Collect R/S stereodescriptors for the alkyl fragment of an ester.

    Builds an atom_to_locant mapping for the alkyl chain using IUPAC
    numbering: finds the longest carbon chain, numbers from the terminal
    that gives the lowest locant to the attachment point (O-bonded C).

    Args:
        mol: RDKit Mol object (CIP labels should already be assigned).
        alkyl_atoms: Atom indices of the alkyl fragment.
        ester_match: Ester SMARTS match tuple.

    Returns:
        List of (locant, cip_code) tuples for alkyl fragment stereocenters.
    """
    from .stereochemistry import collect_stereodescriptors

    alkyl_set = set(alkyl_atoms)

    # Find the oxygen-bonded carbon in the alkyl fragment (attachment point).
    anchor_c = None
    for idx in alkyl_atoms:
        atom = mol.GetAtomWithIdx(idx)
        if atom.GetSymbol() != 'C':
            continue
        for nbr in atom.GetNeighbors():
            if nbr.GetSymbol() == 'O' and nbr.GetIdx() not in alkyl_set:
                anchor_c = idx
                break
        if anchor_c is not None:
            break

    if anchor_c is None:
        return []

    # Collect carbon atoms in the alkyl fragment (a fullerene cage is no chain: its paths are too many to list)
    from ..perception.fullerene import cage_atoms
    cage = cage_atoms(mol)
    carbon_atoms = [
        idx for idx in alkyl_atoms
        if mol.GetAtomWithIdx(idx).GetSymbol() == 'C' and idx not in cage
    ]

    if len(carbon_atoms) <= 1:
        return []

    # An acyclic attachment carbon is numbered on the chain of the alkyl prefix: the longest chain of
    # acyclic carbons through it ('butan-2-yl'), not a longest path through a ring of a substituent
    # of it ('(1R,2S)-7-chloro-1-(3,5-dihydroxyphenyl)-2-methylundecyl', not '(7R,8S)-...').
    ring_info = mol.GetRingInfo()
    if ring_info.NumAtomRings(anchor_c) == 0:
        chain = _acyclic_chain_through(mol, anchor_c, [c for c in carbon_atoms if ring_info.NumAtomRings(c) == 0])
        if chain:
            return collect_stereodescriptors(mol, {a: i + 1 for i, a in enumerate(chain)})

    # Build adjacency for carbons within alkyl fragment
    adj: dict = {c: [] for c in carbon_atoms}
    for c in carbon_atoms:
        atom = mol.GetAtomWithIdx(c)
        for nbr in atom.GetNeighbors():
            if nbr.GetIdx() in adj:
                adj[c].append(nbr.GetIdx())

    # Find the longest chain through the alkyl fragment using DFS from
    # each terminal carbon. The longest chain determines IUPAC numbering.
    terminals = [c for c in carbon_atoms if len(adj[c]) <= 1]
    if not terminals:
        terminals = carbon_atoms  # fallback: all are potential starts

    best_chain: list = []
    for start in terminals:
        # DFS to find longest path from start
        stack = [(start, [start])]
        while stack:
            node, path = stack.pop()
            extended = False
            for nbr in adj[node]:
                if nbr not in path:
                    stack.append((nbr, path + [nbr]))
                    extended = True
            if not extended and len(path) > len(best_chain):
                best_chain = path

    if not best_chain:
        return []

    # Number the chain: choose direction that gives the anchor_c the
    # lowest locant (IUPAC rule: lowest locant for attachment point).
    if anchor_c in best_chain:
        idx_fwd = best_chain.index(anchor_c) + 1  # 1-based locant forward
        idx_rev = len(best_chain) - best_chain.index(anchor_c)  # 1-based reversed
        if idx_rev < idx_fwd:
            best_chain = list(reversed(best_chain))
    # else: anchor not on longest chain (branch); keep forward order

    # Build atom_to_locant from the numbered chain
    atom_to_locant = {}
    for i, atom_idx in enumerate(best_chain):
        atom_to_locant[atom_idx] = i + 1  # 1-based

    return collect_stereodescriptors(mol, atom_to_locant)


def _acyclic_chain_through(mol, anchor: int, carbons: List[int]) -> list:
    """The longest chain of ``carbons`` (acyclic) that holds ``anchor``, numbered so that ``anchor`` has the lowest
    locant; ``[]`` when that is not one chain in one direction (two arms of one length, or two longest paths in an arm:
    the choice then needs the further criteria of which the caller's general numbering makes)."""
    allowed = set(carbons)
    arms = []
    for start in sorted(n.GetIdx() for n in mol.GetAtomWithIdx(anchor).GetNeighbors() if n.GetIdx() in allowed):
        parent, depth, order = {start: anchor}, {start: 1}, [start]
        for node in order:                                   # breadth-first: the acyclic carbons form a tree
            for nb in mol.GetAtomWithIdx(node).GetNeighbors():
                j = nb.GetIdx()
                if j in allowed and j not in parent and j != anchor:
                    parent[j], depth[j] = node, depth[node] + 1
                    order.append(j)
        deepest = max(depth.values())
        ends = [a for a in order if depth[a] == deepest]
        if len(ends) > 1:
            return []
        arm, node = [], ends[0]
        while node != anchor:
            arm.append(node)
            node = parent[node]
        arms.append(list(reversed(arm)))
    arms.sort(key=len, reverse=True)
    if not arms or (len(arms) > 2 and len(arms[1]) == len(arms[2])):
        return []
    if len(arms) == 1:
        return [anchor] + arms[0]
    if len(arms[0]) == len(arms[1]):
        return []                                            # the anchor in the middle: two directions
    return list(reversed(arms[1])) + [anchor] + arms[0]     # the shorter arm first: the anchor's locant is lowest


def find_ester_match(mol) -> Optional[tuple]:
    """
    Find the first ester match in a molecule.

    Args:
        mol: RDKit Mol object

    Returns:
        Tuple of atom indices for the ester, or None if no ester found
    """
    pattern = _compiled_smarts("[CX3](=O)[OX2][#6]")
    matches = mol.GetSubstructMatches(pattern)
    if matches:
        return matches[0]
    return None


def _noncarbon_ester_cut(mol, acid_center: int) -> Optional[Tuple[int, int]]:
    """``(ester oxygen, O-side organyl atom)`` of an acid centre: the single-bonded oxygen
    whose OTHER heavy neighbour is the organyl, else None."""
    for nb in mol.GetAtomWithIdx(acid_center).GetNeighbors():
        if nb.GetAtomicNum() != 8:
            continue
        bond = mol.GetBondBetweenAtoms(acid_center, nb.GetIdx())
        if bond is None or bond.GetBondTypeAsDouble() != 1.0:
            continue
        others = [x for x in nb.GetNeighbors()
                  if x.GetIdx() != acid_center and x.GetAtomicNum() > 1]
        if len(others) == 1:
            return nb.GetIdx(), others[0].GetIdx()
    return None


def name_noncarbon_ester(mol, match: tuple, siblings: tuple = ()) -> Optional[str]:
    """Name an ester whose acid OR alcohol component is not the ordinary
    carbon-on-oxygen carboxylic ester (/ /):

      * pseudoester   R-CO-O-Z  (Z a Group-13/14/15 organyl) -> 'Zyl acylate'
                      (CH3-CO-O-Si(CH3)3 -> 'trimethylsilyl acetate')
      * sulfonic ester R-SO2-O-R' -> 'R'yl R-sulfonate'
                      (CH3-SO2-O-CH3 -> 'methyl methanesulfonate')
      * sulfinic ester R-S(=O)-O-R' -> 'R'yl R-sulfinate'

    Single mechanism (root-cause, not a per-class string surgery): the acid
    center is ``match[0]`` (a carbonyl C or an S). Locate the ester oxygen and
    the O-side organyl structurally, sever the ester bond to recover the NEUTRAL
    free acid, name it through the general pipeline (``name_compound`` — handles
    retained/systematic, ring, unsaturated, substituted acids), convert the
    '-ic acid' ending to the '-ate' anion stem (``_acid_name_to_ate``), and name
    the O-side organyl via ``name_substituent`` (yields 'methyl' / 'trimethylsilyl'
    / 'ethyl'). Compose '<organyl> <acid>ate'. Fail-closed (return None) on any
    unnameable component so the caller cascade-continues.

    ``match[0]`` = acid center; the ester oxygen is the single-bonded O on the
    acid center whose OTHER heavy neighbour is the organyl.

    ``siblings``: the other ester groups of the molecule. "Fully esterified acids
    derived from a single acid" (the Blue Book, "This rule applies equally to carboxylic,
    sulfonic, sulfinic, etc. acids"): when every group is cut, the acid is one polyacid and the
    organyl is one name, the organyl is multiplied in front of the anion ('bis(tributylstannyl)
    butanedioate'). Otherwise one group is cut and the others stay prefixes, the group of the
    lowest canonical rank, so that the atom order of the input does not decide which.
    """
    group = list({m[0]: m for m in (match, *siblings)}.values())
    if len(group) > 1:
        ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=False))
        group.sort(key=lambda m: ranks[m[0]])
        name = _name_noncarbon_ester_cuts(mol, group)
        if name:
            return name
        if _one_organyl_bears_identical_groups(mol, group, ranks):
            from .hub_group_esters import name_polyvalent_group_ester
            polyvalent = name_polyvalent_group_ester(mol, group)
            if polyvalent:
                return polyvalent
            # no name of the multiplicative rule (anions that differ, a hub with a halogen ...): the one-cut name stays the
            # fallback of the wider tiers, labelled below the PIN ("When anions are different, two methods
            # are used"; method (2), one anion principal and the other ester groups prefixes, "acceptable in general
            # nomenclature", the Blue Book), as before the multiplicative rule declined it to the general engine's
            # suffix-free name ('1-{[bis(acetyloxy)boranyl]oxy}-1-oxoethane')
            one_cut = _name_noncarbon_ester_cuts(mol, group[:1])
            if one_cut:
                from ..metrics.provenance import record_non_pin_label
                record_non_pin_label(one_cut)
            return one_cut
        # one group cut, the others prefixes ('(methanesulfonyl)oxy'): the group of the lowest canonical rank is no
        # choice of (the senior ester is the parent of the PIN), so the name is labelled below the PIN
        one_cut = _name_noncarbon_ester_cuts(mol, group[:1])
        if one_cut:
            from ..metrics.provenance import record_non_pin_label
            record_non_pin_label(one_cut, "P-65.6.3.3.4.2", "the ester the name is built on is not chosen by seniority")
        return one_cut
    return _name_noncarbon_ester_cuts(mol, group[:1])


def _one_organyl_bears_identical_groups(mol, group: list, ranks: list) -> bool:
    """Whether the first group of ``group`` has an identical sibling (the same canonical rank of the acid centre)
    on the same organyl atom: one multivalent organyl esterified by one acid. "Polyesters formed
    from a single 'alcoholic' component" (the Blue Book): "When anions are identical functional class
    multiplicative nomenclature is used", 'ethane-1,2-diyl diacetate'; the one-cut name with the other groups as
    '(acyloxy)' prefixes is no name of this rule: the caller names the group (``name_polyvalent_group_ester``) or
    falls through to the other producers."""
    first = _noncarbon_ester_cut(mol, group[0][0])
    return first is not None and any(
        ranks[m[0]] == ranks[group[0][0]] and (_noncarbon_ester_cut(mol, m[0]) or (None, None))[1] == first[1]
        for m in group[1:])


def _severed_acid_smiles(mol, group: list, cuts: list) -> Optional[str]:
    """The SMILES of the neutral free acid that severing the ester O -> organyl bond of every acid centre of ``group``
    leaves (``cuts``: ``_noncarbon_ester_cut`` of each), else None: the acid centres must be one fragment, and no
    organyl may stay joined to it (a sultone, sultine or lactone-like ring has no 'organyl acylate' form)."""
    try:
        rw = Chem.RWMol(mol)
        for ester_o, organyl in cuts:
            rw.RemoveBond(ester_o, organyl)
            # a bracket '[O]' of the input spelling has no implicit hydrogen to take back
            rw.GetAtomWithIdx(ester_o).SetNoImplicit(False)
        m2 = rw.GetMol()
        Chem.SanitizeMol(m2)
    except (ValueError, RuntimeError):
        return None
    acid_center = group[0][0]
    acid_frag = next((f for f in Chem.GetMolFrags(m2) if acid_center in f), None)
    if acid_frag is None or any(m[0] not in acid_frag for m in group):
        return None
    # Cyclic ester (sultone/sultine/lactone-like): severing the ester bond leaves
    # the organyl STILL bonded to the acid center via the ring — the two-component
    # 'organyl acylate' form does not apply. Fail-closed.
    if any(organyl in acid_frag for _, organyl in cuts):
        return None
    try:
        return Chem.MolFragmentToSmiles(
            m2, atomsToUse=list(acid_frag), canonical=True, isomericSmiles=True)
    except (ValueError, RuntimeError):
        return None


def _free_acid_name(acid_smi: str) -> Optional[str]:
    """The name of the free acid of ``acid_smi``, None when it has none (``rules.free_acid_names``)."""
    from .free_acid_names import free_acid_name
    return free_acid_name(acid_smi)


def has_identical_acyloxy_groups(mol) -> bool:
    """Whether ``mol`` has two acyloxy groups of one acyl: the shape of which the producers of a multiplied anion name
    the ester ('dibutylstannanediyl diacetate', ``name_polyvalent_group_ester``; 'ethane-1,2-diyl diacetate',
    ``_try_functional_class_diol_diester``). The isotope decorator asks it of the label-free skeleton: a label on one
    of the groups makes them unlike, and no multiplied anion carries it (``rules.isotope_alternative``)."""
    ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=False))
    acyl = set()
    for carbonyl_c, *_ in mol.GetSubstructMatches(_compiled_smarts("[CX3](=[OX1])[OX2][#6,Si,Ge,Sn,Pb,Al,Ga,In,Tl]")):
        if ranks[carbonyl_c] in acyl:
            return True
        acyl.add(ranks[carbonyl_c])
    return False


def _name_noncarbon_ester_cuts(mol, group: list) -> Optional[str]:
    """'<organyl(s)> <acid>ate' with the ester bond of every acid centre of ``group`` severed
    (``name_noncarbon_ester``); a group of several needs one organyl name and an acid whose name
    carries every acid group as a suffix."""
    cuts = [_noncarbon_ester_cut(mol, m[0]) for m in group]
    if any(c is None for c in cuts):
        return None

    acid_smi = _severed_acid_smiles(mol, group, cuts)
    acid_name = _free_acid_name(acid_smi) if acid_smi else None
    if acid_name is None:
        return None
    count = len(group)
    # anhydrides come before esters in the seniority of classes
    from .noncarbon_acid_anhydrides import is_monobasic_noncarbon_acid_centre, mixed_noncarbon_anhydride
    if count == 1:
        anhydride = mixed_noncarbon_anhydride(mol, *cuts[0], acid_name)
        if anhydride:
            return anhydride
    else:
        # a group of an anhydride-forming E is no fully esterified acid: the caller cuts one group, as for one
        multiplier = multiplier_table(20).get(count)
        if (multiplier is None or any(is_monobasic_noncarbon_acid_centre(mol, *cut) for cut in cuts)
                or not re.search(rf"{multiplier}(?:oic|carboxylic|sulfonic|sulfinic) acid$", acid_name)):
            return None
    anion = _acid_name_to_ate(acid_name)
    if anion is None:
        return None

    # --- Name the O-side organyl as a substituent group. ---
    from ..assembly.substituent_enumerator import name_substituent
    organyl_names = set()
    for ester_o, organyl in cuts:
        organyl_atoms = _bfs_fragment(mol, organyl, exclude_atom=ester_o)
        if not organyl_atoms:
            return None
        try:
            organyl_names.add(name_substituent(mol, organyl_atoms, organyl))
        except Exception:
            return None
    organyl_name = organyl_names.pop() if len(organyl_names) == 1 else None
    if not organyl_name:
        return None
    if count > 1:
        organyl_name = _multiplied_organyl(count, organyl_name)
    return f"{organyl_name} {anion}"


# ============================================================================
# Acyloxy Prefix Naming (IUPAC)
# ============================================================================
#
# When an ester is named as a substituent prefix (e.g., on a ring parent),
# the R-CO-O- portion is named as an "acyloxy" group:
#   acid name (drop "-ic") + "-yloxy"
#
# "Esters cited as prefixes" (the Blue Book) is the governing
# rule -- "an ester group is indicated by prefixes as 'acyloxy' for the group
# R-CO-O-" -- and it is also the rule cited by every acyloxy row of Appendix 2.
# (The section heading previously named here does not exist in the
# book; grep returns the .2.3 heading only.)
#
# THE RULE, in one line: the acyloxy prefix is the PIN ACYL GROUP name + 'oxy'.
# It is NOT "the trivial form if one exists". the rule's own examples give
# both sides of the boundary:
# 3-(benzoyloxy)propanoic acid (PIN)
# benzoic acid IS retained as a preferred IUPAC name (
# "Only the following five carboxylic acids retained names and
#           are also preferred IUPAC names"), so 'benzoyloxy' is PREFERRED.
# 3-[(pyridine-3-carbonyl)oxy]propanoic acid (PIN)
#             3-(nicotinoyloxy)propanoic acid
#           nicotinic acid is retained for GENERAL nomenclature only
# (heading; its row at reads "nicotinic acid
#           pyridine-3-carboxylic acid (PIN)"), so the trivial-derived acyloxy
#           prefix is the NON-preferred alternative.
# Also from the same rule: "The systematic name 'acetyloxy' is preferred to the
# contracted name 'acetoxy'."
#
# Per-row PIN status. The preferred ACYL prefixes are enumerated by
# "Acyl groups derived from carboxylic acids having retained names that
# are preferred IUPAC names ... i.e., carboacyl groups" and listed under
# acetyl, formyl, benzoyl,
# oxalyl, oxalo. Appendix 2 confirms each row independently --
# its legend reads "The symbol * designates the preferred prefix":
#
# PIN, must survive: formyloxy*, acetyloxy* ("acetoxy =
# acetyloxy*"), benzoyloxy*
#   NON-PIN:            propionyloxy -- Appendix 2 prints "propanoyloxy* =
# propionyloxy", so propanoyloxy is
# preferred; propionic acid is general-only
# NON-PIN: palmitic/stearic/oleic -- general-only (
# rows). Appendix 2:
# "hexadecanoyl* = palmitoyl",
# "octadecanoyl* = stearoyl",
# "(9Z)-octadec-9-enoyl* = oleoyl"
#   NOT IN THE BOOK AT ALL (0 hits, controls prove the grep finds known
#   positives): lauric, myristic, arachidic, arachidonic, linoleic, linolenic,
#                       valeric, caproic -- and 'butyryloxy', 'valeryloxy',
#                       'caproyloxy', 'oxalyloxy', 'lactyloxy',
#                       'palmitoyloxy', 'lauroyloxy', 'stearoyloxy',
#                       'oleoyloxy', 'arachidoyloxy' are each 0 hits, while
# 'hexadecanoyloxy' and
# 'octadecanoyloxy' do appear.
#
# ⚠ WHY THE NON-PIN ROWS BELOW ARE STILL HERE. This function is a SPELLING
# CONVERTER: it turns a stem that a caller ALREADY CHOSE into its 'oxy' form. It
# is not the PIN decision point -- that is get_acid_fragment_name(), which is
# where Tasks J2 and J3 made the fix. Measured (fresh process per molecule, trace
# on this function): after J3 no namer path supplies ANY of the trivial keys
# below except formic/acetic/benzoic, which are the three PIN rows. Deleting the
# non-PIN rows would therefore change no emitted name, and would make this
# function strictly WORSE for a direct caller, because the generic '-ic' ->
# '-yloxy' rule below FABRICATES rather than failing closed:
# 'palmitic' -> 'palmityloxy', 'oleic' -> 'oleyloxy'. That is the contributor guide #9
# ("removing a wrong output can unmask a worse generator") at function level.
#
# ⚠ DO NOT ADD A ROW KEYED ON A SYSTEMATIC STEM. Five such rows
# ('dodecanoic'/'tetradecanoic'/'hexadecanoic'/'octadecanoic'/'icosanoic' ->
# 'lauroyloxy'/'myristoyloxy'/'palmitoyloxy'/'stearoyloxy'/'arachidoyloxy') were
# removed in Task J3. They were the LIVE defect: they took a stem that was
# already the PIN and converted it BACK to the non-PIN word, which is how
# '(palmitoyloxy)acetic acid' survived the Task J2 fix to the ester word. A
# systematic key here cannot ever be correct -- by construction its input is
# already preferred. See internal notes
TRIVIAL_ACID_TO_ACYLOXY = {
    # --- preferred prefixes (PIN); these MUST survive ---
    "formic": "formyloxy",           # formyloxy* Appendix 2
    "acetic": "acetyloxy",           # acetyloxy* Appendix 2
    "benzoic": "benzoyloxy",         # benzoyloxy* Appendix 2
    # --- general-nomenclature spellings only; NON-PIN, and unreachable from the
    # --- namer after J2/J3. Retained solely so a direct caller gets the
    # --- documented general form instead of a fabrication (see note above).
    "propionic": "propionyloxy",     # non-PIN: propanoyloxy*
    "butyric": "butyryloxy",
    "valeric": "valeryloxy",
    "caproic": "caproyloxy",
    "oxalic": "oxalyloxy",
    "lactic": "lactyloxy",
    "lauric": "lauroyloxy",          # C12:0 non-PIN: dodecanoyl*
    "myristic": "myristoyloxy",      # C14:0  non-PIN: tetradecanoyl
    "palmitic": "palmitoyloxy",      # C16:0 non-PIN: hexadecanoyl*
    "stearic": "stearoyloxy",        # C18:0 non-PIN: octadecanoyl*
    "oleic": "oleoyloxy",            # C18:1 non-PIN: (9Z)-octadec-9-enoyl*
    "linoleic": "linoleoyloxy",      # C18:2  non-PIN
    "linolenic": "linolenoyloxy",    # C18:3  non-PIN
    "arachidic": "arachidoyloxy",    # C20:0  non-PIN: icosanoyl
    "arachidonic": "arachidonoyloxy", # C20:4 non-PIN
}


def get_acyloxy_prefix(acid_name: str) -> str:
    """
    Convert an acid name to its acyloxy prefix form (IUPAC).

    Used when an ester group is named as a substituent prefix rather than
    the principal characteristic group. The R-CO-O- portion becomes an
    "acyloxy" prefix.

    Conversion rule: drop "-ic" (or "-ic acid"), add "-yloxy".

    ⚠ This is a SPELLING converter, not the PIN decision point. It converts the
    stem its caller already chose; whether that stem is preferred is decided by
    get_acid_fragment_name(). See the note on TRIVIAL_ACID_TO_ACYLOXY above --
    the table deliberately retains non-PIN general-nomenclature spellings, and
    they are unreachable from the namer.

    Args:
        acid_name: The acid name without "acid" suffix
                   (e.g., "acetic", "propanoic", "benzoic")

    Returns:
        The acyloxy prefix (e.g., "acetyloxy", "propanoyloxy", "benzoyloxy")

    Examples:
        >>> get_acyloxy_prefix("acetic")
        'acetyloxy'
        >>> get_acyloxy_prefix("propanoic")
        'propanoyloxy'
        >>> get_acyloxy_prefix("benzoic")
        'benzoyloxy'
        >>> get_acyloxy_prefix("formic")
        'formyloxy'
    """
    name = acid_name.strip()

    # Strip trailing " acid" if present (case-insensitive check)
    if name.lower().endswith(" acid"):
        name = name[:-5].strip()

    # Check trivial acid lookup first (use lowercase key for lookup)
    name_lower = name.lower()
    if name_lower in TRIVIAL_ACID_TO_ACYLOXY:
        return TRIVIAL_ACID_TO_ACYLOXY[name_lower]

    # Handle -carboxylic acids (ring acids like cyclopentanecarboxylic, cyclohexanecarboxylic)
    # carboxylic -> carbonyloxy (not carboxylyloxy from the generic -ic rule)
    if name_lower.endswith("carboxylic"):
        return name[:-len("carboxylic")] + "carbonyloxy"

    # Systematic conversion: drop "-ic", add "-yloxy"
    # Works for both "-oic" (propanoic -> propanoyloxy) and "-ic" (generic)
    # Preserves original case (important for stereodescriptors like (11Z,14Z)-)
    if name_lower.endswith("ic"):
        acyl = name[:-2] + "yl"
        # An acyl group with locants or a stereodescriptor is enclosed before 'oxy' ("[(4-methoxy-4-
        # oxobutanoyl)oxy]", the Blue Book): 'prop-2-enoyloxy' cites two locant sets side by side.
        if any(ch.isdigit() for ch in acyl) or acyl.startswith("("):
            from ..assembly.naming_utils import apply_enclosing_marks
            return apply_enclosing_marks(acyl, -1) + "oxy"
        return acyl + "oxy"

    # Fallback: just append "yloxy"
    return name + "yloxy"


def name_ester_as_prefix(mol, ester_match: tuple) -> Optional[str]:
    """
    Generate an acyloxy prefix name for an ester group.

    Used when the ester is a substituent (not the principal characteristic
    group). Extracts the acid fragment, determines its name, and converts
    to the acyloxy prefix form.

    For branched acid fragments, the principal chain is used for the acid
    stem and branch substituents are included as prefixes in the acyloxy
    name (IUPAC).

    Args:
        mol: RDKit Mol object
        ester_match: Tuple of atom indices from ester SMARTS match

    Returns:
        Acyloxy prefix string (e.g., "acetyloxy", "propanoyloxy",
        "(2-methylpropanoyl)oxy" for branched acids),
        or None if the ester is a lactone or cannot be named.

    Examples:
        For methyl acetate (COC(C)=O), returns "acetyloxy"
        For methyl propanoate (COC(=O)CC), returns "propanoyloxy"
        For isobutyrate ester (OC(=O)C(C)C), returns "(2-methylpropanoyl)oxy"
    """
    # Lactones cannot be named as acyloxy prefixes
    if is_lactone(mol, ester_match):
        return None

    # Parse into acid and alkyl fragments
    acid_atoms, alkyl_atoms = parse_ester_fragments(mol, ester_match)

    if not acid_atoms:
        return None

    # Try standard acid naming first -- this handles trivial/retained acid
    # names (acetic, linoleic, palmitic, etc.) and unsaturated acid naming.
    # Only fall through to branched-chain analysis when the standard path
    # would produce an incorrect stem from total carbon count.
    acid_name = get_acid_fragment_name(mol, acid_atoms)
    if not acid_name:
        return None  # an acid get_acid_fragment_name cannot name (e.g. ring-bearing)

    # IUPAC For branched acid fragments where total carbon
    # count differs from principal chain length, use the principal chain
    # and include branch substituent prefixes. This catches cases like
    # isobutyric acid (CC(C)C=O: 4 total C, but principal chain = 3C).
    # Skip if the acid fragment has a ring or if a trivial name was found.
    acid_has_ring = acid_fragment_has_ring(mol, acid_atoms)

    if not acid_has_ring:
        acid_set_early = set(acid_atoms)
        acid_principal_chain = _find_acid_principal_chain(mol, acid_atoms, ester_match[0])
        if acid_principal_chain and len(acid_principal_chain) >= 2:
            total_carbons = sum(
                1 for idx in acid_atoms
                if mol.GetAtomWithIdx(idx).GetSymbol() == 'C'
            )
            chain_carbons = len(acid_principal_chain)

            # Only use branched naming when the chain is shorter than total
            # carbons, indicating true carbon branching (not just heteroatom
            # substituents like -OH, -OOH on a linear chain).
            has_carbon_branch = chain_carbons < total_carbons

            # 0-WRONG (verified atom-order hazard): this branched carbon-COUNT
            # path selects a principal chain and names every off-chain carbon as
            # a saturated alkyl branch -- it is BLIND to a C=C/C#C that connects
            # the branch. For methacrylic acid (C=C(C)C(=O)O) it named the
            # =CH2 branch '2-methyl' (SATURATED, = a DIFFERENT molecule,
            # isobutyryloxy) for one atom ordering while the standard path below
            # correctly gives '2-methylprop-2-enoyloxy'. Same bug shape as this
            # file's `_has_nonring_unsat` guard. Defer ANY unsaturated acid
            # fragment to the standard get_acid_fragment_name path, which handles
            # unsaturation (ene/yne locants) correctly regardless of atom order.
            _acid_unsaturated = any(
                b.GetBondTypeAsDouble() in (2.0, 3.0)
                and b.GetBeginAtomIdx() in acid_set_early
                and b.GetEndAtomIdx() in acid_set_early
                and b.GetBeginAtom().GetSymbol() == 'C'
                and b.GetEndAtom().GetSymbol() == 'C'
                for b in mol.GetBonds())
            if _acid_unsaturated:
                has_carbon_branch = False

            if has_carbon_branch:
                chain_set = set(acid_principal_chain)
                chain_length = len(acid_principal_chain)
                acid_stem = get_acid_stem(chain_length)

                # The =O of THIS ester only is part of the acyl word's suffix; the =O of another carbon of the acid
                # side (a second ester, an amide, a ketone) is a prefix ('oxo') of it, never left out with the
                # suffix's own ('(1-ethoxybutanoyl)oxy' for the 4-ethoxy-4-oxobutanoyl group of a hydrogen
                # succinate ester: another molecule).
                carbonyl_o_set = {
                    o for o in acid_atoms
                    if mol.GetAtomWithIdx(o).GetSymbol() == 'O'
                    and mol.GetBondBetweenAtoms(ester_match[0], o) is not None
                    and mol.GetBondBetweenAtoms(ester_match[0], o).GetBondTypeAsDouble() == 2.0}

                # Build acid-side substituent prefixes using universal pipeline
                ester_o = ester_match[2] if len(ester_match) > 2 else None
                exclude = set(carbonyl_o_set)
                if ester_o is not None:
                    exclude.add(ester_o)
                exclude.update(set(alkyl_atoms))

                acid_prefix_str = ""
                try:
                    from ..assembly.composer import _integrate_universal_prefixes
                    acid_prefix_str = _integrate_universal_prefixes(
                        mol, chain_set,
                        parent_type="chain",
                        principal_chain=acid_principal_chain,
                        exclude_atoms=exclude,
                        fail_closed=True,       # a branch it cannot name voids the word (it would be dropped silently)
                    )
                except Exception as exc:
                    logger.debug("Ester acyloxy prefix acid-side discovery failed: %s", exc)
                    return None
                if not acid_prefix_str and any(
                        mol.GetAtomWithIdx(a).GetAtomicNum() > 1 for a in set(acid_atoms) - chain_set - exclude):
                    return None     # heavy atoms of the acid side no prefix names: the word would drop them

                # Build the full acyloxy prefix with branches
                # e.g., "2-methylpropanoic" -> "(2-methylpropanoyl)oxy"
                full_acid_name = f"{acid_prefix_str}{acid_stem}" if acid_prefix_str else acid_stem
                acyloxy = get_acyloxy_prefix(full_acid_name)

                # If branched, wrap in parentheses: "(2-methylpropanoyl)oxy"
                if acid_prefix_str and acyloxy:
                    # Rewrite: strip "yloxy" suffix, wrap acyl in parens, add "oxy"
                    if acyloxy.endswith("yloxy"):
                        acyl_part = acyloxy[:-3]  # "...yl"
                        acyloxy = f"({acyl_part})oxy"
                return acyloxy

    # Convert to acyloxy prefix. The word is the name of the acid by its carbon count ('acetic', 'butanoic'): it spells an
    # acyl group of carbon and the =O of the ester only, so an acyl chain with a group of its own ('3-aminopropanoyl',
    # 'chloroacetyl', 'acetoacetyl' reaching here when the chain is the whole acid) is no such word (another molecule).
    if not acid_has_ring and any(
            a != ester_match[1] and mol.GetAtomWithIdx(a).GetAtomicNum() > 1 and mol.GetAtomWithIdx(a).GetSymbol() != 'C'
            for a in acid_atoms):
        return None
    return get_acyloxy_prefix(acid_name)


def detect_exocyclic_esters(mol) -> List[dict]:
    """
    Detect ester groups where the ester oxygen is bonded to a ring atom.

    These are "exocyclic" esters: the ring is the parent structure and
    the ester should be named as an acyloxy prefix on the ring.

    For example, cyclohexyl acetate (CC(=O)OC1CCCCC1) has an ester oxygen
    bonded to a cyclohexane ring carbon. The ester should be named as
    "acetyloxy" prefix on cyclohexane.

    Excludes lactones (cyclic esters where both the carbonyl C and alkyl C
    are in the same ring).

    Args:
        mol: RDKit Mol object

    Returns:
        List of dicts, each containing:
            - ester_match: tuple of atom indices from SMARTS match
            - ring_attach_atom_idx: index of the ring atom bonded to ester O
            - acyloxy_prefix: the acyloxy prefix string (e.g., "acetyloxy")

    Examples:
        For cyclohexyl acetate: returns [{"ester_match": (...),
            "ring_attach_atom_idx": 3, "acyloxy_prefix": "acetyloxy"}]
        For ethyl acetate: returns [] (no ring attachment)
    """
    pattern = _compiled_smarts("[CX3](=O)[OX2][#6]")
    matches = mol.GetSubstructMatches(pattern)

    results = []
    for match in matches:
        # Skip lactones
        if is_lactone(mol, match):
            continue

        # match[2] is the ester oxygen, match[3] is the alkyl carbon
        # Check if the alkyl carbon (position 3) is in a ring
        alkyl_c_idx = match[3]
        alkyl_c_atom = mol.GetAtomWithIdx(alkyl_c_idx)

        if not alkyl_c_atom.IsInRing():
            continue

        # This is an exocyclic ester on a ring parent
        # Get the acyloxy prefix
        acyloxy = name_ester_as_prefix(mol, match)
        if acyloxy is None:
            continue

        results.append({
            "ester_match": match,
            "ring_attach_atom_idx": alkyl_c_idx,
            "acyloxy_prefix": acyloxy,
        })

    return results


# ============================================================================
# Multi-ester Detection and Naming (IUPAC)
# ============================================================================
#
# Dicarboxylic acid diesters: two ester groups sharing a diacid backbone.
# Named as "[multiplier]alkyl [parent]anedioate".
#   e.g., COC(=O)CC(=O)OC -> "dimethyl propanedioate"
#
# Trivial diacid names used where available:
#   oxalic -> oxalate, malonic -> malonate, succinic -> succinate, etc.
# Otherwise systematic: get_chain_prefix(N) + "anedioate"


# Trivial diacid name -> trivial diacid ester suffix (dioate form)
TRIVIAL_DIACID_TO_DIOATE = {
    "oxalic": "oxalate",
    "malonic": "malonate",
    "succinic": "succinate",
    "glutaric": "glutarate",
    "adipic": "adipate",
    "phthalic": "phthalate",
    "fumaric": "fumarate",
    "maleic": "maleate",
}

# Backbone carbon count -> trivial diacid acid name
# Only use trivial names when IUPAC prefers them.
# Oxalic (2C) is the standard case; longer chains use systematic names
# per IUPAC 2013 preference for "propanedioate" over "malonate", etc.
BACKBONE_LENGTH_TO_TRIVIAL = {
    2: "oxalic",
}


def classify_multi_ester(mol, ester_matches: list) -> str:
    """
    Classify a multi-ester compound by its structural pattern.

    Args:
        mol: RDKit Mol object
        ester_matches: List of ester SMARTS match tuples
                       (carbonyl_c, carbonyl_o, ester_o, alkyl_c)

    Returns:
        Classification string:
        - "single": only one ester match
        - "dicarboxylic_diester": two esters sharing a diacid backbone
        - "polyol_polyester": multiple esters on a polyol (handled in plan 41-02)
        - "independent": multiple esters with no shared backbone
    """
    if len(ester_matches) < 2:
        return "single"

    if len(ester_matches) == 2:
        # Check if the two carbonyl carbons are connected via C-C bonds
        # (i.e., they share a dicarboxylic acid backbone)
        c1 = ester_matches[0][0]  # carbonyl carbon of first ester
        c2 = ester_matches[1][0]  # carbonyl carbon of second ester

        # Collect ester oxygen indices to exclude from BFS
        ester_oxygens = set()
        for match in ester_matches:
            ester_oxygens.add(match[2])  # ester oxygen (-O-)

        # BFS from c1 to c2, only following C-C bonds, excluding ester oxygens
        # or both carbonyls on one ring system: an ester on a ring nitrogen is a carboxylic acid of the ring too
        # ('1H-indole-1,5-dicarboxylic acid'), reached through the N, not a C-C path
        if _carbons_connected(mol, c1, c2, ester_oxygens) or _both_ester_carbonyls_on_ring(mol, ester_matches):
            return "dicarboxylic_diester"

    # Polyol polyester detection: multiple ester oxygens connect to a shared
    # alcohol backbone (e.g., triacetin = glycerol triacetate).
    # For each ester match, the alkyl_c (match[3]) is a backbone carbon.
    # If all backbone carbons are connected via C-C bonds -> polyol polyester.
    backbone_carbons = []
    ester_oxygens = set()
    carbonyl_carbons = set()
    for match in ester_matches:
        ester_oxygens.add(match[2])  # ester oxygen (-O-)
        carbonyl_carbons.add(match[0])  # carbonyl carbon
        backbone_carbons.append(match[3])  # alkyl carbon (backbone side)

    # All backbone carbons must be connected via carbon-only paths
    # excluding ester oxygens and carbonyl carbons
    exclude = ester_oxygens | carbonyl_carbons
    if len(backbone_carbons) >= 2:
        all_connected = True
        for i in range(1, len(backbone_carbons)):
            if not _carbons_connected(mol, backbone_carbons[0], backbone_carbons[i], exclude):
                all_connected = False
                break
        if all_connected:
            return "polyol_polyester"

    return "independent"


def _ring_walk_locants(mol, ring_set: set, start: int, second: int) -> Optional[list]:
    """Walk a simple monocyclic ring atom-by-atom from ``start`` through
    ``second``, returning the full bond-adjacency atom order.

    Returns None if the walk cannot complete (defensive; should not happen
    for a genuine SSSR ring atom set).
    """
    order = [start, second]
    prev, current = start, second
    while len(order) < len(ring_set):
        atom = mol.GetAtomWithIdx(current)
        nxt = None
        for nbr in atom.GetNeighbors():
            nid = nbr.GetIdx()
            if nid in ring_set and nid != prev:
                nxt = nid
                break
        if nxt is None:
            return None
        order.append(nxt)
        prev, current = current, nxt
    return order


def _insert_ring_ester_locant(acylate_name: str, locant: int = 1) -> str:
    """Insert an explicit ring-attachment locant before a SYSTEMATIC
    ring-acid ESTER suffix -- 'cyclohexanecarboxylate' ->
    'cyclohexane-1-carboxylate'.

    "Citation of locants" is deny-by-default: once ANY locant in
    a name's scope is essential (a substituent prefix on the same ring
    takes one), every locant in that scope must be cited, including the
    parent's own suffix attachment. Retained trivial acyl stems
    ('benzoate', 'acetate', ...) do not match this systematic
    '-carboxylate' suffix and are returned unchanged -- a retained
    parent's single attachment point needs no numeral (licence).
    """
    suffix = "carboxylate"
    if acylate_name.endswith(suffix):
        stem = acylate_name[: -len(suffix)]
        if stem.endswith('-') or (stem and stem[-1].isdigit()):
            return acylate_name  # already locanted
        return f"{stem}-{locant}-{suffix}"
    return acylate_name


def _carbonyl_is_ring_bonded(mol, carbonyl_c: int) -> bool:
    """True iff the KNOWN carbonyl carbon ``carbonyl_c`` (identified
    directly from its ester SMARTS match, never inferred from a scanned
    atom set) is itself in a ring (lactone-like) or directly bonded to a
    ring atom (benzoic-/cyclohexanecarboxylic-shape).

    a phase Wave 2 (#6, review fix): ``acid_is_ring_acid(mol,
    acid_atoms)`` decides this by scanning a whole ``acid_atoms`` set for
    the FIRST carbon that looks like a carbonyl and returning based on
    THAT one. For a multi-ester molecule, ``parse_ester_fragments``'s BFS
    excludes only THIS ester's own ``ester_o``, so a ring principal's
    ``acid_atoms`` can be contaminated with a SECOND ester's atoms
    (including its carbonyl carbon) reachable around the ring. Which
    carbon the scan hits first then depends on set/atom-index order --
    the SAME molecule, spelled with a different SMILES atom order, could
    take a different branch. Anchoring directly on the specific,
    already-known ``carbonyl_c`` is invariant to all of that.
    """
    ring_info = mol.GetRingInfo()
    if ring_info.NumAtomRings(carbonyl_c) > 0:
        return True  # lactone-like / carbonyl itself in a ring
    atom = mol.GetAtomWithIdx(carbonyl_c)
    return any(nbr.IsInRing() for nbr in atom.GetNeighbors())


def _name_ring_principal_independent_esters(
    mol, principal: dict, non_principal: list,
    alkyl_name: str,
) -> Optional[str]:
    """Rebuild an independent-ester name when the PRINCIPAL ester's acid is
    a ring acid (e.g. cyclohexanecarboxylic, benzoic) and one or more
    NON-PRINCIPAL esters sit on that same ring -- either directly
    (Ar-O-C(=O)R) or through a single pendant atom (Ar-CH2-O-C(=O)R).

    a phase Wave 2 (#6): the OLD code named the non-principal acid
    ALONE (dropping the alcohol-side linking atom entirely -- the
    methylene of a '-CH2-O-C(=O)R' arm) and space-joined it in front of
    the whole name with no locant -- a wrong-molecule / OPSIN-unparseable
    candidate. This rebuilds each non-principal ester as a COMPLETE,
    LOCANTED substituent prefix (methylene included) sited on the ring,
    reusing the same ``name_substituent_fragment`` compound-substituent
    namer the ring-as-parent composer already uses for this exact shape
    (``rules/polyfunctional.py``'s ring-as-parent path, which names the
    same '-CH2-O-C(=O)CH3' arm as ``'(acetyloxy)methyl'`` when it reaches
    it directly).

    Fails closed (returns None) on any topology this narrow
    reconstruction cannot positively confirm -- a fused/complex ring
    acid, a non-principal ester whose alcohol-side atom is not either ON
    the ring or a single plain atom bonded to it, or a substituent
    fragment ``name_substituent_fragment`` cannot express. NEVER falls
    back to the old space-joined form for a ring principal -- that form
    is proven wrong (dropped atom, no locant), never an acceptable
    "uglier but honest" degrade.

    a phase Wave 2 (#6, review fix): every structural decision here
    is anchored on the PRINCIPAL ester's own known match atoms
    (``principal['match']``), NEVER on ``principal['acid_atoms']`` --
    that set can be contaminated with a second ester's atoms (see
    ``_carbonyl_is_ring_bonded``'s docstring), and scanning it for "the"
    ring or "the" acid name is exactly the order-dependent bug that let
    the SAME molecule, spelled with a different SMILES atom order, fall
    through to the old broken path and fabricate a wrong acid stem
    (measured: 'decanoate' for a cyclohexanecarboxylate principal).
    """
    principal_carbonyl_c = principal['match'][0]
    ring_info = mol.GetRingInfo()

    # Find the ring atom directly bonded to the KNOWN carbonyl carbon --
    # never inferred from principal['acid_atoms'].
    start_atom = None
    for nbr in mol.GetAtomWithIdx(principal_carbonyl_c).GetNeighbors():
        if nbr.IsInRing():
            start_atom = nbr.GetIdx()
            break
    if start_atom is None:
        return None

    # The ring at start_atom must be a single, simple SSSR ring (not
    # shared atom-for-atom with a second ring) for this reconstruction.
    candidate_rings = [r for r in ring_info.AtomRings() if start_atom in r]
    if len(candidate_rings) != 1:
        return None  # fused/spiro/bridged at this atom -- out of scope
    ring_atoms = set(candidate_rings[0])

    # Derive the acid name from the CLEAN ring atom set alone (no
    # dependency on principal['acid_atoms'] at all) -- order-invariant.
    acid_name = get_ring_acid_name(mol, sorted(ring_atoms))
    if not acid_name:
        return None
    acylate_name = get_acylate_name(acid_name)
    if not acylate_name:
        return None

    ring_neighbors = [
        nbr.GetIdx() for nbr in mol.GetAtomWithIdx(start_atom).GetNeighbors()
        if nbr.GetIdx() in ring_atoms
    ]
    if len(ring_neighbors) != 2:
        return None  # not a simple monocyclic ring atom -- decline

    from ..assembly.substituent_naming import name_substituent_fragment

    # Classify each non-principal ester's shape relative to the ring.
    entries = []  # [{'ring_atom': int, 'prefix_name': str}, ...]
    for ester in non_principal:
        match = ester['match']
        ester_o = match[2]
        attach = match[3]

        if attach in ring_atoms:
            # Direct acyloxy substituent on the ring (Ar-O-C(=O)R).
            non_principal_acid_name = get_acid_fragment_name(mol, ester['acid_atoms'])
            if not non_principal_acid_name:
                return None
            prefix_name = get_acyloxy_prefix(non_principal_acid_name)
            if not prefix_name:
                return None
            entries.append({'ring_atom': attach, 'prefix_name': prefix_name})
            continue

        # Pendant single-atom arm (Ar-CH2-O-C(=O)R). The arm's attach atom
        # must have EXACTLY two heavy neighbors -- the ring atom and the
        # ester oxygen -- so name_substituent_fragment's parent framing
        # (ring = parent_chain) is unambiguous. Anything else (further
        # branching, a second ring, a longer topological path back to the
        # ring) is declined rather than guessed at.
        attach_atom_obj = mol.GetAtomWithIdx(attach)
        heavy_neighbors = [n.GetIdx() for n in attach_atom_obj.GetNeighbors()]
        ring_side = [n for n in heavy_neighbors if n in ring_atoms]
        if (len(heavy_neighbors) != 2 or len(ring_side) != 1
                or ester_o not in heavy_neighbors):
            return None
        parent_ring_atom = ring_side[0]

        sub_atoms = set(ester['acid_atoms']) | {attach, ester_o}
        prefix_name = name_substituent_fragment(
            mol, sorted(sub_atoms), attach, sorted(ring_atoms),
        )
        if not prefix_name:
            return None  # cannot safely express this arm -- decline, never flatten
        entries.append({'ring_atom': parent_ring_atom, 'prefix_name': prefix_name})

    if not entries:
        return None

    # Orient the ring in the direction giving the lowest locant SET to the
    # non-principal substituents (lowest locants).
    best_order = None
    best_locants = None
    for second in ring_neighbors:
        order = _ring_walk_locants(mol, ring_atoms, start_atom, second)
        if order is None:
            continue
        atom_to_locant = {a: i + 1 for i, a in enumerate(order)}
        locants = sorted(atom_to_locant[e['ring_atom']] for e in entries)
        if best_locants is None or locants < best_locants:
            best_locants = locants
            best_order = atom_to_locant

    if best_order is None:
        return None

    # Group identical prefixes for multiplier handling and format with locants.
    from collections import defaultdict

    from ..assembly.composer import _format_prefix_groups
    prefix_groups: dict = defaultdict(list)
    for e in entries:
        prefix_groups[e['prefix_name']].append(best_order[e['ring_atom']])

    prefix_str = _format_prefix_groups(dict(prefix_groups))
    if not prefix_str:
        return None

    ring_locant = best_order[start_atom]  # always 1 by construction
    final_acylate = _insert_ring_ester_locant(acylate_name, ring_locant)

    from ..assembly.composition_primitives import _join_prefix_to_name
    ring_part = _join_prefix_to_name(prefix_str, final_acylate)

    return f"{alkyl_name} {ring_part}"


def name_independent_esters(mol, ester_matches: list) -> Optional[str]:
    """
    Name a molecule with independent ester groups (IUPAC).

    Independent esters are multiple ester groups that do not share an acid
    backbone (not dicarboxylic diester) or alcohol backbone (not polyol
    polyester).  The most senior ester bond becomes the principal suffix
    (-oate) and the remaining ester bonds become acyloxy prefixes.

    Strategy:
      1. Score each ester by acid fragment size (largest acid = principal).
      2. The principal ester uses standard "alkyl [parent]oate" format.
      3. Non-principal esters become acyloxy prefixes on the parent chain.
      4. If the molecule is too complex, return None (decomposition handles it).

    Args:
        mol: RDKit Mol object
        ester_matches: List of ester SMARTS match tuples
                       (carbonyl_c, carbonyl_o, ester_o, alkyl_c)

    Returns:
        Name string, or None if the molecule is too complex for this handler.
    """
    if len(ester_matches) < 2:
        return None

    # Parse all ester fragments and score by acid fragment size
    ester_data = []
    for match in ester_matches:
        acid_atoms, alkyl_atoms = parse_ester_fragments(mol, match)
        if not acid_atoms or not alkyl_atoms:
            return None  # Cannot parse fragments -- too complex
        acid_carbon_count = sum(
            1 for idx in acid_atoms
            if mol.GetAtomWithIdx(idx).GetSymbol() == 'C'
        )
        ester_data.append({
            'match': match,
            'acid_atoms': acid_atoms,
            'alkyl_atoms': alkyl_atoms,
            'acid_carbon_count': acid_carbon_count,
        })

    # Sort by acid carbon count descending -- largest acid = principal ester
    ester_data.sort(key=lambda e: e['acid_carbon_count'], reverse=True)
    # "Polyester names formed by using substitutive nomenclature, and/or multiplicative nomenclature, and
    # functional class nomenclature" (the Blue Book): the ester the functional class name is built on is the senior
    # one (``rules.ester_seniority``), not the one whose acid side counts the most carbons: that count reaches the atoms of
    # a second ester that hangs on the acid (``_carbonyl_is_ring_bonded``), so a benzoate beside a benzofuran-2-carboxylate
    # outweighed it ('methyl 4-{[(1-benzofuran-2-carbonyl)oxy]methyl}benzoate' for '[4-(methoxycarbonyl)phenyl]methyl
    # 1-benzofuran-2-carboxylate'). The rest keep the order of the count.
    from .ester_seniority import senior_ester
    _senior = senior_ester(mol, ester_matches)
    ester_data.sort(key=lambda e: 0 if _senior is not None and tuple(e['match']) == tuple(_senior) else 1)

    # Principal ester: name as "alkyl [acid]oate"
    principal = ester_data[0]

    # a phase Wave 2 (#6): when the PRINCIPAL ester's acid is a RING
    # acid, the OLD space-joined/unlocanted acyloxy-prefix path below is
    # PROVEN WRONG (it drops the alcohol-side linking atom of any
    # non-principal ester whose alkyl carbon is a pendant substituent on
    # that ring, and never cites a locant at all). Rebuild it as a
    # complete, locanted substituent prefix instead; fail closed (None)
    # rather than fall through to the broken join for this shape.
    #
    # (Review fix) This check -- and the WHOLE ring-principal branch it
    # guards -- must be decided from principal['match'][0] (the KNOWN
    # carbonyl carbon), never from principal['acid_atoms']: that set can
    # be contaminated with the OTHER ester's atoms (see
    # `_carbonyl_is_ring_bonded`'s docstring), which previously made
    # `acid_is_ring_acid(mol, principal['acid_atoms'])` -- and the
    # subsequent `get_acid_fragment_name` call -- return DIFFERENT
    # answers for the SAME molecule depending on SMILES atom order.
    if _carbonyl_is_ring_bonded(mol, principal['match'][0]):
        alkyl_name = get_alkyl_fragment_name(mol, principal['alkyl_atoms'])
        if not alkyl_name:
            return None
        return _name_ring_principal_independent_esters(
            mol, principal, ester_data[1:], alkyl_name,
        )

    # (the Blue Book): the senior ester is the functional class name and every other ester a
    # prefix of its acid ('methyl 2-(acetyloxy)propanoate', as 'phenyl 3-(benzoyloxy)benzoate (PIN)'): the acid
    # analog of the senior ester, named whole with its acyloxy prefixes, then '-ate'
    carbonyls = [m[0] for m in ester_matches]
    if all(ester_carbonyls_share_an_acid_parent(mol, carbonyls[0], c) for c in carbonyls[1:]):
        return name_polyacid_polyester(mol)     # esters of ONE polyacid: 'trimethyl butane-1,1,3-tricarboxylate'
    via_acid = name_polyfunctional_ester_via_acid(mol, tuple(principal['match']), verified_acid=True)
    if via_acid:
        return via_acid
    acid_name = get_acid_fragment_name(mol, principal['acid_atoms'])
    if not acid_name:
        return None

    from ..data.trivial_acids import get_acylate_name
    acylate_name = get_acylate_name(acid_name)
    if not acylate_name:
        return None

    alkyl_name = get_alkyl_fragment_name(mol, principal['alkyl_atoms'])
    if not alkyl_name:
        return None

    # Non-principal esters: convert to acyloxy prefixes
    acyloxy_prefixes = []
    for ester in ester_data[1:]:
        non_principal_acid_name = get_acid_fragment_name(mol, ester['acid_atoms'])
        if not non_principal_acid_name:
            return None  # Cannot name a non-principal acid -- bail out
        acyloxy = get_acyloxy_prefix(non_principal_acid_name)
        acyloxy_prefixes.append(acyloxy)

    # Sort acyloxy prefixes alphabetically per IUPAC
    from ..assembly.naming_utils import alpha_sort_key
    if not acyloxy_prefixes:
        return None

    # Group identical acyloxy prefixes with multipliers
    from collections import Counter
    prefix_counts = Counter(acyloxy_prefixes)
    prefix_parts = []
    for prefix, count in sorted(prefix_counts.items(), key=lambda x: alpha_sort_key(x[0])):
        if count == 1:
            prefix_parts.append(f"({prefix})")
        else:
            from ..assembly.naming_utils import multiplied_component as _mc
            prefix_parts.append(_mc(count, prefix, f"({prefix})"))

    prefix_str = "-".join(prefix_parts)

    # Assemble: "[acyloxy prefixes] alkyl [acid]oate"
    # The acyloxy prefixes modify the alkyl part, so format is:
    # "alkyl [prefix][acid]oate" or "[prefix] alkyl [acid]oate"
    # Per IUPAC, acyloxy prefixes on the acid parent chain go in front of the
    # oate name. For truly independent esters this is not standard; return the
    # best-effort name or None for decomposition to handle.
    if prefix_str:
        return f"{prefix_str} {alkyl_name} {acylate_name}"
    else:
        return f"{alkyl_name} {acylate_name}"


def _carbons_connected(mol, start: int, target: int, exclude_atoms: set) -> bool:
    """
    Check if two atoms are connected via a path of carbon atoms only.

    BFS from start to target, only traversing C-C single/double bonds,
    excluding specified atoms (ester oxygens).

    Args:
        mol: RDKit Mol object
        start: Starting atom index
        target: Target atom index
        exclude_atoms: Set of atom indices to exclude from traversal

    Returns:
        True if start and target are connected via carbon-only path
    """
    visited = {start}
    queue = deque([start])

    while queue:
        current = queue.popleft()
        if current == target:
            return True

        atom = mol.GetAtomWithIdx(current)
        for neighbor in atom.GetNeighbors():
            nbr_idx = neighbor.GetIdx()
            if nbr_idx in visited or nbr_idx in exclude_atoms:
                continue
            # Only follow carbon atoms
            if neighbor.GetSymbol() != 'C':
                continue
            visited.add(nbr_idx)
            queue.append(nbr_idx)

    return False


def _find_backbone_carbons(mol, c1: int, c2: int, ester_oxygens: set) -> Optional[List[int]]:
    """
    Find the shortest carbon-only path between two carbonyl carbons.

    Uses BFS to find the backbone of a dicarboxylic acid diester.
    The backbone includes both carbonyl carbons.

    Args:
        mol: RDKit Mol object
        c1: First carbonyl carbon index
        c2: Second carbonyl carbon index
        ester_oxygens: Set of ester oxygen indices to exclude

    Returns:
        List of atom indices forming the backbone path (c1 to c2),
        or None if no carbon-only path exists.
    """
    # BFS for shortest path
    visited = {c1}
    queue = deque([(c1, [c1])])

    while queue:
        current, path = queue.popleft()
        if current == c2:
            return path

        atom = mol.GetAtomWithIdx(current)
        for neighbor in atom.GetNeighbors():
            nbr_idx = neighbor.GetIdx()
            if nbr_idx in visited or nbr_idx in ester_oxygens:
                continue
            if neighbor.GetSymbol() != 'C':
                continue
            visited.add(nbr_idx)
            queue.append((nbr_idx, path + [nbr_idx]))

    return None


# ---------------------------------------------------------------------------
# Ring dicarboxylic-acid diester (/)
# ---------------------------------------------------------------------------
# When BOTH ester carbonyls are bonded to a ring, the parent is the ring
# di-carboxylic acid (benzene-1,3-dicarboxylic acid), NOT an acyclic -dioate
# chain.  The legacy backbone BFS (_find_backbone_carbons) walks THROUGH the
# ring carbons and linearises the ring, so dimethyl isophthalate became
# "dimethyl pentanedioate" — a constitutionally different molecule.

_diacid_namer_singleton = None


def _diacid_namer():
    """Lazily-cached namer for intermediate (di)acid fragments.

    Grammar + OPSIN validity gate are disabled: the di-acid name is an
    INTERMEDIATE that gets transformed into the ester ("...dicarboxylate"),
    not a final emitted name, so it must not be gated (mirrors the
    fragment-intermediate contract at namer.py:1044).
    """
    global _diacid_namer_singleton
    if _diacid_namer_singleton is None:
        from ..namer import Orthonym
        _diacid_namer_singleton = Orthonym(
            _disable_grammar_validation=True,
            _disable_opsin_validity_gate=True,
        )
    return _diacid_namer_singleton


def _build_diacid_from_diester(mol, ester_matches):
    """Return the di-acid Mol obtained by stripping both ester alkyl groups.

    For each ester (carbonyl_c, =O, ester_o, alkyl_c) the ester_o--alkyl_c bond
    is broken and the entire alkyl fragment removed; the ester oxygen keeps its
    bond to the carbonyl carbon and sanitises to -C(=O)OH.  Returns None on
    failure.
    """
    rw = Chem.RWMol(mol)
    to_remove = set()
    for m in ester_matches:
        ester_o, alkyl_c = m[2], m[3]
        stack = [alkyl_c]
        seen = {ester_o}
        while stack:
            a = stack.pop()
            if a in seen:
                continue
            seen.add(a)
            to_remove.add(a)
            for nbr in mol.GetAtomWithIdx(a).GetNeighbors():
                if nbr.GetIdx() not in seen:
                    stack.append(nbr.GetIdx())
        bond = rw.GetBondBetweenAtoms(ester_o, alkyl_c)
        if bond is not None:
            rw.RemoveBond(ester_o, alkyl_c)
    for idx in sorted(to_remove, reverse=True):
        rw.RemoveAtom(idx)
    try:
        diacid = rw.GetMol()
        Chem.SanitizeMol(diacid)
    except Exception:
        return None
    return diacid


def _both_ester_carbonyls_on_ring(mol, ester_matches) -> bool:
    """True iff every ester carbonyl carbon is bonded to a ring atom and all
    those ring atoms belong to one connected ring system (so the parent is a
    single ring di/poly-carboxylic acid, not two separate ring acids)."""
    ring_neighbors = []
    for m in ester_matches:
        carbonyl_c = m[0]
        ring_nbrs = [n.GetIdx() for n in mol.GetAtomWithIdx(carbonyl_c).GetNeighbors()
                     if n.IsInRing()]
        if not ring_nbrs:
            return False
        ring_neighbors.append(ring_nbrs[0])
    # All anchoring ring atoms in the same ring system (share a fused component).
    ri = mol.GetRingInfo()
    components = []
    for ring in ri.AtomRings():
        rset = set(ring)
        merged = False
        for comp in components:
            if comp & rset:
                comp |= rset
                merged = True
        if not merged:
            components.append(set(rset))
    # second pass to merge transitively-fused rings
    changed = True
    while changed:
        changed = False
        for i in range(len(components)):
            for j in range(i + 1, len(components)):
                if components[i] & components[j]:
                    components[i] |= components[j]
                    components[j] = set()
                    changed = True
        components = [c for c in components if c]
    return any(all(a in comp for a in ring_neighbors) for comp in components)


def _acid_name_to_ate(acid_name: str) -> Optional[str]:
    """Convert an acid name to its ester anion stem:
    '...ic acid' -> '...ate' (dicarboxylic acid -> dicarboxylate; dioic ->
    dioate).  Returns None when the input is not an '-ic acid' form.

    The ester keeps the acid name's PIN status: a recorded non-PIN fragment in the
    acid name (decision A's demoted 'N-<acyl>' float, ...) does not survive the
    suffix swap, so the '-ate' stem is recorded too
    (``metrics.provenance.record_derived_non_pin_fragment``)."""
    if acid_name and acid_name.endswith("ic acid"):
        ate = acid_name[: -len("ic acid")] + "ate"
        from ..metrics.provenance import record_derived_non_pin_fragment
        record_derived_non_pin_fragment(acid_name, ate)
        return ate
    return None


def _name_ring_dicarboxylic_diester(mol, ester_matches: list) -> Optional[str]:
    """Name a ring di-carboxylic-acid diester as 'dialkyl <ring>-x,y-dicarboxylate'.

    Builds the di-acid, names it via the GENERAL pipeline (bypassing the
    retained-name dispatch so the SYSTEMATIC PIN benzene-1,3-dicarboxylic acid
    is used, not the non-PIN retained 'isophthalic acid'), then converts the
    '-ic acid' suffix to '-ate' and prefixes the alkyl group(s).  Fail-closed.
    """
    if len(ester_matches) != 2:
        return None
    if not _both_ester_carbonyls_on_ring(mol, ester_matches):
        return None

    alkyl_names = []
    for m in ester_matches:
        _acid_atoms, alkyl_atoms = parse_ester_fragments(mol, m)
        if not alkyl_atoms:
            return None
        alkyl_name = get_alkyl_fragment_name(mol, alkyl_atoms)
        if not alkyl_name:
            return None
        alkyl_names.append(alkyl_name)

    tagged = Chem.Mol(mol)
    for m in ester_matches:
        tagged.GetAtomWithIdx(m[0]).SetIntProp("_diester_c", 1)
    diacid = _build_diacid_from_diester(tagged, ester_matches)
    if diacid is None:
        return None

    from ..assembly.composer import assemble_name
    from ..namer import compute_features
    try:
        diacid_smiles = Chem.MolToSmiles(diacid)
        feats = compute_features(diacid, diacid_smiles)
        _diacid_namer()._classify(feats)
        acid_name = assemble_name(feats, style="pin")
    except Exception:
        return None

    ate = _acid_name_to_ate(acid_name)
    # Guard: only accept a well-formed ring-acid PIN (must carry the
    # 'carboxyl' suffix root); reject garbled/empty stems.
    if ate is None or "carboxyl" not in ate:
        return None

    if alkyl_names[0] == alkyl_names[1]:
        return f"{_multiplied_organyl(2, alkyl_names[0])} {ate}"
    # (the Blue Book): "different organyl groups are cited in
    # alphanumerical order " -- 'butyl 2-ethylhexyl', never the plain
    # string order that put the locant first ('2-ethylhexyl butyl').
    from ..assembly.naming_utils import alpha_sort_key_total
    from .mixed_ester_locants import located_organyl_words, positions_equivalent
    if not positions_equivalent(diacid, [a.GetIdx() for a in diacid.GetAtoms() if a.HasProp("_diester_c")]):
        from ..namer import _validity_gate_name_to_smiles     # the two acid positions differ: locants
        return located_organyl_words(mol, alkyl_names, ate, alpha_sort_key_total, _validity_gate_name_to_smiles)
    first, second = sorted(alkyl_names, key=alpha_sort_key_total)
    return f"{first} {second} {ate}"


@_labels_polyacid_monoester
def name_polyfunctional_ester_via_acid(mol, ester_match: tuple,
                                       verified_acid: bool = False) -> Optional[str]:
    """Name a polyfunctional compound whose most-senior group is a SINGLE ester.

    The ester stays the principal group (suffix '-oate'); every junior group
    (acyl halide -> oxo+halo, ketone/aldehyde -> oxo, nitrile -> cyano, -OH ->
    hydroxy, ...) is a prefix on the acid-side chain (IUPAC +
    esters outrank acyl halides/amides/nitriles/aldehydes/ketones/alcohols).

    Strategy (mirrors the diester ring path): build the ACID analog (ester ->
    free -COOH), name it via the GENERAL pipeline (which already emits those
    junior groups as prefixes), then convert '-ic acid' -> '-ate' and prepend
    the alkyl group as a separate word.  The junior groups must lie on the ACID
    side; the removed alkyl side must be a plain hydrocarbon.  Fail-closed.
    """
    _acid_atoms, alkyl_atoms = parse_ester_fragments(mol, ester_match)
    if not alkyl_atoms:
        return None

    # W8 P3 (the Blue Book): amino-acid esters (the alpha-amino
    # group is what routes a molecule like 'methyl alaninate' through this
    # POLYFUNCTIONAL path rather than the plain single-FG name_ester) use the
    # retained '-ate' stem (e.g. 'methyl L-alaninate'). Tried BEFORE the
    # acid-analog/general-pipeline route below; declines (returns None, falls
    # through with no regression) for anything out of scope.
    aa_ester_name = _name_amino_acid_ester(mol, _acid_atoms, alkyl_atoms, ester_match)
    if aa_ester_name is not None:
        return aa_ester_name

    # The acid-analog strategy only reconstructs the ACID side, so the alcohol
    # side must be named as ONE complete substituent word or its atoms would be
    # silently dropped into a different molecule. A plain hydrocarbon alkyl side
    # takes the fast path; an alkyl side that carries its OWN junior functional
    # groups (oxo, hydroxy, halo, ...) is legal (-- the ester stays
    # senior, the alcohol side's groups are prefixes on that substituent) PROVIDED
    # the recursive substituent namer expresses the whole fragment. That namer is
    # complete-by-construction (it names the entire fragment or declines), so it
    # is the fail-closed gate: `CC(=O)OCC1CCCC1=O` -> `(2-oxocyclopentyl)methyl
    # acetate`, and anything it cannot fully name returns None (no atom drop).
    alkyl_set = set(alkyl_atoms)
    _alkyl_has_fg = any(
        mol.GetAtomWithIdx(a).GetSymbol() not in ('C', 'H') for a in alkyl_set
    )
    if _alkyl_has_fg:
        from ..assembly.substituent_enumerator import name_substituent
        _attach = _ester_attachment_atom(mol, alkyl_set)
        if _attach is None:
            return None
        try:
            alkyl_name = name_substituent(mol, sorted(alkyl_set), _attach)
        except Exception:
            return None
        if not alkyl_name or alkyl_name == "substituent":
            return None
    else:
        alkyl_name = get_alkyl_fragment_name(mol, alkyl_atoms)
        if not alkyl_name:
            return None

    # W8-P6 Cluster D: the alkyl (alcohol-side) component, cited
    # as a separate word, must carry its OWN stereodescriptor immediately
    # before it -- mirrors name_ester's collector, which
    # this polyfunctional-routed path (taken whenever the acid side carries a
    # junior functional group, e.g. -OH, alongside the ester) never called,
    # silently dropping a chiral alkyl fragment's descriptor.
    import re as _re_pf_alkyl
    if (not _re_pf_alkyl.match(r'^\(\d*[RSrsEZez](,\d*[RSrsEZez])*\)', alkyl_name)
            and not _alkyl_name_cites_rs(alkyl_name)):
        alkyl_stereo = _collect_alkyl_fragment_stereo(mol, alkyl_atoms, ester_match)
        alkyl_stereo = [(loc, cip) for loc, cip in alkyl_stereo if cip in ('R', 'S')]
        if alkyl_stereo:
            from .stereochemistry import format_stereodescriptor_string as _fmt_pf_alkyl
            alkyl_name = f"{_fmt_pf_alkyl(alkyl_stereo)}{alkyl_name}"

    acid_mol = _build_diacid_from_diester(mol, [ester_match])
    if acid_mol is None:
        return None

    from ..assembly.composer import assemble_name
    from ..namer import compute_features
    try:
        acid_smiles = Chem.MolToSmiles(acid_mol)
    except Exception:
        return None

    # (the Blue Book): if the acid analog is EXACTLY one of the
    # retained / functional-replacement inorganic-acid parents (carbamimidic
    # acid, carbonimidic acid, ...), its '-ic acid' name is the PIN stem — the
    # general chain pipeline (which does not consult the inorganic-acids
    # dispatch row @40) would emit the systematic-but-non-PIN
    # '1-aminomethanimidic acid' instead. Only substitute when the whole acid
    # analog is the exact table SMILES (no substituents to drop).
    from .inorganic_acids import lookup_exact_acid_name
    retained = lookup_exact_acid_name(acid_smiles)
    if retained is None:
        # (the Blue Book): an EXACT unsubstituted formic / oxalic / acetic
        # / benzoic / oxamic acid analog takes its retained PIN, as the bare acid
        # does upstream of the composer ('acetic acid'); assemble_name alone
        # builds the systematic 'ethanoic acid', which made
        # 'CC(=O)OCC(N)C' -> '2-aminopropyl ethanoate' (PIN: '... acetate',
        # 'ethyl acetate (PIN)'). A substituted acetic acid is already
        # 'chloroacetic acid' etc. from the composer (retained_acetic_from_prefixes).
        from ..data.trivial_acids import retained_pin_carboxylic_acid
        retained = retained_pin_carboxylic_acid(acid_smiles)
    if retained is not None:
        acid_name = retained
    elif verified_acid:
        # The whole naming pipeline (its own validity gate included) names the
        # acid analog, not the bare composer: the composer alone can name a
        # decorated ring acid while silently dropping a branch (measured:
        # '2-amino-4-phenylthiophene-3-carboxylic acid' for an N-acylated
        # 2-aminothiophene acid), which only the final whole-name gate caught.
        from orthonym import name_compound  # lazy: re-entrant on the acid analog
        from ..errors import is_failure_name
        try:
            acid_name = name_compound(acid_smiles)
        except Exception:
            return None
        if not acid_name or is_failure_name(acid_name):
            return None
    else:
        try:
            feats = compute_features(acid_mol, acid_smiles)
            _diacid_namer()._classify(feats)
            acid_name = assemble_name(feats, style="pin")
        except Exception:
            return None

    ate = _acid_name_to_ate(acid_name)
    if ate is None:
        return None
    # Reject garbled stems (empty / bare-suffix artefacts).
    if len(ate) < 4 or ate.startswith("ano"):
        return None
    # a ring-nitrogen ester of the alcohol part outranks the ester the name is built on ('tert-butyl
    # 4-(acetyloxy)piperidine-1-carboxylate', not '1-(tert-butoxycarbonyl)piperidin-4-yl acetate'): label below the PIN
    from ..decomposition.ester_in_alcohol import label_ester_with_acid_ester_alcohol
    return label_ester_with_acid_ester_alcohol(f"{alkyl_name} {ate}", alkyl_name, {"acid": acid_smiles},
                                               Chem.MolToSmiles(mol))


def name_polyfunctional_diester_free_hydroxy(
    mol, ester_matches: list, principal_chain: list,
) -> Optional[str]:
    """(BB verbatim worked example at '2-(acetyl-
    oxy)-3-(hexadecanoyloxy)propyl (9Z)-octadec-9-enoate') + (greater
    number of skeletal atoms): a partially-esterified acyclic polyol bearing
    exactly TWO different noncyclic ester groups plus >=1 free hydroxyl, all
    on the SAME short saturated carbon backbone (the diacylglycerol shape).

    The senior acid (the ester whose acid-side principal chain has MORE
    carbons -- seniority of chains) stays the functional-class parent
    ('<yl> <acid>oate'); the OTHER ester is demoted to an 'acyloxy' prefix
    and the free hydroxyl(s) to 'hydroxy' prefixes, both cited on the 'yl'
    word, exactly as the rule's worked examples do it.

    a phase: this closes the gap where ``name_polyfunctional_ester_via_
    acid`` (the single-ester acid-analog strategy) declines outright for
    >1 ester match, and the legacy fallback in
    ``rules/polyfunctional.py::name_polyfunctional`` then demoted BOTH
    esters and promoted the junior hydroxy class to principal -- inverting
    (ester class 9 outranks hydroxy class 17).

    Fail-closed scope (returns None -- caller falls through to the legacy
    acyloxy-all/'-ol' demotion, which is uglier but not wrong -- for
    anything broader):
      - exactly 2 ester matches;
      - `principal_chain` is a plain acyclic, saturated, all-carbon chain;
      - BOTH esters' alkyl (alcohol-side) attachment atoms sit ON that
        chain, and neither acid is a ring acid;
      - every atom of `principal_chain` not consumed by an ester attachment
        is either UNDECORATED or bears exactly one free hydroxyl (any other
        decoration -- halogen, amine, a third ester, ... -- declines);
      - the two acids' principal-chain lengths are NOT tied (a tie is
        outside this narrow scope).
    """
    if len(ester_matches) != 2:
        return None
    if not principal_chain or len(principal_chain) < 2:
        return None
    chain_set = set(principal_chain)

    # The backbone this path decorates must be a plain acyclic saturated
    # carbon chain -- it never renders a ring or an unsaturated backbone.
    for a in principal_chain:
        atom = mol.GetAtomWithIdx(a)
        if atom.GetSymbol() != 'C' or atom.IsInRing():
            return None
    for i in range(len(principal_chain) - 1):
        bond = mol.GetBondBetweenAtoms(principal_chain[i], principal_chain[i + 1])
        if bond is None or bond.GetBondTypeAsDouble() != 1.0:
            return None

    infos = []
    for m in ester_matches:
        if len(m) < 4:
            return None
        alkyl_c = m[3]
        if alkyl_c not in chain_set:
            return None
        acid_atoms, alkyl_atoms = parse_ester_fragments(mol, m)
        if not acid_atoms or not alkyl_atoms:
            return None
        if acid_is_ring_acid(mol, acid_atoms):
            return None  # bounded to acyclic acids
        acid_chain = _find_acid_principal_chain(mol, acid_atoms)
        if not acid_chain:
            return None
        infos.append({
            'match': m, 'attach': alkyl_c,
            'acid_atoms': acid_atoms, 'alkyl_atoms': alkyl_atoms,
            'acid_len': len(acid_chain),
        })

    if infos[0]['acid_len'] == infos[1]['acid_len']:
        return None  # tied acid length -- outside this narrow scope

    infos.sort(key=lambda x: -x['acid_len'])
    principal, demoted = infos[0], infos[1]

    # The demoted ester's acyloxy prefix -- reuses the SAME single-ester
    # prefix builder the ring-acid path already relies on, so the spelling
    # ('(9Z)-pentadec-9-enoyloxy') is identical to what OST already emits
    # elsewhere for this exact acyl group.
    acyloxy_word = name_ester_as_prefix(mol, demoted['match'])
    if not acyloxy_word:
        return None

    # Any OTHER backbone position must carry a free chain hydroxyl (the
    # only junior decoration this path knows how to place). Anything else
    # (halogen, amine, a third ester, ...) declines fail-closed.
    consumed = {principal['attach'], demoted['attach']}
    hydroxy_atoms = []
    for a in principal_chain:
        if a in consumed:
            continue
        atom = mol.GetAtomWithIdx(a)
        oh_nbrs = [nb for nb in atom.GetNeighbors()
                   if nb.GetSymbol() == 'O' and nb.GetIdx() not in chain_set
                   and nb.GetTotalNumHs() >= 1]
        if len(oh_nbrs) == 1:
            hydroxy_atoms.append(a)
        elif oh_nbrs:
            return None  # more than one O-substituent here -- unmodelled

    # The ester oxygen that bridges each attachment atom to its own acid
    # side belongs to NEITHER acid_atoms nor alkyl_atoms (parse_ester_
    # fragments splits AT that atom), so it must be matched by identity,
    # not fragment membership.
    ester_o_for = {
        principal['attach']: principal['match'][2],
        demoted['attach']: demoted['match'][2],
    }
    accounted = consumed | set(hydroxy_atoms)
    for a in principal_chain:
        atom = mol.GetAtomWithIdx(a)
        for nb in atom.GetNeighbors():
            nidx = nb.GetIdx()
            if nidx in chain_set:
                continue
            if nb.GetAtomicNum() <= 1:
                continue  # implicit/explicit H
            if a in ester_o_for and nidx == ester_o_for[a]:
                continue  # this position's own ester oxygen
            if a in accounted and nb.GetSymbol() == 'O' and nb.GetTotalNumHs() >= 1:
                continue  # this position's own free hydroxyl
            return None  # unaccounted decoration -- decline

    # ---- Numbering (/): the principal ester's attachment
    # atom gets the LOWEST possible locant on the 'yl' word; on an
    # exact-centre tie, gives the lowest locant to whichever
    # decoration is cited first in alphanumerical order. ----
    chain = list(principal_chain)
    attach = principal['attach']
    fwd_k = chain.index(attach) + 1
    rev_k = len(chain) - chain.index(attach)

    decorations = {demoted['attach']: acyloxy_word}
    for a in hydroxy_atoms:
        decorations[a] = 'hydroxy'

    if rev_k < fwd_k:
        chain = list(reversed(chain))
    elif rev_k == fwd_k:
        from ..assembly.naming_utils import alpha_sort_key as _alpha_sort_key
        chain_len0 = len(chain)
        fwd_pos = {a: chain.index(a) + 1 for a in decorations}
        rev_pos = {a: chain_len0 + 1 - p for a, p in fwd_pos.items()}
        if fwd_pos != rev_pos:
            names_alpha = sorted(decorations, key=lambda a: _alpha_sort_key(decorations[a]))
            cur_seq = tuple(fwd_pos[a] for a in names_alpha)
            flip_seq = tuple(rev_pos[a] for a in names_alpha)
            if flip_seq < cur_seq:
                chain = list(reversed(chain))

    k = chain.index(attach) + 1
    chain_pos = {a: i + 1 for i, a in enumerate(chain)}

    # ---- Build the decorated 'yl' word (prefix ordering +
    # enclosing-mark escalation, both via the shared formatter). ----
    from collections import defaultdict as _dd

    from ..assembly.composer import _format_prefix_groups
    branch_groups: dict = _dd(list)
    if hydroxy_atoms:
        branch_groups['hydroxy'] = sorted(chain_pos[a] for a in hydroxy_atoms)
    branch_groups[acyloxy_word].append(chain_pos[demoted['attach']])
    prefix_str = _format_prefix_groups(dict(branch_groups))

    chain_len = len(chain)
    if k == 1:
        try:
            base = get_alkyl_name(chain_len)
        except (ValueError, KeyError):
            return None
        yl_word = f"{prefix_str}{base}"
    else:
        try:
            stem = get_chain_prefix(chain_len)
        except (ValueError, KeyError):
            return None
        yl_word = f"{prefix_str}{stem}an-{k}-yl"

    # Stereo on the yl fragment (/ mirrors name_ester's
    # collector, renumbered to THIS chain's own locants -- the attachment
    # atom is frequently the stereocentre, e.g. '(2S)-...propan-2-yl').
    from .stereochemistry import (
        collect_stereodescriptors as _collect_stereo,
    )
    from .stereochemistry import (
        format_stereodescriptor_string as _fmt_stereo,
    )
    yl_stereo = [(loc, cip) for loc, cip in _collect_stereo(mol, chain_pos)
                 if cip in ('R', 'S')]
    if yl_stereo:
        yl_word = f"{_fmt_stereo(yl_stereo)}{yl_word}"

    acylate_word = _build_ester_acid_word(
        mol, principal['match'], principal['acid_atoms'], principal['alkyl_atoms'],
    )
    if not acylate_word:
        return None

    # This is METHOD (2) of (the Blue Book) "When anions are
    # different, two methods are used": one anion is principal and the other
    # ester is a prefix of the organyl. "Method (1) generates preferred IUPAC
    # names but names formed by using method (2) are acceptable in general
    # nomenclature"; even the worked example it follows is the (2) form
    # of '(1) propane-1,2,3-triyl 2-acetate 1-hexadecanoate 3-[(9Z)-octadec-9-
    # enoate] (PIN)'. The method (1) name of a partial ester
    # ('2-hydroxypropane-1,3-diyl 1-decanoate 3-docosanoate') cannot be verified
    # (OPSIN 2.9.0 does not parse it), so it is not built; this valid, round-
    # tripping name ships at the general tier, never as pin_verified.
    from ..assembly.fragment_naming import is_top_level_naming
    if is_top_level_naming():
        from ..metrics.provenance import record_general_ring_prefix
        record_general_ring_prefix()
    return f"{yl_word} {acylate_word}"


def name_dicarboxylic_diester(mol, ester_matches: list) -> Optional[str]:
    """
    Name a dicarboxylic acid diester compound.

    Produces names in the format "[multiplier]alkyl [parent]anedioate".
    If the two alkyl groups differ, they are listed in alphabetical order.

    Args:
        mol: RDKit Mol object
        ester_matches: List of exactly 2 ester SMARTS match tuples

    Returns:
        Name string (e.g., "dimethyl propanedioate"), or None on failure.
    """
    if len(ester_matches) != 2:
        return None

    # Ring-attached diester: both carbonyls bonded to a ring ->
    # the parent is the ring di-carboxylic acid, not an acyclic -dioate.
    ring_name = _name_ring_dicarboxylic_diester(mol, ester_matches)
    if ring_name is not None:
        return ring_name

    # Collect ester oxygens
    ester_oxygens = set()
    for match in ester_matches:
        ester_oxygens.add(match[2])

    # Get alkyl names for each ester
    alkyl_names = []
    for match in ester_matches:
        _acid_atoms, alkyl_atoms = parse_ester_fragments(mol, match)
        if not alkyl_atoms:
            return None
        alkyl_name = get_alkyl_fragment_name(mol, alkyl_atoms)
        if not alkyl_name:
            return None
        alkyl_names.append(alkyl_name)

    # Find backbone between the two carbonyl carbons
    c1 = ester_matches[0][0]
    c2 = ester_matches[1][0]
    backbone = _find_backbone_carbons(mol, c1, c2, ester_oxygens)
    if backbone is None:
        return None

    backbone_length = len(backbone)

    # Branch review fixes: the '<prefix>anedioate' below names only an UNSUBSTITUTED,
    # SATURATED backbone -- for 'COC(=O)CC(C)C(=O)OC' it gave 'dimethyl butanedioate',
    # a different molecule the round trip then rejected, so the PIN tier abstained.
    # A substituted or unsaturated backbone is named from its acid component instead
    # (``name_polyacid_polyester``); unchanged otherwise.
    _acid = _build_diacid_from_diester(mol, ester_matches)
    if (_acid is None or _acid.GetNumHeavyAtoms() != backbone_length + 4
            or any(mol.GetBondBetweenAtoms(a, b).GetBondTypeAsDouble() != 1.0
                   for a, b in zip(backbone, backbone[1:])
                   if mol.GetBondBetweenAtoms(a, b) is not None)):
        return name_polyacid_polyester(mol)

    # Get the dioate name
    dioate_name = _get_dioate_name(backbone_length)

    # Assemble the name
    if alkyl_names[0] == alkyl_names[1]:
        # Same alkyl groups: use multiplier
        return f"{_multiplied_organyl(2, alkyl_names[0])} {dioate_name}"
    else:
        # Different alkyl groups: alphanumerical order ("different
        # organyl groups are cited in alphanumerical order ",
        # the Blue Book)
        from ..assembly.naming_utils import alpha_sort_key_total
        sorted_names = sorted(alkyl_names, key=alpha_sort_key_total)
        return f"{sorted_names[0]} {sorted_names[1]} {dioate_name}"


# ---------------------------------------------------------------------------
# Branch review fixes: esters of ONE polyacid
# ---------------------------------------------------------------------------

def ester_carbonyl_atoms(mol) -> List[int]:
    """The carbonyl carbons of the carboxylic ester groups C(=O)-O-C of ``mol``:
    not a lactone (carbonyl carbon and ester oxygen in one ring), not an
    anhydride (the 'alkyl' carbon is itself an acyl carbon)."""
    out = set()
    ri = mol.GetRingInfo()
    for m in mol.GetSubstructMatches(_compiled_smarts("[CX3](=O)[OX2][#6]")):
        c, o, r = m[0], m[2], m[3]
        if any(c in ring and o in ring for ring in ri.AtomRings()):
            continue
        ra = mol.GetAtomWithIdx(r)
        if ra.GetSymbol() == 'C' and any(
                b.GetBondTypeAsDouble() == 2.0
                and b.GetOtherAtom(ra).GetSymbol() == 'O' for b in ra.GetBonds()):
            continue
        out.add(c)
    return sorted(out)


def non_carbamate_ester_carbonyl_atoms(mol) -> List[int]:
    """The carbonyl carbons of ``ester_carbonyl_atoms`` that are no carbamate carbon: the carbon bears no nitrogen. A
    carbamate N-C(=O)-O-C is an ester of carbamic acid, named by its own functional-class route (the
    Blue Book; SENIORITY ORDER FOR CLASSES, Table 4.1), not one of the carboxylic esters the ester rules of
    ``assembly.ester_prefix_probe`` act on."""
    return [c for c in ester_carbonyl_atoms(mol)
            if not any(n.GetSymbol() == 'N' for n in mol.GetAtomWithIdx(c).GetNeighbors())]


def ester_carbonyls_share_an_acid_parent(mol, c0: int, c1: int) -> bool:
    """True when the acid carbons ``c0`` and ``c1`` of two ester groups belong to ONE
    acid component whose parent can carry both as suffixes (the
    Blue Book "The senior parent structure has the maximum number of substituents
    corresponding to the principal characteristic group (suffix)"): they are bonded
    ('oxalate'), or joined by a path of acyclic carbon atoms (a chain through both:
    '...dioate'), or each bonded to an atom of the same ring system ('...-1,2-
    dicarboxylate'). A path through a heteroatom, or from a ring into a side chain,
    gives no such parent ('4-(2-methoxy-2-oxoethyl)benzoate' stays an ester prefix,
    )."""
    if mol.GetBondBetweenAtoms(c0, c1) is not None:
        return True
    ri = mol.GetRingInfo()

    def _carbons(c):
        return [n.GetIdx() for n in mol.GetAtomWithIdx(c).GetNeighbors()
                if n.GetAtomicNum() == 6]

    ring0 = {n for n in _carbons(c0) if ri.NumAtomRings(n)}
    ring1 = {n for n in _carbons(c1) if ri.NumAtomRings(n)}
    if ring0 and ring1:
        systems: List[set] = []
        for ring in ri.AtomRings():
            r = set(ring)
            for s in [s for s in systems if s & r]:
                systems.remove(s)
                r |= s
            systems.append(r)
        if any(s & ring0 and s & ring1 for s in systems):
            return True
    goal = {n for n in _carbons(c1) if not ri.NumAtomRings(n)}
    stack = [n for n in _carbons(c0) if not ri.NumAtomRings(n)]
    seen = set(stack)
    while stack:
        a = stack.pop()
        if a in goal:
            return True
        for nb in mol.GetAtomWithIdx(a).GetNeighbors():
            i = nb.GetIdx()
            if (i in seen or i in (c0, c1) or nb.GetAtomicNum() != 6
                    or ri.NumAtomRings(i)):
                continue
            seen.add(i)
            stack.append(i)
    return False


def ester_shares_its_acid_with_another_ester(mol, carbonyl_c: int) -> bool:
    """True when another ester group's acid carbon shares ``carbonyl_c``'s acid
    parent (``ester_carbonyls_share_an_acid_parent``): the molecule is then an
    ester of one polyacid, and a name citing only ``carbonyl_c``'s ester as the
    functional-class ester (the other as an '(alkoxycarbonyl)' prefix) is not its
    PIN (the Blue Book "Fully esterified acids derived from a
    single acid are systematically named by placing the name(s) of the hydroxylic
    component ... in front of the name of the acid component"; 'dimethyl
    butanedioate (PIN)')."""
    try:
        others = [c for c in ester_carbonyl_atoms(mol) if c != carbonyl_c]
        return any(ester_carbonyls_share_an_acid_parent(mol, carbonyl_c, c)
                   for c in others)
    except Exception:  # noqa: BLE001 -- undecidable: do not claim the PIN
        return True


def record_polyacid_monoester_non_pin(mol, carbonyl_c: int, name: Optional[str]) -> None:
    """Label ``name`` below the PIN (``metrics.provenance.record_non_pin_label``)
    when it names ``mol`` as a mono-ester of ``carbonyl_c``'s acid although the
    molecule is an ester of one polyacid (``ester_shares_its_acid_with_another_
    ester``). The name is unchanged; the round trip still judges it."""
    if not name or carbonyl_c is None:
        return
    if ester_shares_its_acid_with_another_ester(mol, carbonyl_c):
        from ..metrics.provenance import record_non_pin_label
        record_non_pin_label(name)


def _organyl_assignment_is_unambiguous(mol, matches, alkyl_names) -> bool:
    """True iff no two ester groups of ``mol`` with different organyl names can swap those organyls and leave the same
    molecule (stereo layer included): then no locant tells one group from another, so the organyl groups of its ester need
    none (the Blue Book "When necessary, locants are cited at the front of the organyl groups";
    'ethyl methyl butanedioate (PIN)', '1-ethyl 4-methyl (2R,3S)-...' when they are needed).

    The stereo layer decides it: the ethyl methyl esters of the meso (2R,3S)-2,3-dimethylbutanedioic acid differ by which
    acid group the ethyl is on and are enantiomers, so 'ethyl methyl (2R,3S)-2,3-dimethylbutanedioate' names both alike;
    so does 'ethyl methyl (3R)-3-methylpentanedioate' (a centre of the acid that is none until the organyls differ). The
    (2R,3R) acid swaps its groups by a rotation: its one name needs no locant. The acid is read with an isotope label on the
    oxygen of each group that says which organyl the group carries; the acid with the labels of two groups exchanged is read
    against the original by canonical SMILES."""
    try:
        marked = Chem.Mol(mol)
        for k, m in enumerate(matches):
            marked.GetAtomWithIdx(m[2]).SetIntProp('_organyl_group', k)
        acid = _build_diacid_from_diester(marked, matches)
        if acid is None:
            return False
        group_o = {a.GetIntProp('_organyl_group'): a.GetIdx() for a in acid.GetAtoms() if a.HasProp('_organyl_group')}
        if len(group_o) != len(matches):
            return False
        names = sorted(set(alkyl_names))
        assigned = [names.index(n) for n in alkyl_names]

        def _key(labels):
            rw = Chem.RWMol(acid)
            for k, label in enumerate(labels):
                rw.GetAtomWithIdx(group_o[k]).SetIsotope(900 + label)
            labelled = rw.GetMol()
            Chem.AssignStereochemistry(labelled, cleanIt=True, force=True)
            return Chem.MolToSmiles(labelled)

        base = _key(assigned)
        for i in range(len(assigned)):
            for j in range(i + 1, len(assigned)):
                if assigned[i] != assigned[j]:
                    swapped = list(assigned)
                    swapped[i], swapped[j] = swapped[j], swapped[i]
                    if _key(swapped) != base:
                        return False
        return True
    except Exception:  # noqa: BLE001 -- undecidable: the locants would be needed
        return False


def name_polyacid_polyester(mol) -> Optional[str]:
    """(the Blue Book): the fully esterified ester of ONE
    polyacid, named 'dimethyl 2-methylbutanedioate' -- the organyl word, multiplied,
    in front of the anion name of the acid component.

    The acid component is built from structure (every ester alkyl stripped,
    ``_build_diacid_from_diester``) and named by the strict pipeline, exactly as the
    ring dicarboxylate path does (``_name_ring_dicarboxylic_diester``); its name must
    carry EVERY acid group as a suffix ('...dioic acid', '...tricarboxylic acid'),
    else the parent is not one polyacid parent and this declines. Scope, fail-closed:
    every ester group of the molecule shares one acid parent, no free acid group,
    stereo-free organyl groups, 2-4 esters. Different organyl groups are "cited in
    alphanumerical order " ('ethyl methyl butanedioate (PIN)', 'ethyl methyl
    propanedioate (PIN)'); "When necessary, locants are cited at the front of the
    organyl groups" ('1,1-diethyl 3-methyl butane-1,1,3-tricarboxylate (PIN)'), which this
    does not build: with different organyl groups it declines unless no exchange of two organyls gives another
    molecule, stereo layer included (``_organyl_assignment_is_unambiguous``: no locant tells one group from another).
    """
    try:
        carbonyls = ester_carbonyl_atoms(mol)
        if not 2 <= len(carbonyls) <= 4:
            return None
        if any(not ester_carbonyls_share_an_acid_parent(mol, carbonyls[0], c)
               for c in carbonyls[1:]):
            return None
        if mol.HasSubstructMatch(_compiled_smarts("[CX3](=O)[OX2H1,OX1-]")):
            return None  # a free acid group is senior (partial ester)
        matches = []
        for m in mol.GetSubstructMatches(_compiled_smarts("[CX3](=O)[OX2][#6]")):
            if m[0] in carbonyls and all(m[0] != x[0] for x in matches):
                matches.append(m)
        if len(matches) != len(carbonyls):
            return None
        alkyl_names = []
        for m in matches:
            _acid_atoms, alkyl_atoms = parse_ester_fragments(mol, m)
            if not alkyl_atoms or any(
                    mol.GetAtomWithIdx(a).HasProp('_CIPCode') for a in alkyl_atoms):
                return None
            alkyl = get_alkyl_fragment_name(mol, alkyl_atoms)
            if not alkyl or ' ' in alkyl or not re.fullmatch(r"[A-Za-z0-9,\-\(\)\[\]]*yl", alkyl):
                return None
            alkyl_names.append(alkyl)
        acid = _build_diacid_from_diester(mol, matches)
        if acid is None:
            return None
        located = len(set(alkyl_names)) > 1 and not _organyl_assignment_is_unambiguous(mol, matches, alkyl_names)
        from ..assembly.composer import assemble_name
        from ..namer import compute_features
        feats = compute_features(acid, Chem.MolToSmiles(acid))
        _diacid_namer()._classify(feats)
        # A substituted propanedioic acid cites no locant: C-2 is its only
        # substitutable carbon, so (the Blue Book, 'chloropropanedioic
        # acid (PIN)') omits the locant of one substituent and ("All
        # locants are omitted for parent compounds when all substitutable hydrogen
        # atoms have the same locant") those of two. The acid composer cites them for
        # most substituents ('2-phenylpropanedioic acid', '2,2-dimethylpropanedioic
        # acid'), so no polyester of a substituted propanedioic acid is built here.
        _chain = list(getattr(feats, "principal_chain", None) or ())
        _acid_c = {m[0] for m in acid.GetSubstructMatches(
            _compiled_smarts("[CX3](=O)[OX2H1]"))}
        if (len(_chain) == 3 and _chain[0] in _acid_c and _chain[-1] in _acid_c
                and acid.GetAtomWithIdx(_chain[1]).GetTotalNumHs() < 2):
            return None
        acid_name = assemble_name(feats, style="pin")
        mult = multiplier_table(4)[len(matches)]
        if not acid_name or not (acid_name.endswith((f"{mult}oic acid", f"{mult}carboxylic acid"))):
            return None
        ate = _acid_name_to_ate(acid_name)
        if ate is None:
            return None
        from collections import Counter
        from ..assembly.naming_utils import alpha_sort_key_total
        counts = Counter(alkyl_names)
        # a lone organyl is a word of its own, whole ('2,3-dihydroxypropyl'); a multiplied one takes the marks of
        words = {a: (_multiplied_organyl(counts[a], a) if counts[a] > 1 else a) for a in counts}
        organyls = " ".join(words[a] for a in sorted(counts, key=alpha_sort_key_total))
        name = f"{organyls} {ate}"
        if located:     # "When necessary, locants are cited at the front of the organyl groups"
            from ..namer import _validity_gate_name_to_smiles
            from .mixed_ester_locants import located_organyl_words
            name = located_organyl_words(mol, alkyl_names, ate, alpha_sort_key_total, _validity_gate_name_to_smiles,
                                         chain_length=len(_chain))
            if not name:
                return None
        # The acid component is named by a gate-free intermediate namer, whose raw
        # composer output can describe another molecule ('2-(1-aminoethyl)butane-
        # dioic acid' for the 1-aminoethylidene acid). Ship the polyester name only
        # when OPSIN reads it back to the input by full InChI; otherwise decline, so
        # a caller keeps its own (labelled) name instead of losing it to a rejected
        # one.
        from ..validation.opsin_roundtrip import opsin_roundtrip_check
        if not opsin_roundtrip_check(Chem.MolToSmiles(mol), name).get("passed"):
            return None
        return name
    except Exception:  # noqa: BLE001 -- a producer bug must never crash naming
        return None


def _get_dioate_name(backbone_length: int) -> str:
    """
    Get the dioate suffix name for a dicarboxylic acid ester.

    Checks trivial diacid names first, then falls back to systematic.

    Args:
        backbone_length: Number of carbons in the diacid backbone
                         (including both carbonyl carbons)

    Returns:
        Dioate name (e.g., "oxalate", "propanedioate", "hexanedioate")
    """
    # Check for trivial diacid name
    trivial_acid = BACKBONE_LENGTH_TO_TRIVIAL.get(backbone_length)
    if trivial_acid and trivial_acid in TRIVIAL_DIACID_TO_DIOATE:
        return TRIVIAL_DIACID_TO_DIOATE[trivial_acid]

    # Systematic: get_chain_prefix(N) + "anedioate"
    prefix = get_chain_prefix(backbone_length)
    return f"{prefix}anedioate"


# ============================================================================
# Polyol Polyester Naming (IUPAC)
# ============================================================================
#
# Fully-esterified polyols (triacetin, triglycerides) are named using
# acyloxy prefixes on the polyol backbone:
#   "locants-multiplier(acyloxy)parent"
#
# Examples:
#   triacetin -> "1,2,3-tri(acetyloxy)propane"
#   mixed triester -> "1,3-di(acetyloxy)-2-(propanoyloxy)propane"


#: the namespace of the record of the functional class names of polyesters of identical acid components that
#: ``_try_functional_class_diol_diester`` built in this naming call: names whose anion is multiplied, which no choice among the
#: chains of the acid components can alter. Kept in the scope of the naming call (``assembly.memo.side_put``), keyed
#: by the structure and the name, so that no call of a process reads what an earlier one noted
_CLASS_NAMED_POLYESTERS = "class_named_polyester"


def _polyester_record_key(mol, name: str) -> tuple:
    return (Chem.MolToSmiles(mol), name)


def is_class_named_polyester(name: Optional[str], mol=None) -> bool:
    """True when ``name`` is a functional class name of a polyester of identical acid components that
    :func:`_try_functional_class_diol_diester` built for ``mol`` in this naming call ('(4-chloro-1,3-phenylene)bis(methylene)
    diacetate'). The anion of such a name is the multiplied acid component: the molecule has no choice among the chains of
    its acid components (identical, and bearing no ring prefix of the alcoholic component) for "Selection of the
    principal chain" to settle, so ``perception.chains.chain_parent_prefix_seniority`` has nothing to say about it."""
    if not name or mol is None:
        return False
    from ..assembly.memo import side_get
    return bool(side_get(_CLASS_NAMED_POLYESTERS, _polyester_record_key(mol, name)))


def _try_functional_class_diol_diester(mol, ester_matches: list) -> Optional[str]:
    """The functional class name of a polyester of identical acid components (see :func:`_functional_class_polyester`),
    noted as built by this producer."""
    name = _functional_class_polyester(mol, ester_matches)
    if name:
        from ..assembly.memo import side_put
        side_put(_CLASS_NAMED_POLYESTERS, _polyester_record_key(mol, name), True)
    return name


def _alcohol_side_has_stereocentre(mol, ester_matches: list) -> bool:
    """True when an atom outside the acid components of the ester groups (what each carbonyl carbon reaches without
    passing an ester oxygen) is a tetrahedral stereocentre of the drawing."""
    ester_oxygens = {m[2] for m in ester_matches}
    acid_side = set()
    stack = [m[0] for m in ester_matches]
    while stack:
        a = stack.pop()
        if a in acid_side:
            continue
        acid_side.add(a)
        stack.extend(n.GetIdx() for n in mol.GetAtomWithIdx(a).GetNeighbors()
                     if n.GetIdx() not in ester_oxygens and n.GetIdx() not in acid_side)
    return any(a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED and a.GetIdx() not in acid_side
               for a in mol.GetAtoms())


def _functional_class_polyester(mol, ester_matches: list) -> Optional[str]:
    """/ a symmetric diol diester (two IDENTICAL acyl
    groups esterifying a divalent acyclic diol) is the functional-class
    multiplicative PIN '<diol-diyl> di<acid>oate' (ethane-1,2-diyl diacetate),
    NOT the substitutive bis(acyloxy) form.

    "Polyesters formed from a single 'alcoholic' component", (the Blue Book):
    "When anions are identical functional class multiplicative nomenclature is used ... Multiplicative prefixes
    'di', 'tri', etc. are used when anions are unsubstituted; when substituted, prefixes 'bis', 'tris', etc." --
    'propane-1,2,3-triyl triacetate (PIN)', so the polyol of three to six identical esters is named the same way
    ('butane-1,2,3,4-tetrayl tetraacetate'; the book prints no example above three, the rule has no limit).

    The acid of each group is the one the acyl namer names. Where it has no word (the heterocyclic ring acids,
    'pyridine-4-carboxylic acid') the acid is read from its structure as the hub groups' is (``anion_of_free_acid``): the
    multiplicative name is then the name of the rule, and the substitutive '2-[(pyridine-4-carbonyl)oxy]ethyl
    pyridine-4-carboxylate' of the producers below is not (with identical anions the functional class
    multiplicative name is used). Such a name is read back by OPSIN here before it is returned, and carries the PIN label
    only where its anion is plain (``_acid_substitution``); a ring system of several rings is named below the PIN.

    Fail-closed scope: two to six esters, identical acyl fragments, a clean
    acyclic polyol backbone (unbranched, the attachment carbons carrying the ester oxygens),
    carrying no other substituents. Returns the PIN or None (fall through).
    """

    if len(ester_matches) not in _POLYOL_VALENCE:
        return None
    from .isotope_alternative import alternative_skeleton_active
    if alternative_skeleton_active():
        return None             # no offer in the second skeleton of the isotope decorator (``rules.isotope_alternative``)

    ester_oxygens = set()
    carbonyl_carbons = set()
    for match in ester_matches:
        ester_oxygens.add(match[2])
        carbonyl_carbons.add(match[0])
    exclude = ester_oxygens | carbonyl_carbons

    # (1) identical acyl groups (as '-oate' anion names). The acid is named with
    # its substituents (anhydrides._name_acyl_acid, the producer of the anhydride
    # acid words): the bare carbon count of get_acid_fragment_name read
    # ClCH2-CO- as 'acetic', a different acid.
    from .anhydrides import _name_acyl_acid
    anions = []
    substituted = False
    plain = True
    read_from_structure = False
    for c_c, c_o, e_o, alk_c in ester_matches:
        acid_name, sub = _name_acyl_acid(mol, c_c, e_o, c_o)
        anion = _acid_name_to_ate(acid_name + " acid") if acid_name else None
        if anion is None:
            # an acid the acyl namer has no word for (a heterocyclic ring acid, 'pyridine-4-carboxylic acid') is read
            # from its structure as the acid of the hub groups is (``anion_of_free_acid``): the free acid named and
            # its anion multiplied, so the name is the functional class one and no substitutive one
            acid_smi = _severed_acid_smiles(mol, [(c_c, c_o, e_o, alk_c)], [(e_o, alk_c)])
            from .hub_group_esters import anion_of_free_acid
            read = anion_of_free_acid(acid_smi) if acid_smi else None
            if read is None:
                return None
            anion, sub, plain_acid = read
            plain = plain and plain_acid
            read_from_structure = True
        substituted = substituted or sub
        anions.append(anion)
    if len(set(anions)) != 1:
        return None

    # (2) name the diol residue as a divalent -diyl group with attachment locants. A residue that is not a bare
    #     alkane chain (a substituted or unsaturated chain, a ring, or arms joined by a ring or a hetero atom) is a
    # multivalent organyl group named as the central multiplicative group is (
    #): '2-chloropropane-1,3-diyl', '1,2-phenylenebis(methylene)', 'oxydi(ethane-2,1-diyl)'.
    diyl = _polyol_organyl_name(mol, [m[3] for m in ester_matches], ester_oxygens,
                                exclude)
    if diyl is not None and _alcohol_side_has_stereocentre(mol, ester_matches):
        diyl = None     # the bare '<alkane>-diyl' cites no configuration: the group reader states it
    if diyl is None:
        from .multiplicative_general import name_ester_organyl_group
        diyl = name_ester_organyl_group(mol, ester_matches)
    if diyl is None:
        return None

    # (3) multiplied acid anion: 'di' + 'acetate' -> 'diacetate' (
    #     'di' before a consonant, no elision); a substituted anion takes 'bis'
    # (the Blue Book; 'propane-1,3-diyl
    # bis(chloroacetate) (PIN)').
    count = len(ester_matches)
    name = f"{diyl} {_multiplied_anion(anions[0], count, substituted)}"
    if read_from_structure:
        # the acid of this name was not read by the acyl namer, so no word of it is certain but that of a plain anion
        # (``anion_of_free_acid``): the label stays below the PIN for any other, and the read-back is run here, so
        # that a refused candidate leaves the caller its own name
        from ..validation.opsin_roundtrip import opsin_roundtrip_check
        if opsin_roundtrip_check(Chem.MolToSmiles(mol), name).get("passed") is not True:
            return None
        if not plain:
            from ..metrics.provenance import record_non_pin_label
            record_non_pin_label(name)
    return name


_POLYOL_VALENCE = {2: "diyl", 3: "triyl", 4: "tetrayl", 5: "pentayl", 6: "hexayl"}
_POLYOL_MULTIPLIER = multiplier_table(6)
_POLYOL_COMPLEX_MULTIPLIER = multiplier_table(6, kind="complex")


def _is_clean_alkane_backbone(mol, ordered: list, ester_oxygens: set) -> bool:
    """True iff the chain ``ordered`` is a bare alkane: carbons only, none aromatic, every bond to a heavy atom a single
    bond, and every heavy neighbour of a chain atom is another chain atom or one of ``ester_oxygens``. A name built on
    '<alkane>ane' with acyloxy prefixes holds nothing else, so a chain with a double bond, a halogen, a hydroxy group or a
    ring heteroatom beside it is named without those atoms ('1,3-bis(acetyloxy)propane' for 2-chloropropane-1,3-diyl
    diacetate, another molecule)."""
    allowed = set(ordered) | set(ester_oxygens)
    for idx in ordered:
        atom = mol.GetAtomWithIdx(idx)
        if atom.GetSymbol() != 'C' or atom.GetIsAromatic():
            return False
        for bond in atom.GetBonds():
            nbr = bond.GetOtherAtom(atom)
            if nbr.GetAtomicNum() <= 1:
                continue
            if nbr.GetIdx() not in allowed or bond.GetBondTypeAsDouble() != 1.0:
                return False
    return True


def _multiplied_anion(anion: str, count: int, substituted: bool) -> str:
    """The multiplied anion words of a functional class polyester name, ``count`` identical anions.

    (the Blue Book): "Multiplicative prefixes 'di', 'tri', etc. are used when anions are
    unsubstituted; when substituted, prefixes 'bis', 'tris', etc. are used" ('ethane-1,2-diyl diacetate (PIN)',
    'propane-1,3-diyl bis(chloroacetate) (PIN)'). The anion is enclosed where puts a multiplied component in
    marks: "(e) functionalized parent hydrides with locants" ('di(benzene-1-sulfonic acid)') and "(f) simple
    components containing brackets"; a substituted anion takes the marks of. The mark is the one
    gives after the marks the anion already holds, the parentheses of a stereodescriptor counted (
    ): 'di[(3E,5E)-hepta-3,5-dienoate]', 'bis[(2S)-2-chloropropanoate]', 'di(prop-2-enoate)' as the salts
    word it ('zinc di(prop-2-enoate)').

    An anion with no locant and no mark that begins with a multiplying prefix ('dodecanoate', 'octadecanoate') is joined
    as it was before this primitive: (d) enclose it ('di(pentanal)', 'di(decanoic acid)';
    'alumanetriyl tri(octadecanoate)') and the book prints it bare in GLYCERIDES ('propane-1,2,3-triyl
    trioctadecanoate', with no PIN label), so the spelling is not certain (``name_polyvalent_group_ester``
    leaves such a name below the PIN)."""
    from ..assembly.naming_utils import apply_enclosing_marks
    if substituted:
        return f"{_POLYOL_COMPLEX_MULTIPLIER[count]}{apply_enclosing_marks(anion, -1)}"
    if any(ch.isdigit() or ch in "([{" for ch in anion):
        return f"{_POLYOL_MULTIPLIER[count]}{apply_enclosing_marks(anion, -1)}"
    return f"{_POLYOL_MULTIPLIER[count]}{anion}"


def _polyol_organyl_name(mol, attach_atoms: list, ester_oxygens: set,
                         exclude: set) -> Optional[str]:
    """'<alkane>-<locants>-<n>yl' for a clean acyclic polyol residue: an unbranched
    saturated carbon chain whose only heavy neighbours are its own atoms and the
    ester oxygens (two on one carbon for an acylal: 'ethane-1,1-diyl
    dibutanoate (PIN)', the Blue Book); the attachment locants as low as
    possible. None for any other residue."""
    if len(attach_atoms) not in _POLYOL_VALENCE:
        return None
    backbone = _find_polyol_backbone(mol, list(attach_atoms), exclude)
    if backbone is None or len(backbone) < 2:
        return None
    ordered = _order_backbone_chain(mol, backbone, exclude)
    if ordered is None:
        return None
    # Fail closed if any backbone carbon carries a heavy substituent outside the
    # backbone / the ester oxygens (keep it a clean unsubstituted polyol).
    if not _is_clean_alkane_backbone(mol, ordered, ester_oxygens):
        return None
    n = len(ordered)
    parent_prefix = get_chain_prefix(n)
    if not parent_prefix:
        return None
    fwd = {idx: i + 1 for i, idx in enumerate(ordered)}
    rev = {idx: n - i for i, idx in enumerate(ordered)}
    fwd_locs = sorted(fwd[a] for a in attach_atoms)
    rev_locs = sorted(rev[a] for a in attach_atoms)
    locs = fwd_locs if fwd_locs <= rev_locs else rev_locs
    return (f"{parent_prefix}ane-{render_locants(locs)}-"
            f"{_POLYOL_VALENCE[len(attach_atoms)]}")


def name_polyol_identical_inorganic_ester(mol, attach_atoms: list, ester_oxygens: set,
                                          group_atoms: set, anion: str) -> Optional[str]:
    """(the Blue Book): "When anions are identical functional
    class multiplicative nomenclature is used" ('ethane-1,2-diyl diacetate (PIN)',
    ; 'propane-1,2,3-triyl triacetate (PIN)'); esters of noncarbon
    acids "are named in the same way as esters of organic acids" (
    ): 'ethane-1,2-diyl dinitrite', 'propane-1,2,3-triyl trinitrate'.

    ``attach_atoms`` are the polyol carbons bearing the ester oxygens, and
    ``group_atoms`` every atom of the inorganic anion groups (ester oxygens
    included). The molecule must be the polyol residue plus those groups and
    nothing else; otherwise None."""
    exclude = set(group_atoms)
    organyl = _polyol_organyl_name(mol, list(attach_atoms), set(ester_oxygens), exclude)
    if organyl is None:
        return None
    backbone = _find_polyol_backbone(mol, list(attach_atoms), exclude)
    if set(range(mol.GetNumAtoms())) != (backbone | set(group_atoms)):
        return None
    return f"{organyl} {_POLYOL_MULTIPLIER[len(attach_atoms)]}{anion}"


def _ester_cut_components(mol, ester_matches: list):
    """Split the molecule at every ester ``carbonyl_C -- ester_O`` single bond
    and return the connected components (each a ``set`` of atom indices).

    The ester oxygen stays on the ALCOHOL side of the cut (it is the alcohol's
    former -OH oxygen); the carbonyl oxygen (=O) stays on the ACID side. So a
    component that contains one or more carbonyl carbons and no ester oxygen is
    an *acid unit*; one that contains one or more ester oxygens and no carbonyl
    carbon is an *alcohol unit*. Deterministic (iterates atom indices in order).
    """
    cut = set()
    for m in ester_matches:
        cut.add((m[0], m[2]))
        cut.add((m[2], m[0]))
    seen = set()
    comps = []
    for a in range(mol.GetNumAtoms()):
        if a in seen:
            continue
        stack = [a]
        comp = set()
        while stack:
            x = stack.pop()
            if x in seen:
                continue
            seen.add(x)
            comp.add(x)
            for nbr in mol.GetAtomWithIdx(x).GetNeighbors():
                nid = nbr.GetIdx()
                if (x, nid) in cut:
                    continue
                if nid not in seen:
                    stack.append(nid)
        comps.append(comp)
    return comps


def name_symmetric_multiplicative_diacid_diester(
    mol, ester_matches: list
) -> Optional[str]:
    """-- functional-class MULTIPLICATIVE ester name for a fully
    esterified, SYMMETRIC di-ester built from two identical DIBASIC acid units
    bridged by one central symmetric divalent diol and capped by two identical
    monovalent alcohols, e.g.

        CH3-O-CO-CH2-CH2-CO-O-CH2-CH2-O-CO-CH2-CH2-CO-O-CH3
        -> 'dimethyl ethane-1,2-diyl dibutanedioate' (PIN)

    (the Blue Book) "Polyester names formed by using
    functional class multiplicative nomenclature": "Symmetrical esters are named
    by including the organyl constituent in the multiplied anion component
    name." The bi-/polyvalent central group is cited as the LAST organyl group,
    as a separate word immediately before the multiplied anion name (
    the Blue Book); the monovalent terminal organyl groups are cited first.

    This is the PIN ONLY because no senior characteristic group survives -- every
    acid is esterified, so the seniority layer sets principal_group == "ester"
    and the molecule reaches the ester dispatcher at all. When a free -COOH (or
    any group senior to the ester) survives, principal_group is that group, the
    molecule never reaches here, and the substitutive acyloxy-prefix name stays
    the PIN (the Blue Book). This builder therefore cannot
    flip a surviving-suffix ester row.

    Fail-closed scope (returns None -> caller falls through to the existing
    substitutive/independent cascade UNCHANGED): anything but exactly two
    identical clean-linear-saturated dibasic acid units + exactly one clean
    acyclic symmetric divalent diol bridging them + exactly two identical
    monovalent terminal alcohols. The constructed name is finally RT-gated
    (OPSIN offer): only returned when it round-trips to the input structure, so
    it is 0-wrong and never relaxes anything without a working OPSIN.
    """
    if len(ester_matches) != 4:
        return None

    carbonyl_cs = {m[0] for m in ester_matches}
    ester_os = {m[2] for m in ester_matches}
    exclude = carbonyl_cs | ester_os

    comps = _ester_cut_components(mol, ester_matches)
    acid_units = []
    alcohol_units = []
    for comp in comps:
        has_cc = bool(comp & carbonyl_cs)
        has_eo = bool(comp & ester_os)
        if has_cc and not has_eo:
            acid_units.append(comp)
        elif has_eo and not has_cc:
            alcohol_units.append(comp)
        elif has_cc and has_eo:
            # A single component holding both an acid and an alcohol end is not
            # the clean multiplicative shape (e.g. a spectator ring/ether links
            # them) -- decline.
            return None

    # --- Acid units: exactly two identical clean saturated DIBASIC acids ------
    if len(acid_units) != 2:
        return None
    dioate_name = None
    for comp in acid_units:
        ccs = sorted(comp & carbonyl_cs)
        if len(ccs) != 2:
            return None  # not dibasic
        backbone = _find_backbone_carbons(mol, ccs[0], ccs[1], ester_os)
        if backbone is None:
            return None
        comp_carbons = {
            i for i in comp if mol.GetAtomWithIdx(i).GetSymbol() == 'C'
        }
        if comp_carbons != set(backbone):
            return None  # branched / substituted diacid -> decline
        comp_oxygens = [
            i for i in comp if mol.GetAtomWithIdx(i).GetSymbol() == 'O'
        ]
        if len(comp_oxygens) != 2:
            return None  # only the two carbonyl =O may remain
        for i in comp:
            if mol.GetAtomWithIdx(i).GetSymbol() not in ('C', 'O'):
                return None  # heteroatom in the acid backbone -> decline
        # Saturated backbone only (_get_dioate_name ignores unsaturation, so a
        # fumarate/maleate diester would otherwise be mis-stemmed; RT would
        # catch it, but decline early).
        bset = set(backbone)
        for bond in mol.GetBonds():
            a1, a2 = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            if a1 in bset and a2 in bset and bond.GetBondTypeAsDouble() != 1.0:
                return None
        name = _get_dioate_name(len(backbone))
        if dioate_name is None:
            dioate_name = name
        elif dioate_name != name:
            return None  # the two acids differ -> not multiplicative

    # --- Alcohol units: one central divalent diol + two monovalent terminals --
    central = [c for c in alcohol_units if len(c & ester_os) >= 2]
    terminals = [c for c in alcohol_units if len(c & ester_os) == 1]
    if len(central) != 1 or len(terminals) != 2:
        return None
    central_comp = central[0]
    if len(central_comp & ester_os) != 2:
        return None  # only a DIvalent central group is handled here

    # The central diol must BRIDGE the two different acid units (one bond to
    # each) -- otherwise it is not the symmetric multiplicative topology.
    central_matches = [m for m in ester_matches if m[2] in central_comp]
    bridged = set()
    for m in central_matches:
        for ai, comp in enumerate(acid_units):
            if m[0] in comp:
                bridged.add(ai)
    if len(bridged) != 2:
        return None

    # Name the central diol as a clean acyclic '-diyl' group (reuses the diol
    # logic of _try_functional_class_diol_diester).
    backbone_start = [m[3] for m in central_matches]
    diol_bb = _find_polyol_backbone(mol, backbone_start, exclude)
    if diol_bb is None or len(diol_bb) < 2:
        return None
    ordered = _order_backbone_chain(mol, diol_bb, exclude)
    if ordered is None:
        return None
    bset = set(ordered)
    allowed = bset | ester_os
    for idx in ordered:
        atom = mol.GetAtomWithIdx(idx)
        if atom.GetSymbol() != 'C':
            return None
        for nbr in atom.GetNeighbors():
            if nbr.GetAtomicNum() <= 1:
                continue
            if nbr.GetIdx() not in allowed:
                return None  # substituted / hetero central group -> decline
    n = len(ordered)
    diol_prefix = get_chain_prefix(n)
    if not diol_prefix:
        return None
    fwd = {idx: i + 1 for i, idx in enumerate(ordered)}
    rev = {idx: n - i for i, idx in enumerate(ordered)}
    attach = [m[3] for m in central_matches]
    fwd_locs = sorted(fwd[a] for a in attach)
    rev_locs = sorted(rev[a] for a in attach)
    locs = fwd_locs if fwd_locs <= rev_locs else rev_locs
    diyl = f"{diol_prefix}ane-{render_locants(locs)}-diyl"

    # Name the two terminal monovalent alcohols; require them IDENTICAL
    # (symmetric case). name_independent_esters / handle the
    # unsymmetrical case; keep this builder narrow.
    term_names = []
    for comp in terminals:
        tmatch = next(m for m in ester_matches if m[2] in comp)
        _acid_atoms, alkyl_atoms = parse_ester_fragments(mol, tmatch)
        if not alkyl_atoms:
            return None
        tname = get_alkyl_fragment_name(mol, alkyl_atoms)
        if not tname:
            return None
        term_names.append(tname)
    if len(set(term_names)) != 1:
        return None  # unsymmetrical terminals -> out of this builder's scope

    # Multipliers: the terminal-organyl multiplier follows /and
    # the hyphen/enclosure rules, so route it through the shared
    # multiplied_component helper rather than a bare 'di' concat: 'dimethyl'
    # (simple), 'di-tert-butyl' (italic-led, hyphen, no parens),
    # 'di(propan-2-yl)' (locanted -> enclosed), 'bis(2-methylpropyl)'
    # (substituted -> bis + enclosed). BB: 'di(propan-2-yl) disulfite',
    # 'bis(2-methylpropyl)...'. The acid-side 'di' stays a plain concat
    # (the diacid stem is a simple word). Two acids, two identical terminals.
    from ..assembly.naming_utils import (
        enclose_if_compound as _enclose_if_compound,
        multiplied_component as _multiplied_component,
    )
    _term = _multiplied_component(
        2, term_names[0], _enclose_if_compound(term_names[0]))
    candidate = f"{_term} {diyl} di{dioate_name}"

    # RT gate (offer): only route to functional-class when the name round-trips
    # to the input structure. Fail closed (no JVM / unparseable / mismatch)
    # so the caller keeps the current substitutive output. See.
    try:
        from ..validation.opsin_roundtrip import opsin_roundtrip_check
        smiles = Chem.MolToSmiles(mol)
        if not smiles:
            return None
        if opsin_roundtrip_check(smiles, candidate).get("passed") is True:
            return candidate
    except Exception:  # fail-closed: never emit an unverified functional-class name
        return None
    return None


def name_polyol_polyester(mol, ester_matches: list) -> Optional[str]:
    """
    Name a fully-esterified polyol compound using acyloxy prefixes.

    Identifies the polyol backbone, determines acyloxy prefixes for each
    ester group, and assembles the name with locants and multipliers.

    Args:
        mol: RDKit Mol object
        ester_matches: List of ester SMARTS match tuples
                       (carbonyl_c, carbonyl_o, ester_o, alkyl_c)

    Returns:
        Name string (e.g., "1,2,3-tri(acetyloxy)propane"), or None on failure.
    """

    if len(ester_matches) < 2:
        return None

    # Collect structural data from each ester match
    ester_oxygens = set()
    carbonyl_carbons = set()
    for match in ester_matches:
        ester_oxygens.add(match[2])
        carbonyl_carbons.add(match[0])

    # Find backbone: BFS from backbone carbons through C-C bonds only,
    # excluding ester oxygens and carbonyl carbons
    exclude = ester_oxygens | carbonyl_carbons
    backbone_start_atoms = [match[3] for match in ester_matches]  # alkyl_c per ester

    # BFS to find full backbone
    backbone = _find_polyol_backbone(mol, backbone_start_atoms, exclude)
    if backbone is None or len(backbone) < 2:
        return None

    # Order backbone as a linear chain (find two endpoints with degree 1 within backbone)
    ordered = _order_backbone_chain(mol, backbone, exclude)
    if ordered is None:
        return None
    # The parent is the bare alkane with the acyloxy groups as its only prefixes ("Esters cited as
    # prefixes", the Blue Book): a backbone with an atom or a bond that name does not hold is no backbone of it.
    if not _is_clean_alkane_backbone(mol, ordered, ester_oxygens):
        return None

    backbone_length = len(ordered)
    parent_prefix = get_chain_prefix(backbone_length)
    if not parent_prefix:
        return None
    parent_name = parent_prefix + "ane"

    # Map backbone atom index -> 1-based locant
    locant_map = {atom_idx: i + 1 for i, atom_idx in enumerate(ordered)}

    # For each ester, get the acyloxy prefix and the attachment locant
    ester_info = []  # list of (locant, acyloxy_prefix)
    for match in ester_matches:
        carbonyl_c = match[0]
        ester_o = match[2]
        alkyl_c = match[3]  # backbone attachment point

        # Get acid fragment for this ester
        acid_atoms = _bfs_fragment(mol, carbonyl_c, exclude_atom=ester_o)
        acid_name = get_acid_fragment_name(mol, acid_atoms)
        if not acid_name:
            return None
        # The carbon-count name of get_acid_fragment_name drops the acid's own
        # substituents ('acetic' for ClCH2-CO-, a different molecule): decline
        # unless the acid named with its substituents is that same bare acid.
        from .anhydrides import _name_acyl_acid
        _full, _sub = _name_acyl_acid(mol, carbonyl_c, ester_o, match[1])
        if _sub or _full != acid_name:
            return None
        acyloxy = get_acyloxy_prefix(acid_name)

        # Get locant for attachment
        locant = locant_map.get(alkyl_c)
        if locant is None:
            return None
        ester_info.append((locant, acyloxy))
    # Different acids: "## When anions are different, two methods are used" (the Blue Book),
    # (1) the anion names after the polyol group or (2) one principal anion with the other ester groups as prefixes of
    # its organyl group ('(formyloxy)methyl acetate'); the bare alkane with every ester as a prefix is neither, so this
    # fallback declines and the method (2) name of the other routes stands ('2-[(but-2-ynoyl)oxy]ethyl benzoate').
    if len({acyloxy for _locant, acyloxy in ester_info}) > 1:
        return None

    # Group by acyloxy prefix
    from collections import defaultdict
    groups = defaultdict(list)
    for locant, acyloxy in ester_info:
        groups[acyloxy].append(locant)

    # Sort groups alphabetically by acyloxy prefix name
    sorted_groups = sorted(groups.items(), key=lambda x: x[0])

    # Build prefix parts using format_substituent_prefix for proper
    # IUPAC parenthesization (acyloxy = compound prefix = bis/tris)
    from ..assembly.naming_utils import format_substituent_prefix
    parts = []
    for acyloxy, locants in sorted_groups:
        locants.sort()
        count = len(locants)
        parts.append(format_substituent_prefix(acyloxy, locants, count))

    # Check if we can simplify by trying lowest locants numbering
    # Try reverse numbering and pick whichever gives lower first-point-of-difference
    reverse_locant_map = {atom_idx: backbone_length - i
                          for i, atom_idx in enumerate(ordered)}
    reverse_info = []
    for match in ester_matches:
        alkyl_c = match[3]
        locant = reverse_locant_map.get(alkyl_c)
        if locant is None:
            break
        # Reuse same acyloxy prefix
        acid_atoms = _bfs_fragment(mol, match[0], exclude_atom=match[2])
        acid_name = get_acid_fragment_name(mol, acid_atoms)
        if not acid_name:
            return None
        acyloxy = get_acyloxy_prefix(acid_name)
        reverse_info.append((locant, acyloxy))

    if len(reverse_info) == len(ester_info):
        # Compare locant sets for first-point-of-difference
        forward_locants = sorted(loc for loc, _ in ester_info)
        reverse_locants = sorted(loc for loc, _ in reverse_info)
        if reverse_locants < forward_locants:
            # Use reverse numbering
            groups_rev = defaultdict(list)
            for locant, acyloxy in reverse_info:
                groups_rev[acyloxy].append(locant)

            sorted_groups_rev = sorted(groups_rev.items(), key=lambda x: x[0])
            parts = []
            for acyloxy, locants in sorted_groups_rev:
                locants.sort()
                count = len(locants)
                parts.append(format_substituent_prefix(acyloxy, locants, count))

    # Assemble: join parts with hyphens, append parent name
    prefix_str = "-".join(parts)
    name = f"{prefix_str}{parent_name}"
    # A fully esterified polyol cited with its esters as 'acyloxy' prefixes on
    # the bare hydride is not the PIN: (the Blue Book) cites
    # an ester as a prefix only "when [...] another group is present that has
    # priority for citation as the principal group or when all ester groups
    # cannot be described by the methods prescribed for naming esters", and
    # gives polyol esters such a method ('propane-1,2,3-triyl
    # triacetate (PIN)'; "Method (1) generates preferred IUPAC
    # names", 'propane-1,2,3-triyl 1,2-diacetate 3-propanoate (PIN)').
    # This is the fallback after the functional-class builder declined; the
    # name is valid and round-trip verified, so it still ships, and the
    # name-scoped record keeps it off pin_verified. TRIAGE g3 C10b.
    from ..metrics.provenance import record_non_pin_fragment
    record_non_pin_fragment(name)
    return name


def _find_polyol_backbone(mol, start_atoms: list, exclude: set) -> Optional[set]:
    """
    BFS from backbone start atoms through C-C bonds to find the full backbone.

    Args:
        mol: RDKit Mol object
        start_atoms: List of atom indices that are known backbone carbons
        exclude: Set of atom indices to exclude (ester oxygens, carbonyl carbons)

    Returns:
        Set of backbone atom indices, or None if not all start atoms connected.
    """
    if not start_atoms:
        return None

    visited = set()
    queue = deque(start_atoms)
    visited.update(start_atoms)

    while queue:
        current = queue.popleft()
        atom = mol.GetAtomWithIdx(current)
        for neighbor in atom.GetNeighbors():
            nbr_idx = neighbor.GetIdx()
            if nbr_idx in visited or nbr_idx in exclude:
                continue
            if neighbor.GetSymbol() != 'C':
                continue
            visited.add(nbr_idx)
            queue.append(nbr_idx)

    # Verify all start atoms are in the connected set
    for sa in start_atoms:
        if sa not in visited:
            return None

    return visited


def _order_backbone_chain(mol, backbone: set, exclude: set) -> Optional[list]:
    """
    Order backbone atoms as a linear chain from one end to the other.

    Finds endpoint atoms (those with only 1 backbone neighbor) and
    traverses from one endpoint to the other.

    Args:
        mol: RDKit Mol object
        backbone: Set of backbone atom indices
        exclude: Set of atom indices to exclude from neighbor counting

    Returns:
        Ordered list of backbone atom indices, or None if not a linear chain.
    """
    # Build adjacency within backbone
    adj = {idx: [] for idx in backbone}
    for idx in backbone:
        atom = mol.GetAtomWithIdx(idx)
        for neighbor in atom.GetNeighbors():
            nbr_idx = neighbor.GetIdx()
            if nbr_idx in backbone:
                adj[idx].append(nbr_idx)

    # A chain is a path: no atom has more than two backbone neighbours and the atoms are joined by one bond fewer than
    # their number. A walk that reaches every atom proves neither: the walk of an ortho-phenylene with a chain on each
    # side covers the six ring atoms with the ring-closing bond left out, and the name read the ring as a chain
    # ('1,9-bis(acetyloxy)nonane', C13H24O4, for 2-[2-(acetyloxy)ethyl]benzyl acetate, C13H16O4).
    if (any(len(nbrs) > 2 for nbrs in adj.values())
            or sum(len(nbrs) for nbrs in adj.values()) != 2 * (len(backbone) - 1)):
        return None

    # Find endpoints (degree 1 in backbone)
    endpoints = [idx for idx in backbone if len(adj[idx]) == 1]
    if len(endpoints) < 2:
        # Not a linear chain (could be cyclic backbone or single atom)
        if len(backbone) == 1:
            return list(backbone)
        return None

    # Traverse from first endpoint
    ordered = []
    visited = set()
    current = endpoints[0]
    while current is not None:
        ordered.append(current)
        visited.add(current)
        next_atom = None
        for nbr in adj[current]:
            if nbr not in visited:
                next_atom = nbr
                break
        current = next_atom

    if len(ordered) != len(backbone):
        return None  # Not a simple linear chain

    return ordered
