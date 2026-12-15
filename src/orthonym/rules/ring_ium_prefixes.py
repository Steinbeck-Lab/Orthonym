"""The '-ium' name of a protonated ring nitrogen whose neutral molecule takes a suffix ('4-carboxypiperidin-1-ium').

(the Blue Book) ranks '6 Cations' before '7 Acids' and every later class, so the ring
cation is the principal characteristic group: the parent is the ring hydride with the '-ium' suffix (
), and a group the neutral molecule names as a suffix is cited as a prefix ('4-carboxy-1-methylpyridin-1-ium
chloride (PIN)', an acyl group on a ring nitrogen is an 'acyl' prefix of the ring-ium parent,
). The neutral name cannot be reused here: its suffix ('piperidine-4-carboxylic acid') or its other parent (the
pseudoketone '2-ethoxy-1-(4-ethylpiperazin-1-yl)ethan-1-one') does not hold the '-ium'. The name is built in one
numbering of the ring, as for a ring cation with no hydrogen (``ions._emit_ring_cumulative_suffix``, DEMOTE): the
cation's low locant, then the prefixes, every substituent of the ring a prefix, the bare ring the stem.
"""
import re


def ring_ium_with_prefixes(mol, ring_mol, ring_system, center_idx: int) -> str:
    """'4-(ethoxyacetyl)-1-ethylpiperazin-1-ium' for the protonated ring nitrogen ``center_idx`` of ``mol``, else ''.

    ``ring_mol`` is ``mol`` with that nitrogen neutral, index-preserving; it is numbered (a protonated ring atom
    read on ``mol`` looks like the indicated hydrogen of a parent). Declined for a stem with an indicated
    hydrogen, which this composition cannot place."""
    from .ions import _elide_terminal_e, _join_prefix_stem, _p74_bare_ring_stem, _p74_ring_substituent_prefix
    from .ring_cation_hydro import ring_cation_locants
    if mol.GetAtomWithIdx(center_idx).GetSymbol() != 'N' or not mol.GetAtomWithIdx(center_idx).GetTotalNumHs():
        return ''
    if _tautomer_competes(mol, ring_system, center_idx):
        return ''
    try:
        locants, indicated_h = ring_cation_locants(ring_mol, ring_system, center_idx)
    except (RuntimeError, ValueError, KeyError, IndexError):
        return ''
    if not locants or center_idx not in locants or indicated_h is not None:
        return ''
    prefix = _p74_ring_substituent_prefix(mol, ring_system, locants, set())
    if not prefix:
        return ''
    from .ring_ion_stereo import ring_stereo_front     # the bare ring's block is not the ion's
    stem, front = ring_stereo_front(mol, _p74_bare_ring_stem(mol, ring_system, center_idx), locants)
    if not stem or re.match(r'^\d+[Hh]-', stem):
        return ''
    name = f"{front}{_join_prefix_stem(prefix, _elide_terminal_e(stem))}-{locants[center_idx]}-ium"
    if not _stem_agrees(mol, ring_system, locants, stem) and _reads_back(name, mol, center_idx) is False:
        return ''
    return name


def _stem_agrees(mol, ring_system, locants, stem: str) -> bool:
    """True unless the stem's 'hydro' and indicated-hydrogen locants name other ring positions than the atoms with no
    ring double bond in ``locants``, the numbering the prefixes are cited in. The stem is numbered on the bare ring
    (``ions._p74_bare_ring_stem``) and the prefixes on the substituted one; where the two run in opposite directions
    the name puts a group on the wrong atom: OCCC1=[NH+]CCC1 came out '2-(2-hydroxyethyl)-3,4-dihydro-2H-pyrrol-1-ium'
    (the group on the saturated C2, not on C5 next to N), which the read-back refused, and it took the place of the
    right name of the routes after it ('[5-(2-hydroxyethyl)-3,4-dihydro-2H-pyrrol-1-ium-1-yl]azanide' for the ylide).
    A stem with neither (a mancude or a fully saturated ring) holds no position to disagree with; a ring O, S, Se or
    Te is never a hydro position. A disagreement is only a lead: the two numberings may differ by a symmetry of the
    ring ('4-carboxy-1,2,3,6-tetrahydropyridin-1-ium'), so the caller reads the name back (:func:`_reads_back`)."""
    from rdkit import Chem
    cited = set()
    for group in re.findall(r'(\d+(?:,\d+)*)-(?:di|tri|tetra|penta|hexa|hepta|octa|nona|deca)?hydro', stem):
        cited |= {int(x) for x in group.split(',')}
    cited |= {int(x) for x in re.findall(r'(?:^|[-(\[])(\d+)H-', stem)}
    if not cited:
        return True
    ring = set(ring_system)
    unsaturated = (Chem.BondType.DOUBLE, Chem.BondType.AROMATIC, Chem.BondType.TRIPLE)
    saturated = {locants[a] for a in ring if a in locants and isinstance(locants[a], int)
                 and mol.GetAtomWithIdx(a).GetSymbol() not in ('O', 'S', 'Se', 'Te') and not any(
        b.GetBondType() in unsaturated and b.GetOtherAtomIdx(a) in ring for b in mol.GetAtomWithIdx(a).GetBonds())}
    return cited == saturated


def _reads_back(name: str, mol, center_idx: int):
    """True when OPSIN reads ``name`` to the full InChIKey of the cation of ``mol`` that holds ``center_idx``, False
    when it reads another structure or none, None without OPSIN (the name is then kept, as before)."""
    from rdkit import Chem
    from ..jvm_bridge import opsin_available
    if not opsin_available():
        return None
    from ..validation.opsin_roundtrip import opsin_parse
    from ..validation.twin_spellings import opsin_spelling
    part = next(f for f in Chem.GetMolFrags(mol, asMols=False, sanitizeFrags=False) if center_idx in f)
    try:
        cation = Chem.MolFromSmiles(Chem.MolFragmentToSmiles(mol, atomsToUse=list(part)))
        parsed = opsin_parse(opsin_spelling(name))
        read = Chem.MolFromSmiles(parsed) if parsed else None
        return bool(read is not None and cation is not None
                    and Chem.MolToInchiKey(read) == Chem.MolToInchiKey(cation))
    except Exception:  # noqa: BLE001 -- a read-back that fails proves nothing: the name is withheld
        return False


def _tautomer_competes(mol, ring_system, center_idx: int) -> bool:
    """True when an exocyclic N, O or S that carries hydrogen stands on an sp2 atom of the ring ('2-amino-4,5-dihydro-
    1,3-thiazol-3-ium', '4-aminopyridin-1-ium', '3-hydroxypyridin-1-ium'), or the cationic nitrogen carries an sp2 or
    aryl carbon outside the ring (a protonated enamine: '1-(3-iminocyclohex-1-en-1-yl)piperidin-1-ium' is also the
    iminium of its resonance form). The hydron can then be read on another atom ('1,3-thiazolidin-2-iminium'), and
    the Blue Book sets no skeletal 'ium' against such a cationic suffix (the Blue Book; decision
    'internal notes): no PIN is claimed, the molecule is left to the other producers."""
    from rdkit import Chem
    ring = set(ring_system)
    for nb in mol.GetAtomWithIdx(center_idx).GetNeighbors():
        if nb.GetIdx() not in ring and (nb.GetIsAromatic() or any(
                b.GetBondType() != Chem.BondType.SINGLE for b in nb.GetBonds())):
            return True
    for i in ring:
        atom = mol.GetAtomWithIdx(i)
        if not (atom.GetIsAromatic() or any(b.GetBondType() == Chem.BondType.DOUBLE for b in atom.GetBonds())):
            continue
        for nb in atom.GetNeighbors():
            if nb.GetIdx() not in ring and nb.GetSymbol() in ('N', 'O', 'S') and nb.GetTotalNumHs():
                return True
    return False


def ring_acyl_token(mol, root: int, ring_atom: int, sub_atoms):
    """The acyl prefix of a carbonyl-rooted substituent ``sub_atoms`` of a ring cation ('acetyl', 'ethoxyacetyl',
    'benzoyl'), else None. (the Blue Book): the acyl prefix, not the '2-ethoxy-1-oxoethyl' of
    general nomenclature. The numbering tie key and the name read the same token
    (``ions._p74_ring_substituent_groups``)."""
    from rdkit import Chem
    a = mol.GetAtomWithIdx(root)
    if a.GetSymbol() != 'C' or not any(
            b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtom(a).GetSymbol() == 'O' for b in a.GetBonds()):
        return None
    from ..assembly.substituent_naming import acyl_prefix_from_branch
    return acyl_prefix_from_branch(mol, root, ring_atom, set(sub_atoms))
