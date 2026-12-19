"""Prefix forms and principal-group rules of the benzene-ring writer (``rules.benzene``) that do not
come from the groups of the ring alone: they depend on the molecule's principal group or are
spelled by a retained prefix of the Blue Book."""
from typing import Dict, Optional


def hydroxy_is_principal(principal_group: Optional[str]) -> bool:
    """True when the molecule's principal group is a hydroxy, thiol or amine group: a ketone or an
    ester of the ring cannot be the principal group of this naming, so it is a prefix
    ('4-acetylphenol', '4-(methoxycarbonyl)phenol', '4-(methoxycarbonyl)anilinium'). That is the
    case when the group is the centre of an anion or a cation, which 'SENIORITY ORDER FOR
    CLASSES' (the Blue Book, Table 4.1, '6 Cations' before '7 Acids') ranks above
    acids and every class below them; in a neutral molecule the ketone or ester would have been
    the principal group (an amine ranks below both), so a neutral molecule never meets this."""
    if not principal_group:
        return False
    from .seniority import get_suffix
    return get_suffix(principal_group, is_ring=True) in ('ol', 'thiol', 'amine')


def pnictogen_oxoacid_prefix(mol, sub_atoms, start_idx: int) -> Optional[str]:
    """'arsono' or 'stibono' for a carbon-free ``-As(=O)(OH)2`` or ``-Sb(=O)(OH)2`` substituent.

    Retained names for substituent groups derived from mononuclear noncarbon
    oxoacids (the Blue Book): '–As(O)(OH)2 arsono (preselected prefix)' and '–Sb(O)(OH)2
    stibono (preselected prefix)', as '–P(O)(OH)2 phosphono (preselected prefix)'
    ; the acids themselves, arsonic acid HAs(O)(OH)2 and stibonic acid HSb(O)(OH)2, are
    preselected names. ``seniority.PREFIX_FORMS`` holds the prefixes. ``None``
    for any other shape (an organyl or a hydrogen on the central atom, an ester oxygen, a charge)."""
    centre = mol.GetAtomWithIdx(start_idx)
    prefix = {'As': 'arsono', 'Sb': 'stibono'}.get(centre.GetSymbol())
    if prefix is None or centre.GetFormalCharge() != 0 or centre.GetTotalNumHs() != 0 or len(sub_atoms) != 4:
        return None
    oxygens = [mol.GetAtomWithIdx(a) for a in sub_atoms if a != start_idx]
    order = {o.GetIdx(): mol.GetBondBetweenAtoms(start_idx, o.GetIdx()).GetBondTypeAsDouble() for o in oxygens}
    doubly = [o for o in oxygens if order[o.GetIdx()] == 2.0]
    singly = [o for o in oxygens if order[o.GetIdx()] == 1.0]
    if len(doubly) != 1 or len(singly) != 2 or doubly[0].GetSymbol() != 'O':
        return None
    if any(o.GetSymbol() != 'O' or o.GetFormalCharge() != 0 or o.GetTotalNumHs() != 1 for o in singly):
        return None
    return prefix


def dichalcoganyl_prefix(mol, start_idx: int, ring_atoms) -> Optional[dict]:
    """-SeSeH / -TeTeH on a ring: 'diselanyl' / 'ditellanyl', as -SSH is 'disulfanyl', the prefix
    of the 'diselenoperoxol' / 'ditelluroperoxol' suffix (Table 6.1, the Blue Book)."""
    symbol = mol.GetAtomWithIdx(start_idx).GetSymbol()
    nb = [n for n in mol.GetAtomWithIdx(start_idx).GetNeighbors() if n.GetIdx() not in ring_atoms]
    if (symbol in ('Se', 'Te') and len(nb) == 1 and nb[0].GetSymbol() == symbol and nb[0].GetDegree() == 1
            and nb[0].GetTotalNumHs() == 1):
        return {'name': {'Se': 'diselanyl', 'Te': 'ditellanyl'}[symbol], 'atoms': [start_idx, nb[0].GetIdx()]}
    return None


_HALO_PREFIX = {'F': 'fluoro', 'Cl': 'chloro', 'Br': 'bromo', 'I': 'iodo'}


def halosulfur_oxide_prefix(mol, s_idx: int, neighbors) -> Optional[Dict]:
    """The prefix record of a ring -SO2-X or -SO-X (X a halogen) cited beside a senior group: 'Acyl halides and
    pseudohalides as substituent groups', method (2) (the Blue Book), "a compound prefix composed of a halo or
    halogeno prefix and an appropriate divalent acyl group, such as 'sulfonyl'"; '-SO2-Cl chlorosulfonyl (preselected
    prefix)', '-S(=O)-Cl chlorosulfinyl (preselected prefix)'. ``neighbors`` are the sulfur's atoms
    off the ring; None for any other sulfur, and when no group senior to the sulfur acid halide is present (the
    molecule's principal group is the sulfur acid halide: 'benzene-1-sulfonyl chloride', not a sulfonamide parent)."""
    halo = [n for n in neighbors if n.GetSymbol() in _HALO_PREFIX and not n.GetIsotope()]
    oxo = [n for n in neighbors if n.GetSymbol() == 'O'
           and mol.GetBondBetweenAtoms(s_idx, n.GetIdx()).GetBondTypeAsDouble() == 2.0]
    if len(halo) != 1 or len(oxo) not in (1, 2) or len(neighbors) != len(oxo) + 1 \
            or mol.GetAtomWithIdx(s_idx).GetFormalCharge():
        return None
    from ..assembly.strict_ring_prefix import principal_group
    if principal_group(mol)[0] in ('sulfonyl_halide', 'sulfinyl_halide'):
        return None     # the sulfur acid halide is itself the principal group: its suffix, never a prefix
    return {'name': _HALO_PREFIX[halo[0].GetSymbol()] + ('sulfonyl' if len(oxo) == 2 else 'sulfinyl'),
            'atoms': [s_idx, halo[0].GetIdx()] + [n.GetIdx() for n in oxo]}


def halomethyl_prefix(halogen_parts) -> str:
    """The enclosed prefix of a methyl group carrying only halogens, from its halogen prefixes in order
    (``['chloro', 'difluoro']``): the one-atom 'methyl' group takes the enclosing marks of a mononuclear
    parent, the first prefix bare and the others enclosed with a multiplier outside the marks
    (the Blue Book, USER ruling 2026-12-18): '[chlorodi(fluoro)methyl]',
    '(trifluoromethyl)'."""
    from ..assembly.composition_primitives import apply_mononuclear_enclosing
    from ..assembly.naming_utils import apply_enclosing_marks
    return apply_enclosing_marks(''.join(apply_mononuclear_enclosing(list(halogen_parts), True)) + 'methyl', -1)
