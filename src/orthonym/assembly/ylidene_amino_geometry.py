"""The ylidene of an '(R-ylidene)amino' group and the configuration of its C=N bond.

``substituent_naming._located_fg_hetero_root`` names a nitrogen-rooted branch '-N=C<' as '(R-ylidene)amino'. The C=N
bond joins the ylidene's free valence to the amino nitrogen, outside the ylidene's own atoms, so the ylidene's namer
cannot cite its configuration, and the prefix used to leave it out ('{[amino(4-{...})methylidene]amino}oxy' for a
bis-amidoxime): the name failed the stereo check, and since this namer runs before the book-group writer whose name the
complete tier ships, the molecule had no name at best-effort.
"""
import re

from rdkit import Chem

#: a stereodescriptor block a name opens with: '(E)-', '(2E)-', '(1Z,3S)-', 'rel-(1R,2S)-'
_OPENING_STEREO_BLOCK = re.compile(
    r"^(?:rel-|rac-)?\((?:\d+[a-z]?'*)?[RSEZMPrsmpct]\*?(?:,(?:\d+[a-z]?'*)?[RSEZMPrsmpct]\*?)*\)-")
#: the free-valence locant an ylidene prefix cites at its own level: 'butan-2-ylidene'
_CITED_YLIDENE_LOCANT = re.compile(r"-(\d+)-ylidene$")


def ylidene_branch_name(mol, attach_idx: int, h: int, sub_set, name):
    """The name of the branch at ``h`` of the amino nitrogen ``attach_idx`` as the '(R-ylidene)amino' group cites it,
    or None. A C or N branch on a double bond must be an ylidene ('methylideneamino', not 'methylamino' for -N=CH2,
    23540343); its C=N configuration is cited where :func:`ylidene_with_bond_geometry` can write it, except on the far
    nitrogen of a hydrazine (:func:`on_acyclic_nitrogen`)."""
    bond = mol.GetBondBetweenAtoms(attach_idx, h)
    if not name or bond.GetBondType() != Chem.BondType.DOUBLE:
        return name
    if mol.GetAtomWithIdx(h).GetSymbol() in 'CN' and not name.rstrip(')]}').endswith('idene'):
        return None
    return name if on_acyclic_nitrogen(mol, attach_idx, sub_set) else ylidene_with_bond_geometry(mol, bond, name)


def ylidene_with_bond_geometry(mol, bond, ylidene: str) -> str:
    """A compound ylidene of an '(R-ylidene)amino' group, the one the group encloses ('[amino(phenyl)methylidene]
    amino'), with the configuration of ``bond`` cited at its front: '(Z)-amino(phenyl)methylidene',
    '(2E)-butan-2-ylidene'. The descriptor stands at the free-valence locant, read off the ylidene's own level: the
    number-free one-carbon 'methylidene' takes it bare ("No locant is required before the stereodescriptor when none
    is present in a name", the Blue Book), as the book-group writer gives it
    (``rules.terminal_fragment._ylidene_part_name``); a cited '-N-ylidene' takes it at N.

    Every other ylidene is returned unchanged, so its name keeps the route it had: a simple one, cited bare in
    'ethylideneamino', whose descriptor the name-level writer places (``rules.ylidene_nitrogen_stereo``); a ring
    ylidene with indicated hydrogen ('-2(1H)-ylidene'); one that opens with a descriptor block of its own (the two
    would be one block); and a bond the labeller gives no E/Z."""
    from .naming_utils import needs_brackets
    from .substituent_naming import _fg_enclose
    from ..rules.descriptor_locant import bond_descriptor_block, lone_descriptor, own_level
    enclosed = needs_brackets(ylidene) or _fg_enclose(ylidene) != ylidene   # as the amino group encloses it
    if not enclosed or _OPENING_STEREO_BLOCK.match(ylidene):
        return ylidene
    cited = _CITED_YLIDENE_LOCANT.search(ylidene)
    if cited is None and not own_level(ylidene).endswith("methylidene"):
        return ylidene
    if not bond_descriptor_block(mol, bond, ylidene):
        return ylidene
    # bond_descriptor_block labelled the bond: its E/Z, at the free-valence locant
    return lone_descriptor(int(cited.group(1)) if cited else 1, bond.GetProp("_CIPCode"), ylidene) + ylidene


def on_acyclic_nitrogen(mol, attach_idx: int, sub_set) -> bool:
    """True when the nitrogen ``attach_idx`` hangs on an acyclic nitrogen outside the fragment: the N=C group is then
    the far end of a hydrazine ('-NH-N=C<'), whose prefix is 'hydrazinyl'/'hydrazinylidene' (Changes from the 1979
    edition, the Blue Book), not an '(R-ylidene)amino' group on 'amino'; the hydrazine writers place that bond's
    descriptor (``n_branch_prefixes._hydrazine_root_prefix``). A ring nitrogen of the parent (an N-amino imide) keeps
    the '(R-ylidene)amino' group."""
    return any(nb.GetSymbol() == 'N' and not nb.IsInRing() and nb.GetIdx() not in sub_set
               for nb in mol.GetAtomWithIdx(attach_idx).GetNeighbors())
