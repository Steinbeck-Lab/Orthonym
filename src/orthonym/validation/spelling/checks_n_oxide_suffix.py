"""A ring N-oxide whose name cites another group as the suffix is no PIN.

"Amine oxides, imine oxides, and chalcogen analogues" (the Blue Book): "Because of the zwitterionic
nature of a nitrogen oxide, amine and imine oxides are placed with zwitterions in the order of compound classes
. Thus, amine and imine oxides are named by method (1) and all other amino groups, if present, are named
as substituent groups by using the prefix 'amino'"; '2-(3-carbamoyl-5-carboxyphenyl)ethan-1-amine N-oxide (PIN)'
, not '3-(2-aminoethyl)-5-carbamoylbenzoic acid N3-oxide'. An imine oxide is R2C=N+(R)-O- (
); a ring nitrogen oxide is one. Its parent therefore carries no suffix: 'pyridine-3,4-dicarboxylic acid
1-oxide' (PIN '3,4-dicarboxypyridine 1-oxide'), 'quinolin-3-ol 1-oxide', 'ethyl pyridine-4-carboxylate 1-oxide' and
'pyridin-2-amine 1-oxide' are correct names that are not the PIN.

Read: a single fragment with a ring N+ bonded to an O- and no other charge (a nitro group, an azide or another
neutral group drawn with separated charges aside), a name that ends in
'<locants>-oxide' or 'N-oxide' (or di-/tri-), and a suffix in what comes before it.

The oxidised ring nitrogen is cited by its ring number ('pyridine 1-oxide', '2H-pyrrole 1-oxide'): where the book
writes the oxide of a ring heteroatom by functional class it cites the ring number ('1,2-thiazinane 1-oxide',
the Blue Book; '[1-15N]pyrazine 1-oxide', the Blue Book); the italic 'N-oxide' names a chain amine or
imine nitrogen, which has no number of its own ('N-methylpropan-2-imine N-oxide (PIN)', the Blue Book).
So '2H-pyrrole N-oxide' names the right structure in another style, and is not the PIN.
"""
from __future__ import annotations

import re

from rdkit import Chem

from ..pin_spelling import SpellingFailure, register
from .models import P10

_RING_N_OXIDE = Chem.MolFromSmarts('[#7+;R]-[O-]')
_NITRO = Chem.MolFromSmarts('[N+](=O)[O-]')
#: neutral groups drawn with separated charges, named without them: nitro, azide, isocyanide, diazo, nitrile oxide,
#: and an S or P oxide drawn as S+-O- / P+-O-
_CHARGE_SEPARATED = tuple(Chem.MolFromSmarts(s) for s in (
    '[N+](=O)[O-]', '[#7]=[#7+]=[#7-]', '[#7+]#[#6-]', '[#6]=[#7+]=[#7-]', '[#6]#[#7+]-[O-]', '[#16+]-[O-]',
    '[#15+]-[O-]'))
_OXIDE_TERM = re.compile(r"\s+(?:N'*|\d+'*)(?:,(?:N'*|\d+'*))*-(?:di|tri)?oxide$")
#: the end of a name word that is a suffix (Table 4.4): acids and their esters, amides, nitriles, aldehydes,
#: ketones, alcohols, thiols, amines, imines
_SUFFIX_END = re.compile(
    r"(?:(?:oic|carboxylic|sulfonic|sulfinic|phosphonic|carbothioic|ic) acid|ate|"
    r"thioic [OS]-acid|amide|carboxamide|sulfonamide|carbonitrile|nitrile|nitrile oxide|carbaldehyde|aldehyde|[a-z]al|"
    r"one|thione|ol|thiol|amine|imine|urea|carbohydrazide|hydrazide|carboximidamide|amidine|oxime|hydrazone|"
    r"anhydride|(?:carbonyl|sulfonyl|sulfinyl|oyl|acetyl|formyl) (?:fluoride|chloride|bromide|iodide|azide|cyanide))$")


_CHAIN_N_OXIDE = Chem.MolFromSmarts('[#7+;!R]-[O-]')
#: the locants before '-oxide' at the end of a name part ('N-oxide', '1,N-dioxide', "N'-oxide")
_OXIDE_LOCANTS = re.compile(r"\s+((?:N'*|\d+'*)(?:,(?:N'*|\d+'*))*)-(?:di|tri)?oxide$")


def ring_n_oxide_is_read(frag) -> bool:
    """A component with a ring N-oxide and no other charge (a neutral group drawn with separated charges, such as a
    nitro group or an azide, aside) or radical: the component the ring N-oxide checks of this module judge."""
    oxides = frag.GetSubstructMatches(_RING_N_OXIDE)
    if not oxides:
        return False
    allowed = {i for m in oxides for i in m}
    allowed |= {i for pat in _CHARGE_SEPARATED for m in frag.GetSubstructMatches(pat) for i in m}
    return not any((a.GetFormalCharge() and a.GetIdx() not in allowed) or a.GetNumRadicalElectrons()
                   for a in frag.GetAtoms())



def _names_oxide_with_suffix(part: str) -> bool:
    m = _OXIDE_TERM.search(part)
    if not m:
        return False
    head = re.sub(r"\s*\([^()]*\)$", "", part[:m.start()]).strip()     # a stereo or other trailing parenthesis
    return bool(_SUFFIX_END.search(head))


@register('P-62.5')
def ring_n_oxide_suffix_check(mol, name):
    """A failure when ``mol`` is a ring N-oxide and ``name`` cites a suffix on the parent of the oxide."""
    if not name or P10.search(name):
        return None
    if not any(ring_n_oxide_is_read(frag) for frag in Chem.GetMolFrags(mol, asMols=True)):
        return None
    # an adduct name 'A—B (1/1)' is read part by part
    parts = re.sub(r"\s*\(\d+(?:/\d+)+\)$", "", name.strip()).split("\u2014")
    if not any(_names_oxide_with_suffix(part.strip()) for part in parts):
        return None
    return SpellingFailure('P-62.5', "a ring N-oxide is senior to the other classes (zwitterion): the parent of "
                                     "the oxide carries no suffix, other groups are prefixes")


def _chain_n_oxide(mol) -> bool:
    """An N-oxide on a chain nitrogen anywhere in ``mol`` (a nitro group is none): its 'N-oxide' is right, and a name
    part is not matched to its component here."""
    nitro = {m[0] for m in mol.GetSubstructMatches(_NITRO)}
    return any(m[0] not in nitro for m in mol.GetSubstructMatches(_CHAIN_N_OXIDE))


@register('P-62.5')
def ring_n_oxide_takes_its_locant(mol, name):
    """A failure when every N-oxide of ``mol`` is on a ring nitrogen and ``name`` cites one with the italic 'N'."""
    if not name or P10.search(name):
        return None
    if _chain_n_oxide(mol) or not any(ring_n_oxide_is_read(frag) for frag in Chem.GetMolFrags(mol, asMols=True)):
        return None
    parts = re.sub(r"\s*\(\d+(?:/\d+)+\)$", "", name.strip()).split("\u2014")
    for part in parts:
        m = _OXIDE_LOCANTS.search(part.strip())
        if m and any(loc.startswith('N') for loc in m.group(1).split(',')):
            return SpellingFailure('P-62.5', "the oxide of a ring nitrogen cites the ring number of that nitrogen "
                                             "('pyridine 1-oxide'), not the italic 'N'")
    return None
