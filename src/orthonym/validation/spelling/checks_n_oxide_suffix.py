"""A ring N-oxide whose name cites another group as the suffix is no PIN.

 "Amine oxides, imine oxides, and chalcogen analogues" (the Blue Book): "Because of the zwitterionic
nature of a nitrogen oxide, amine and imine oxides are placed with zwitterions in the order of compound classes
(see. Thus, amine and imine oxides are named by method (1) and all other amino groups, if present, are named
as substituent groups by using the prefix 'amino'"; '2-(3-carbamoyl-5-carboxyphenyl)ethan-1-amine N-oxide (PIN)'
(:26636), not '3-(2-aminoethyl)-5-carbamoylbenzoic acid N3-oxide'. An imine oxide is R2C=N+(R)-O-,
:43010); a ring nitrogen oxide is one. Its parent therefore carries no suffix: 'pyridine-3,4-dicarboxylic acid
1-oxide' (PIN '3,4-dicarboxypyridine 1-oxide'), 'quinolin-3-ol 1-oxide', 'ethyl pyridine-4-carboxylate 1-oxide' and
'pyridin-2-amine 1-oxide' are correct names that are not the PIN.

Read: a single fragment with a ring N+ bonded to an O- and no other charge (a nitro group aside), a name that ends in
'<locants>-oxide' or 'N-oxide' (or di-/tri-), and a suffix in what comes before it.
"""
from __future__ import annotations

import re

from rdkit import Chem

from ..pin_spelling import SpellingFailure, register
from .models import P10

_RING_N_OXIDE = Chem.MolFromSmarts('[#7+;R]-[O-]')
_NITRO = Chem.MolFromSmarts('[N+](=O)[O-]')
_OXIDE_TERM = re.compile(r"\s+(?:N|\d+)(?:,(?:N|\d+))*-(?:di|tri)?oxide$")
#: the end of a name word that is a suffix, Table 4.4): acids and their esters, amides, nitriles, aldehydes,
#: ketones, alcohols, thiols, amines, imines
_SUFFIX_END = re.compile(
    r"(?:(?:oic|carboxylic|sulfonic|sulfinic|phosphonic|carbothioic|ic) acid|ate|"
    r"amide|carboxamide|sulfonamide|carbonitrile|nitrile|carbaldehyde|[a-z]al|one|thione|ol|thiol|amine|imine|"
    r"carbohydrazide|hydrazide|carboximidamide|amidine|oxime|hydrazone|anhydride|"
    r"carbonyl (?:fluoride|chloride|bromide|iodide))$")


def _oxide_component(frag) -> bool:
    """A component with a ring N-oxide and no other charge (a nitro group aside) or radical."""
    oxides = frag.GetSubstructMatches(_RING_N_OXIDE)
    if not oxides:
        return False
    allowed = {i for m in oxides for i in m} | {i for m in frag.GetSubstructMatches(_NITRO) for i in m}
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
    if not any(_oxide_component(frag) for frag in Chem.GetMolFrags(mol, asMols=True)):
        return None
    # an adduct name 'A—B (1/1)' is read part by part
    parts = re.sub(r"\s*\(\d+(?:/\d+)+\)$", "", name.strip()).split("\u2014")
    if not any(_names_oxide_with_suffix(part.strip()) for part in parts):
        return None
    return SpellingFailure('P-62.5', "a ring N-oxide is senior to the other classes (zwitterion): the parent of "
                                     "the oxide carries no suffix, other groups are prefixes")
