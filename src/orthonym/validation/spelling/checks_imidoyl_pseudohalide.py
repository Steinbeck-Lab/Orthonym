"""Spelling check: an imidoyl, hydrazonoyl or thioyl halide or pseudohalide named in a lower class (registered with
:func:`orthonym.validation.pin_spelling.register`).

The order of classes puts "10 Acid halides and pseudohalides [first in the order of the corresponding acid given
above ...]" (the Blue Book) before "11 Amides" (the Blue Book) and "14 Nitriles" (the Blue Book),
and the acids above include "the corresponding peroxy, imidic, and hydrazonic acids" (the Blue Book). The halide
or pseudohalide of an imidic, hydrazonic or thioic acid is therefore named by functional class, the acyl group and the
class word: 'cyclohexanecarboximidoyl chloride (PIN)' (the Blue Book), 'cyclohexanecarbothioyl chloride (PIN)'
(the Blue Book), the acyl pseudohalides of the suffix acids (the Blue Book), and '... benzenecarbothioyl
cyanide' as the class-10 reading of a thioyl cyanide (the Blue Book). The carbonic twins read the same way:
'carbonimidoyl dicyanide (PIN) (not 2-iminopropanedinitrile)' (the Blue Book). A name that writes such a group as
a nitrile, an amide or a prefix on a parent hydride ('2-iminopropanenitrile', '2-cyano-2-(hydroxyimino)acetamide',
'1-chloro-1-(phenylhydrazinylidene)ethane') is a valid name, not the PIN. Where the book prints no example of an arm
(the N-oxy, hydrazonoyl and N-substituted imidoyl cyanides), the reading is contested, and a contested name stays
below the PIN as well.

Structure side: an acyclic carbon R-C(=X)-Y whose R is carbon or hydrogen, X an uncharged =N (imidoyl, N-oxy imidoyl,
hydrazonoyl), =S, =Se or =Te, and Y a halogen, -CN, -N3, -NC, -NCO, -NCS or -NCSe. Not this check: a carbon with a
heteroatom R (a carbonic acid derivative), a ring carbon, a molecule of more than one fragment, a radical, an ion or a
zwitterion (a charged atom outside a nitro, azide or isocyanide group), a molecule with an acid, anhydride or ester.
Name side: the name does not end in a class-10 word, nor in the word of a senior class ('acid', 'anhydride', an ester
or anion word in '-ate' or '-ite'). The one printed exception is kept: an ester of the oxime named by skeletal
replacement, where the C=N lies inside the chain and the amide is the suffix ('7-cyano-3-methyl-4-oxo-2,5-dioxa-
3,6-diazaoct-6-en-8-amide (PIN)', the Blue Book). Reads the structure and the name only.
"""
from __future__ import annotations

import re

from rdkit import Chem

from ..pin_spelling import SpellingFailure, register
from .checks_parent import _CLASS_PAT

RULE = 'P-41'

# the name ends in a class-10 word (a separate word, so 'hydrazide' is no 'azide'; a nuclide label may stand in front,
# '(13C)cyanide') or in a senior-class word, before any closing marks and a ratio
_CLASS_WORD_END = re.compile(
    r'(?:(?:^|\s)(?:di|tri|tetra)?(?:\([^()\s]*\))?(?:fluoride|chloride|bromide|iodide|cyanide|azide|isocyanide'
    r'|isocyanate|isothiocyanate|isoselenocyanate)|acid|anhydride|ate|ite)[)\]}]*(?:\s*\(\d+/\d+\))?$')

# a replacement prefix joined to an acyclic chain stem: a skeletal replacement ('a') name ('2,5-dioxa-3,6-diazaoct-6-ene')
_A_CHAIN_NAME = re.compile(
    r'(?:oxa|aza|thia|selena|tellura|phospha|arsa|stiba|sila|germa|stanna|plumba|bora)'
    r'(?:meth|eth|prop|but|pent|hex|hept|oct|non|dec|undec|dodec|tridec|tetradec|pentadec|hexadec|heptadec|octadec'
    r'|nonadec|icos|henicos|docos|tricos|tetracos|triacont|tetracont)')

# the acyl carbon, its =X atom and the first atom of Y
_GROUP = Chem.MolFromSmarts(
    '[CX3;!R](=[$([NX2;+0]),$([SX1;+0]),$([SeX1;+0]),$([TeX1;+0])])'
    '[F,Cl,Br,I,$([CX2]#[NX1]),$([NX2]=[N+]=[N-]),$([NX2]=C=[O,S,Se]),$([N+]#[C-])]')

# an ester of the oxime: the =N-O- of the group carries an acyl, sulfonyl or phosphoryl group
_OXIME_ESTER = Chem.MolFromSmarts(
    '[NX2;$(N=[CX3;!R])]-[OX2]-[$([CX3]=[O,S]),$([SX4](=O)=O),$([SX3]=O),$([PX4]=[O,S])]')

# charge-separated neutral groups that may sit in the molecule: nitro, azide, isocyanide
_NEUTRAL_CHARGED = tuple(Chem.MolFromSmarts(s) for s in (
    '[N+](=O)[O-]', '[N-]=[N+]=[N]', '[N]=[N+]=[N-]', '[N+]#[C-]'))

# acids and esters that the class table of checks_parent does not list
_SENIOR_MORE = tuple(Chem.MolFromSmarts(s) for s in (
    '[OX2H1][!#6;!#1;$(*=[O,S])]',                       # an acid OH on an oxoacid centre (As, Se, Te, P, S, ...)
    '[OX2H1][BX3]',                                      # boron acids
    '[#6][OX2][!#6;!#1;!#7;$(*=[O,S])]',                 # an ester of such a centre (sulfate, phosphate, ...)
    '[#6][OX2][NX3+](=O)[O-]',                           # nitrate esters
    '[#6][OX2][BX3]',                                    # borate esters
    # esters and anhydrides of the carbon acids that the class table reads only with an O-carbon: thioesters, silyl
    # esters, peroxy acids and peroxy esters (the O-O on the carbonyl), imidic (imidate) esters, and nitrite esters
    '[CX3](=[O,S,Se])-!@[OX2,SX2,SeX2]-[!#1;!$([NX2]=[CX3;!R])]', '[CX3;!R](=[NX2])-!@[OX2,SX2]-[!#1]',
    '[#6][OX2][NX2]=O',
))


def _senior_class_present(mol) -> bool:
    """An acid, anhydride or ester anywhere in the molecule (classes 7 to 9)."""
    if any(rank < 9 and mol.HasSubstructMatch(pat) for rank, _cls, pat in _CLASS_PAT):
        return True
    return any(mol.HasSubstructMatch(pat) for pat in _SENIOR_MORE)


def _class_ten_group(mol) -> bool:
    """A group R-C(=X)-Y of the class with R carbon or hydrogen (implicit or explicit)."""
    for c_idx, x_idx, y_idx in mol.GetSubstructMatches(_GROUP):
        others = [n for n in mol.GetAtomWithIdx(c_idx).GetNeighbors() if n.GetIdx() not in (x_idx, y_idx)]
        if all(n.GetAtomicNum() in (1, 6) for n in others):
            return True
    return False


def _neutral_molecule(mol) -> bool:
    """No radical, and every charged atom belongs to a nitro, azide or isocyanide group."""
    if any(a.GetNumRadicalElectrons() for a in mol.GetAtoms()):
        return False
    charged = {a.GetIdx() for a in mol.GetAtoms() if a.GetFormalCharge()}
    if not charged:
        return True
    allowed = {i for pat in _NEUTRAL_CHARGED for m in mol.GetSubstructMatches(pat) for i in m}
    return charged <= allowed


@register(RULE)
def imidoyl_pseudohalide_class_check(mol, name):
    """The structure holds an imidoyl, hydrazonoyl or thioyl halide or pseudohalide (class 10) with no senior class,
    and the name does not cite the class."""
    if _CLASS_WORD_END.search(name.strip()) or not mol.HasSubstructMatch(_GROUP):
        return None
    if not _class_ten_group(mol) or len(Chem.GetMolFrags(mol)) != 1 or not _neutral_molecule(mol):
        return None
    if _senior_class_present(mol) or (_A_CHAIN_NAME.search(name) and mol.HasSubstructMatch(_OXIME_ESTER)):
        return None
    return SpellingFailure(
        RULE, "the structure has an imidoyl, hydrazonoyl or thioyl halide or pseudohalide (class 10, senior to amides "
              "and nitriles); the name does not cite it by functional class")
