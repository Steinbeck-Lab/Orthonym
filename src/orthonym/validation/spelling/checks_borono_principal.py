"""A boronic acid that no senior group outranks is the parent; a name that cites it as 'borono' is no PIN.

 "Seniority order for classes" (the Blue Book), Table 4.1: "7 Acids" are senior to "8 Anhydrides", "9 Esters",
"10 Acid halides", "11 Amides" and every later class; "Class 7c. Noncarbon acids having substitutable hydrogen
atoms on the central atom" (:18318) lists "boronic acid BH(OH)2" (:18350), after the 7a suffix acids (carboxylic,
sulfonic, sulfinic,...) and after the N, P, As and Sb acids of class 7c ("(a) the central atom first in the list
N > P > As > Sb > B"). The prefix 'borono':36341) is for a -B(OH)2 that a senior group outranks:
'4-boronobenzoic acid'. Without one, 'N-benzyl-4-boronobenzamide' is a correct name but not the PIN
('[4-(benzylcarbamoyl)phenyl]boronic acid').

Read: the name cites 'borono' and no 'boronic acid'; the structure has a C-B(OH)2 group and none of: a 7a acid group
(carboxylic, peroxy and chalcogen/imidic analogues; sulfonic, sulfinic, selenonic, seleninic, telluronic, tellurinic on
carbon), an organo acid of P, As or Sb (7c, senior to B), a charged atom other than the pair of a nitro group or an
N-oxide, or an unpaired electron (classes 1 to 6). Phosphate and sulfate esters are class 7d, junior to 7c (:18376).
"""
from __future__ import annotations

from rdkit import Chem

from ..pin_spelling import SpellingFailure, register

_BORONIC = Chem.MolFromSmarts("[#6][BX3]([OX2H1])[OX2H1]")
_SENIOR = [Chem.MolFromSmarts(x) for x in (
    "[CX3](=[O,S,Se,Te,N])[O,S,Se,Te;X2;H1]",                 # 7a carboxylic, chalcogeno and imidic acids
    "[CX3](=[O,S,Se,Te,N])[O,S;X2][O,S;X2;H1]",                # 7a peroxy and thioperoxy acids
    "[S,Se,Te;X4;$(*[#6])](=[O,S,N])(=[O,S,N])[O,S;X2;H1]",   # sulfonic, selenonic, telluronic and their analogues
    "[S,Se,Te;X3;$(*[#6])](=[O,S,N])[O,S;X2;H1]",             # sulfinic, seleninic, tellurinic and their analogues
    "[P,As,Sb;$(*[#6])][OX2H1]",                                # 7c organo acids of P, As, Sb (senior to B);
)]                                                               # not a phosphate/sulfate ester (7d, junior to 7c)
#: the charge pairs of a nitro group or an N-oxide: no ion
_NEUTRAL_PAIR = Chem.MolFromSmarts("[#7+]~[#8-]")


@register('P-41')
def borono_principal_check(mol, name):
    """A failure when ``name`` cites as 'borono' a boronic acid that no senior group outranks."""
    if mol is None or not name or "borono" not in name or "boronic acid" in name:
        return None
    if not mol.HasSubstructMatch(_BORONIC):
        return None
    paired = {i for m in mol.GetSubstructMatches(_NEUTRAL_PAIR) for i in m}
    if any((a.GetFormalCharge() and a.GetIdx() not in paired) or a.GetNumRadicalElectrons() for a in mol.GetAtoms()):
        return None   # an ion or a radical (classes 1 to 6)
    if any(mol.HasSubstructMatch(p) for p in _SENIOR):
        return None
    return SpellingFailure('P-41', "a boronic acid (class 7c) outranks the suffix chosen; with no senior acid it is "
                                   "the parent ('...boronic acid'), not the prefix 'borono'")
