"""Spelling check: an ester of a boron acid or of a phosphorus(III) acid named on a borane or phosphane parent, with no
ester word (registered with :func:`orthonym.validation.pin_spelling.register`).

Heading "Esters of mononuclear noncarbon oxoacids", the Blue Book: "Esters of mononuclear noncarbon
acids are named in the same way as esters of organic acids. Alkyl groups, aryl groups, etc. are cited
as separate words ... followed by the name of the appropriate anion"; 'methyl diphenylphosphinite (PIN)',
'phenyl dimethylborinate (PIN)', 'methyl bis(1-hydroxybutan-2-yl)borinate (PIN)' (the ester above the
alcohol). "All preferred IUPAC names for esters are named by functional class nomenclature"
(the Blue Book), and esters (class 9) rank above amides, amines, alcohols, thiols and the heteroatom parents (Table 4.1,
).
So a molecule whose senior class is such an ester has a name with the ester word ('benzyl diethylborinate', 'tris(2-
aminoethyl) borate', 'butane-1,4-diyl bis(dibutylphosphinite)'); a substitutive name on a borane or phosphane parent
('{[(diethylboranyl)oxy]methyl}benzene', '[1,3-phenylenebis(oxy)]bis(diphenylphosphane)') is correct but no PIN.

Not this group: an acid, an anhydride or another ester (of a carbon or a noncarbon acid), an ion, a radical, a second
fragment; a centre in a ring (a cyclic ester is named as a heterocycle: '1,3,2-dioxaborolane'); a cyanate or
thiocyanate on the centre ('boric cyanic trianhydride (PIN)', an anhydride); a centre bonded to a halogen or a
nitrogen, left unread here although those esters have infix names too ('ethylboronochloridic acid (PIN)';
'methyl N,P-dimethylphosphonamidite (PIN)'). Reads the structure and the name only.
"""
from __future__ import annotations

import re

from rdkit import Chem

from ..pin_spelling import SpellingFailure, register

RULE = "P-67.1.3.2"

#: an acyclic three-coordinate B or P with single bonds only, no OH or SH, whose neighbours are C, H, O and S only,
#: bonded through O or S to a carbon: an ester of a boron acid (borate, boronate, borinate) or of a phosphorus(III) acid
#: (phosphite, phosphonite, phosphinite); a centre bonded to a halogen or a nitrogen is left unread
_B_P_ESTER = Chem.MolFromSmarts(
    "[BX3,PX3;!R;+0;!$(*=*);!$(*[OX2H1,OX1-,SX2H1,SX1-]);!$(*~[!#6;!#1;!#8;!#16])][OX2,SX2][#6]")
#: a group of a senior class or another ester: acids, anhydrides, esters of carbon acids and of noncarbon oxoacids
_SENIOR_OR_OTHER_ESTER = tuple(Chem.MolFromSmarts(s) for s in (
    "[CX3](=[O,S,Se,N])[OX2H1,SX2H1,SeX2H1]",                  # carboxylic, chalcogen and imidic acids
    "[B,P,As,Sb,S,Se,Te,Si,N;!$([N+](=O)[O-])][OX2H1,SX2H1]",   # acids of noncarbon centres
    "[CX3](=[O,S])[OX2,SX2][CX3]=[O,S]",                       # anhydrides
    "[B,P,As,Sb,Si][OX2,SX2][B,P,As,Sb,Si]",                   # anhydrides of noncarbon acids ('borinic anhydride')
    "[!#6;!#1](=O)[OX2][!#6;!#1]", "[!#6;!#1](=O)[OX2][CX3]=[O,S]",
    "[CX3](=[O,S,Se,N])[OX2,SX2,SeX2][#6]",                    # esters on carbon (carboxylic, carbonate, thio, imidic)
    "[!#6;!#1;!#7](=[O,S])[OX2,SX2][#6]",                      # esters of noncarbon oxoacids with an oxo group
    "[CX3](=O)[OX2][!#6;!#1]",                                 # pseudoesters
    "[B,P][OX2,SX2]C#N",                                       # cyanic anhydrides of the B and P acids
))
#: the ester or anhydride word of a functional class name: a word ends in '-ate', '-ite' or 'anhydride'
_CLASS_WORD = re.compile(r"(?:ate|ite|anhydride)[)\]}]*$")


@register(RULE)
def boron_phosphorus_ester_name_check(mol, name):
    """A molecule whose senior class is an ester of a boron or phosphorus(III) acid is named with no ester word. A thio
    or imido acyl group on the O of the centre makes a mixed anhydride (class 8, 'acetic dimethylborinic anhydride
    (PIN)'): it is flagged too, as its name needs the word 'anhydride'."""
    if not name or mol is None or not mol.HasSubstructMatch(_B_P_ESTER):
        return None
    if len(Chem.GetMolFrags(mol)) != 1:
        return None
    if any(a.GetNumRadicalElectrons() or a.GetFormalCharge() for a in mol.GetAtoms()):
        return None
    if any(mol.HasSubstructMatch(p) for p in _SENIOR_OR_OTHER_ESTER):
        return None
    if any(_CLASS_WORD.search(word) for word in name.split()):
        return None
    return SpellingFailure(RULE, "an ester of a boron or phosphorus(III) acid is the senior class; its functional "
                                 "class ester name is the PIN, not a name on a borane or phosphane parent")
