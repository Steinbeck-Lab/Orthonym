"""Spelling check an ester of a peroxy acid written as a prefix where no group senior to the esters is
present (registered with :func:`orthonym.validation.pin_spelling.register`).

Heading "Esters of acids modified by functional replacement nomenclature" (the Blue Book): the names of esters
are derived from acids modified by functional replacement, "their peroxy analogues" included ('SO-methyl
benzene(carbothioperoxoate) (PIN)', the Blue Book; the anion 'propaneperoxoate (PIN)', the Blue Book). In the
order of classes esters (class 9) rank above acid halides, amides, nitriles, aldehydes, ketones, hydroxy compounds and
amines (the Blue Book). So with no principal group, or one junior to the esters, the ester names the
molecule ('tert-butyl ethaneperoxoate', '2-cyanooctan-2-yl ethaneperoxoate'), and a name that writes the peroxy ester as
a prefix ('2-(acetylperoxy)-2-methylpropane', '(tert-butylperoxy)methanal') describes the right structure but is no PIN.

Not this group: a diacyl peroxide ('acetic peroxyanhydride (PIN)', the Blue Book), a cyclic peroxy ester (a ring
pseudoketone, '5,5-diphenyl-1,2-dioxolan-3-one'), ions and radicals (classes 1-6, senior to the esters), and a molecule
that also holds an acid, an anhydride or another ester (the carboxylic acid outranks its peroxy analogue, so an ordinary
ester is the principal group there). The structure side is an open C(=O)-O-O-C group whose last carbon is no acyl
carbon; the name side is the end of the name. Reads perception only, never naming code or OPSIN.
"""
from __future__ import annotations

import re

from rdkit import Chem

from ..pin_spelling import SpellingFailure, register
from .checks_cyanate_ester import _charged_or_radical

_PEROXY_ESTER = Chem.MolFromSmarts('[CX3](=[OX1])!@[OX2]!@[OX2]!@[#6;!$([#6]=[O,S,Se,N]);!$([#6]#*)]')
_ESTER_WORD = re.compile(r'peroxoate\)?$')

#: groups that make the check stand aside: acids and anhydrides (classes 7 and 8, above the esters), another carboxylic
#: ester (formates included; the carboxylic acid outranks its peroxy analogue), and, read safely, the esters of carbonic,
#: cyanic and noncarbon oxoacids (the Blue Book). Structure only; the checks import no naming code.
_SENIOR_OR_OTHER_ESTER = tuple(Chem.MolFromSmarts(s) for s in (
    '[CX3](=[O,S,Se,N])[OX2H1,SX2H1,SeX2H1]',            # carboxylic, thio, seleno, imidic acids
    '[CX3](=O)O[OX2H1]',                                 # peroxy acids
    '[!#6;!#1;!#7](=O)[OX2H1]',                          # oxoacids of S, Se, P, As, B, ...
    '[B,P,As,Sb;!$(*=*)]-[OX2H1]',                       # acids with no =O (boronic, phosphonous, arsonous)
    '[CX3](=[O,S])[OX2,SX2][CX3]=[O,S]',                 # anhydrides
    '[CX3](=[O,S])[OX2,SX2][OX2,SX2][CX3]=[O,S]',        # peroxyanhydrides ('acetic peroxyanhydride (PIN)')
    '[CX3;$([CH1]),$(C[#6])](=[O,S,Se])[OX2,SX2,SeX2;!R][#6]',   # carboxylic and formic esters
    '[#7,#8][CX3](=[O,S])[OX2,SX2]',                     # carbamates and carbonates
    '[#6;!$([#6]=[O,S,N])]-[O,S,Se;X2]-[C;X2]#[N;X1]',   # cyanate esters
    '[!#6;!#1;!#7](=O)[OX2;!R][#6]',                     # esters of noncarbon oxoacids
    '[O,S]=[N+]([O-])[OX2][#6]', '[OX1]=[NX2][OX2][#6]',   # nitrates and nitrites
))


def _other_ester_or_senior_group(mol, peroxy_atoms) -> bool:
    """A group of :data:`_SENIOR_OR_OTHER_ESTER` beside the peroxy esters: a match that uses an atom of no peroxy ester."""
    return any(not set(m) <= peroxy_atoms for p in _SENIOR_OR_OTHER_ESTER if p is not None
               for m in mol.GetSubstructMatches(p))


@register('P-65.6.3.3.7.1')
def peroxy_ester_prefix_check(mol, name):
    """The name writes an ester of a peroxy acid as a prefix where the ester outranks the principal group."""
    if not name:
        return None
    matches = mol.GetSubstructMatches(_PEROXY_ESTER)
    if not matches or _charged_or_radical(mol) or _ESTER_WORD.search(name.strip()):
        return None
    if _other_ester_or_senior_group(mol, {i for m in matches for i in m}):
        return None
    return SpellingFailure('P-65.6.3.3.7.1', "an ester of a peroxy acid outranks the principal group (class 9); the "
                                             "ester name ('... peroxoate') is the PIN")
