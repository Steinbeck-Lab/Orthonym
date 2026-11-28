"""An acyclic heteroatom parent hydride beside a ring with a senior atom is no PIN parent.

 (the Blue Book): "The senior parent structure, whether cyclic or acyclic, has the senior atom in
accordance with the seniority of classes... N > P > As > Sb > Bi > Si > Ge > Sn > Pb > B > Al > Ga > In > Tl > O > S >
Se > Te > C. This criterion is applied to select the senior atom in parents and to choose between rings and chains";
'1-(trimethylsilyl)-1H-imidazole (PIN) (N is senior to Si)' (:18940). (1) (:19340): "When a ring and a chain
contain the same senior element, the ring is chosen as parent." So 'trimethyl[(pyridin-2-yl)oxy]silane' (PIN
'2-[(trimethylsilyl)oxy]pyridine') and 'diphenyl(pyridin-2-yl)phosphane' (PIN '2-(diphenylphosphanyl)pyridine') are
correct names that are not the PIN; 'tert-butyldi(methyl)(oxiranylmethoxy)silane (PIN) (Si is senior to O)' (:18930)
and 'trimethyl(phenyl)silane' keep their label.

Only a one-word name on an acyclic parent hydride of Si, Ge, Sn, Pb, B, Al, Ga, In, Tl, P, As, Sb or Bi is read. A
group that can be cited as a suffix, an amine nitrogen, a charge, an isotope, a radical, a second fragment or a primed
name leaves the label as it was decides first, or the structure is out of this check's reach).
"""
from __future__ import annotations

from rdkit import Chem

from ..pin_spelling import SpellingFailure, register
from .models import P10, read_units

_ORDER = ('N', 'P', 'As', 'Sb', 'Bi', 'Si', 'Ge', 'Sn', 'Pb', 'B', 'Al', 'Ga', 'In', 'Tl', 'O', 'S', 'Se', 'Te', 'C')
_RANK = {el: i for i, el in enumerate(_ORDER)}
#: the parent words read, by the element of their senior atom
_PARENT_ELEMENT = (('siloxane', 'Si'), ('silane', 'Si'), ('germoxane', 'Ge'), ('germane', 'Ge'), ('stannoxane', 'Sn'),
                   ('stannane', 'Sn'), ('plumbane', 'Pb'),
                   ('borane', 'B'), ('alumane', 'Al'), ('gallane', 'Ga'), ('indigane', 'In'), ('thallane', 'Tl'),
                   ('phosphane', 'P'), ('arsane', 'As'), ('stibane', 'Sb'), ('bismuthane', 'Bi'))
_DECIDED_EARLIER = [Chem.MolFromSmarts(q) for q in (
    '[$([#6]=[O,S,Se,Te]),$([#6;!R]=[#7]),$([OX2H1]),$([SX2H1]),$([SeX2H1]),$([TeX2H1]),$([#6]#[NX1])]',
    '[NX3;!R;!$(N=*);!$(N#*)]',                          # an amine (of any degree) or an amide-type nitrogen
    '[#7;!R]=[#7]', '[#7;!R]=[#6]')]
_NITRO = Chem.MolFromSmarts('[N+](=O)[O-]')


def _parent_element(name):
    if not name or ' ' in name.strip() or "'" in name or P10.search(name):
        return None
    parsed = read_units(name)
    if parsed is None:
        return None
    tops = [p for p in parsed[2] if p.unit.encl is None]
    if len(tops) != 1:
        return None
    top = tops[0]
    if not top.parent or top.endings or top.repl or top.multiplied or top.hydro or top.ih:
        return None
    if 'cyclo' in top.parent or 'spiro' in top.parent:
        return None                       # a ring or cage parent ('bicyclo[2.2.1]heptasilane') is no chain
    return next((el for stem, el in _PARENT_ELEMENT if top.parent.endswith(stem)), None)


@register('P-44.1.2')
def senior_atom_parent_check(mol, name):
    """A name on an acyclic heteroatom parent hydride when a ring of the molecule holds an atom of the same or a
    senior class,:18917; (1),:19340)."""
    el = _parent_element(name)
    if el is None:
        return None
    if len(Chem.GetMolFrags(mol)) != 1 or any(mol.HasSubstructMatch(q) for q in _DECIDED_EARLIER):
        return None
    nitro = {i for m in mol.GetSubstructMatches(_NITRO) for i in m}
    if any((a.GetFormalCharge() and a.GetIdx() not in nitro) or a.GetIsotope() or a.GetNumRadicalElectrons()
           for a in mol.GetAtoms()):
        return None
    if not any(a.GetSymbol() == el and not a.IsInRing() for a in mol.GetAtoms()):
        return None                       # the parent element is not on a chain: the name is read wrongly here
    senior = [a.GetSymbol() for a in mol.GetAtoms() if a.IsInRing() and a.GetSymbol() in _RANK
              and _RANK[a.GetSymbol()] <= _RANK[el]]
    if not senior:
        return None
    best = min(senior, key=_RANK.get)
    return SpellingFailure('P-44.1.2', f"a ring holds {best}, of the same or a senior class to the {el} of the acyclic "
                                       "parent; the ring is the parent")
