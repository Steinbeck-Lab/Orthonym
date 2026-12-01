"""Abstentions that keep a re-run name of the PIN tier uncertified where no check reads what decides the PIN.

``assembly.pin_rerun.rerun_name_certified`` certifies a re-run name only when no spelling check fails or ABSTAINS
and the name is fully covered. A check that returns None ("no failure, undecided") does not block it, so a name
whose defect no check can read would pass once its units are covered. These checks return ABSTAIN (never a
failure) for three such readings. ABSTAIN lowers no label (``validation.pin_spelling``: "A label never reads the
difference: PASS, ABSTAIN and None are all 'no failure'"); it only withholds the re-run certificate.
"""
from __future__ import annotations

import re

from rdkit import Chem

from ..pin_spelling import ABSTAIN, register
from .models import read_units

@register('P-58.2.5')
def hydro_prefixed_ring_ylidene_unread(mol, name):
    """ "Nondetachable hydro prefixes vs. indicated hydrogen" (the Blue Book): "Names formed by the
    'added indicated hydrogen' method are preferred to names using 'hydro' prefixes" ('naphthalen-3-yl-1(2H)-
    ylidene (PIN)',:40580, not '1,2-dihydronaphthalen-3-yl-1-ylidene'). A ring unit whose hydro prefixes cover the
    position of its own '-ylidene' ('2,6-dioxo-1,2,3,6-tetrahydropyridin-3-ylidene', '5-oxo-4,5-dihydro-1H-pyrazol-
    4-ylidene') makes room for the ylidene by hydro prefixes; no check builds the added-hydrogen form, so ABSTAIN.
    Hydro prefixes beside added hydrogen on the ylidene ('3,4-dihydronaphthalen-1(2H)-ylidene') are not this case."""
    parsed = read_units(name) if name else None
    if parsed is None:
        return None
    for p in parsed[2]:
        hydro = {loc for locs, _raw in p.hydro for loc in locs}
        if not hydro:
            continue
        for locs, text, added in p.endings:
            if 'ylidene' in text and not added and hydro & set(locs):
                return ABSTAIN
    return None


#: an ester name ('methyl... -oate', 'ethyl...carboxylate') that carries an alkoxycarbonyl prefix
_ESTER_WORD = re.compile(r"\S(?:oate|carboxylate)$")
_OXYCARBONYL = re.compile(r"oxy[)\]}]*carbonyl[)\]}]")  # '(methoxycarbonyl)', '[(benzyloxy)carbonyl]'


@register('P-44.1.1')
def ester_with_oxycarbonyl_prefix_unread(mol, name):
    """ (the Blue Book) "The senior parent structure has the maximum number of substituents
    corresponding to the principal characteristic group": an alkoxycarbonyl prefix beside an ester suffix may be a
    second ester group the parent should carry ('dimethyl butanedioate', not 'methyl 3-(methoxycarbonyl)
    propanoate'). The principal-group count check has no ester class, so it does not read this: ABSTAIN."""
    if not name or ' ' not in name.strip():
        return None
    if _ESTER_WORD.search(name.strip()) and _OXYCARBONYL.search(name):
        return ABSTAIN
    return None


#: an acyclic N that is not an amide, sulfonamide or imide N (the N of an acyl group is part of its suffix group)
_N_CENTRE = Chem.MolFromSmarts('[NX3;!R;!$(N[#6,#16]=[O,S,N]);!$(N-[#6]#N)]')
_PRINCIPAL = tuple(Chem.MolFromSmarts(s) for s in (
    '[CX3](=[O,S])[OX2H1,SX2H1]', '[CX3](=[O,S])[#7]', '[CX2]#[NX1]', '[CX3H1](=O)', '[CX3](=O)([#6])[#6]',
    '[OX2H1][#6]', '[SX2H1][#6]'))
def _multiplicative_name(name) -> bool:
    """True when the reader marks a unit of ``name`` multiplicative ('1,1'-[...azanediyl]di(propan-2-ol)')."""
    parsed = read_units(name)
    return parsed is None or any('multiplicative' in p.notes for p in parsed[2]) or 'azanediyl' in name


@register('P-51.3.1')
def n_centre_twin_halves_unread(mol, name):
    """ "Preferred IUPAC multiplicative names" (the Blue Book): "Multiplicative nomenclature is
    preferred to substitutive nomenclature... to express multiple occurrences of identical parent structures"
    ('4,4'-azanediyldibenzonitrile (PIN)',:26419). The multiplicative check does not read an acyclic N centre; when
    such an N joins two halves of the same constitution (stereodescriptors left out: the parent structures are
    identical in constitution, and their descriptors are cited separately) that each hold a principal group, and
    the name is not multiplicative, ABSTAIN."""
    if not name or len(Chem.GetMolFrags(mol)) != 1 or _multiplicative_name(name):
        return None
    principal = {m[0] for p in _PRINCIPAL for m in mol.GetSubstructMatches(p)}
    if not principal:
        return None
    for (n_idx,) in mol.GetSubstructMatches(_N_CENTRE):
        ends = [nb for nb in mol.GetAtomWithIdx(n_idx).GetNeighbors() if nb.GetAtomicNum() > 1]
        if len(ends) < 2:
            continue
        bonds = [mol.GetBondBetweenAtoms(n_idx, e.GetIdx()).GetIdx() for e in ends]
        cut = Chem.FragmentOnBonds(mol, bonds, addDummies=True, dummyLabels=[(1, 1)] * len(bonds))
        frags = Chem.GetMolFrags(cut, asMols=False, sanitizeFrags=False)
        seen = {}
        for e in ends:
            atoms = next(f for f in frags if e.GetIdx() in f)
            real = {i for i in atoms if i < mol.GetNumAtoms()}
            key = Chem.MolFragmentToSmiles(cut, list(atoms), isomericSmiles=False, canonical=True)
            seen.setdefault(key, []).append(bool(real & principal))
        if any(len(v) >= 2 and all(v) for v in seen.values()):
            return ABSTAIN
    return None


#: the principal class of a name, read from its end, and the prefix that would carry the same class inside a unit
_CLASS_BY_ENDING = (
    (re.compile(r"(?:oic|carboxylic|sulfonic) acid$"), re.compile(r"carboxy|sulfo(?!n)")),
    (re.compile(r"amide$"), re.compile(r"carbamoyl|amido|amino\)-\d+[a-z]?'*-oxo|oxo\S*amino")),
    (re.compile(r"nitrile$"), re.compile(r"cyano")),
    (re.compile(r"(?:al|carbaldehyde)$"), re.compile(r"formyl|oxo")),
    (re.compile(r"one$"), re.compile(r"oxo")),
    (re.compile(r"(?:ol|thiol)$"), re.compile(r"hydroxy|sulfanyl")),
    (re.compile(r"amine$"), re.compile(r"amino")),
)


@register('P-44.1.1')
def principal_group_across_a_one_position_link_unread(mol, name):
    """ (the Blue Book) "The senior parent structure has the maximum number of substituents
    corresponding to the principal characteristic group", then the longer chain and the other criteria: when an
    enclosed 'amino', 'oxy' or 'sulfamoyl' unit (decided without a reader model, ``coverage._one_atom_unit``) holds a
    group of the name's principal class, the choice between the parent and the chain across the N or O link is one
    no check reads ('2-[(3-hydroxypropyl)amino]ethan-1-ol' for the PIN '3-[(2-hydroxyethyl)amino]propan-1-ol'):
    ABSTAIN."""
    if not name:
        return None
    end = name.strip()
    marker = next((m for e, m in _CLASS_BY_ENDING if e.search(end)), None)
    if marker is None:
        return None
    parsed = read_units(name)
    if parsed is None:
        return None
    for p in parsed[2]:
        if p.parent in ("amino", "oxy", "sulfamoyl") and p.unit.encl is not None:
            inner = "".join(pr.raw for pr in p.prefixes)
            if marker.search(inner):
                return ABSTAIN
    return None
