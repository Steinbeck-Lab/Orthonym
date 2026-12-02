"""A ring parent from the name table cites the lambda of a ring atom with a nonstandard bonding number.

The rule on nonstandard bonding numbers (the Blue Book) cites 'λn' with the atom's locant on the parent hydride,
also where the ring bonds force the number ('1,1-dimethyl-3-{[(1λ4-thian-3-yl)sulfanyl]methyl}-1λ4-thiane (PIN)',
the Blue Book; '1H-1λ4-thiophen-1-one (PIN)', the Blue Book). ``heterocycles.name_heterocycle`` returns the
name table's ring name ('thiane', 'thietane', 'thiophene', 'thiomorpholine') before its lambda branch, so the
substituted-heterocycle path, which asks for it (``cite_lambda_on_table``), spelt '1,1-dimethylthiane' and
'thiane-1,4-dione'. :func:`lambda_on_table_name` gives that path the table name with its lambda.
"""
from __future__ import annotations

import re
from typing import Optional

from .lambda_convention import LAMBDA, nonstandard_bonding_number

#: retained ring names whose chalcogen takes locant 1 ('thiomorpholine (S instead of O) (PIN)', the Blue Book); with a
#: nonstandard bonding number the chalcogen is cited '1λn-thiomorpholine', as ``ring_chalcogen_oxide`` spells it
_CHALCOGEN_MORPHOLINES = {'thiomorpholine': 'S', 'selenomorpholine': 'Se', 'telluromorpholine': 'Te'}


def _bare_ring_name(name: str) -> str:
    """``name`` less its lambda symbols and its indicated hydrogen ('1H-1λ6-thiophene' -> '1-thiophene')."""
    return re.sub(r'^(?:\d+H-)+', '', re.sub(LAMBDA + r'\d+', '', name))


def lambda_on_table_name(mol, ring_atoms, table_name: str) -> Optional[str]:
    """The table name of a ring that holds an atom with a nonstandard bonding number, cited with its lambda, or None.

    The lambda branch of the heterocycle namer (``heterocycles._name_lambda_heteromonocycle``) gives the name when it
    spells the same ring name ('1λ4-thiane', '1,4λ6-oxathiane', '1H-1λ6-thiophene'); the chalcogen of a retained
    morpholine is '1λn-'. None when the element of a lambda atom occurs twice in the ring (the lambda branch's
    numbering could then differ from the caller's) or when the lambda branch spells another ring name."""
    hyper = [i for i in ring_atoms if nonstandard_bonding_number(mol, i) is not None]
    if not hyper:
        return None
    symbols = [mol.GetAtomWithIdx(i).GetSymbol() for i in ring_atoms]
    if any(symbols.count(mol.GetAtomWithIdx(i).GetSymbol()) > 1 for i in hyper):
        return None
    element = _CHALCOGEN_MORPHOLINES.get(table_name)
    if element is not None:
        if len(hyper) == 1 and mol.GetAtomWithIdx(hyper[0]).GetSymbol() == element:
            return f"1{LAMBDA}{nonstandard_bonding_number(mol, hyper[0])}-{table_name}"
        return None
    from .heterocycles import (_name_lambda_heteromonocycle, classify_heterocycle, get_heteroatom_locants,
                               orient_heterocycle)
    oriented, _ = orient_heterocycle(mol, ring_atoms)
    if not oriented:
        return None
    name = _name_lambda_heteromonocycle(mol, oriented, get_heteroatom_locants(oriented, mol),
                                        classify_heterocycle(mol, ring_atoms))
    if not name:
        return None
    bare = _bare_ring_name(name)
    if bare == table_name or re.sub(r'^\d+-', '', bare) == table_name:
        return name
    return None
