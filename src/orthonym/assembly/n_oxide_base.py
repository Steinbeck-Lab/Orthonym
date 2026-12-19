"""The base of an amine or imine N-oxide, named for the functional class name '<base> N-oxide'.

The base is the whole parent of the name ('N,N-dimethyl-1-phenylmethanamine N-oxide'), not a piece spliced into a larger
name, so it is named as a fresh top-level compound and the locant rules of a whole compound apply to it: it cites the
'1' that 'N,N-dimethyl-1-phenylmethanamine' cites (USER ruling 2026-12-18; the Blue Book).
"""
from __future__ import annotations

from typing import Optional


def name_n_oxide_base(base_smiles: str, base_mol, mol, n_idx: int, matches=None) -> Optional[str]:
    """The name of the base ``base_smiles`` of an N-oxide of ``mol`` (N at ``n_idx``). The one N-oxide of a molecule
    on an acyclic nitrogen (``matches`` of the amine or imine N-oxide pattern) has a base that is the whole parent of
    '<base> N-oxide': without another charge it is named as a fresh top-level compound
    (``fragment_naming.isolated_naming_session``, fresh memo; None for a refusal). Any other base is named by the
    fragment naming (a second N-oxide stays a prefix of the base: '...dimethyl(oxo)-λ5-azanyl...')."""
    from .fragment_naming import isolated_naming_session, name_fragment_recursively
    whole_parent = matches is not None and len(matches) == 1 and not mol.GetAtomWithIdx(n_idx).IsInRing()
    if whole_parent and not any(a.GetFormalCharge() for a in base_mol.GetAtoms()):
        from ..errors import is_refusal_sentinel
        from ..namer import name_compound
        with isolated_naming_session(reset_cache=True):
            name = name_compound(base_smiles)
        return None if is_refusal_sentinel(name) else name
    return name_fragment_recursively(base_smiles)
