"""The prefixes of a benzene amidine that has ring substituents too.

The benzene namer glued the N/N' prefix string of the amidine to the ring prefix string, ring prefixes first and with no
hyphen ('3,4-dimethoxyN'-{...}benzene-1-carboximidamide'), which reads as no structure.
"""
from typing import Dict, List


def amidine_and_ring_prefixes(ring_groups: Dict[str, List[int]], n_substituents) -> str:
    """The N and N' groups ((nlocant, name) pairs) in the same name-keyed set as the ring prefixes, so that the whole
    set is cited in one alphanumerical series (the Blue Book) and a name on a ring atom and on a nitrogen
    takes one multiplying prefix, as for a benzamide (``benzene._name_substituted_benzamide``:
    'N,4-dimethylbenzamide')."""
    from .benzene import _build_prefix_string_with_locants
    merged: Dict[str, List] = {name: list(locants) for name, locants in ring_groups.items()}
    for nlocant, name in n_substituents:
        merged.setdefault(name, []).append(nlocant)
    return _build_prefix_string_with_locants(merged, mono_needs_locant=True)
