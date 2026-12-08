"""The locant-free name of a ring parent completely substituted by one halogen.

"All locants are omitted in compounds or substituent groups in which all substitutable positions are completely
substituted or modified, for example, by hydro, in the same way. Except for hydrogen atoms attached to chalcogen atoms,
such as in acids, alcohols, and to the carbon atoms of formyl groups (aldehydes), all hydrogen atoms are considered
substitutable" (heading "Omission of locants"); 'heptafluorobutanoic acid (PIN)'.

The producers of such names cite the halogen locants ('1,2,3,4,5,6,7,8-octachloronaphthalene'), each in its own
render. This is the one audited place that removes them, at the top-level exit of ``Orthonym.name``, for the class
:func:`.locant_omission.uniformly_halogenated_ring` decides on the structure: the name changes only when it cites
exactly one locant set of n entries before the multiplied halogen prefix of n, and nothing in the name is left to
need a locant once that set goes (or one suffix locant that no isomer needs, 'pentafluorobenzenethiol'). A name that
keeps a locant or a fusion descriptor is left as it is: the book cites the prefix locants beside an essential one in
'1,2,3-trimethyltrisulfan-2-ium (PIN)' and omits them in 'heptamethyltrisilan-2-ylium (PIN)'
, and the engine's ruling "an essential locant left restores them all" stands
(``tests/unit/rules/test_p14_3_4_5_parent_scope.py``).

The locant-free name ships only when OPSIN reads it to the input's full InChIKey and no spelling check fails on it;
else the name stays as it was (and ``validation/spelling/checks_perhalo_ring_locant`` reads the cited form as a
spelling failure).
"""
from __future__ import annotations

import contextvars
from typing import Optional, Tuple

from rdkit import Chem
from ..perception.molcache import parse_smiles

#: Set while an adduct component is named as a fresh outermost naming (``fragment_naming.name_in_fresh_frame``): the
#: component is not the caller's input, so its name is not changed here.
COMPONENT_FRAME = contextvars.ContextVar("orthonym_component_frame", default=False)


def locant_free_spelling(name: str, found: Tuple[str, int, bool], *, ion_word: bool = False) -> Optional[str]:
    """``name`` without the locants of its uniform halogen prefix, or None when the name is not in the forced form
    (``validation.spelling.uniform_halogen_class.locant_free_spelling``, the one spelling the spelling check reads)."""
    from ..validation.spelling.uniform_halogen_class import locant_free_spelling as spelling
    return spelling(name, found, ion_word=ion_word)


def uniform_halogen_name(name, smiles: str):
    """The locant-free name for the caller's input when it is in the class and the locant-free form reads back; else
    ``name`` (``namer``'s top-level exit)."""
    from ..errors import is_failure_name
    from .locant_omission import (
        uniform_suffix_ring,
        uniformly_halogenated_ring,
        uniformly_substituted_ring,
    )
    if not isinstance(name, str) or not name or is_failure_name(name) or COMPONENT_FRAME.get():
        return name
    from .metal_offer import INSIDE_METAL_REWRITE
    if INSIDE_METAL_REWRITE.get():
        return name
    try:
        mol = parse_smiles(smiles)
        # one halogen, else any one kind of group ('2,3,5,6-tetramethylpyrazine' -> 'tetramethylpyrazine'), else one
        # kind of suffix group ('benzene-1,2,3,4,5,6-hexacarboxylic acid' -> 'benzenehexacarboxylic acid'); a ring of
        # sulfonyl halides is in the last two, and the producer's name decides which spelling applies
        found = [c for c in (d(mol) for d in (uniformly_halogenated_ring, uniformly_substituted_ring,
                                              uniform_suffix_ring)) if c] if mol is not None else []
        ion_word = False
        if not found and mol is not None:
            # a salt or anion of such a ring ('sodium 2,3,4,5,6-pentafluorophenoxide'); the class is still this
            # module's predicate, on the anion's neutral parent, and the anion's word is its own unit
            from ..validation.spelling.uniform_halogen_class import salt_class
            salt = salt_class(mol, decide=lambda m: uniformly_halogenated_ring(m) or uniform_suffix_ring(m))
            found, ion_word = [salt] if salt else [], True
        if not found:
            return name
        from ..namer import _caller_input
        caller = _caller_input()
        caller_mol = parse_smiles(caller) if caller else None
        if caller_mol is None or Chem.MolToSmiles(mol) != Chem.MolToSmiles(caller_mol):
            return name
        twin = next((t for t in (locant_free_spelling(name, f, ion_word=ion_word) for f in found) if t), None)
        if twin is None or twin == name:
            return name
        from ..metrics.provenance import get_provenance, name_carries_non_pin_part
        if name_carries_non_pin_part(get_provenance(), name):
            return name
        if not _reads_back(twin, mol):
            return name
        from ..validation.pin_spelling import check_pin_spelling
        if check_pin_spelling(mol, twin):
            return name
        return twin
    except Exception:  # noqa: BLE001 - the twin is an offer: any failure keeps the producer's name
        return name


def _reads_back(twin: str, mol) -> bool:
    from ..validation.opsin_roundtrip import opsin_parse
    parsed = opsin_parse(twin)
    back = Chem.MolFromSmiles(parsed) if parsed else None
    if back is None:
        return False
    return Chem.MolToInchiKey(back) == Chem.MolToInchiKey(mol)
