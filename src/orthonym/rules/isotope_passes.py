"""The passes of the isotope decorator over one labelled molecule (IUPAC 2013).

``rules.isotopes._decorate_labelled`` runs the strategies of the decorator once. Two kinds of input need a
second look when it declines, and each is made only then, so no name the first pass builds changes:

* a stereocentre a nuclide makes: the strategies run again on the molecule with those centres
  unspecified and the name they build is completed (``rules.isotope_induced``);
* a name that OPSIN reads as a tautomer of the input, where the first pass accepts only the drawing: the
  strategies run again with that reading accepted (``rules.isotope_compare.tautomer_passes``), when the
  first pass refused one.

Every name still reads back as the input by the full InChIKey with its isotope layer, so a pass can add
names and never a wrong one.
"""
from __future__ import annotations

from typing import Optional

from rdkit import Chem

from . import isotopes as _iso
from .isotope_compare import tautomer_passes
from .isotope_induced import decorate_induced, induced_centres


def lone_atom_isotope_name(original: Chem.Mol) -> Optional[str]:
    """The name of a labelled lone atom or monoatomic ion that reads back, or None.

    A lone atom names its nuclide inside its own name ('(36Cl)chloranide', ``rules.metal_atoms.lone_atom_name``);
    the skeleton name of the stripped atom is the name of another ion form ('chloride'), which OPSIN does not read
    with a nuclide in front. The same read-back as every candidate of the decorator decides."""
    from .metal_atoms import lone_atom_name
    name = lone_atom_name(original)
    if name is None:
        return None
    token = _iso._RADICAL_READING.set(original.GetAtomWithIdx(0).GetNumRadicalElectrons() > 0)
    try:
        return name if _iso._isotope_round_trips(name, original) else None
    finally:
        _iso._RADICAL_READING.reset(token)


def labelled_ion_salt_name(original: Chem.Mol, style: str) -> Optional[str]:
    """The name of a salt whose every label sits on a one-atom anion ('potassium (18F)fluoranide',
    'sodium deuteride', 'N,N,N-trimethylmethanaminium (36Cl)chloranide') that reads back, or None.

    The anion takes the name of the lone ion (:func:`lone_atom_isotope_name`; Table 8.1 of):
    the skeleton name of the stripped salt gives the class word ('fluoride'), which OPSIN does not read with
    a nuclide in front. The same read-back as every candidate of the decorator decides."""
    frags = Chem.GetMolFrags(original, asMols=False, sanitizeFrags=False)
    if len(frags) < 2:
        return None
    labelled = [a.GetIdx() for a in original.GetAtoms() if a.GetIsotope()]
    one_atom = {f[0] for f in frags if len(f) == 1}
    if not labelled or any(i not in one_atom or original.GetAtomWithIdx(i).GetFormalCharge() >= 0
                           for i in labelled):
        return None
    from .salts import name_salt
    try:
        name = name_salt(original, style=style)
    except Exception:  # noqa: BLE001 - a salt the producer cannot take is declined here
        return None
    if not name or not any(original.GetAtomWithIdx(i).GetSymbol() == 'H'
                           or f"({original.GetAtomWithIdx(i).GetIsotope()}" in name for i in labelled):
        return None
    return name if _iso._isotope_round_trips(name, original) else None


def decorate_passes(smiles: str, style: str, namer, original: Chem.Mol, stripped: Chem.Mol,
                    label_map) -> Optional[str]:
    """The name of ``original`` (``stripped`` and ``label_map`` as ``rules.isotopes.strip_isotopes``
    returns them for it), or None. The locants of its descriptors that cite an atom of a phane amplificant
    are spelt as composite locants (``rules.isotope_phane_locants``): every strategy of the passes
    writes integers, so the spelling is settled here, on the name that any of them returns."""
    from .isotope_phane_locants import decorated_with_composite_locants
    return decorated_with_composite_locants(_decorate_passes(smiles, style, namer, original, stripped, label_map),
                                            original)


def _decorate_passes(smiles: str, style: str, namer, original: Chem.Mol, stripped: Chem.Mol,
                     label_map) -> Optional[str]:
    """The passes of :func:`decorate_passes`."""
    induced = induced_centres(original)
    with tautomer_passes(original) as state:
        for accept in (False, True):
            state["accept"] = accept
            # The scope composer is not run as drawn on a molecule with an induced centre: every name it
            # builds lacks that descriptor and fails the read-back; it runs on the molecule without the
            # centre (``decorate_induced``).
            result = _iso._decorate_labelled(smiles, style, namer, original, stripped, label_map,
                                             composer=not induced)
            if result is None and induced:
                result = decorate_induced(style, namer, original, induced)
            if result is not None or not state["refused"]:
                return result
    return None
