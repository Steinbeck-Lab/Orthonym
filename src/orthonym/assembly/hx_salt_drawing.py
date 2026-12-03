"""An amine drawn beside one hydrogen halide (``CN.Cl``), or beside a bare hydron and a halide ion (``CN.[H+].[Cl-]``),
named as its salt when the hydron has one place to go.

The salt of an organic base takes a binary name, the cation then the anion: "Preferred IUPAC names for salts of organic
bases are binary names formed by citing the name of the cation followed by that of the anion" (salts of organic bases,
the Blue Book); among the ways to name an amine salt, "Method (1) leads to preferred IUPAC names",
'methanaminium chloride (PIN)' (amine and imine salts, cation and anion names); and the monosalt of a
diamine is named the same way, '2-aminoethan-1-aminium chloride (PIN)', while 'ethane-1,2-diamine monohydrochloride'
is a name of general nomenclature. The adduct name ('methanamine—hydrogen chloride (1/1)') is kept for
a salt "of indefinite structure": "When the above rule cannot be applied because the structure is indefinite, amine and
imine salts are named as organic-inorganic adducts", as '2-ethylbenzene-1,4-diamine—hydrogen chloride (1/1)'
, whose two nitrogen atoms are not alike. The last sentence there, "Preferred IUPAC names cannot be assigned to
salts that include inorganic acids pending the development of rules ...", speaks of those adduct names, which cite the
inorganic acid by its name; the salt names above it are preferred names.

So the input is named through its salt drawing (the hydron moved from the halogen, or from the bare hydron, to the one
site) when, and only when, that site is definite (:func:`hx_salt_drawing`):

* every nitrogen atom of the organic part is a site, and every three-bonded phosphorus and arsenic atom; no site is
  ruled out as "not basic", so a molecule with two unlike nitrogen atoms (an amine and an amide, an amine and a
  pyridine) keeps its adduct name;
* a site whose salt would put the hydron where the compound does not take it makes the salt indefinite: an
  enamine-type nitrogen (the hydron of an enamine salt can sit on carbon, of an enaminone on oxygen), an amide-type
  nitrogen (bonded to C, P or S that carries =O or =S: amides, lactams, imides, thioamides, sulfonamides take it on the
  chalcogen), a pyrrole-type ring nitrogen (with a hydrogen atom or three ring bonds: pyrroles and indoles take it on
  carbon, pyridones on oxygen), a nitrogen triple-bonded (a nitrile), double-bonded to an atom other than carbon, or
  in a cumulated group (an isocyanate, an isothiocyanate, a carbodiimide), and an imine nitrogen on a carbon that also
  carries O, S or N (an imidic acid or lactim drawing, an imidate, an oxazoline, an amidine);
* the salt drawn on each site must be one species (one fixed-hydrogen InChI, stereo included): two nitrogen atoms
  related by symmetry give one salt; any drawing that RDKit cannot sanitize makes the salt indefinite.

The standard InChIKey does not see the site (both salts of ``NCCN(C)C.Br`` share the input's key), so the rule above is
the guard that the salt name states the right one. The name ships only when the salt drawing's own row is a PIN that
OPSIN reads back itself (``verified == 'opsin'``, which compares the site of the hydron of a charged input,
``validation.protonation_identity``), and when the input and the salt drawing share one standard InChIKey; the row keeps
that label, as the book gives the salt name as the preferred name of this compound. Any other input, or a salt drawing
without that row, is named as drawn, as before.

The input is read as written only where RDKit reads it as the engine does: an input with a stereo group (a racemate or
an unknown enantiomer, which the engine reads apart), a stereocentre on an atom other than carbon (a lone-pair centre,
which the engine respells first) or a chirality other than tetrahedral is named as drawn; a molecule input goes through
the engine's own reading (``input_mol.smiles_for``), and one it refuses is refused as before. Only the PIN style
(``style='pin'``) names through the salt drawing.

Kept out of ``namer.py`` so that file stays within its size budget."""
from __future__ import annotations

import contextlib
import contextvars
from typing import Optional

from rdkit import Chem

#: the hydrogen halides (as the halogen) and the halide ions
_HALOGENS = frozenset({'F', 'Cl', 'Br', 'I'})
#: the elements of an organic part named here; any other element (a metal) leaves the input as drawn
_NONMETALS = frozenset({'H', 'B', 'C', 'N', 'O', 'F', 'Si', 'P', 'S', 'Cl', 'As', 'Se', 'Br', 'Te', 'I'})
#: a nitro group, the one charge-separated group an organic part may hold (its charges cancel within the group)
_NITRO = Chem.MolFromSmarts('[N+](=O)[O-]')
#: a nitrogen whose salt is indefinite (module docstring): enamine-type, amide-type, pyrrole-type, a nitrile, double
#: bonded to an atom other than carbon, in a cumulated group, or an imine N on a carbon that carries O, S or N
_INDEFINITE_N = tuple(Chem.MolFromSmarts(s) for s in (
    '[#7]-[#6]=,#[#6]',
    '[#7]-[#6,#15,#16]=[#8,#16]',
    '[n;H1,X3]',
    '[#7]#*',
    '[#7]=[!#6]',
    '[#7]=[#6]=*',
    '[#7]=[#6]-[#7,#8,#16]',
))

#: True while a caller's input is named: a naming inside it (the salt drawing, the drawing as written, a respelling the
#: namer names on the way) does not come back here
_OPEN: "contextvars.ContextVar[bool]" = contextvars.ContextVar("orthonym_hx_salt_open", default=False)


@contextlib.contextmanager
def caller_call():
    """While this block runs, :func:`hx_salt_row` names nothing."""
    token = _OPEN.set(True)
    try:
        yield
    finally:
        _OPEN.reset(token)


def is_open() -> bool:
    """True inside :func:`caller_call`."""
    return _OPEN.get()


def _hydrogen_halide(frag) -> Optional[str]:
    """The halogen of a neutral hydrogen halide with no isotope label, else None."""
    if frag.GetNumAtoms() != 1:
        return None
    atom = frag.GetAtomWithIdx(0)
    if (atom.GetSymbol() in _HALOGENS and atom.GetFormalCharge() == 0 and atom.GetTotalNumHs() == 1
            and not atom.GetIsotope() and not atom.GetNumRadicalElectrons()):
        return atom.GetSymbol()
    return None


def _halide_ion(frag) -> Optional[str]:
    """The halogen of a halide ion with no isotope label, else None."""
    if frag.GetNumAtoms() != 1:
        return None
    atom = frag.GetAtomWithIdx(0)
    if (atom.GetSymbol() in _HALOGENS and atom.GetFormalCharge() == -1 and atom.GetTotalNumHs() == 0
            and not atom.GetIsotope() and not atom.GetNumRadicalElectrons()):
        return atom.GetSymbol()
    return None


def _bare_hydron(frag) -> bool:
    """A bare hydron with no isotope label ('[H+]')."""
    if frag.GetNumAtoms() != 1:
        return False
    atom = frag.GetAtomWithIdx(0)
    return (atom.GetAtomicNum() == 1 and atom.GetFormalCharge() == 1 and atom.GetDegree() == 0
            and not atom.GetIsotope())


def _organic_part_ok(frag) -> bool:
    """The organic part holds carbon, only nonmetals, no radical electron, and no charge outside a nitro group."""
    atoms = list(frag.GetAtoms())
    if not any(a.GetSymbol() == 'C' for a in atoms):
        return False
    if any(a.GetSymbol() not in _NONMETALS or a.GetNumRadicalElectrons() for a in atoms):
        return False
    charged = {a.GetIdx() for a in atoms if a.GetFormalCharge()}
    nitro = {i for match in frag.GetSubstructMatches(_NITRO) for i in match[:3:2]}
    return charged <= nitro


def _sites(frag):
    """Every neutral nitrogen atom, and every neutral three-bonded phosphorus and arsenic atom, in canonical-rank
    order; None when a site is a nitrogen whose salt is indefinite (``_INDEFINITE_N``)."""
    indefinite = {match[0] for pattern in _INDEFINITE_N for match in frag.GetSubstructMatches(pattern)}
    out = []
    for atom in frag.GetAtoms():
        if atom.GetFormalCharge():
            continue
        if atom.GetSymbol() == 'N' or (atom.GetSymbol() in ('P', 'As')
                                       and atom.GetTotalValence() == 3):
            if atom.GetIdx() in indefinite:
                return None
            out.append(atom.GetIdx())
    ranks = list(Chem.CanonicalRankAtoms(frag, breakTies=True))
    return sorted(out, key=lambda i: ranks[i])


def _fixed_h_inchi(mol) -> str:
    from rdkit.Chem.inchi import MolToInchi
    try:
        return MolToInchi(mol, options='/FixedH') or ''
    except Exception:  # noqa: BLE001 -- no InChI is no species: the caller declines
        return ''


def hx_salt_drawing(smiles) -> Optional[str]:
    """The SMILES of the salt drawing of ``smiles`` (an amine with one hydrogen halide, or with a bare hydron and a
    halide ion, 1:1) when its protonation site is definite (module docstring), else None. ``smiles`` may be a SMILES
    string or an RDKit molecule."""
    try:
        if isinstance(smiles, Chem.Mol):
            # only a molecule of two or three parts is read here (its reading is then made twice, here and by the
            # engine; a pure function); any other molecule reaches the engine's reading once, as before
            if smiles.GetNumAtoms() == 0 or len(Chem.GetMolFrags(smiles)) not in (2, 3):
                return None
            from ..input_mol import smiles_for
            smiles = smiles_for(smiles)
        if not isinstance(smiles, str) or '.' not in smiles or '|' in smiles:
            return None
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or mol.GetStereoGroups():
            return None
        if any(a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED
               and (a.GetSymbol() != 'C' or a.GetChiralTag() not in (Chem.ChiralType.CHI_TETRAHEDRAL_CW,
                                                                      Chem.ChiralType.CHI_TETRAHEDRAL_CCW))
               for a in mol.GetAtoms()):
            return None
        frags = Chem.GetMolFrags(mol, asMols=True)
        if len(frags) == 2:
            halogens = [_hydrogen_halide(f) for f in frags]
            if sum(h is not None for h in halogens) != 1:
                return None
            halogen = next(h for h in halogens if h)
            organic = frags[halogens.index(None)]
        elif len(frags) == 3:
            hydrons = [f for f in frags if _bare_hydron(f)]
            halides = [h for h in (_halide_ion(f) for f in frags) if h]
            organic_parts = [f for f in frags if not _bare_hydron(f) and _halide_ion(f) is None]
            if len(hydrons) != 1 or len(halides) != 1 or len(organic_parts) != 1:
                return None
            halogen, organic = halides[0], organic_parts[0]
        else:
            return None
        if not _organic_part_ok(organic):
            return None
        sites = _sites(organic)
        if not sites:
            return None
        drawings = {}
        for idx in sites:
            rw = Chem.RWMol(organic)
            atom = rw.GetAtomWithIdx(idx)
            atom.SetFormalCharge(1)
            atom.SetNumExplicitHs(atom.GetTotalNumHs() + 1)
            atom.SetNoImplicit(True)
            try:
                Chem.SanitizeMol(rw)
            except Exception:  # noqa: BLE001 -- a salt RDKit cannot draw makes the site indefinite
                return None
            ion_smiles = f"{Chem.MolToSmiles(rw)}.[{halogen}-]"
            ion = Chem.MolFromSmiles(ion_smiles)
            key = _fixed_h_inchi(ion) if ion is not None else ''
            if not key:
                return None
            drawings.setdefault(key, ion_smiles)
        if len(drawings) != 1:
            return None
        ion_smiles = next(iter(drawings.values()))
        if Chem.MolToInchiKey(mol) != Chem.MolToInchiKey(Chem.MolFromSmiles(ion_smiles)):
            return None
        return ion_smiles
    except Exception:  # noqa: BLE001 -- a drawing that fails to build is no salt: the input is named as drawn
        return None


def hx_salt_row(namer, smiles) -> Optional[dict]:
    """The ``name_tiered`` row of ``smiles`` named through its salt drawing (:func:`hx_salt_drawing`), or None: the
    namer's style is not 'pin', the drawing is indefinite, or its row is not a PIN that OPSIN reads back itself. The
    row keeps the salt drawing's label, says ``source == 'hx_salt_drawing'`` and gives the drawing under
    ``salt_drawing``."""
    if getattr(namer, 'style', None) != 'pin':
        return None
    ion_smiles = hx_salt_drawing(smiles)
    if ion_smiles is None:
        return None
    row = namer.name_tiered(ion_smiles)
    if row.get('tier') != 'pin_verified' or row.get('verified') != 'opsin' or not row.get('name'):
        return None
    from rdkit.Chem import rdMolDescriptors
    from ..input_mol import smiles_for
    mol = Chem.MolFromSmiles(smiles if isinstance(smiles, str) else smiles_for(smiles))
    return {**row, 'source': 'hx_salt_drawing', 'formula': rdMolDescriptors.CalcMolFormula(mol),
            'salt_drawing': ion_smiles}
