"""Radical identity: does a name's OPSIN parse carry the same radical centres as
the input structure?

The full standard InChIKey encodes neither radical electrons nor bond order, so
it cannot tell a radical from a closed-shell or differently placed twin with the
same formula and connectivity:

    [CH2][CH2]      vs  C=C                 (ethane-1,2-diyl vs ethene)
    [O]c1ccc([O])cc1 vs O=C1C=CC(=O)C=C1    (a bis(oxyl) vs p-benzoquinone)
    CN(C)[O]        vs  C[N+](C)[O-]        (an aminoxyl vs its charge form)
    [CH2]C=CC       vs  C=C[CH]C            (two allyl-type radical sites)

Every gate that accepts a name on full-key equality alone is therefore
radical-blind. This module is the one definition of the stricter rule, applied
whenever the input or the parse carries a chemical radical:

  1. the radical profile (element and radical-electron count of every radical
     atom) must be equal -- this also rejects a lambda-convention name whose
     parse is a radical for a closed-shell input, and the reverse;
  2. the stereo-stripped canonical isomeric SMILES must be equal -- graph
     identity over element, charge, hydrogen count, isotope, bond order and
     radical placement. Stereo is left to the caller's own stereo logic.

The verdict also answers for the other thing the standard key cannot see, the hydrogens of a
hypervalent halogen (``key_blind_hydrogens``): every gate that asks this module about a name
asks that too, so a name that adds or loses a hydrogen on an iodine is a ``"mismatch"`` here whatever its
radical profile. It is asked from this one function because this is the verdict every full-key
gate already consults (the validity gate, the self-consistency verdict, the shipped-name round trip,
``verify_or_none`` and the rule-level read-backs), so no gate needs a second call.

Radical electrons on most METAL atoms are not counted: RDKit's valence model
assigns them to bare cations such as [Pb+2] or [Sn+2] and to covalent metal
centres, and they are not chemical radicals in the sense of. The p-block
metals Al, Ga, In, Sn, Tl, Pb, Bi and Po are the exception, because names
radicals on them ('stannyl' the Blue Book, 'plumbyl', 'alumanyl'
) and the key cannot place them either: [SnH2][SnH2][SnH3]
(tristannan-1-yl) and [SnH3][SnH][SnH3] (tristannan-2-yl) share one InChIKey. A
radical electron on one of these counts unless the atom is drawn as a salt: a
bare ion (no neighbour, no hydrogen, charged) or an atom with no hydrogen whose
neighbours are all salt-like (N, O, F, S, Cl, Se, Br, Te, I) -- so 'tin(II)
dichloride' ([Sn+2].2[Cl-], parsed as Cl[Sn]Cl) stays "n/a". Transition metals
and groups 1/2 stay excluded (Cu+2, Mn+2 and Cl[Mg] carry RDKit radical
counts).

An input whose carbon radicals are the carbons that lost their bond to its one bond-free metal atom
(``[Li].CCC[CH2]``, the ``RECONNECT_RADICAL`` drawings of ``data/metal_scope.py``) is judged against its bonded
drawing (``CCCC[Li]``): it is another drawing of the same compound (``_radical_joined_drawing``).

One named whole-molecule exemption: dioxygen, the retained name for O2
(data/retained_names.py), whose ground state is the triplet [O][O] while OPSIN
draws O=O; says radical names "do not indicate nor imply an electronic
structure or spin multiplicity" (the Blue Book).
"""
from typing import Tuple

from rdkit import Chem

# Non-metals and metalloids: a radical electron on one of these is a chemical
# radical (silyl, boranyl, arsanyl, germyl ... are radicals).
_NONMETALS = frozenset({
    1, 2, 5, 6, 7, 8, 9, 10, 14, 15, 16, 17, 18, 32, 33, 34, 35, 36,
    51, 52, 53, 54, 85, 86,
})

# p-block metals whose radicals names (stannyl, plumbyl, alumanyl, ...):
# Al, Ga, In, Sn, Tl, Pb, Bi, Po. Counted unless drawn as a salt (see below).
_P_BLOCK_METALS = frozenset({13, 31, 49, 50, 81, 82, 83, 84})
# Neighbours that make a hydrogen-free p-block metal a salt-like (ionic or
# covalent-salt) drawing rather than a radical centre.
_SALT_LIKE_NEIGHBOURS = frozenset({7, 8, 9, 16, 17, 34, 35, 52, 53})

# (input canonical SMILES, parse canonical SMILES) pairs accepted by name.
_EXEMPT_PAIRS = frozenset({("[O][O]", "O=O")})


def _is_radical_centre(atom) -> bool:
    """Does this atom's radical electron count as a chemical radical?"""
    if not atom.GetNumRadicalElectrons():
        return False
    z = atom.GetAtomicNum()
    if z in _NONMETALS:
        return True
    if z not in _P_BLOCK_METALS:
        return False
    if atom.GetTotalNumHs():
        return True
    if atom.GetDegree() == 0:
        return atom.GetFormalCharge() == 0   # a bare ion is a salt drawing
    return not all(nb.GetAtomicNum() in _SALT_LIKE_NEIGHBOURS
                   for nb in atom.GetNeighbors())


def radical_profile(mol) -> Tuple[Tuple[str, int], ...]:
    """Sorted (element, radical electrons) of every radical centre: each
    non-metal radical atom, and each p-block-metal radical atom not drawn as a
    salt."""
    return tuple(sorted(
        (a.GetSymbol(), a.GetNumRadicalElectrons())
        for a in mol.GetAtoms()
        if _is_radical_centre(a)))


def _stereo_free_smiles(mol) -> str:
    copy = Chem.Mol(mol)
    Chem.RemoveStereochemistry(copy)
    return Chem.MolToSmiles(copy)


def _radical_joined_drawing(input_smiles: str):
    """The bonded drawing of an input whose carbon radicals are the carbons that lost their bond to its one
    bond-free metal atom (``[Li].CCC[CH2]`` -> ``CCCC[Li]``, mechanism ``RECONNECT_RADICAL`` of
    ``data/metal_scope.py``), else None. Such an input is another drawing of the compound of its bonded drawing
    (the same standard InChIKey and an independent count of atoms, charges and radical electrons:
    ``assembly.metal_offer.metal_radical_joined_spelling_and_order``), so a name of it is judged against the bonded
    drawing, as the name of an ionic or a dative drawing is judged against its other drawing (user decision
    2026-11-06). Any other radical input keeps the strict rule."""
    from ..assembly.metal_offer import metal_radical_joined_spelling_and_order
    joined = metal_radical_joined_spelling_and_order(input_smiles)
    return joined[0] if joined is not None else None


def _organic_part_smiles(mol):
    """The canonical SMILES of ``mol`` without its metal atoms, every other atom with its hydrogens fixed and with
    no charge and no radical electron (the bonds to the metal are the ones a drawing of the compound may break
    heterolytically or homolytically); None when RDKit cannot write it."""
    from ..perception.metals import RADICAL_JOIN_METAL_SYMBOLS
    if mol is None:
        return None
    try:
        rw = Chem.RWMol(mol)
        for atom in rw.GetAtoms():
            atom.SetNumExplicitHs(atom.GetTotalNumHs())
            atom.SetNoImplicit(True)
            atom.SetFormalCharge(0)
            atom.SetNumRadicalElectrons(0)
        for idx in sorted((a.GetIdx() for a in rw.GetAtoms() if a.GetSymbol() in RADICAL_JOIN_METAL_SYMBOLS),
                          reverse=True):
            rw.RemoveAtom(idx)
        part = rw.GetMol()
        part.UpdatePropertyCache(strict=False)
        return Chem.MolToSmiles(part, isomericSmiles=False)
    except (RuntimeError, ValueError):
        return None


def radical_identity_verdict(input_smiles: str, parsed_smiles: str) -> str:
    """:func:`_radical_identity_verdict_impl`, memoised for the life of the process:
    the verdict is a pure function of the two strings (RDKit parses and radical
    profiles only; no provenance, no budget), so one process computes it once per
    pair. ``ORTHONYM_MEMO=off|verify`` and ``ORTHONYM_PROCESS_CACHE=0`` bypass the
    memo exactly as for ``fg_detect``."""
    from ..assembly.memo import pure_cache_or_compute
    return pure_cache_or_compute(
        "radical_identity_verdict", (input_smiles, parsed_smiles),
        lambda: _radical_identity_verdict_impl(input_smiles, parsed_smiles))


def _radical_identity_verdict_impl(input_smiles: str, parsed_smiles: str) -> str:
    """``"n/a"`` when neither side carries a chemical radical (the caller's own
    checks decide), else ``"ok"`` or ``"mismatch"``. A radical input whose parse
    RDKit cannot read is a ``"mismatch"`` (fail closed). A parse whose hydrogens on a
    hypervalent halogen are not the input's is a ``"mismatch"`` too
    (``key_blind_hydrogens``)."""
    from .key_blind_hydrogens import key_blind_hydrogen_verdict
    if key_blind_hydrogen_verdict(input_smiles, parsed_smiles) == "mismatch":
        return "mismatch"
    # a hydrogen molecule drawn '[HH]' and read '[H][H]' is one graph (perception.lone_pair_reading)
    from ..perception.lone_pair_reading import hydrogen_molecules_as_atoms
    mi = Chem.MolFromSmiles(input_smiles) if input_smiles else None
    if mi is None:
        return "n/a"
    mi = hydrogen_molecules_as_atoms(mi)
    pi = radical_profile(mi)
    mo = Chem.MolFromSmiles(parsed_smiles) if parsed_smiles else None
    if mo is None:
        return "mismatch" if pi else "n/a"
    mo = hydrogen_molecules_as_atoms(mo)
    po = radical_profile(mo)
    if not pi and not po:
        return "n/a"
    if (Chem.MolToSmiles(mi), Chem.MolToSmiles(mo)) in _EXEMPT_PAIRS:
        return "ok"
    joined = _radical_joined_drawing(input_smiles) if pi else None
    if joined is not None:
        verdict = _radical_identity_verdict_impl(joined, parsed_smiles)
        if verdict != "n/a":
            return verdict
        # the key does not see on which carbon the metal sits ('[Li]CC=CC' and '[Li]C(C)C=C' share one): the
        # parts without the metal must be one graph, with the hydrogens of every atom
        joined_mol = Chem.MolFromSmiles(joined)
        if joined_mol is None:
            return "mismatch"
        same = _organic_part_smiles(hydrogen_molecules_as_atoms(joined_mol)) == _organic_part_smiles(mo)
        return "ok" if same else "mismatch"
    if pi != po:
        return "mismatch"
    return "ok" if _stereo_free_smiles(mi) == _stereo_free_smiles(mo) else "mismatch"
