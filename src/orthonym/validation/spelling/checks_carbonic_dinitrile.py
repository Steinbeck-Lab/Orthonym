"""Spelling check: the dinitrile of carbonic acid written as a substituted propanedinitrile (registered with
:func:`orthonym.validation.pin_spelling.register`).

Heading "Nitriles/cyanides corresponding to carbonic, and di- and polycarbonic acids"
(the Blue Book): "Nitriles corresponding to carbonic acid and di- and polycarbonic acids are named by functional
class nomenclature." Its examples: NC-CO-CN 'carbonyl dicyanide (PIN)', NC-C(=NH)-CN 'carbonimidoyl dicyanide
(PIN) (not 2-iminopropanedinitrile)', NC-C(=NNH2)-CN 'carbonohydrazonoyl dicyanide (PIN) (not
2-hydrazonopropanedinitrile)'. So a name that writes NC-C(=X)-CN (X = O, S, Se, Te or N, substituted or not)
as a 'propanedinitrile' ('[(3-chlorophenyl)hydrazinylidene]propanedinitrile') is a valid name and not the PIN, with
or without the locant 2.

The structure side is the one carbon of the molecule that holds two nitrile groups; it is acyclic and has a double
bond to a neutral chalcogen or nitrogen atom. The name side ends in 'propanedinitrile'. A C=C ylidene
('benzylidenepropanedinitrile') is not this group: its C-2 is no carbonic acid carbon. No naming code, no OPSIN.
"""
from __future__ import annotations

from rdkit import Chem

from ..pin_spelling import SpellingFailure, register

RULE = "P-66.5.3.1"
_HETERO = ("O", "S", "Se", "Te", "N")


def _is_nitrile_carbon(atom) -> bool:
    return atom.GetSymbol() == "C" and any(
        b.GetBondType() == Chem.BondType.TRIPLE and b.GetOtherAtom(atom).GetSymbol() == "N"
        for b in atom.GetBonds())


def carbonic_dinitrile_carbon(mol):
    """The index of the one acyclic carbon with two nitrile neighbours and a double bond to O, S, Se, Te or N, or None
    (no such carbon, or a second carbon with two nitrile neighbours)."""
    found = []
    for atom in mol.GetAtoms():
        if atom.GetSymbol() != "C" or atom.IsInRing():
            continue
        if sum(1 for nb in atom.GetNeighbors() if _is_nitrile_carbon(nb)) == 2:
            found.append(atom)
    if len(found) != 1:
        return None
    atom = found[0]
    # a neutral partner: '=[N+]=[N-]' is a diazo group, named by the prefix 'diazo' ('diazopropanedinitrile')
    if any(b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtom(atom).GetSymbol() in _HETERO
           and b.GetOtherAtom(atom).GetFormalCharge() == 0 for b in atom.GetBonds()):
        return atom.GetIdx()
    return None


@register(RULE)
def carbonic_dinitrile_check(mol, name):
    """A 'propanedinitrile' name for the nitrile of carbonic acid (or of its imidic or hydrazonic acid)."""
    if not name or mol is None or not name.endswith("propanedinitrile"):
        return None
    if carbonic_dinitrile_carbon(mol) is None:
        return None
    return SpellingFailure(RULE, "a nitrile corresponding to carbonic acid is named by functional class ('carbonyl "
                                 "dicyanide', 'carbonimidoyl dicyanide', 'carbonohydrazonoyl dicyanide'); the "
                                 "substitutive 'propanedinitrile' name is not the PIN")
