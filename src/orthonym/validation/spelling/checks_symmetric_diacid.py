"""Spelling check: the locant of the one substitution on a symmetric propanedioic or butanedioic acid, its dianion or
its symmetric diester (registered with :func:`orthonym.validation.pin_spelling.register`).

Heading "Omission of locants", (the Blue Book): "The locant is omitted in monosubstituted
symmetrical parent hydrides or parent compounds where there is only one kind of substitutable hydrogen"
('chloropropanedioic acid (PIN)', 'chlorobutanedioic acid (PIN)');: "All locants are omitted
for parent compounds when all substitutable hydrogen atoms have the same locant" (every substitutable hydrogen of
propanedioic acid sits on C-2), and 'diethyl ethyl(methyl)propanedioate' (a PIN by the 2021 correction). Acid
hydrogens are not substitutable ("Except for hydrogen atoms attached to chalcogen atoms, such as in acids").
The E/Z of a C-2 ylidene takes its chain locant ("Chain locants are used when double bonds are 'exo' to the chain",
), so such a name has one spelling and is left alone. A stereocentre at C-2 of the acid adds no locant (a
descriptor is "preceded by a numerical or letter locant ... when such locants are present"), but the producer
does not write that spelling yet, so those names are left alone here too.

Two cases:

* a propanedioic or butanedioic acid with one substitution (any number on propanedioic acid, all on C-2), and the
  propanedioate dianion, its salts and symmetric diesters: a locant on the substitution is no PIN;
* the butanedioate dianion, its salts and symmetric diesters with one substitution: two readings. omits
  the locant, while the book's only symmetric derivative of a monosubstituted butanedioic acid keeps it,
  'diacetic 2-methylbutanedioic dianhydride (PIN)'; so neither spelling is the PIN.

Not this group: amides and hydrazides (their N-H is substitutable: '2-methylpropanediamide (PIN)'); nitriles
and aldehydes, which the rule reaches too ('methylbutanedinitrile'), are left to a later change; mixed esters and
hydrogen salts (the two acid positions differ); pentanedioic acid and longer; rings on the chain; a second diacid in
the molecule; isotopically labelled molecules. Reads the structure and the name only.
"""
from __future__ import annotations

import re
from typing import Optional

from rdkit import Chem

from ..pin_spelling import SpellingFailure, register
from .models import read_units

RULE = "P-14.3.4.3"

#: a carboxy carbon of the acid, its anion or an ester: C(=O)-O(H), C(=O)-O(-), C(=O)-O-C
_CARBOXY = Chem.MolFromSmarts("[CX3;!R](=[OX1])[OX2H1,OX1-,$([OX2][#6])]")
_PARENTS = {"propanedioic": (1, "acid"), "butanedioic": (2, "acid"),
            "propanedioate": (1, "dioate"), "butanedioate": (2, "dioate")}


def _end(mol, carbon: int, oxygen: int) -> Optional[str]:
    """'OH', 'O-' or the canonical SMILES of the ester's organyl group with its oxygen, for the carboxy group at
    ``carbon``."""
    o = mol.GetAtomWithIdx(oxygen)
    if o.GetFormalCharge() == -1:
        return "O-"
    if o.GetTotalNumHs() == 1:
        return "OH"
    rest = [nb.GetIdx() for nb in o.GetNeighbors() if nb.GetIdx() != carbon]
    if len(rest) != 1:
        return None
    seen, stack = {oxygen, carbon}, [rest[0]]
    group = set()
    while stack:
        i = stack.pop()
        if i in seen:
            continue
        seen.add(i)
        group.add(i)
        stack.extend(nb.GetIdx() for nb in mol.GetAtomWithIdx(i).GetNeighbors() if nb.GetIdx() not in seen)
    # the ester oxygen is kept in the fragment: it marks where the group is attached ('propyl' is not 'propan-2-yl')
    # and completes the attachment carbon's neighbours, so its configuration is kept
    return "R:" + Chem.MolFragmentToSmiles(mol, atomsToUse=sorted(group | {oxygen}), isomericSmiles=True,
                                           canonical=True)


def symmetric_diacid(mol, n_interior: int):
    """``(kind, substitutions)`` of the one symmetric diacid of ``n_interior`` chain carbons (1 propanedioic,
    2 butanedioic) in ``mol``: kind 'acid', 'anion' or 'ester' (both ends alike), substitutions the number of bonds
    from the interior carbons to atoms outside the parent compound. None when there is no such diacid, when there
    are two, or when the ends differ."""
    carboxy = {}
    for c, _o, x in mol.GetSubstructMatches(_CARBOXY):
        carboxy.setdefault(c, x)
    found = []
    for c1, x1 in carboxy.items():
        for nb in mol.GetAtomWithIdx(c1).GetNeighbors():
            if nb.GetSymbol() != "C":
                continue                # an acyloxy or carbamate carbonyl reaches C-2 through O or N: no chain
            path = [nb.GetIdx()]
            if n_interior == 2:
                nxt = [a.GetIdx() for a in nb.GetNeighbors() if a.GetSymbol() == "C" and a.GetIdx() != c1]
                path_ends = [(path + [j]) for j in nxt]
            else:
                path_ends = [path]
            for chain in path_ends:
                last = mol.GetAtomWithIdx(chain[-1])
                for nb2 in last.GetNeighbors():
                    c2 = nb2.GetIdx()
                    if c2 == c1 or c2 not in carboxy or c2 in chain or c1 > c2:
                        continue
                    found.append((c1, x1, chain, c2, carboxy[c2]))
    if len(found) != 1:
        return None
    c1, x1, chain, c2, x2 = found[0]
    interior = [mol.GetAtomWithIdx(i) for i in chain]
    if any(a.GetSymbol() != "C" or a.IsInRing() or a.GetFormalCharge() for a in interior):
        return None
    if any(mol.GetBondBetweenAtoms(i, j).GetBondTypeAsDouble() != 1 for i, j in zip([c1] + chain, chain + [c2])):
        return None
    e1, e2 = _end(mol, c1, x1), _end(mol, c2, x2)
    if e1 is None or e1 != e2:
        return None
    parent = {c1, c2, *chain}
    subs = sum(1 for a in interior for nb in a.GetNeighbors() if nb.GetIdx() not in parent)
    kind = "acid" if e1 == "OH" else "anion" if e1 == "O-" else "ester"
    return kind, subs, tuple(chain)


def _ylidene_stereo(mol, interior) -> bool:
    """A stereo double bond from an interior chain carbon (an ylidene's E/Z)."""
    return any(b.GetStereo() != Chem.BondStereo.STEREONONE for i in interior for b in mol.GetAtomWithIdx(i).GetBonds())


def _stereocentre(mol, interior) -> bool:
    """A stereocentre on an interior chain carbon."""
    return any(mol.GetAtomWithIdx(i).GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED for i in interior)


@register(RULE)
def symmetric_diacid_locant_check(mol, name):
    """The one substitution of a symmetric propanedioic or butanedioic acid (or the propanedioate) cited with a locant;
    any spelling of a monosubstituted symmetric butanedioate (two readings)."""
    if not name or mol is None or not re.search(r"(?:propane|butane)dio(?:ic acid|ate)$", name):
        return None
    if any(a.GetIsotope() for a in mol.GetAtoms()):
        return None
    parsed = read_units(name)
    if parsed is None:
        return None
    for p in parsed[2]:
        if p.unit.encl is not None or p.parent not in _PARENTS or not p.prefixes:
            continue
        n_interior, ending = _PARENTS[p.parent]
        found = symmetric_diacid(mol, n_interior)
        if found is None:
            return None
        kind, subs, interior = found
        if (ending == "acid") != (kind == "acid") or subs < 1 or (n_interior == 2 and subs != 1):
            return None
        # the E/Z of a C-2 ylidene takes its chain locant ("Chain locants are used when double bonds are 'exo' to the
        # chain"), and then every locant is cited: one spelling, on the acid and the butanedioate alike
        if _ylidene_stereo(mol, interior):
            return None
        if n_interior == 2 and kind != "acid":
            return SpellingFailure(RULE, "a monosubstituted symmetric butanedioate has two readings (the locant "
                                         "omitted by the symmetric-parent rule, kept in the book's "
                                         "'diacetic 2-methylbutanedioic dianhydride'); neither spelling is the PIN")
        # a stereocentre at C-2 of the acid: its unlocanted spelling is the PIN (a descriptor takes a locant "when such
        # locants are present"), but the producer does not write it yet; left to that follow-on change so the
        # names are not lowered before the PIN spelling exists. A descriptor inside a prefix does not touch the locant.
        if _stereocentre(mol, interior):
            return None
        if any(pr.locs for pr in p.prefixes):
            return SpellingFailure(RULE, f"a locant is cited for the substitution of the symmetric '{p.parent}'; "
                                         "every substitutable hydrogen is alike, so the PIN cites none")
        return None
    return None
