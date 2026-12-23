"""N-substituted polyamines of a polycyclic hydrocarbon parent (``rules.polycyclic_amines``).

(the Blue Book): two or more amine groups on one parent cite "'*N*' locants for substitution on the
nitrogen atom for amines named by method (1). Method (2) is used only for monoamines"; the locant of
the parent as the superscript. The numerals of the ring are lowest before the N-locants:
'*N*4,2-dimethylpentane-2,4-diamine (PIN)'; among N-locants the group cited first takes the lowest:
'*N*1-ethyl-*N*3-methylpropane-1,3-diamine (PIN)'. The polycyclic namer wrote a bare 'N-' beside a second
amine ('N-methylnaphthalene-1,5-diamine', a false PIN that read back by luck) and abstained where the luck ran out.
Geminal amines take no superscripts (excepts them): they keep the bare 'N'.
"""
from __future__ import annotations

import pytest

from tests.support.pin_tiers import tier_row

TIERS = ("pin", "best-effort")

#: (SMILES, the PIN): numerals of the ring first, then the lowest N-locants, then the group cited first the lowest
PINS = [
    ("CNc1cccc2c(N)cccc12", "N1-methylnaphthalene-1,5-diamine"),
    ("CNc1ccc(N)c2ccccc12", "N1-methylnaphthalene-1,4-diamine"),
    ("CNc1ccc2cc(N)ccc2c1", "N2-methylnaphthalene-2,6-diamine"),
    ("CN(C)c1cccc2c(N)cccc12", "N1,N1-dimethylnaphthalene-1,5-diamine"),
    ("CNc1ccc2c(c1)C(C)(C)c1cc(N)ccc1-2", "N2,9,9-trimethyl-9H-fluorene-2,7-diamine"),
    ("CNc1cccc2cc3c(N)cccc3cc12", "N1-methylanthracene-1,5-diamine"),
    ("Nc1cccc2c(Nc3ccccc3)cccc12", "N1-phenylnaphthalene-1,5-diamine"),
    ("c1ccc(Nc2cccc3c(N)cccc23)nc1", "N1-(pyridin-2-yl)naphthalene-1,5-diamine"),
    ("C[C@H](Nc1cccc2c(N)cccc12)c1ccccc1", "N1-[(1S)-1-phenylethyl]naphthalene-1,5-diamine"),
    ("CNc1cccc2c(NC)cccc12", "N1,N5-dimethylnaphthalene-1,5-diamine"),
    ("CCNc1cccc2c(NC)cccc12", "N1-ethyl-N5-methylnaphthalene-1,5-diamine"),
    ("CCN(CC)c1ccc2cc(N(C)C)ccc2c1", "N2,N2-diethyl-N6,N6-dimethylnaphthalene-2,6-diamine"),
    ("CN(C)c1cccc2cccc(N(C)C)c12", "N1,N1,N8,N8-tetramethylnaphthalene-1,8-diamine"),
    ("CNc1ccc(N)c2cc(Cl)ccc12", "6-chloro-N1-methylnaphthalene-1,4-diamine"),
    ("CNc1ccc(N)c2ccc(Cl)cc12", "6-chloro-N4-methylnaphthalene-1,4-diamine"),
    ("CNc1cc(C)c(N)c2ccccc12", "N4,2-dimethylnaphthalene-1,4-diamine"),
    ("CNc1cc(N)c2cc(N)ccc2c1", "N3-methylnaphthalene-1,3,7-triamine"),
    ("CNc1ccc2cccc(NC)c2c1Cl", "8-chloro-N1,N7-dimethylnaphthalene-1,7-diamine"),
    ("CNc1cc(N)cc2c(NC)cccc12", "N1,N5-dimethylnaphthalene-1,3,5-triamine"),
    ("CNc1ccc2cccc(NC)c2c1C", "N1,N7,8-trimethylnaphthalene-1,7-diamine"),
    ("CNc1ccc(N)c2c([N+](=O)[O-])cccc12", "N1-methyl-5-nitronaphthalene-1,4-diamine"),
    ("CNc1cc(N)cc2c([N+](=O)[O-])cccc12", "N1-methyl-5-nitronaphthalene-1,3-diamine"),
    ("CNc1cccc2cc([N+](=O)[O-])ccc12", "N-methyl-6-nitronaphthalen-1-amine"),
    ("C[C@H](Nc1cccc2c(NC)cccc12)c1ccccc1", "N1-methyl-N5-[(1S)-1-phenylethyl]naphthalene-1,5-diamine"),
]

#: groups that differ only in R/S or E/Z: the lower locant to R and Z (the Blue Book)
CONFIGURATION_TIES = [
    ("C[C@H](Nc1cccc2c(N[C@H](C)c3ccccc3)cccc12)c1ccccc1",
     "N1-[(1R)-1-phenylethyl]-N5-[(1S)-1-phenylethyl]naphthalene-1,5-diamine"),
    ("CC[C@H](C)Nc1cccc2c(N[C@H](C)CC)cccc12", "N1-[(2R)-butan-2-yl]-N5-[(2S)-butan-2-yl]naphthalene-1,5-diamine"),
    ("C/C=C/CNc1cccc2c(NC/C=C\\C)cccc12", "N1-[(2Z)-but-2-en-1-yl]-N5-[(2E)-but-2-en-1-yl]naphthalene-1,5-diamine"),
    ("C[C@H](NC(=O)c1cccc2c(C(=O)N[C@H](C)c3ccccc3)cccc12)c1ccccc1",
     "N1-[(1R)-1-phenylethyl]-N5-[(1S)-1-phenylethyl]naphthalene-1,5-dicarboxamide"),
]
PINS += CONFIGURATION_TIES


@pytest.mark.opsin_gate
@pytest.mark.parametrize("tier", TIERS)
@pytest.mark.parametrize("smiles,pin", PINS)
def test_every_n_group_takes_the_locant_of_its_nitrogen(smiles, pin, tier):
    row = tier_row(smiles, tier)
    assert (row["name"], row["tier"]) == (pin, "pin_verified")


#: (SMILES, the name): kept below the PIN, the name kept at best-effort
BELOW_PIN = [
    # a group with its own amine: another parent may hold more amine groups (counted, not refused, in a later lane)
    ("NCCNc1cccc2c(N)cccc12", "N1-(2-aminoethyl)naphthalene-1,5-diamine"),
    # the N-locants (N1 on another image) against the prefix cited first (bromo 5): the book gives no such case
    ("CNc1ccc(N)c2c(Cl)ccc(Br)c12", "5-bromo-8-chloro-N4-methylnaphthalene-1,4-diamine"),
    # geminal amines take superscripts and primes, 'N3-ethyl-N′3-methylhexane-3,3-diamine (PIN)',
    # which this writer does not spell: the bare N is kept, below the PIN
    ("CNC1(N)c2ccccc2-c2ccccc12", "N-methyl-9H-fluorene-9,9-diamine"),
    ("CN(C)C1(N)c2ccccc2-c2ccccc12", "N,N-dimethyl-9H-fluorene-9,9-diamine"),
]


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles,name", BELOW_PIN)
def test_an_undecided_or_other_parent_polyamine_stays_below_the_pin(smiles, name):
    assert tier_row(smiles, "pin")["tier"] == "abstain"
    row = tier_row(smiles, "best-effort")
    assert (row["name"], row["tier"]) == (name, "systematic_verified")


#: names this lane leaves as they were: one amine, benzene, the polyamides
UNCHANGED = [
    ("CNc1cccc2ccccc12", "N-methylnaphthalen-1-amine"),
    ("c1ccc(Nc2cccc3ccccc23)nc1", "N-(naphthalen-1-yl)pyridin-2-amine"),
    ("CNc1ccc(N)cc1", "N1-methylbenzene-1,4-diamine"),
    ("CNC(=O)c1ccc2cc(C(=O)NC)ccc2c1", "N2,N6-dimethylnaphthalene-2,6-dicarboxamide"),
    ("Nc1cccc2c(N)cccc12", "naphthalene-1,5-diamine"),
]


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles,pin", UNCHANGED)
def test_one_amine_and_other_writers_are_unchanged(smiles, pin):
    row = tier_row(smiles, "pin")
    assert (row["name"], row["tier"]) == (pin, "pin_verified")


@pytest.mark.opsin_gate
def test_two_n_substituted_geminal_amines_keep_their_prefixes():
    # 'N9,N9-dimethyl...' would read back as one methyl on each nitrogen but names the N,N-dimethyl isomer
    assert tier_row("CNC1(NC)c2ccccc2-c2ccccc12", "pin")["tier"] == "abstain"
    row = tier_row("CNC1(NC)c2ccccc2-c2ccccc12", "best-effort")
    assert "N9" not in row["name"] and row["tier"] != "pin_verified"


#: naphthalene numbering on the atoms of the query 'c1ccc2ccccc2c1' (atom 9 and atom 2 are next to the fusion atoms)
_NAPHTHALENE = {9: 1, 0: 2, 1: 3, 2: 4, 3: "4a", 4: 5, 5: 6, 6: 7, 7: 8, 8: "8a"}


def _numbered(smiles, wanted):
    """``(mol, atom_to_locant)``: a numbering of the naphthalene of ``smiles`` that puts the ring atom carrying each
    exocyclic group of ``wanted`` ({'NH2', 'NHC', 'Cl', 'Br'} -> locant) at that locant."""
    from rdkit import Chem
    mol = Chem.MolFromSmiles(smiles)

    def group(idx):
        for nb in mol.GetAtomWithIdx(idx).GetNeighbors():
            if not nb.IsInRing():
                if nb.GetSymbol() == "N":
                    return "NH2" if nb.GetTotalNumHs() == 2 else "NHC"
                return nb.GetSymbol()
        return None

    for match in mol.GetSubstructMatches(Chem.MolFromSmarts("c1ccc2ccccc2c1"), uniquify=False):
        numbering = {match[q]: loc for q, loc in _NAPHTHALENE.items()}
        if all(numbering[a] == wanted[group(a)] for a in numbering if group(a) in wanted):
            return mol, numbering
    raise AssertionError("no such numbering")


@pytest.mark.unit
def test_n_locants_are_read_on_the_lowest_image_unless_stereodescriptors_fix_the_numbering():
    from orthonym.rules.benzene_polyamide import polycyclic_polyamine_prefixes
    mol, numbering = _numbered("CNc1cccc2c(N)cccc12", {"NH2": 1, "NHC": 5})
    assert polycyclic_polyamine_prefixes(mol, numbering, [1, 5], {5: ["methyl"]}, {}, False) == ("N1-methyl", False)
    # the stereodescriptors cite the given numbering: N5 would not be the lowest, so no name here
    assert polycyclic_polyamine_prefixes(mol, numbering, [1, 5], {5: ["methyl"]}, {}, True) is None


@pytest.mark.unit
def test_n_locants_against_the_first_cited_ring_prefix_are_undecided():
    from orthonym.rules.benzene_polyamide import polycyclic_polyamine_prefixes
    mol, numbering = _numbered("CNc1ccc(N)c2c(Cl)ccc(Br)c12", {"NH2": 1, "NHC": 4, "Br": 5, "Cl": 8})
    part, undecided = polycyclic_polyamine_prefixes(mol, numbering, [1, 4], {4: ["methyl"]},
                                                    {"bromo": [5], "chloro": [8]}, False)
    assert (part, undecided) == ("5-bromo-8-chloro-N4-methyl", True)
    mol, numbering = _numbered("CNc1ccc(N)c2cc(Cl)ccc12", {"NHC": 1, "NH2": 4, "Cl": 6})
    assert polycyclic_polyamine_prefixes(mol, numbering, [1, 4], {1: ["methyl"]}, {"chloro": [6]}, False) == \
        ("6-chloro-N1-methyl", False)


@pytest.mark.unit
def test_two_n_substituted_nitrogens_on_one_atom_are_not_promoted():
    from rdkit import Chem
    from orthonym.rules.polycyclic_amines import amine_suffix_plan
    mol = Chem.MolFromSmiles("CNC1(NC)c2ccccc2-c2ccccc12")
    core = {a.GetIdx() for a in mol.GetAtoms() if a.IsInRing()}
    nitrogens = [a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == "N"]
    c9 = next(a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == "C" and a.GetDegree() == 4)
    plan = amine_suffix_plan(mol, core, [(9, "methylamino", n) for n in nitrogens],
                             {"methylamino": [9, 9]}, {c9: 9}, False)
    assert plan.promote == [] and plan.n_part is None and plan.not_pin


@pytest.mark.unit
def test_an_undecided_n_locant_order_is_no_pin():
    from orthonym.rules.polycyclic_amines import amine_suffix_plan
    mol, numbering = _numbered("CNc1ccc(N)c2c(Cl)ccc(Br)c12", {"NH2": 1, "NHC": 4, "Br": 5, "Cl": 8})
    n_idx = next(a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == "N" and a.GetDegree() == 2)
    plan = amine_suffix_plan(mol, set(numbering), [(4, "methylamino", n_idx)],
                             {"amino": [1], "methylamino": [4], "bromo": [5], "chloro": [8]}, numbering, False)
    assert plan.n_part == "5-bromo-8-chloro-N4-methyl" and plan.not_pin


@pytest.mark.opsin_gate
@pytest.mark.parametrize("seed", ["0", "4"])
def test_tied_groups_get_the_same_locants_under_every_hash_seed(seed):
    # the image search ordered tied groups by a set: the N-locants of R and S followed the string hash
    import json
    import os
    import subprocess
    import sys
    code = ("import json, sys; from tests.support.pin_tiers import tier_row; "
            "print(json.dumps([tier_row(s, 'pin')['name'] for s in json.loads(sys.argv[1])]))")
    env = dict(os.environ, PYTHONHASHSEED=seed)
    out = subprocess.run([sys.executable, "-c", code, json.dumps([s for s, _ in CONFIGURATION_TIES])],
                         capture_output=True, text=True, env=env, check=True, timeout=600)
    assert json.loads(out.stdout.strip().splitlines()[-1]) == [name for _, name in CONFIGURATION_TIES]
