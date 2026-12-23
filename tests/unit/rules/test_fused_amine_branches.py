"""The N-substituted amine of a fused heterocycle, read by one namer (``rules.fused_amine_branches``).

(the Blue Book) names a secondary or tertiary amine as an N-substituted primary amine,
'4-methoxy-N-phenylaniline (PIN)'. ``rules.fused_rings.name_fused_heterocycle`` named the groups on the
nitrogen with the suffix side (``_exocyclic_amine_n_substituents``) but decided whether the nitrogen is accounted for
with the prefix identifier, whose chain readers refuse a heteroatom ('3-chlorophenyl') or a substituted ring group
('7,7-dimethyl-7H-benzo[c]fluoren-9-yl'): the molecule was declined. Before 2026-11-06 a carbon-count placeholder
('N-nonadecylanilino', a name of another group) let it through; it must not come back.

The parent amine follows the fused core keeps the PIN only when it outranks every ring system on the nitrogen
. Two or more amine suffixes cite the N-locant: 'N4,2-dimethylpentane-2,4-diamine (PIN)'.
"""
from __future__ import annotations

import pytest
from rdkit import Chem

from orthonym import Orthonym
from orthonym.rules.fused_amine_branches import (
    amine_branches,
    core_is_the_amine_parent,
    usable_branch_name,
)

#: the minimal row of PubChem CID 137510289 (its 4,7,7-triphenyl group replaced by 7,7-dimethyl)
DIMETHYLBENZOFLUORENYL_AMINE = "c1ccc(N(c2cccc3oc4ccccc4c23)c2ccc3c(c2)C(C)(C)c2c-3c3ccccc3cc2)cc1"


@pytest.mark.unit
@pytest.mark.parametrize("name,usable", [
    ("phenyl", True),
    ("7,7-dimethyl-7H-benzo[c]fluoren-9-yl", True),
    ("substituent", False),
    ("unknown organic compound", False),
    (None, False),
    ("", False),
])
def test_only_a_real_group_name_is_cited(name, usable):
    assert usable_branch_name(name) is usable


def _core_and_nitrogen(mol, core_smarts):
    """The amine nitrogen on a ring and the match of ``core_smarts`` it is bonded to."""
    n_idx = next(a.GetIdx() for a in mol.GetAtoms()
                 if a.GetSymbol() == "N" and not a.IsInRing() and a.GetTotalNumHs() <= 1
                 and any(nb.IsInRing() for nb in a.GetNeighbors()))
    for match in mol.GetSubstructMatches(Chem.MolFromSmarts(core_smarts)):
        if any(mol.GetBondBetweenAtoms(n_idx, i) for i in match):
            return n_idx, set(match)
    raise AssertionError(f"no {core_smarts} on the nitrogen")


@pytest.mark.unit
def test_the_suffix_side_names_both_groups_of_the_nitrogen():
    mol = Chem.MolFromSmiles(DIMETHYLBENZOFLUORENYL_AMINE)
    n_idx, core = _core_and_nitrogen(mol, "c1ccc2c(c1)oc1ccccc12")
    names, atoms = amine_branches(mol, n_idx, core)
    assert sorted(names) == ["7,7-dimethyl-7H-benzo[c]fluoren-9-yl", "phenyl"]
    assert not any("nonadecyl" in n for n in names)
    assert len(atoms) == 25


@pytest.mark.unit
@pytest.mark.parametrize("smiles,core_smarts,is_parent", [
    # quinazoline (two N) outranks quinoline (one N):
    ("c1ccc2c(c1)ncnc2Nc1ccc2ncccc2c1", "c1ccc2ncccc2c1", False),
    ("c1ccc2c(c1)ncnc2Nc1ccc2ncccc2c1", "c1ccc2ncncc2c1", True),
    # the same ring system on both sides is not decided here
    ("Cc1ccc2c(c1)ncnc2Nc1ncnc2ccccc12", "c1ccc2ncncc2c1", False),
    # a benzene ring and a chain never outrank the fused heterocycle
    ("Clc1cccc(Nc2ncnc3ccccc23)c1", "c1ccc2ncncc2c1", True),
    # a further amine nitrogen on the group: more amines may name another parent
    ("NCCNc1ncnc2ccccc12", "c1ccc2ncncc2c1", False),
])
def test_the_fused_core_is_the_parent_amine_only_when_it_outranks_the_groups(smiles, core_smarts, is_parent):
    mol = Chem.MolFromSmiles(smiles)
    n_idx, core = _core_and_nitrogen(mol, core_smarts)
    got = amine_branches(mol, n_idx, core)
    assert got is not None
    assert core_is_the_amine_parent(mol, core, [got[1]]) is is_parent


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles,name", [
    (DIMETHYLBENZOFLUORENYL_AMINE,
     "N-(7,7-dimethyl-7H-benzo[c]fluoren-9-yl)-N-phenyldibenzo[b,d]furan-1-amine"),
    ("C1=CC=C(C=C1)C2=CC=CC3=C2C=CC4=C3C5=C(C4(C6=CC=CC=C6)C7=CC=CC=C7)C=C(C=C5)N(C8=CC=CC=C8)C9=C1C2=CC=CC=C2OC1=CC=C9",
     "N-phenyl-N-(4,7,7-triphenyl-7H-benzo[c]fluoren-9-yl)dibenzo[b,d]furan-1-amine"),
    ("c1ccc(N(c2ccc3[nH]c4ccccc4c3c2)c2ccc3c(c2)C(C)(C)c2c-3c3ccccc3cc2)cc1",
     "N-(7,7-dimethyl-7H-benzo[c]fluoren-9-yl)-N-phenyl-9H-carbazol-3-amine"),
    ("COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1",
     "N-(3-chloro-4-fluorophenyl)-7-methoxy-6-[3-(morpholin-4-yl)propoxy]quinazolin-4-amine"),
    ("Clc1cccc(Nc2ncnc3ccccc23)c1", "N-(3-chlorophenyl)quinazolin-4-amine"),
    ("ClCCN(CCCl)c1ncnc2ccccc12", "N,N-bis(2-chloroethyl)quinazolin-4-amine"),
    ("c1coc(CNc2ncnc3[nH]cnc23)c1", "N-[(furan-2-yl)methyl]-9H-purin-6-amine"),
    ("COc1ccc(CNc2ncnc3[nH]cnc23)cc1", "N-[(4-methoxyphenyl)methyl]-9H-purin-6-amine"),
    # quinoline (10 ring atoms) outranks purine (9): the purine namer steps aside
    ("c1ccc2ncc(Nc3ncnc4[nH]cnc34)cc2c1", "N-(9H-purin-6-yl)quinolin-3-amine"),
    # purine (nitrogen) outranks dibenzofuran:
    ("c1ccc2c(c1)oc1cccc(Nc3ncnc4[nH]cnc34)c12", "N-(dibenzo[b,d]furan-1-yl)-9H-purin-6-amine"),
])
def test_an_n_substituted_amine_on_a_fused_heterocycle_gets_its_pin(smiles, name):
    row = Orthonym().name_tiered(smiles)
    assert (row["tier"], row["name"]) == ("pin_verified", name)
    from tests.support.pin_tiers import tier_row
    wide = tier_row(smiles, "best-effort")
    assert (wide["tier"], wide["name"]) == ("pin_verified", name)       # the wider tier returns the PIN


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles,name", [
    ("CCNc1ncnc2ccc(N)cc12", "N4-ethylquinazoline-4,6-diamine"),
    ("CCNc1ccc2ncnc(N)c2c1", "N6-ethylquinazoline-4,6-diamine"),
    ("CN(C)c1ncnc2ccc(N)cc12", "N4,N4-dimethylquinazoline-4,6-diamine"),
    ("CNc1ncnc2ccc(NCC)cc12", "N6-ethyl-N4-methylquinazoline-4,6-diamine"),
    ("Nc1nc2ccccc2c(n1)Nc1cccc(Cl)c1", "N4-(3-chlorophenyl)quinazoline-2,4-diamine"),
    ("CNc1nc2c(N)ncnc2n1C", "N8,9-dimethyl-9H-purine-6,8-diamine"),
    # a symmetry of the ring system that keeps every other locant gives the substituted nitrogen the lower locant
    ("CNc1ccc2cc3ccc(N)cc3nc2c1", "N3-methylacridine-3,6-diamine"),
    ("Nc1ccc2cc3ccc(NC)cc3nc2c1", "N3-methylacridine-3,6-diamine"),
    ("CN(C)c1ccc2cc3ccc(N)cc3nc2c1", "N3,N3-dimethylacridine-3,6-diamine"),
    ("CNc1ccc2[nH]c3ccc(N)cc3c2c1", "N3-methyl-9H-carbazole-3,6-diamine"),
    # ... but never one that moves the indicated hydrogen: the drawn tautomer decides
    ("CNc1cc2[nH]cnc2cc1N", "N6-methyl-1H-1,3-benzimidazole-5,6-diamine"),
    ("Nc1cc2[nH]cnc2cc1NC", "N5-methyl-1H-1,3-benzimidazole-5,6-diamine"),
    # two amines on purine against one on quinoline: purine is the parent though quinoline is senior
    ("Nc1nc(Nc2ccc3ncccc3c2)c2nc[nH]c2n1", "N6-(quinolin-6-yl)-9H-purine-2,6-diamine"),
    # a stereodescriptor in a substituent is cited inside its prefix: the image may still move the N-locant
    ("C[C@H](Nc1ccc2cc3ccc(N)cc3nc2c1)c1ccccc1", "N3-[(1S)-1-phenylethyl]acridine-3,6-diamine"),
    ("CNc1ccc2c(c1)nc1cc(N)ccc1c2/C=C/C", "N3-methyl-9-[(1E)-prop-1-en-1-yl]acridine-3,6-diamine"),
    # only a ring system bonded to the nitrogen competes as the parent amine: the bipyridine is a CH2 away
    ("c1ccnc(c1)-c1ccc(CNc2ccnc3ccccc23)cn1", "N-[([2,2'-bipyridin]-5-yl)methyl]quinolin-4-amine"),
])
def test_two_amine_suffixes_cite_the_n_locant(smiles, name):
    row = Orthonym().name_tiered(smiles)
    assert (row["tier"], row["name"]) == ("pin_verified", name)


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles", [
    "c1ccc2c(c1)ncnc2Nc1ccc2ncccc2c1",           # quinazoline is the parent, not quinoline
    "c1ccc2nc(Nc3ccc4ncccc4c3)cnc2c1",           # quinoxaline is the parent, not quinoline
    "CN(c1ccc2ncccc2c1)c1ncnc2ccccc12",
    "Cc1ccc2c(c1)ncnc2Nc1ncnc2ccccc12",          # the same ring system: the more substituted one is the parent
    "NCCNc1ncnc2ccccc12",                        # a further amine: another parent may carry more amines
    # a ring assembly is read whole (2 rings, 12 atoms for 2,2'-bipyridine): it outranks the fused core
    "c1ccnc(c1)-c1ccc(Nc2ccnc3ccccc23)cn1",
    "c1csc(c1)-c1ccc(Nc2ccc3sccc3c2)s1",
    "c1ccnc(c1)-c1ccc(Nc2ncnc3[nH]cnc23)cn1",
])
def test_an_amine_joining_a_ring_the_core_does_not_outrank_is_no_pin(smiles):
    row = Orthonym().name_tiered(smiles)
    assert row["tier"] != "pin_verified"
    from tests.support.pin_tiers import tier_row
    wide = tier_row(smiles, "best-effort")
    assert wide["tier"] == "systematic_verified"                         # best-effort keeps a name


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles,name", [
    ("COc1cc(N2CCOCC2)ccc1Nc1ncc(Cl)c(Nc2ccccc2NS(C)(=O)=O)n1",
     "N-[2-({5-chloro-2-[2-methoxy-4-(morpholin-4-yl)anilino]pyrimidin-4-yl}amino)phenyl]methanesulfonamide"),
    ("OC(=O)CCc1ccc(cc1)Nc1ccc(N2CCOCC2)cc1", "3-{4-[4-(morpholin-4-yl)anilino]phenyl}propanoic acid"),
    ("Oc1ccc2ncnc(Nc3cccc(Cl)c3)c2c1", "4-(3-chloroanilino)quinazolin-6-ol"),
    ("c1ccc(CNc2ncnc3[nH]cnc23)cc1", "N-benzyl-9H-purin-6-amine"),
])
def test_names_that_shipped_before_stay(smiles, name):
    row = Orthonym().name_tiered(smiles)
    assert (row["tier"], row["name"]) == ("pin_verified", name)
