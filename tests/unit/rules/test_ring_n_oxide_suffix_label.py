"""Amine and imine oxides "are placed with zwitterions in the order of compound classes... and all other amino groups,
if present, are named as substituent groups" (the Blue Book; '2-(3-carbamoyl-5-carboxyphenyl)ethan-1-amine
N-oxide (PIN)',:26636). A ring nitrogen oxide is an imine oxide (:43010), so the parent of the oxide carries no
suffix; a name with one is no PIN (validation/spelling/checks_n_oxide_suffix.py).
"""
import pytest
from rdkit import Chem

from orthonym.validation.spelling.checks_n_oxide_suffix import ring_n_oxide_suffix_check

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("smiles,name", [
    ("C1=C[N+](=CC(=C1C(=O)O)C(=O)O)[O-]", "pyridine-3,4-dicarboxylic acid 1-oxide"),
    ("C1=CC=C2C(=C1)C=C(C=[N+]2[O-])O", "quinolin-3-ol 1-oxide"),
    ("CCOC(=O)C1=CC=[N+](C=C1)[O-]", "ethyl pyridine-4-carboxylate 1-oxide"),
    ("CC1(C)C=[N+]([O-])C(C(=O)O)C1", "4,4-dimethyl-3,4-dihydro-2H-pyrrole-2-carboxylic acid N-oxide"),
    ("Nc1cccc[n+]1[O-]", "pyridin-2-amine 1-oxide"),
    ("C1=CC=C(C=C1)C2=[N+](C3=CC=CC=C3NC2=O)[O-]", "3-phenylquinoxalin-2(1H)-one 4-oxide"),
    ("OC(=O)c1cccc[n+]1[O-].NCCO", "pyridine-2-carboxylic acid 1-oxide\u20142-aminoethan-1-ol (1/1)"),   # an adduct
    ("ON=Cc1cccc[n+]1[O-]", "pyridine-2-carbaldehyde oxime 1-oxide"),
])
def test_a_ring_n_oxide_with_a_suffix_is_flagged(smiles, name):
    failure = ring_n_oxide_suffix_check(Chem.MolFromSmiles(smiles), name)
    assert failure is not None and failure.rule == "P-62.5", name


@pytest.mark.parametrize("smiles,name", [
    ("C1=C[N+](=CC(=C1C(=O)O)C(=O)O)[O-]", "3,4-dicarboxypyridine 1-oxide"),
    ("c1cc[n+]([O-])cc1", "pyridine 1-oxide"),
    ("Cc1cc[n+]([O-])cc1", "4-methylpyridine 1-oxide"),
    ("CN(C)CCc1cc(C(N)=O)cc(C(=O)O)c1", "3-[2-(dimethylamino)ethyl]-5-carbamoylbenzoic acid"),   # no oxide
    ("C[N+](C)([O-])CCc1cc(C(N)=O)cc(C(=O)O)c1", "3-carbamoyl-5-[2-(dimethylazaniumyl)ethyl]benzoic acid"),  # acyclic: not read
    ("[O-][n+]1ccccc1C(=O)[O-].[Na+]", "sodium 1-oxidopyridine-2-carboxylate"),                  # a salt
    ("OC(=O)c1cccc[n+]1[O-].NCCO", "2-carboxypyridine 1-oxide\u20142-aminoethan-1-ol (1/1)"),
    ("C[C@H](O)c1cccc[n+]1[O-]", "2-[(1S)-1-hydroxyethyl]pyridine 1-oxide"),
])
def test_other_names_pass(smiles, name):
    assert ring_n_oxide_suffix_check(Chem.MolFromSmiles(smiles), name) is None, name
