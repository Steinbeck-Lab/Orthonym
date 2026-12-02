"""An N-oxide component of an organic adduct is cited before the components of the suffix classes
(rules/adducts.py `sort_components`).

The components of an organic adduct are cited "in the order of seniority of classes " (the Blue Book),
and amine and imine oxides "are placed with zwitterions in the order of compound classes" (the Blue Book): the
zwitterions are senior to the acids and every later class (the Blue Book), so 'pyridine 1-oxide—benzoic acid
(1/1)', not 'benzoic acid—pyridine 1-oxide (1/1)'. The ions and radicals are senior to the zwitterions; the order does
not rank organic ions, so an N-oxide is not moved ahead of one.
"""
import pytest
from rdkit import Chem

from orthonym.rules.adducts import _is_n_oxide_component, component_sort_key, sort_components

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("components, first", [
    (["OC(=O)c1ccccc1", "[O-][n+]1ccccc1"], "[O-][n+]1ccccc1"),
    (["OC(=O)C(F)(F)F", "C[N+]1([O-])CCCCC1"], "C[N+]1([O-])CCCCC1"),
    (["OCC", "C[N+](C)(C)[O-]"], "C[N+](C)(C)[O-]"),
])
def test_the_n_oxide_component_comes_first(components, first):
    assert sort_components([(c,) for c in components])[0][0] == first


def test_an_organic_ion_keeps_the_order_without_the_n_oxide_rule():
    comps = [("O=C([O-])C([O-])=O",), ("[O-][n+]1ccccc1",), ("[Fe+2]",)]
    assert sort_components(comps) == sorted(comps, key=lambda t: component_sort_key(t[0], False))
    assert sort_components(comps)[0][0] == "O=C([O-])C([O-])=O"


@pytest.mark.parametrize("smiles, is_oxide", [
    ("[O-][n+]1ccccc1", True),
    ("C[N+]1([O-])CCCCC1", True),
    ("CC(C)=[N+](C)[O-]", True),
    ("C=[N+]([O-])O", False),                      # an azinic acid: two O on the N
    ("C[N+](=O)[O-]", False),                      # a nitro group
])
def test_what_counts_as_an_n_oxide_component(smiles, is_oxide):
    assert _is_n_oxide_component(Chem.MolFromSmiles(smiles)) is is_oxide
