"""The parent component of a fusion name is the senior component, first by "(b) a component containing the greater
number of rings" (the Blue Book; '6H-pyrazino[2,3-b]carbazole (PIN)',:12232); retained bicycles are parent
components ('benzo[g]quinoline (PIN)',:13978; '...pyrimido[1,2,3-cd]purin-7-ylium (PIN)',:41706). A name on a
monocyclic parent that, with a component fused to it, forms indole, a naphthyridine or purine is no PIN
(validation/spelling/checks_fusion_senior_parent.py).
"""
import pytest

from orthonym.validation.spelling.checks_fusion_senior_parent import fusion_senior_parent_check

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("name", [
    "9-chloro-1H-naphtho[2,3-b]pyrrole-2,3-dione",
    "6-chlorodipyrido[3,2-b:3',4'-d]pyridine",
    "3-methyl-3,5-dihydro-4H-pyrido[2,3-b]pyrrolo[3,2-d]pyridin-4-one",
    "1,4-dihydro-9H-diimidazo[1,2-a:4',5'-d]pyrimidin-9-one",
    "pyrido[3,2-b]thieno[3,2-d]pyridin-6(5H)-one",
    "2-methyldiimidazo[1,2-a:4',5'-d]pyrimidine",
    "pyrrolo[1,2-a]thieno[2,3-e]pyridine",                 # indolizine
    "diimidazo[1,2-a:5',4'-d]pyrimidine",
    "pyrazino[2,3-d]thieno[3,2-b]pyrimidine",             # pteridine
])
def test_a_monocyclic_parent_beside_a_retained_bicycle_is_flagged(name):
    failure = fusion_senior_parent_check(None, name)
    assert failure is not None and failure.rule == "P-25.3.2.4", name


@pytest.mark.parametrize("name", [
    "benzo[1,2-c:4,5-c']dipyrrole",                      # a multiparent name (:13453)
    "naphtho[2,3-d][1,2,3]triazole",                     #:13980
    "pyrido[2',3':4,5]thieno[2,3-b]pyridine",            # a higher-order component
    "1H-pyrrolo[2,3-b]pyridine",
    "imidazo[1,2-a]pyrimidine",
    "1H-imidazo[4,5-b]pyridine",
    "pyrido[2,3-d]pyrimidine",
    "1H-benzo[f]indole",
    "1H-benzimidazo[1,2-a]pyrimidine",
    "pyrido[2,3-b:5,4-b']dipyridine",                     # a multiparent name
    "pyrrolo[1,2-a]pyrazine",
])
def test_other_names_pass(name):
    assert fusion_senior_parent_check(None, name) is None, name
