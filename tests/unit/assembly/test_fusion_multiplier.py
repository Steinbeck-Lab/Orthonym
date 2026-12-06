"""A multiplied component that opens with an attached component of a fusion name takes 'bis', 'tris', ...

Heading "The prefixes 'bis', 'tris', 'tetrakis', etc. are also used to avoid ambiguity" (the Blue Book), (d)
"before attached components in fusion nomenclature to distinguish a multiplicative prefix from multiplied
attached fusion components": 'bis(benzo[a]anthracen-1-yl) (preferred prefix) ... whereas dibenzo[a]anthracen-1-yl
might be interpreted as a dibenzoanthracene ring system'. The locants in between change nothing:
'bis(1,2-oxazol-3-yl) ... whereas di(1,2-oxazol-3-yl) might be interpreted as a dioxazole ring system'.
"""
import pytest

from orthonym.assembly.fusion_front import opens_with_fusion_component
from orthonym.assembly.naming_utils import get_multiplier_prefix
from orthonym.validation.spelling.checks_marks import _opens_with_fusion_component, fusion_component_multiplier_check

pytestmark = pytest.mark.unit

FUSION = ["benzo[c]acridin-7-yl", "benzo[b][1,8]naphthyridin-5-yl", "thieno[3,2-b]thiophen-2-yl",
          "1,3-benzothiazol-2-yl", "2H-1,3-benzodioxol-5-yl", "1H-1,3-benzimidazol-2-yl", "1-benzofuran-2-yl",
          "1H-pyrrolo[2,3-b]pyridin-3-yl", "cyclopenta[a]phenanthren-3-yl",
          # an attached component that opens with bracketed locants, two indicated hydrogens, a lambda locant
          "[1,2,4]triazolo[1,5-a]pyrimidin-7-yl", "[1,3]thiazolo[5,4-b]pyridin-2-yl",
          "2H-[1,3]dioxolo[4,5-g]quinolin-6-yl",
          "[1]benzothieno[3,2-b][1]benzothiophen-2-yl", "1H,3H-thieno[3,4-c]furan-1-yl", "1λ4,3-benzodithiol-2-yl",
          # a name that begins with 'di' too ('bis(diazenyl) ... (not didiazenyl)')
          "dibenzo[b,d]furan-2-yl",
          # a parent, an anion ('bis(cyclobuta[1,2-c]furan) (PIN)')
          "1-benzofuran", "1-benzofuran-2-carboxylate"]
# simple components keep 'di': a benzo word without locants, a von Baeyer or spiro descriptor, indicated hydrogen alone
# ('di(1H-imidazol-1-yl)methanethione (PIN)'), a ring without an attached component
SIMPLE = ["benzyl", "benzoyl", "benzenesulfonyl", "bicyclo[2.2.1]heptan-2-yl", "spiro[4.5]decan-8-yl",
          "1H-imidazol-1-yl", "quinoxalin-2-yl", "naphthalen-1-yl", "propan-2-yl"]


@pytest.mark.parametrize("group", FUSION + SIMPLE)
def test_the_writer_and_the_check_read_alike(group):
    assert opens_with_fusion_component(group) == _opens_with_fusion_component(group)


@pytest.mark.parametrize("group", FUSION)
def test_a_fusion_component_takes_bis(group):
    assert get_multiplier_prefix(2, group) == "bis"
    assert get_multiplier_prefix(3, group) == "tris"


@pytest.mark.parametrize("group", SIMPLE)
def test_a_simple_component_keeps_di(group):
    assert get_multiplier_prefix(2, group) == "di"


@pytest.mark.parametrize("name", ["2,3-di(1,3-benzothiazol-2-yl)quinoxaline", "tri(1-benzofuran-2-yl)borane",
                                  "N1,N6-di(benzo[c]acridin-7-yl)hexane-1,6-diamine",
                                  "ethyl di(2H-1,3-benzodioxol-5-yl)acetate",
                                  "di([1,3]thiazolo[5,4-b]pyridin-2-yl)methanone",
                                  # a multiplied ester word
                                  "di(1,3-benzothiazol-2-yl) carbonate", "tri(2H-1,3-benzodioxol-5-yl) phosphate"])
def test_the_check_flags_di_before_a_fusion_component(name):
    assert fusion_component_multiplier_check(None, name) is not None


@pytest.mark.parametrize("name", ["2,3-bis(1,3-benzothiazol-2-yl)quinoxaline", "di(1H-imidazol-1-yl)methanethione",
                                  "3,5-di([1,1'-biphenyl]-3-yl)pyridine", "1,4-di(benzenesulfonyl)piperazine",
                                  "di(bicyclo[3.2.1]octan-3-yl)amine"])
def test_the_check_passes_other_names(name):
    assert fusion_component_multiplier_check(None, name) is None


# emitted names, PIN tier (each read back by OPSIN 2.9.0 to the input's InChIKey): the derived multiplier before a
# fusion component through the ring, acyclic, ester and carbonate producers; a simple component keeps 'di'
NAMED = {
    "c1ccc2sc(nc2c1)-c1nc2ccccc2nc1-c1nc2ccccc2s1": "2,3-bis(1,3-benzothiazol-2-yl)quinoxaline",
    "O=C(c1ccnc2ncnn12)c1ccnc2ncnn12": "bis([1,2,4]triazolo[1,5-a]pyrimidin-7-yl)methanone",
    "O=C(Oc1ccnc2ncnn12)Oc1ccnc2ncnn12": "bis([1,2,4]triazolo[1,5-a]pyrimidin-7-yl) carbonate",
    "O=C(c1ccc2oc3ccccc3c2c1)c1ccc2oc3ccccc3c2c1": "bis(dibenzo[b,d]furan-2-yl)methanone",
    "CCOC(=O)C(c1ccc2OCOc2c1)c1ccc2OCOc2c1": "ethyl bis(2H-1,3-benzodioxol-5-yl)acetate",
    "CC(C)c1ccc(C(C)C)cc1": "1,4-di(propan-2-yl)benzene",
}


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", NAMED.items())
def test_the_emitted_name_carries_the_multiplier(opsin_gate, smiles, name):
    from orthonym.cli import _tiered_namer
    row = _tiered_namer("pin", "pin").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (name, "pin_verified")
