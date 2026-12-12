"""The isotope decorator runs once more on another spelling of the label-free skeleton when no pass finds a name.

The skeleton producers of 1.2.0 give some skeletons a name the nuclide symbols cannot enter at the labelled part (an
ester class word, a multiplied group the labels make unlike), and those labelled molecules were declined although 1.1.0
named them. The engine's recovery name and the universal floor's spelling of the skeleton take the symbols (
the Blue Book: the symbols go before the part that is substituted). Best-effort tier only, after every other pass;
the name is recorded below the PIN.
"""
import pytest

pytestmark = pytest.mark.opsin_gate


@pytest.fixture(scope="module")
def namer():
    from orthonym import Orthonym
    return Orthonym(general_fallback=True, general_fallback_unverified=True, allow_aromatic_general=True)


@pytest.mark.parametrize("smiles,expected", [
    # PubChem 11481769: the ester skeleton's name takes no (18O) at the ester oxygen
    ("CC1(CCOC1)[18O]C(=O)CCC2=CC=CC=C2", "3-methyl-3-[(3-phenylpropanoyl)(18O)oxy]oxolane"),
    # PubChem 136756175
    ("[2H]O[P+]([O-])([O-])O[2H]", "2,2-dioxido(2H2)-1,3-dioxa-2-phosphapropan-2-ium"),
    # PubChem 149837227
    ("[2H]C([2H])([2H])S(=O)(=O)N1C=C2CN(CC2=N1)[2H]",
     "3-[(2H3)methanesulfonyl](7-2H)-2,3,7-triazabicyclo[3.3.0]octa-1,4-diene"),
])
def test_the_labelled_molecule_is_named_below_the_pin(namer, smiles, expected):
    from tests.support.read_back import same_key
    row = namer.name_tiered(smiles)
    assert row["name"] == expected and row["tier"] == "systematic_verified", row
    assert same_key(smiles, expected)


def test_only_at_the_best_effort_tier():
    from rdkit import Chem

    from orthonym import Orthonym
    from orthonym.rules.isotope_respelled_skeleton import decorate_on_other_spellings
    called = []
    assert decorate_on_other_spellings(Chem.MolFromSmiles("CCO"), Orthonym(), lambda: called.append(1)) is None
    assert not called


def test_the_given_spelling_is_for_the_skeleton_alone():
    from orthonym.rules import isotope_respelled_skeleton as irs
    token = irs._SPELLING.set(("CCO", "1-oxapropane"))
    try:
        assert irs.skeleton_spelling("OCC") == "1-oxapropane"
        assert irs.skeleton_spelling("CCCO") is None
    finally:
        irs._SPELLING.reset(token)
    assert irs.skeleton_spelling("OCC") is None


def test_a_name_another_offer_gives_is_kept(namer):
    # a labelled diacetate with stereo: the stereo-composed offer names it on its stereo-free drawing; the step is the
    # last offer, so it does not replace that name with one on another skeleton spelling ('10,14-bis(acetyloxy)...')
    smiles = "[2H]C([2H])([2H])N1CC[C@]23c4c5ccc(OC(C)=O)c4O[C@H]2[C@@H](OC(C)=O)C=C[C@H]3[C@H]1C5"
    row = namer.name_tiered(smiles)
    assert row["name"].endswith("-10-yl acetate"), row
