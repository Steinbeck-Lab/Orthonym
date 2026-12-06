"""A labelled name is a PIN only when the name of the unlabelled skeleton it is built on is one.

"The name of an isotopically substituted compound is formed by adding or inserting the nuclide symbol(s) ... before the
part of the compound that is isotopically substituted" (the Blue Book). A non-PIN record made on the skeleton name
used to be lost on the labelled name, which then shipped with the PIN label:
- a descriptor inside a prefix raises its enclosing marks ('N-(phenylacetyl)' -> 'N-[phenyl(2H2)acetyl]') or leaves a
  hyphen at the start of one ('[(4,5-2H2)-1H-imidazol-1-yl]'), so the recorded part is no longer a substring;
- a descriptor splits a multiplied prefix ('N-(2H3)methyl-N-methyl' on 'N,N-dimethyl', '2-(15N)amino-6-amino' on
  '2,6-diamino'), so no string comparison finds the skeleton;
- a descriptor with locants of two nuclides ('(2-13C,2,2,2-2H3)') was not read as a descriptor.
"""
import pytest

from orthonym.cli import _tiered_namer
from orthonym.metrics import provenance as pv
from orthonym.rules.isotope_memos import _without_descriptors


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [
    # amine.HCl adducts with a definite protonation site: the adduct name of the skeleton is below the PIN
    ("Cl.[2H]C([2H])([2H])N(C)CC(C)N1c2ccccc2Sc2ccccc21",
     "N-(2H3)methyl-N-methyl-2-(10H-phenothiazin-10-yl)propan-1-amine—hydrogen chloride (1/1)"),
    ("Cl.Cl.NCCCCC([15NH2])C(=O)O", "2-(15N)amino-6-aminohexanoic acid—hydrogen chloride (1/2)"),
    ("Cl.[2H][13C]([2H])([2H])C(c1cnc[nH]1)c1cccc(C)c1C",
     "5-[1-(2,3-dimethylphenyl)(2-13C,2,2,2-2H3)ethyl]-1H-imidazole—hydrogen chloride (1/1)"),
    ("Cl.[2H]c1ncn(CC(=O)O)c1[2H]", "[(4,5-2H2)-1H-imidazol-1-yl]acetic acid—hydrogen chloride (1/1)"),
])
def test_labelled_name_on_a_non_pin_skeleton_is_below_the_pin(opsin_gate, smiles, name):
    assert _tiered_namer("pin", "pin").name_tiered(smiles)["tier"] == "abstain"
    row = _tiered_namer("pin", "best-effort").name_tiered(smiles)
    assert (row["name"], row["tier"], row["is_pin"]) == (name, "systematic_verified", False), row["name"]


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [
    ("[2H]C([2H])([2H])Oc1ccccc1", "(2H3)methoxybenzene"),
    # the skeleton '1-(phenylacetyl)piperidin-2-one' is a PIN (the lactam ring is the parent, the acyl group a prefix);
    # it was 'N-(phenylacetyl)piperidin-2-one', below the PIN, before lane nal. A descriptor that raises the enclosing
    # marks of a prefix is checked by test_a_record_is_read_through_the_descriptors_of_a_labelled_name_only
    ("[2H]C([2H])(C1=CC=CC=C1)C(=O)N2CCCCC2=O", "1-[phenyl(2H2)acetyl]piperidin-2-one"),
    # a labelled spelling the decorator turned down ('(2H1)benzene') says nothing of this one
    ("[2H]C1=CC(=CC(=C1)[2H])[2H]", "(1,3,5-2H3)benzene"),
    ("[2H]N([2H])C(=O)N([2H])C1=CC(=C(C=C1)Cl)Cl", "(3,4-dichlorophenyl)(N3,N3,N1-2H3)urea"),
    # a descriptor that needs a locant: "all locants must be specified and none are omitted" (the Blue Book)
    ("C1(=C(C(=[14C](C(=C1Cl)Cl)O)Cl)Cl)Cl", "2,3,4,5,6-pentachloro(1-14C)phenol"),
    ("[2H]C([2H])([2H])Oc1c(C)cnc(CS(=O)c2nc3ccc(OC)cc3[nH]2)c1C",
     "6-methoxy-2-{[4-(2H3)methoxy-3,5-dimethylpyridin-2-yl]methanesulfinyl}-1H-1,3-benzimidazole"),
])
def test_labelled_name_on_a_pin_skeleton_keeps_the_pin(opsin_gate, smiles, name):
    row = _tiered_namer("pin", "pin").name_tiered(smiles)
    assert (row["name"], row["tier"], row["is_pin"]) == (name, "pin_verified", True), row["name"]


def test_a_descriptor_with_two_nuclides_is_taken_out():
    assert (_without_descriptors("5-[1-(2,3-dimethylphenyl)(2-13C,2,2,2-2H3)ethyl]-1H-imidazole")
            == "5-[1-(2,3-dimethylphenyl)ethyl]-1H-imidazole")
    for kept in ("naphthalen-1(2H)-one", "(1R,2S)-2-aminocyclohexan-1-ol", "(2E)-but-2-enal"):
        assert _without_descriptors(kept) == kept


def test_a_record_is_read_through_the_descriptors_of_a_labelled_name_only():
    assert pv._holds_part("1-[2-oxo(2-13C)propyl]quinoxaline-2,3-dione", (")quinoxaline-2,3-dione",))
    assert pv._holds_part("[(4,5-2H2)-1H-imidazol-1-yl]acetic acid", ("(1H-imidazol-1-yl)acetic acid",))
    # a plain name is matched as it is: the marks of an unlabelled name are part of its spelling
    assert not pv._holds_part("1-[3-oxobutan-2-yl]quinoxaline-2,3-dione", (")quinoxaline-2,3-dione",))
    # a record that holds a descriptor is matched as it is
    assert not pv._holds_part("(1,3,5-2H3)benzene", ("(2H1)benzene",))


def test_an_unlabelled_name_is_matched_as_it_is():
    # a stereodescriptor at a high locant ('(16S)', no sulfur-16) and added hydrogen after a letter locant are no
    # isotopic descriptors, so the record is not read through them
    assert not pv._holds_part("4-[(16S)-16-hydroxyheptadecyl]phenol", ("(16-hydroxyheptadecyl)phenol",))
    assert not pv._holds_part("[naphthalen-4a(2H)-yl]methanol", ("naphthalen-4a-yl",))
    assert pv._holds_part("(34S)sulfanylidene[(2H3)methyl]methane", ("methylmethane",)) is False   # no such record part
    assert _without_descriptors("naphthalen-4a(2H)-ol") == "naphthalen-4a(2H)-ol"


def _carried(skeletons, recorded, name):
    import contextvars

    from orthonym.rules.isotope_memos import carry_skeleton_labels

    def run():
        pv.clear_provenance()
        for part in recorded:
            pv.record_non_pin_label(part)
        carry_skeleton_labels(name, skeletons)
        return pv.name_carries_non_pin_part(pv.get_provenance(), name)
    return contextvars.copy_context().run(run)


def test_every_skeleton_must_hold_a_record():
    # one skeleton with a record and one without: the labelled name may be built on the PIN one
    assert not _carried(["methoxybenzene", "anisole"], ["anisole"], "(2H3)methoxybenzene")
    # every skeleton holds one: the labelled name is built on one of them
    assert _carried(["N,N-dimethylpropan-1-amine—hydrogen chloride (1/1)"] * 2,
                    ["N,N-dimethylpropan-1-amine—hydrogen chloride (1/1)"],
                    "N-(2H3)methyl-N-methylpropan-1-amine—hydrogen chloride (1/1)")
    # a failed skeleton naming built nothing and does not count
    assert _carried(["unknown organic compound", "N,N-dimethylpropan-1-amine—hydrogen chloride (1/1)"],
                    ["N,N-dimethylpropan-1-amine—hydrogen chloride (1/1)"],
                    "N-(2H3)methyl-N-methylpropan-1-amine—hydrogen chloride (1/1)")
