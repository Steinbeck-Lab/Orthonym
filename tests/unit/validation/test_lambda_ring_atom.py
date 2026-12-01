"""A neutral ring atom with a nonstandard bonding number is cited with lambda (validation/spelling/checks_ring_prefix.py).

The book's rule on nonstandard bonding numbers (the Blue Book): "A nonstandard bonding number of a neutral skeletal
atom of a parent hydride is indicated by the symbol 'λn', cited in conjunction with an appropriate locant", also where
the ring bonds force the number ('4λ4-thiaspiro[3.5]nonane (PIN)', the Blue Book). Before this check names such as
'4-methyl-1-sulfanylidene-2,6,7-trioxa-1-phosphabicyclo[2.2.2]octane' and '1,1,1',1'-tetramethyl-4,4'-bithiane' were
labelled PINs.

Once the ring takes its lambda, a ring heterone written as 'oxo' beside a junior suffix shows: the heterone is of the
class of the ketones (the Blue Book) and takes the suffix '-one' (the Blue Book), so
'4-(decane-1-sulfinyl)-1,1-dioxo-1λ6-thiolan-3-ol' is no PIN (the lambda-less spelling of it was withheld before).
"""
import pytest
from rdkit import Chem

from orthonym.validation.spelling.checks_ring_prefix import ring_atom_lambda_is_cited as check
from orthonym.validation.spelling.checks_ring_prefix import ring_heterone_takes_the_suffix as heterone_check

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("smiles, name", [
    ("CS1(C)CCCCC1", "1,1-dimethylthiane"),
    ("O=S1CCC(=O)CC1", "thiane-1,4-dione"),
    ("C1CC(=O)CS(=O)(=O)C1", "thiane-1,1,3-trione"),
    ("O=C1CS(=O)CCN1", "thiomorpholine-1,3-dione"),
    ("C1CS(C1(F)F)(F)(F)(F)F", "1,1,1,1,2,2-hexafluorothietane"),
    ("CC12COP(=S)(OC1)OC2", "4-methyl-1-sulfanylidene-2,6,7-trioxa-1-phosphabicyclo[2.2.2]octane"),
    ("c1ccc(P2(c3ccccc3)(c3ccccc3)C3C4C5C6C4C2C6C53)cc1",
     "9,9,9-triphenyl-9-phosphapentacyclo[4.3.0.0^2,5.0^3,8.0^4,7]nonane"),
    ("CC(C)N1C(=O)C2=CC=CC=C2S1(C3=CC=CC=C3)Cl", "1-chloro-1-phenyl-2-(propan-2-yl)-1,2-benzothiazol-3(2H)-one"),
    ("CS1(C)CCC(CC1)C1CCS(C)(C)CC1", "1,1,1',1'-tetramethyl-4,4'-bithiane"),
])
def test_a_name_without_lambda_fails(smiles, name):
    verdict = check(Chem.MolFromSmiles(smiles), name)
    assert getattr(verdict, "rule", None) == "P-14.1.3", verdict


@pytest.mark.parametrize("smiles, name", [
    # the name cites lambda
    ("CS1(C)CCCCC1", "1,1-dimethyl-1λ4-thiane"),
    ("O=S1(=O)CCCC1", "1λ6-thiolane-1,1-dione"),
    ("C[Se]1(C)CCCCC1", "1,1-dimethyl-1λ4-selenane"),
    # no ring atom with a nonstandard bonding number
    ("C1CCSCC1", "thiane"),
    ("CS(=O)(=O)c1ccccc1", "(methanesulfonyl)benzene"),
    # a charged ring atom (an onium) is not read
    ("C[S+]1CCCCC1", "1-methylthian-1-ium"),
])
def test_other_names_are_not_judged(smiles, name):
    assert check(Chem.MolFromSmiles(smiles), name) is None


@pytest.mark.opsin_gate
def test_the_cage_name_without_lambda_is_no_longer_a_pin():
    from orthonym.cli import _tiered_namer
    smiles = "CC12COP(=S)(OC1)OC2"
    assert _tiered_namer("pin", "pin").name_tiered(smiles)["tier"] != "pin_verified"
    row = _tiered_namer("pin", "best-effort").name_tiered(smiles)
    assert (row["name"], row["tier"]) == ("4-methyl-1-sulfanylidene-2,6,7-trioxa-1-phosphabicyclo[2.2.2]octane",
                                          "systematic_verified")


@pytest.mark.parametrize("smiles, name", [
    ("CCCCCCCCCCS(=O)C1CS(=O)(=O)CC1O", "4-(decane-1-sulfinyl)-1,1-dioxo-1λ6-thiolan-3-ol"),
    ("C1CC(OC1)CNC2CCS(=O)(=O)C2", "1,1-dioxo-N-[(oxolan-2-yl)methyl]-1λ6-thiolan-3-amine"),
    ("CC1([N+](=O)[O-])C(O)S(=O)C1O", "3-methyl-3-nitro-1-oxo-1λ4-thietane-2,4-diol"),
    ("C1=CC=C(C(=C1)C2=C(C(=C(S2(=O)=O)C3=CC=CC=C3Cl)O)O)Cl", "2,5-bis(2-chlorophenyl)-1,1-dioxo-1H-1λ6-thiophene-3,4-diol"),
    ("O=S1(=O)C2C=CCC1C(O)CC2", "9,9-dioxo-9λ6-thiabicyclo[3.3.1]non-6-en-2-ol"),
    ("CS1(C)CS(=O)(=O)CC(O)C1", "1,1-dimethyl-3,3-dioxo-1λ4,3λ6-dithian-5-ol"),   # the second lambda of a locant set
    # an OH on the lambda atom itself is no acid of it
    ("C1CCC(CC1)N[C@@H]2CS2(=O)(O)O", "(2S)-N-cyclohexyl-1,1-dihydroxy-1-oxo-1λ6-thiiran-2-amine"),
])
def test_a_ring_heterone_cited_as_oxo_beside_a_junior_suffix_fails(smiles, name):
    verdict = heterone_check(Chem.MolFromSmiles(smiles), name)
    assert getattr(verdict, "rule", None) == "P-41", verdict


@pytest.mark.parametrize("smiles, name", [
    ("OC1CCS(=O)(=O)C1", "3-hydroxy-1λ6-thiolane-1,1-dione"),                 # the heterone takes the suffix
    ("O=S1CCC(=O)CC1", "1λ4-thiane-1,4-dione"),
    ("OC(=O)C1CCS(=O)(=O)C1", "1,1-dioxo-1λ6-thiolane-3-carboxylic acid"),     # a senior class takes the suffix
    ("COC(=O)C1CCS(=O)(=O)CC1", "methyl 1,1-dioxo-1λ6-thiane-4-carboxylate"),
    ("NS(=O)(=O)C1CCS(=O)(=O)C1", "1,1-dioxo-1λ6-thiolane-3-sulfonamide"),
    ("CS1(C)CCCCC1", "1,1-dimethyl-1λ4-thiane"),                              # no heterone
    # senior classes: a noncarbon acid halide or ester (the Blue Book) and an amine oxide (a zwitterion,
    # the Blue Book)
    ("O=S1(=O)CCC(S(=O)(=O)Cl)C1", "1,1-dioxo-1λ6-thiolane-3-sulfonyl chloride"),
    ("COS(=O)(=O)C1CCS(=O)(=O)C1", "methyl 1,1-dioxo-1λ6-thiolane-3-sulfonate"),
    ("O=[N+]([O-])OC1CCS(=O)(=O)C1", "1,1-dioxo-1λ6-thiolan-3-yl nitrate"),
    ("CC1=C(C)S(=O)C=[N+]1[O-]", "4,5-dimethyl-1-oxo-1H-1λ4,3-thiazole N-oxide"),
    # an =S on the lambda atom: the =O takes the suffix first (the Blue Book)
    ("O=C1CCS(=S)CC1", "1-sulfanylidene-1λ4-thian-4-one"),
    # a selenium ring oxide is not read (its heterone carries no PIN label, review 2026-11-20)
    ("O=[Se@@]1CC[C@H](N)C1", "(1R,3S)-1-oxo-1λ4-selenolan-3-amine"),
])
def test_other_heterone_names_are_not_judged(smiles, name):
    assert heterone_check(Chem.MolFromSmiles(smiles), name) is None
