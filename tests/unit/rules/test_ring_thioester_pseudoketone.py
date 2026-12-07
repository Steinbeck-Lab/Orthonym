"""A ring C(=O)-S bond is a pseudoketone of its ring, not a functional-class thioester ('1,3-thiazolidine-2,4-dione').

Heading "PSEUDOKETONES": "Cyclic anhydrides, esters and amides are named as pseudoketones; the
resulting names are preferred IUPAC names" (the Blue Book); in the order of classes, "lactones and other cyclic
esters are named as heterocycles" (class 9, the Blue Book). An 'amidine' whose C=N lies in a ring is an amino group
on a ring carbon, an amine for seniority (class 19, the Blue Book), junior to the ring pseudoketone; with nothing
senior beside it the ring amine keeps its name.
"""
import pytest

from tests.support.pin_tiers import assert_pin_at_both_tiers

PIN_ROWS = [
    ("O=C1CSC(=O)N1", "1,3-thiazolidine-2,4-dione"),
    ("O=C1C=CCS1", "thiophen-2(5H)-one"),
    ("O=C1NC(=O)C(Cc2ccccc2)S1", "5-benzyl-1,3-thiazolidine-2,4-dione"),
    ("O=C1C[Se]C(=O)N1", "1,3-selenazolidine-2,4-dione"),
    ("NC1=NC(=O)CS1", "2-amino-1,3-thiazol-4(5H)-one"),
    ("O=C1CCCS1", "thiolan-2-one"),
    # the ring pseudoketone is the parent, not a chain or carbocycle ketone
    ("CC(=O)C(C)=C1SC(=O)C(C)(C)S1", "5,5-dimethyl-2-(3-oxobutan-2-ylidene)-1,3-dithiolan-4-one"),
    ("O=C1CCC(CC1)C1CCC(=O)S1", "5-(4-oxocyclohexyl)thiolan-2-one"),
    # C=O before C=S among the ring pseudoketones
    ("O=C1NC(=S)CS1", "4-sulfanylidene-1,3-thiazolidin-2-one"),
    ("O=C1NC(=S)C(=Cc2ccc([N+](=O)[O-])cc2)[Se]1", "5-[(4-nitrophenyl)methylidene]-4-sulfanylidene-1,3-selenazolidin-2-one"),
    ("S=C1NC(=O)CS1", "2-sulfanylidene-1,3-thiazolidin-4-one"),
    # a group senior to the ketones, or a chain C=O, outranks a ring thione
    ("O=C1NC(=S)C(C#N)S1", "2-oxo-4-sulfanylidene-1,3-thiazolidine-5-carbonitrile"),
    ("CC(=O)CC1CCCC(=S)N1", "1-(6-sulfanylidenepiperidin-2-yl)propan-2-one"),
    ("S=C1CCCCN1", "piperidine-2-thione"),
    # a ring C=N with both N in the ring is no group above the ketones: the ring thione keeps the suffix
    ("C1C(=S)N(C(=NO1)C2=CC=CC=C2)C3=CC=CC=C3", "3,4-diphenyl-4H-1,2,4-oxadiazine-5(6H)-thione"),
    ("CN1C=NCC1=S", "3-methyl-3,5-dihydro-4H-imidazole-4-thione"),                       # unchanged
    # a ring C=O beside a ring sulfone: ketone and heterone share one suffix ('...-1λ6,2λ4-diselane-1,1,2-trione')
    ("O=C1CCCS1(=O)=O", "1λ6-thiolane-1,1,2-trione"),
    ("CCN(CC)CCCC(C)NC1CCS(=O)(=O)C1=O", "3-{[5-(diethylamino)pentan-2-yl]amino}-1λ6-thiolane-1,1,2-trione"),
    # a ring C=N with both N in the ring is a heterocycle, cited after a phenol in an adduct ("Organic adducts")
    ("c1ccc([C@H]2CN3CCSC3=N2)cc1.Oc1ccccc1", "phenol—(6S)-6-phenyl-2,3,5,6-tetrahydroimidazo[2,1-b][1,3]thiazole (1/1)"),
    # unchanged
    ("CC(=O)SC", "S-methyl ethanethioate"),
    ("O=C1CCCO1", "oxolan-2-one"),
    ("O=C1Cc2ccccc2S1", "1-benzothiophen-2(3H)-one"),
    # names the lane must keep (base PINs)
    ("CC(=C1N=C(N(C(C)C)C(C)C)SC1=O)c1ccccc1", "2-[di(propan-2-yl)amino]-4-(1-phenylethylidene)-1,3-thiazol-5(4H)-one"),
    ("CCCCCCC1(C)SC(=O)C=C1OCC(=O)NCC(=O)O",
     "{2-[(2-hexyl-2-methyl-5-oxo-2,5-dihydrothiophen-3-yl)oxy]acetamido}acetic acid"),
    ("O=C1SCC(OCC(=O)NCC(=O)O)=C1", "{2-[(5-oxo-2,5-dihydrothiophen-3-yl)oxy]acetamido}acetic acid"),
    ("C1=CC2=C(C=C1Cl)N=C(C3=CSC=C3N2)N", "7-chloro-4H-thieno[3,4-b][1,5]benzodiazepin-10-amine"),
    ("C1C2=CC=CC=C2C(=CN=C1N)C3=CC=C(C=C3)C(F)(F)F", "5-[4-(trifluoromethyl)phenyl]-1H-3-benzazepin-2-amine"),
    ("CC1(CC2=CC=CC=C2C(=N1)N[C@@H](CC3=CC=CC=C3)C(=O)O)C",
     "(2S)-2-[(3,3-dimethyl-3,4-dihydroisoquinolin-1-yl)amino]-3-phenylpropanoic acid"),
]


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles,pin", PIN_ROWS)
def test_ring_thioester_rows(smiles, pin):
    assert_pin_at_both_tiers(smiles, pin)
