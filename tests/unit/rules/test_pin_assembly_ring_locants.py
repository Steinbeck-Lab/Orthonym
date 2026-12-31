"""The locants of a heteromonocyclic component of a ring assembly.

"... Each cyclic system is numbered in the traditional way, one with unprimed locants, the other with primed
locants. Lowest possible locants must be used to denote the positions of attachment" (the Blue Book); the
traditional way of a heteromonocycle: "... The locant '1' is given to a heteroatom that occurs first in the
seniority sequence ... The numbering is then chosen to give lowest locants to heteroatoms considered as a set".
Then indicated hydrogen (""), and "NUMBERING ... (f) detachable alphabetized
prefixes, all considered together", "(g) lowest locants for the substituent cited first as a prefix in the name"
. The writer of the assembly numbered such a ring from the first senior heteroatom in atom order and read the
locants of its substituents off a second numbering, so names with a higher locant than needed were read back and shipped
as PINs ('5-methyl-1,4'-bipiperidine' for 3-methyl-, '4,4'-bipiperazine' for 1,1'-). The read-back cannot see this:
OPSIN reads both numberings to one structure.
"""
import pytest

from tests.support.pin_tiers import assert_pin_at_both_tiers, name_breadth, name_default

pytestmark = pytest.mark.opsin_gate

# each was a PIN with another locant before (the old name in the comment)
RENAMED = [
    # real rows of the named set
    ("CC1CCCN(C2CCNCC2)C1", "3-methyl-1,4'-bipiperidine"),                         # 5-methyl-
    ("FC1CCCN(C2CCNCC2)C1", "3-fluoro-1,4'-bipiperidine"),                         # 5-fluoro-
    ("OC1CCCN(C2CCNCC2)C1", "[1,4'-bipiperidin]-3-ol"),                            # -5-ol
    ("CCOC(=O)C1CCCCN1C1CCNCC1", "ethyl [1,4'-bipiperidine]-2-carboxylate"),       # -6-carboxylate
    ("CC1CCCCN1N1CCCCC1C", "2,2'-dimethyl-1,1'-bipiperidine"),                     # 6,6'-
    ("C1=CN=CC=C1C2=CC(=NC=C2)Cl", "2-chloro-4,4'-bipyridine"),                    # 6-chloro-
    ("C1=CN=C(C=C1C2=CC(=NC=C2)N)N", "[4,4'-bipyridine]-2,2'-diamine"),            # -2,6'-diamine
    ("C1=CC(=C(N=C1)Cl)C2=CC(=NC=C2)Cl", "2,2'-dichloro-3,4'-bipyridine"),         # 2,6'-dichloro-
    ("CCOC1=NC=C(C=C1)C2=CC(=NC=C2Br)OCC", "5'-bromo-2',6-diethoxy-3,4'-bipyridine"),   # 3'-bromo-6,6'-diethoxy-
    ("C1CN(C2CNCCN2)CCN1", "1,2'-bipiperazine"),                                   # 3,4'-
    ("C1=CN=C(N1)C2=NC=CN2", "1H,1'H-2,2'-biimidazole"),                           # 1H,3'H-
    ("C1=CN=C(N1)N2C=CN=C2", "1'H-1,2'-biimidazole"),                              # 3'H-1,2'-
    ("CC1=C(N=C(N1)C2=NC(=C(N2)C)C)C", "4,4',5,5'-tetramethyl-1H,1'H-2,2'-biimidazole"),   # 3H,3'H-
    # constructed: the start atom (junction locants)
    ("C1CNCCN1N1CCNCC1", "1,1'-bipiperazine"),                                     # 4,4'-
    ("c1ccccc1CC1CNCCN1N1CCNCC1", "2-benzyl-1,1'-bipiperazine"),                   # 5-benzyl-4,4'-
    ("C1CNC(CN1)C1CNCCN1", "2,2'-bipiperazine"),                                   # 3,3'-
    ("Cc1cnc(cn1)-c1cnccn1", "5-methyl-2,2'-bipyrazine"),                          # 6-methyl-3,3'-
    ("Cc1cncn1-n1ccnc1", "5-methyl-1,1'-biimidazole"),                             # 4'-methyl-1,3'-
    # the direction of a ring joined on its axis
    ("CC1COCCN1N1CCOCC1", "3-methyl-4,4'-bimorpholine"),                           # 5-methyl-
    ("CC1CN(CCO1)N1CCOCC1", "2-methyl-4,4'-bimorpholine"),                         # 6-methyl-
    ("N#CC1CCCN(C1)C1CCNCC1", "[1,4'-bipiperidine]-3-carbonitrile"),               # -5-carbonitrile
    ("OC1CCN(CC1)N1CCCC(O)C1", "[1,1'-bipiperidine]-3,4'-diol"),                   # -4,5'-diol
    ("ClC1CCN(CC1)N1CCCC(C)C1", "4'-chloro-3-methyl-1,1'-bipiperidine"),           # 4-chloro-5'-methyl-
    # (g): the prefix cited first takes the lower of two mirror positions
    ("CC1CN(CC(CC)C1)C1CCNCC1", "3-ethyl-5-methyl-1,4'-bipiperidine"),             # 5-ethyl-3-methyl-
    ("CCC1CN(CC(C)C1)N1CCCCC1", "3-ethyl-5-methyl-1,1'-bipiperidine"),
    ("CCc1cn(cc1C)-n1cccc1", "3-ethyl-4-methyl-1,1'-bipyrrole"),
    ("CCc1cc(cc(C)n1)-c1ccncc1", "2-ethyl-6-methyl-4,4'-bipyridine"),
    ("CCc1cc(cc(C)n1)-c1cc(C)nc(CC)c1", "2,2'-diethyl-6,6'-dimethyl-4,4'-bipyridine"),
    # a prefix that occurs twice counts as one prefix with one set of locants ('dichloro' ties, the next prefix decides)
    ("c1cnccc1-c1c(C)c(Cl)nc(Cl)c1CCC", "2,6-dichloro-3-methyl-5-propyl-4,4'-bipyridine"),   # 5-methyl-3-propyl-
    ("c1cnccc1-c1c(C)c(Cl)nc(Cl)c1CCCC", "3-butyl-2,6-dichloro-5-methyl-4,4'-bipyridine"),
    # 'butyl' is cited before 'tert-butyl' (the italic prefix breaks the tie last), so it takes the lower locant
    ("CCCCc1cc(cc(n1)C(C)(C)C)-c1ccncc1", "2-butyl-6-tert-butyl-4,4'-bipyridine"),
    ("CC(C)(C)c1cc(cc(CCCC)n1)-c1ccncc1", "2-butyl-6-tert-butyl-4,4'-bipyridine"),
    # the same molecules written from the other side: the prefix order, not the atom order, decides
    ("c1cnccc1-c1c(CCC)c(Cl)nc(Cl)c1C", "2,6-dichloro-3-methyl-5-propyl-4,4'-bipyridine"),
    ("Clc1nc(Cl)c(C)c(c1CCC)-c1ccncc1", "2,6-dichloro-3-methyl-5-propyl-4,4'-bipyridine"),
    # indicated hydrogen chooses the unprimed ring before a substituent, two drawings
    ("C1C=C(C=CO1)C1C=C(C)OC=C1", "2'-methyl-2H,4'H-4,4'-bipyran"),                # 6-methyl-2'H,4H-
    ("CC1=CC(C=CO1)C1=CCOC=C1", "2'-methyl-2H,4'H-4,4'-bipyran"),
    # the assembly as a prefix (its free valence on the second nitrogen)
    ("OC(=O)CCN1CCN(CC1)N1CCNCC1", "3-([1,1'-bipiperazin]-4-yl)propanoic acid"),   # ([4,4'-bipiperazin]-1-yl)
]


@pytest.mark.parametrize("smiles,pin", RENAMED)
def test_heteromonocycle_of_an_assembly_takes_the_lowest_locants(smiles, pin):
    assert_pin_at_both_tiers(smiles, pin)


# right before and kept: fixed by the junction, symmetric rings, the book's parents with indicated hydrogen, isotopes
KEPT = [
    ("Cc1ccnc(c1)-c1ccccn1", "4-methyl-2,2'-bipyridine"),
    ("CC1CCN(CC1)C1CCNCC1", "4-methyl-1,4'-bipiperidine"),
    ("ClC1CN(CC(C)C1)C1CCNCC1", "3-chloro-5-methyl-1,4'-bipiperidine"),
    ("c1ccc(nc1)-c1ccccn1", "2,2'-bipyridine"),
    ("c1ccn(c1)-n1cccc1", "1,1'-bipyrrole"),
    ("C1C=CC=C(O1)C1=CC=CCO1", "6H,6'H-2,2'-bipyran"),
    ("C1C=CC=CN1c1ccccn1", "2H-1,2'-bipyridine"),
    ("CC1(OCCO1)C2OCCO2", "2-methyl-2,2'-bi-1,3-dioxolane"),
    ("CC1CC(C)(C)OB(B2OC(C)CC(C)(C)O2)O1", "4,4,4',4',6,6'-hexamethyl-2,2'-bi-1,3,2-dioxaborinane"),
    ("[2H]C1CCCN(C2CCNCC2)C1", "(3-2H1)-1,4'-bipiperidine"),
    ("C1CNCCC1N1C(C)C(Cl)CC(Cl)C1CCC", "3,5-dichloro-2-methyl-6-propyl-1,4'-bipiperidine"),
    ("C1CNCCC1N1C(C)C(Cl)CC(Cl)C1CCCC", "2-butyl-3,5-dichloro-6-methyl-1,4'-bipiperidine"),
    ("C1CNCCC1N1C(CCC)C(Cl)CC(Cl)C1C", "3,5-dichloro-2-methyl-6-propyl-1,4'-bipiperidine"),
    ("ClC1CC(Cl)C(C)N(C1CCC)C1CCNCC1", "3,5-dichloro-2-methyl-6-propyl-1,4'-bipiperidine"),
]


@pytest.mark.parametrize("smiles,pin", KEPT)
def test_assembly_names_already_lowest_are_kept(smiles, pin):
    assert_pin_at_both_tiers(smiles, pin)


def test_a_stereo_row_moves_its_descriptor_with_the_locant():
    # no PIN for this row at either tier (as before); best-effort keeps a name, now with the lowest locant
    smiles = "C[C@H]1CCCN(C2CCNCC2)C1"
    assert name_default(smiles).get("tier") != "pin_verified"
    b = name_breadth(smiles)
    assert (b.get("name"), b.get("tier")) == ("(3S)-3-methyl-1,4'-bipiperidine", "pin_unverified"), b


# names kept below the PIN as before: the middle ring of a chain of three (lead L-ASSEMBLYCHAIN), a hydro ring, a ring
# nitrogen that carries a substituent, whose indicated hydrogen the assembly writer does not spell (lead L-ASSEMBLYNSUBIH)
BELOW_PIN = [
    ("C1=CSC(=C1)C2=CC(=C(S2)C3=CC=CS3)Br", "3'-bromo-2,2':5',2''-terthiophene"),
    ("c1csc(n1)-c1cnc(s1)-c1nccs1", "2,2':5',2''-ter-1,3-thiazole"),
    # a ring carbon with no hydrogen and no double bond makes a hydro ring, named below the PIN as before
    ("CC1(C)C=CC=NC1C1N=CC=CC1(C)C", "2-(3,3-dimethyl-2,3-dihydropyridin-2-yl)-3,3-dimethyl-2,3-dihydropyridine"),
    ("Cn1cccc1-c1cccn1C", "1-methyl-2-(1-methyl-1H-pyrrol-2-yl)-1H-pyrrole"),
]


@pytest.mark.parametrize("smiles,name", BELOW_PIN)
def test_chain_and_substituted_ring_nitrogen_rows_keep_their_names(smiles, name):
    assert name_default(smiles).get("tier") != "pin_verified"
    b = name_breadth(smiles)
    assert (b.get("name"), b.get("tier")) == (name, "systematic_verified"), b


@pytest.mark.xfail(strict=True, reason="lead L-ASSEMBLYFUSED: a fused component keeps its own numbering branch, which "
                   "ranks the substituent before the indicated hydrogen ('5,5'-dimethyl-3H,3'H-...' for 6,6'-dimethyl-"
                   "1H,1'H-2,2'-bi-1,3-benzimidazole)")
def test_known_false_pin_fused_component():
    assert name_default("CC1=CC2=C(C=C1)N=C(N2)C3=NC4=C(N3)C=C(C=C4)C").get("tier") != "pin_verified"


@pytest.mark.xfail(strict=True, reason="lead L-ASSEMBLYHYDRONAME: a partly hydrogenated ring is named inside 'bi' with its "
                   "own hydro prefixes; the book (BlueBookV2.md:17069) gives the hydro prefixes of the whole assembly")
def test_known_false_pin_hydro_ring_named_inside_bi():
    assert name_default("N1=C(NCCC1)C1=NCCCN1").get("tier") != "pin_verified"
