"""Different cations, and different anions, of a salt are cited in alphanumerical order of their complete names.

Heading "", the Blue Book: "Different cations are cited in alphabetical order" ('ammonium potassium
hexanedioate (PIN)'); anions: 'magnesium iodide methanide', 'butanedioyl bromide chloride (PIN)'
, "names of anions are cited in alphanumerical order" (esters). Heading "ALPHANUMERICAL ORDER"
: "Nonitalic Roman letters are considered first, unless used as locants"; a name begins "with the first
letter of its complete name". The words were sorted with their locants and descriptors ('2,...' and '(9Z)-'
before every letter, 'N,N,N-' under 'N').
"""
import pytest

from orthonym.cli import _tiered_namer
from orthonym.rules.ion_order import ion_citation_key, ion_letters

pytestmark = pytest.mark.opsin_gate


@pytest.mark.parametrize("smiles, name", [
    # a locant or a descriptor in front of the anion's letters
    ("[Ca+2].[Cl-].[O-]c1ccc(Cl)cc1", "calcium chloride 4-chlorophenoxide"),
    ("[Mg+2].[Cl-].[O-]c1ccccc1C", "magnesium chloride 2-methylphenoxide"),
    ("[Zn+2].CCCCCCCC/C=C\\CCCCCCCC(=O)[O-].CCCCCCCCCCCCCCCCCC(=O)[O-]", "zinc octadecanoate (9Z)-octadec-9-enoate"),
    ("[Br-].[Br-].[NH-]C(c1ccccc1)C([NH-])c1ccccc1.[Pt+4]", "platinum dibromide 1,2-diphenylethane-1,2-bis(aminide)"),
    # an italic letter locant in front of the cation's letters
    ("CCCC[N+](CCCC)(CCCC)CCCC.[Na+].[Cl-].[Cl-]", "sodium N,N,N-tributylbutan-1-aminium dichloride"),
    # already in order
    ("[Ca+2].[Cl-].[O-]C(=O)c1ccccc1", "calcium benzoate chloride"),
    ("[K+].[Na+].[O-]C(=O)CCC(=O)[O-]", "potassium sodium butanedioate"),
    ("[NH4+].[K+].[O-]C(=O)CCCCC(=O)[O-]", "ammonium potassium hexanedioate"),
    # the letter of a compound locant is a locant ('4a' under 'm' of 'methyl', '4a,5' under 'o' of 'octahydro')
    ("[Ca+2].[O-]C1(C)CCCCC1.[O-]C1CCCC2(C)CCCCC12",
     "calcium 1-methylcyclohexan-1-olate 4a-methyldecahydronaphthalen-1-olate"),
    ("[Ca+2].C[C@H](O)C([O-])=O.[O-]C1CCC2CCCC=C2C1",
     "calcium (2S)-2-hydroxypropanoate 1,2,3,4,4a,5,6,7-octahydronaphthalen-2-olate"),
    ("[Ca+2].[Cl-].[O-]C1CCC2CCCC=C2C1", "calcium chloride 1,2,3,4,4a,5,6,7-octahydronaphthalen-2-olate"),
    # the systematic word of a one-atom anion is the word that is ordered ('azanetriide', not 'nitride')
    ("[Mg+2].[Mg+2].[N-3].[O-]C=O", "dimagnesium azanetriide formate"),
    ("[Ca+2].[Ca+2].[N-3].[O-]CC", "dicalcium azanetriide ethoxide"),
])
def test_ions_are_cited_in_alphanumerical_order(opsin_gate, smiles, name):
    for tier in ("pin", "best-effort"):
        row = _tiered_namer("pin", tier).name_tiered(smiles)
        assert (row["name"], row["tier"]) == (name, "pin_verified"), (tier, row["name"])


def test_the_key_reads_the_letters_of_the_complete_name():
    assert ion_letters("4-chlorophenoxide") == "chlorophenoxide"
    assert ion_letters("(9Z)-octadec-9-enoate") == "octadecenoate"
    assert ion_letters("N,N,N-tributylbutan-1-aminium") == "tributylbutanaminium"
    assert ion_letters("4-tert-butylphenoxide") == "butylphenoxide"
    assert ion_letters("dibenzo[b,d]furan-2-olate") == "dibenzofuranolate"
    assert ion_letters("(36Cl)chloride") == "chloride"
    # compound locants, word-free brackets, italic and configurational prefixes
    assert ion_letters("4a-methyldecahydronaphthalen-1-olate") == "methyldecahydronaphthalenolate"
    assert ion_letters("(3aR,7aS)-3a,7a-dihydro-1H-inden-1-ide") == "dihydroindenide"
    assert ion_letters("benzo[de]isoquinolin-2-ide") == "benzoisoquinolinide"
    assert ion_letters("benzo[1,2-b:4,5-b']dithiophene-2-carboxylate") == "benzodithiophenecarboxylate"
    assert ion_letters("endo-bicyclo[2.2.1]heptan-2-olate") == "bicycloheptanolate"
    assert ion_letters("D-glycero-D-gulo-heptonate") == "heptonate"
    assert ion_letters("L-alanyl-L-alaninate") == "alanylalaninate"
    # a multiplying prefix inside the complete name counts ('d' of 'dimethyl'), as in '(1,2-difluorobutyl)'
    assert sorted(["ethoxide", "2,6-dimethylphenoxide"], key=ion_citation_key) == ["2,6-dimethylphenoxide", "ethoxide"]
    # the same letters: R before S, then the locants (a total order)
    assert sorted(["(2S)-butan-2-olate", "(2R)-butan-2-olate"], key=ion_citation_key) == \
        ["(2R)-butan-2-olate", "(2S)-butan-2-olate"]
    assert sorted(["butan-2-olate", "butan-1-olate"], key=ion_citation_key) == ["butan-1-olate", "butan-2-olate"]


@pytest.mark.parametrize("smiles, name", [
    # OPSIN 2.9.0 reads the name in citation order as another compound ('gold chloride' beside a dianion): the name in
    # the old order ships below the PIN, recorded as out of the book's order, not the adduct name or no name
    ("CCP(CC)(CC)=C([S-])[S-].[Au+3].[Cl-]", "gold (triethylphosphanylidene)methanebis(thiolate) chloride"),
    ("O=[N+]([O-])c1cc([N+](=O)[O-])c([O-])c([N+](=O)[O-])c1[O-].[OH-].[OH-].[Pb+2].[Pb+2]",
     "dilead 2,4,6-trinitrobenzene-1,3-bis(olate) dihydroxide"),
    # the binary name of one-atom anions: 'dialuminium dichloride methanetetraide' does not read back
    ("[Al+3].[Al+3].[C-4].[Cl-].[Cl-]", "dialuminium methanetetraide dichloride"),
    # it does here, in citation order (a name without carbon is never a PIN)
    ("[Mg+2].[Mg+2].[N-3].[Cl-]", "dimagnesium azanetriide chloride"),
])
def test_a_name_in_citation_order_that_does_not_read_back_keeps_the_old_order_below_the_pin(opsin_gate, smiles, name):
    assert _tiered_namer("pin", "pin").name_tiered(smiles)["tier"] != "pin_verified"
    row = _tiered_namer("pin", "best-effort").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (name, "systematic_verified"), row["name"]


@pytest.mark.parametrize("smiles, name", [
    # the old order ('5-phenylthianthren-5-ium antimony(V) hexafluoride') did not read back; citation order does
    ("[F-].[F-].[F-].[F-].[F-].[F-].[Sb+5].c1ccc([S+]2c3ccccc3Sc3ccccc32)cc1",
     "antimony(V) 5-phenylthianthren-5-ium hexafluoride"),
    ("CCCC[N+](CCCC)(CCCC)CCCC.CCCC[N+](CCCC)(CCCC)CCCC.[Cl-].[Cl-].[Cl-].[Cl-].[Cl-].[Cl-].[Cl-].[Cl-].[Re+3].[Re+3]",
     "bis[rhenium(III)] bis(N,N,N-tributylbutan-1-aminium) octachloride"),
])
def test_a_name_in_citation_order_can_read_back_where_the_old_order_did_not(opsin_gate, smiles, name):
    row = _tiered_namer("pin", "pin").name_tiered(smiles)
    assert row["name"] == name, row["name"]
