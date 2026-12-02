"""The oxide of a ring nitrogen cites that nitrogen's ring number (validation/spelling/checks_n_oxide_suffix.py).

Where the book writes the oxide of a ring heteroatom by functional class it cites the ring number ('1,2-thiazinane
1-oxide', the Blue Book; '[1-15N]pyrazine 1-oxide', the Blue Book); the italic 'N-oxide' names a chain amine
or imine nitrogen, which has no number of its own ('N-methylpropan-2-imine N-oxide (PIN)', the Blue Book).
'2H-pyrrole N-oxide' names the right structure in another style: it is not the PIN.
"""
import pytest
from rdkit import Chem

from orthonym.validation.spelling.checks_n_oxide_suffix import ring_n_oxide_suffix_check as suffix_check
from orthonym.validation.spelling.checks_n_oxide_suffix import ring_n_oxide_takes_its_locant as check

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("smiles, name", [
    ("C1C=CC=[N+]1[O-]", "2H-pyrrole N-oxide"),
    ("C1C[N+](=CC2=CC=CC=C21)[O-]", "3,4-dihydroisoquinoline N-oxide"),
    ("C1C=[N+]1[O-]", "2H-azirine N-oxide"),
    ("[O-][n+]1ccccc1", "pyridine N-oxide"),
    ("[O-][N+](=O)c1cc[n+]([O-])cc1", "4-nitropyridine N-oxide"),                # a nitro group is no N-oxide
    ("C1CC=[N+]([O-])C1.Cl", "3,4-dihydro-2H-pyrrole N-oxide—hydrogen chloride (1/1)"),   # an adduct part
])
def test_a_ring_n_oxide_cited_with_the_italic_n_fails(smiles, name):
    assert getattr(check(Chem.MolFromSmiles(smiles), name), "rule", None) == "P-62.5"


@pytest.mark.parametrize("smiles, name", [
    ("C1C=CC=[N+]1[O-]", "2H-pyrrole 1-oxide"),
    ("C1C[N+](=CC2=CC=CC=C21)[O-]", "3,4-dihydroisoquinoline 2-oxide"),
    ("[O-][n+]1ccccc1", "pyridine 1-oxide"),
    ("CC(C)=[N+](C)[O-]", "N-methylpropan-2-imine N-oxide"),                      # a chain imine
    ("C[N+](C)(C)[O-]", "N,N-dimethylmethanamine N-oxide"),                       # a chain amine
    ("C[N+](C)([O-])Cc1cc[n+]([O-])cc1", "4-[(dimethylamino)methyl]pyridine N-oxide"),   # a chain oxide too: not read
    ("C1C=CC=[N+]1[O-]", "(15N)2H-pyrrole 15N-oxide"),                           # a '15N-oxide' word is not read
    # an adduct with a chain N-oxide in another part: the parts are not matched to the components, so not read
    ("[O-][n+]1ccccc1.C[N+](C)([O-])c1ccccc1", "pyridine 1-oxide\u2014N,N-dimethylaniline N-oxide (1/1)"),
    ("C1CC=[N+]([O-])C1.C[N+](C)([O-])c1ccccc1",
     "3,4-dihydro-2H-pyrrole 1-oxide\u2014N,N-dimethylaniline N-oxide (1/1)"),
    ("C1C[N+](=CC2=CC=CC=C21)[O-].C[N+](C)([O-])c1ccccc1",
     "3,4-dihydroisoquinoline 2-oxide\u2014N,N-dimethylaniline N-oxide (1/1)"),
])
def test_other_names_are_not_judged(smiles, name):
    assert check(Chem.MolFromSmiles(smiles), name) is None


@pytest.mark.parametrize("smiles, name", [
    # an azide, an isocyanide or another neutral group drawn with separated charges does not hide the suffix
    ("[O-][N+]1(CCC(CC1)C(O)=O)c1ccc(cc1)N=[N+]=[N-]", "1-(4-azidophenyl)piperidine-4-carboxylic acid 1-oxide"),
    ("[O-][N+]1(CCC(O)CC1)c1ccc(cc1)N=[N+]=[N-]", "1-(4-azidophenyl)piperidin-4-ol 1-oxide"),
    ("[O-][N+]1(C)CCC(O)C(C1)[N+]#[C-]", "3-isocyano-1-methylpiperidin-4-ol 1-oxide"),
    ("OC(=O)c1cc[n+]([O-])c(c1)-c1ccc(cc1)N=[N+]=[N-]", "2-(4-azidophenyl)pyridine-4-carboxylic acid 1-oxide"),
    # a primed oxide locant is read
    ("C[N+]1([O-])CCC2(CC1)CC(=O)c1ccccc12", "1'-methylspiro[indene-1,4'-piperidin]-3(2H)-one 1'-oxide"),
    # suffixes and functional-class words of the parent
    ("C[N+]1([O-])CCC(CC1)S(=O)(=O)Cl", "1-methylpiperidine-4-sulfonyl chloride 1-oxide"),
    ("C[N+]1([O-])CCC(CC1)C(=S)O", "1-methylpiperidine-4-carbothioic O-acid 1-oxide"),
    ("C[N+]1([O-])CCC(CC1)C#[N+][O-]", "1-methylpiperidine-4-carbonitrile oxide 1-oxide"),
    ("C[N+]1([O-])CCC(CC1)NC(N)=O", "(1-methylpiperidin-4-yl)urea 1-oxide"),
])
def test_the_suffix_check_reads_charge_separated_groups_and_primes(smiles, name):
    assert getattr(suffix_check(Chem.MolFromSmiles(smiles), name), "rule", None) == "P-62.5"


def test_the_suffix_check_still_passes_a_ring_n_oxide_without_a_suffix_beside_an_azide():
    mol = Chem.MolFromSmiles("[O-][N+]1(CCCCC1)c1ccc(cc1)N=[N+]=[N-]")
    assert suffix_check(mol, "1-(4-azidophenyl)piperidine 1-oxide") is None
