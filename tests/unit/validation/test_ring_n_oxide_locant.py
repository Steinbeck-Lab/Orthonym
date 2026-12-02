"""The oxide of a ring nitrogen cites that nitrogen's ring number (validation/spelling/checks_n_oxide_suffix.py).

Where the book writes the oxide of a ring heteroatom by functional class it cites the ring number ('1,2-thiazinane
1-oxide', the Blue Book; '[1-15N]pyrazine 1-oxide', the Blue Book); the italic 'N-oxide' names a chain amine
or imine nitrogen, which has no number of its own ('N-methylpropan-2-imine N-oxide (PIN)', the Blue Book).
'2H-pyrrole N-oxide' names the right structure in another style: it is not the PIN.
"""
import pytest
from rdkit import Chem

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
