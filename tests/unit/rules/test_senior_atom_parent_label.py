"""The senior parent has the senior atom: 'N > P > As > Sb > Bi > Si > Ge > Sn > Pb > B > Al > Ga > In > Tl > O > S > Se >
Te > C. This criterion is applied... to choose between rings and chains' (the Blue Book; '1-(trimethylsilyl)-1H-
imidazole (PIN) (N is senior to Si)',:18940); 'When a ring and a chain contain the same senior element, the ring is
chosen as parent' (:19340). A name on an acyclic heteroatom parent hydride beside such a ring is no PIN
(validation/spelling/checks_senior_atom_parent.py).
"""
import pytest
from rdkit import Chem

from orthonym.validation.spelling.checks_senior_atom_parent import senior_atom_parent_check

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("smiles,name", [
    ("C[Si](C)(C)Oc1ccccn1", "trimethyl[(pyridin-2-yl)oxy]silane"),                         # N > Si
    ("C[Si](C)(C)n1ccnc1", "(1H-imidazol-1-yl)trimethylsilane"),
    ("c1ccc(cc1)P(c1ccccc1)c1ccccn1", "diphenyl(pyridin-2-yl)phosphane"),                    # N > P
    ("CCCC[Sn](CCCC)(CCCC)c1ccccn1", "tributyl(pyridin-2-yl)stannane"),
    ("C[Si](C)(C)Oc1ccc([N+](=O)[O-])cn1", "trimethyl[(5-nitropyridin-2-yl)oxy]silane"),      # nitro allowed
    ("C[Si](C)(C1CCCCC1)c1ccccn1", "cyclohexyldimethyl(pyridin-2-yl)silane"),               # a cyclo prefix
    ("CCCC[Sn](CCCC)(c1ccccn1)O[Sn](CCCC)(CCCC)c1ccccn1", "1,1,3,3-tetrabutyl-1,3-di(pyridin-2-yl)distannoxane"),
    ("C[Si](C)(C)C1=CC=C[Si](C)(C)C1", "trimethyl(1,1-dimethyl-1,2-dihydrosilin-3-yl)silane"),   # ring Si = chain Si (:19340)
])
def test_a_chain_parent_beside_a_senior_ring_is_flagged(smiles, name):
    failure = senior_atom_parent_check(Chem.MolFromSmiles(smiles), name)
    assert failure is not None and failure.rule == "P-44.1.2", name


@pytest.mark.parametrize("smiles,name", [
    ("CC(C)(C)[Si](C)(C)OCC1CO1", "tert-butyldi(methyl)(oxiranylmethoxy)silane"),          # Si > O (:18930)
    ("C[Si](C)(C)c1ccccc1", "trimethyl(phenyl)silane"),                                     # Si > C
    ("CCCCB(CCCC)c1cccs1", "dibutyl(thiophen-2-yl)borane"),                                 # B > S
    ("Pc1cc2ccccc2o1", "(1-benzofuran-2-yl)phosphane"),                                     # P > O (:18934)
    ("C[Si](C)(C)n1ccnc1", "1-(trimethylsilyl)-1H-imidazole"),                              # the PIN itself
    ("C[Si](C)(N)c1ccccn1", "1,1-dimethyl-1-(pyridin-2-yl)silanamine"),                     # a suffix
    ("CN(C)[Si](C)(C)c1ccccn1", "(dimethylamino)dimethyl(pyridin-2-yl)silane"),             # an amine: not judged
    ("C[Si](C)(C)C[Si]12[SiH2][SiH2][SiH]([SiH2][SiH2]1)[SiH2]2", "1-[(trimethylsilyl)methyl]bicyclo[2.2.1]heptasilane"),  # a cage
    ("C[Si](C)(C)Oc1ccccn1.Cl", "trimethyl[(pyridin-2-yl)oxy]silane"),                    # two fragments
    ("C[Si](C)(C)Oc1cccc[n+]1C", "trimethyl[(1-methylpyridin-1-ium-2-yl)oxy]silane"),       # a charge
])
def test_other_names_pass(smiles, name):
    assert senior_atom_parent_check(Chem.MolFromSmiles(smiles), name) is None, name
