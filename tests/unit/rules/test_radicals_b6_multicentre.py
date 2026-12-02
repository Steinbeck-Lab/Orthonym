"""Radicals with several centres.

Blue Book PIN examples, byte-identical, each verified by a strict OPSIN -r round
trip -- which also proves the Kekulé-twin diradicals get their RADICAL name, never a
closed-shell one (p-benzoquinone for [O]c1ccc([O])cc1, xylene for the dimethyl).
"""
import pytest

from orthonym import Orthonym
from orthonym.jvm_budget import jvm_slots
from tests.support.read_back import same_canonical_smiles


ROWS = [
    ("[c]1cc[c]cc1", "benzene-1,4-diyl"),                                  # (PIN)
    ("O=[C]c1ccc(cc1)[C]=O", "benzene-1,4-dicarbonyl"),                    # (PIN)
    ("O=[S]c1ccc(cc1)[S]=O", "benzene-1,4-disulfinyl"),                    # (PIN)
    ("[N]=C=[N]", "methanebis(iminyl)"),                                   # (PIN)
    ("O=C([NH])c1ccccc1C(=O)[NH]", "benzene-1,2-bis(carboxamidyl)"),       # (PIN)
    ("[NH]C(=O)CCC(=O)[NH]", "butanebis(amidyl)"),                         # (PIN)
    ("[CH2]C1CC1[CH2]", "(cyclopropane-1,2-diyl)dimethyl"),                # (PIN)
    ("CC(C)([O])CC(C)(C)[O]", "(2,4-dimethylpentane-2,4-diyl)bis(oxyl)"),  # (PIN)
    ("[O]OC1CC(C1)O[O]", "(cyclobutane-1,3-diyl)bis(peroxyl)"),            # (PIN)
    ("[CH2][CH2]", "ethane-1,2-diyl"),                                     # guard
    ("[CH2][CH][CH2]", "propane-1,2,3-triyl"),                             # guard
    ("[CH2]C=C[CH2]", "but-2-ene-1,4-diyl"),                               # guard
    ("[O]c1ccc([O])cc1", "(benzene-1,4-diyl)bis(oxyl)"),                   # Kekulé twin of p-benzoquinone
    ("[CH2]c1ccccc1[CH2]", "(benzene-1,2-diyl)dimethyl"),                  # Kekulé twin
]


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles,expected", ROWS)
def test_multicentre(smiles, expected):
    with jvm_slots(1, purpose="test-radical-b6"):
        row = Orthonym(style="pin").name_tiered(smiles)
    assert row["name"] == expected and row["tier"] != "abstain"
    assert same_canonical_smiles(expected, smiles)
