"""A ring carboxamide suffix takes the lowest locant before an acylamino prefix of its own amide class.

The heterocycle numbering anchored the suffix positions from every match of the principal group's class
(``classify_parts.heterocyclic_ring``). An N-substituted ring carboxamide ('secondary_amide') and a 'benzamido' or
'acetamido' group on the same ring are matches of one class, so the ring atom that carries the amide NITROGEN was
anchored as a suffix position too. On a pyridine the two positions tie (3 and 5), the next prefix decided, and the
suffix got 5: '3-acetamido-N,2-dimethylpyridine-5-carboxamide' shipped as a PIN, and the PIN tier gave no name for
'N-cyclopropyl-5-(3,4-dimethylbenzamido)-6-(piperazin-1-yl)pyridine-3-carboxamide' (a lost PIN). An amide anchors
only as a ring carboxamide now, whatever its class: NUMBERING (the Blue Book), criterion (c) "principal
characteristic groups and free valences (suffixes)" before (f) "detachable (alphabetized) prefixes";
'2-chloropyridine-3-carboxamide (PIN)'. OPSIN 2.9.0 reads each name back to the input's full InChIKey. With
the old anchoring the pyridine rows get the suffix locant 5 again.
"""
import pytest

from orthonym import Orthonym
from tests.support.rt_assert import assert_full_rt

pytestmark = pytest.mark.opsin_gate

PINS = [
    ("CNC(=O)c1cnc(C)c(NC(C)=O)c1", "5-acetamido-N,6-dimethylpyridine-3-carboxamide"),
    ("CN(C)C(=O)c1cnc(C)c(NC(C)=O)c1", "5-acetamido-N,N,6-trimethylpyridine-3-carboxamide"),
    ("O=C(NC1CC1)c1cnc(C)c(NC(=O)c2ccccc2)c1", "5-benzamido-N-cyclopropyl-6-methylpyridine-3-carboxamide"),
    ("CC1=C(C=C(C=C1)C(=O)NC2=C(N=CC(=C2)C(=O)NC3CC3)N4CCNCC4)C",
     "N-cyclopropyl-5-(3,4-dimethylbenzamido)-6-(piperazin-1-yl)pyridine-3-carboxamide"),
]

# rings where the suffix already won (a primary amide, an unequal tie, a benzene): the same names as before
CONTROLS = [
    ("O=C(N)c1cnc(C)c(NC(=O)c2ccccc2)c1", "5-benzamido-6-methylpyridine-3-carboxamide"),
    ("CNC(=O)c1cc(NC(C)=O)c(C)s1", "4-acetamido-N,5-dimethylthiophene-2-carboxamide"),
    ("CNC(=O)c1ccc(C)c(NC(C)=O)c1", "3-acetamido-N,4-dimethylbenzamide"),
]


@pytest.mark.unit
@pytest.mark.parametrize("smiles,expected", PINS + CONTROLS)
def test_the_suffix_takes_the_lowest_locant(smiles, expected):
    row = Orthonym(style="pin").name_tiered(smiles)
    assert (row["name"], row["tier"], row["is_pin"]) == (expected, "pin_verified", True), row
    assert_full_rt(expected, smiles)
