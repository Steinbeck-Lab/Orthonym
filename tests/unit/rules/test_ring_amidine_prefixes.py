"""A ring amidine with ring substituents cites its N and N' groups in the same series as the ring prefixes.

The benzene namer glued the two prefix strings, ring prefixes first and with no hyphen
('3,4-dimethoxyN'-{...}benzene-1-carboximidamide'), which reads as no structure. The groups now share one
name-keyed set, as for a benzamide: one alphanumerical series (the Blue Book) and one multiplying
prefix for a name on a ring atom and on a nitrogen ('N,4-dimethylbenzamide')."""
import pytest

from orthonym.rules.ring_amidine_prefixes import amidine_and_ring_prefixes as _amidine_and_ring_prefixes


@pytest.mark.parametrize("ring, n_groups, expected", [
    ({"chloro": [4]}, [("N", "methyl")], "4-chloro-N-methyl"),
    ({"methyl": [4]}, [("N", "methyl")], "N,4-dimethyl"),
    ({"methyl": [4]}, [("N", "methyl"), ("N'", "methyl")], "N,N',4-trimethyl"),
    ({"methoxy": [3, 4]}, [("N'", "[3-(2-chlorophenyl)-5-methyl-1,2-oxazole-4-carbonyl]oxy")],
     "N'-{[3-(2-chlorophenyl)-5-methyl-1,2-oxazole-4-carbonyl]oxy}-3,4-dimethoxy"),
])
def test_one_series(ring, n_groups, expected):
    assert _amidine_and_ring_prefixes(ring, n_groups) == expected
