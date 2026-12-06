"""Identical ring substituents on a chain are one multiplied group ('bis(2,3-dihydro-1,4-benzodioxin-6-yl)methanone').

Heading "MULTIPLICATIVE PREFIXES 'DI', 'TRI', ETC. vs. 'BIS', 'TRIS', ETC." (the Blue Book),: multiplicative
prefixes "are the principal method for describing a multiplicity of identical features of a structure in chemical names";
'bis(4,5-dihydrothiophen-2-yl)di(methyl)germane (PIN)'. The fused-ring catalogue match covers one copy, the
general ring namer the other; the two keys are merged when the copies are the same group without stereo. Copies that
differ in descriptors stay apart (heading "COMPOUNDS COMPOSED OF RINGS AND CHAINS", Example 1).
"""
import pytest

from tests.support.pin_tiers import assert_pin_at_both_tiers

PIN_ROWS = [
    ("O=C(c1ccc2OCCOc2c1)c1ccc2OCCOc2c1", "bis(2,3-dihydro-1,4-benzodioxin-6-yl)methanone"),
    ("OC(c1ccc2OCCOc2c1)c1ccc2OCCOc2c1", "bis(2,3-dihydro-1,4-benzodioxin-6-yl)methanol"),
    ("OC(c1ccc2OCCOc2c1)(c1ccc2OCCOc2c1)c1ccc2OCCOc2c1", "tris(2,3-dihydro-1,4-benzodioxin-6-yl)methanol"),
    ("OC(=O)C(c1ccc2OCCOc2c1)c1ccc2OCCOc2c1", "bis(2,3-dihydro-1,4-benzodioxin-6-yl)acetic acid"),
    ("O=C(C1CCc2ccccc2O1)C1CCc2ccccc2O1", "bis(3,4-dihydro-2H-1-benzopyran-2-yl)methanone"),
    ("CC(O)(c1ccc2ccccc2n1)c1ccc2ccccc2n1", "1,1-di(quinolin-2-yl)ethan-1-ol"),
    ("OC(=O)C(c1c[nH]c2ccccc12)c1c[nH]c2ccccc12", "di(1H-indol-3-yl)acetic acid"),
    # copies on chain atoms with different hydrogen counts (C1 of the ketone, C2)
    ("C1=CC=C2C(=C1)C(=CN2)C(C3=CNC4=CC=CC=C43)C(=O)C5=CNC6=CC=CC=C65", "1,2,2-tri(1H-indol-3-yl)ethan-1-one"),
    ("OC(n1ccc2c1OCS2)n1ccc2c1OCS2", "bis(2H,4H-[1,3]oxathiolo[5,4-b]pyrrol-4-yl)methanol"),   # was pin_unverified (BE)
    # unchanged
    ("OC(c1ccc2ccccc2c1)c1ccc2ccccc2c1", "di(naphthalen-2-yl)methanol"),
    # a labelled copy is cited separately
    ("O=C(c1ccc2OCCOc2c1)[13c]1ccc2OCCOc2c1",
     "[2,3-dihydro(6-13C)-1,4-benzodioxin-6-yl](2,3-dihydro-1,4-benzodioxin-6-yl)methanone"),
    ("OC(c1ccc2OCCOc2c1)c1ccc2ccccc2c1", "(2,3-dihydro-1,4-benzodioxin-6-yl)(naphthalen-2-yl)methanol"),
]


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles,pin", PIN_ROWS)
def test_identical_ring_groups_are_one_multiplied_group(smiles, pin):
    assert_pin_at_both_tiers(smiles, pin)


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles", [
    "O=C([C@H]1CCc2ccccc2O1)[C@@H]1CCc2ccccc2O1",          # stereo copies: not merged
    "O=C([C@H]1CCc2ccccc2O1)[C@H]1CCc2ccccc2O1",
    "CC(O)(c1ccc2[nH]cnc2n1)c1ccc2nc[nH]c2n1",              # a 1H and a 3H copy: not merged
])
def test_copies_that_differ_or_carry_stereo_are_not_merged(smiles):
    from orthonym.cli import _tiered_namer
    row = _tiered_namer("pin", "best-effort").name_tiered(smiles)
    assert row["tier"] == "systematic_verified" and "bis(" not in row["name"], row
