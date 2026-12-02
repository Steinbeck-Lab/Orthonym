"""
Wave2 Tier 5c — acyl branch as prefix on a senior benzene parent
(ketones expressed as acyl prefixes when a senior characteristic
group takes the suffix; retained acyl prefixes).

Reproduce-first: 4-acetylbenzoic acid & co. were fail-closed 'unknown' at
HEAD (the benzene path's `_identify_substituent` had amido and acyloxy
recognizers but no ketone-acyl branch, and the generic fallback's carbonyl
guard correctly blocks carbonyl carbons).  benzanilide -> N-phenylbenzamide
was ALREADY CORRECT (stale plan claim).

Fix (scoped, fail-closed): a new acyl-branch recognizer in benzene's
`_identify_substituent` emitting retained/systematic acyl prefixes
(acetyl / propanoyl / butanoyl / benzoyl), gated on a senior suffix FG
existing on ANOTHER ring branch — so acetophenone-class molecules (ketone
would be the PCG) never see it and keep their chain-parent PINs.
"""

import pytest

from orthonym import name_compound


@pytest.mark.unit
@pytest.mark.parametrize(
    "smiles,expected",
    [
        ("CC(=O)c1ccc(C(=O)O)cc1", "4-acetylbenzoic acid"),
        ("CC(=O)c1cccc(C(=O)O)c1", "3-acetylbenzoic acid"),
        ("CC(=O)c1ccc(C(N)=O)cc1", "4-acetylbenzamide"),
        ("CCC(=O)c1ccc(C(=O)O)cc1", "4-propanoylbenzoic acid"),
        ("O=C(c1ccccc1)c1ccc(C(=O)O)cc1", "4-benzoylbenzoic acid"),
        ("CC(=O)c1ccc(C#N)cc1", "4-acetylbenzonitrile"),
        ("CC(=O)c1ccc(C=O)cc1", "4-acetylbenzaldehyde"),
        ("CC(=O)c1ccc(C(=O)O)cc1C", "4-acetyl-3-methylbenzoic acid"),
        # a substituted aryl acyl: "Acyl groups" (the Blue Book), "benzoyl (preferred prefix)
        # (full substitution, see)"; was fail-closed (deferred) here
        ("OC(=O)c1ccc(C(=O)c2ccc(C)cc2)cc1", "4-(4-methylbenzoyl)benzoic acid"),
    ],
)
def test_tier5c_acyl_prefix_on_senior_parent(smiles, expected):
    assert name_compound(smiles) == expected


@pytest.mark.unit
def test_tier5c_sulfonic_acid_with_acetyl(opsin_gate):
    # change-asserted-value: this row pinned a fail-closed deferral ("the sulfo assembly drops locants with an acyl
    # prefix"). The sulfur suffix writer now cites every ring locant, so the acetyl prefix is admitted beside it
    # (rules.benzene._ring_bears_senior_suffix); (the Blue Book) acids (7a) above ketones (16).
    # The ortho/meta/para rows and their read-back are in tests/unit/rules/test_ring_sulfur_acid_with_ketone.py.
    assert name_compound("CC(=O)c1ccc(S(=O)(=O)O)cc1", emit_tier="pin") == "4-acetylbenzene-1-sulfonic acid"


@pytest.mark.unit
@pytest.mark.parametrize(
    "smiles,expected",
    [
        # the PCG-ketone class must keep its chain-parent PIN (gold)
        ("CC(=O)c1ccccc1", "1-phenylethan-1-one"),
        # keto-acid chain controls (oxo prefix, not acetyl)
        ("CC(=O)CC(=O)O", "3-oxobutanoic acid"),
        ("CC(=O)CCC(=O)O", "4-oxopentanoic acid"),
        # amido path (T1c) untouched
        ("CC(=O)Nc1ccc(C(=O)O)cc1", "4-acetamidobenzoic acid"),
        # already-healed rows named in the master plan's success criteria
        ("COc1ccc(Nc2ccccc2)cc1", "4-methoxy-N-phenylaniline"),
        ("O=C(Nc1ccccc1)c1ccccc1", "N-phenylbenzamide"),
        # retained aryl ketone with its own name must not flip
        ("CC(=O)c1ccc(O)cc1", "4-hydroxyacetophenone"),
    ],
)
def test_tier5c_regression_controls(smiles, expected):
    assert name_compound(smiles) == expected
