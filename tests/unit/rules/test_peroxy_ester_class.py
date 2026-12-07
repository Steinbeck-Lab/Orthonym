"""An ester of a peroxy acid written as a prefix where no group above the esters is present is no PIN.

Heading "Esters of acids modified by functional replacement nomenclature" (the Blue Book): ester names come from
the acids modified by functional replacement, their peroxy analogues included ('SO-methyl benzene(carbothioperoxoate)
(PIN)', the Blue Book). Esters (class 9) rank above nitriles, aldehydes, acid halides, ketones and alcohols
(the Blue Book), so '2-(acetylperoxy)-2-methylpropane' is no PIN: the PIN is 'tert-butyl
ethaneperoxoate', which OPSIN 2.9.0 reads back to the same structure.
"""
import pytest
from rdkit import Chem

from orthonym.validation.spelling.checks_peroxy_ester import peroxy_ester_prefix_check
from tests.support.pin_tiers import assert_not_pin_labelled

FAILS = [
    ("CC(=O)OOC(C)(C)C", "2-(acetylperoxy)-2-methylpropane"),
    ("CCCCCCC(C)(C#N)OOC(C)=O", "2-(acetylperoxy)-2-methyloctanenitrile"),
    ("O=COOC(C)(C)C", "(tert-butylperoxy)methanal"),
    ("CC(C)(C)OOC(=O)CCC(Cl)=O", "4-(tert-butylperoxy)-4-oxobutanoyl chloride"),
    ("CC(=O)COOC(C)=O", "1-(acetylperoxy)propan-2-one"),
    ("ClC(=O)OOCc1ccccc1", "benzyloxy carbonochloridate"),     # the ester name: 'benzyl carbonochloridoperoxoate'
]

PASSES = [
    ("CC(=O)OOC(C)(C)C", "tert-butyl ethaneperoxoate"),                    # the ester name itself
    ("O=C(OOC(C)(C)C)c1ccccc1", "tert-butyl benzenecarboperoxoate"),
    ("CC(=O)OOC(C)=O", "acetic peroxyanhydride"),                          # a diacyl peroxide
    ("O=C1CC(c2ccccc2)(c2ccccc2)OO1", "5,5-diphenyl-1,2-dioxolan-3-one"),  # a cyclic peroxy ester: a ring pseudoketone
    ("CC(=O)OOCCC(=O)O", "3-(acetylperoxy)propanoic acid"),                # the acid is the principal group
    ("CC(=O)OOCCC(=O)OC", "methyl 3-(acetylperoxy)propanoate"),            # an ordinary ester outranks the peroxy ester
    ("CC(=O)OOCC[N+](C)(C)C", "2-(acetylperoxy)-N,N,N-trimethylethan-1-aminium"),   # a cation
    # a peroxyanhydride, a formate and an acid with no =O beside the peroxy ester
    ("CC(=O)OOC(=O)CCC(=O)OOC(C)(C)C", "acetic 4-(tert-butylperoxy)-4-oxobutanoic peroxyanhydride"),
    ("CC(C)(C)OOC(=O)CCCOC=O", "4-(tert-butylperoxy)-4-oxobutyl formate"),
    ("CC(=O)OOCCB(O)O", "[2-(acetylperoxy)ethyl]boronic acid"),
]


@pytest.mark.parametrize("smiles, name", FAILS)
def test_prefix_form_fails(smiles, name):
    assert peroxy_ester_prefix_check(Chem.MolFromSmiles(smiles), name) is not None


@pytest.mark.parametrize("smiles, name", PASSES)
def test_other_forms_pass(smiles, name):
    assert peroxy_ester_prefix_check(Chem.MolFromSmiles(smiles), name) is None


@pytest.mark.opsin_gate
def test_a_peroxyanhydride_keeps_its_pin():
    from tests.support.pin_tiers import name_default
    row = name_default("CC(=O)OOC(=O)CCC(=O)OOC(C)(C)C")
    assert (row["name"], row["tier"]) == ("acetic 4-(tert-butylperoxy)-4-oxobutanoic peroxyanhydride", "pin_verified"), row


@pytest.mark.opsin_gate
def test_tert_butyl_peroxyacetate_loses_the_false_pin():
    assert_not_pin_labelled("CC(=O)OOC(C)(C)C", "2-(acetylperoxy)-2-methylpropane")
