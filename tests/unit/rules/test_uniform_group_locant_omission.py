"""A ring completely substituted by one kind of group (not only one halogen) omits the locants of that group.

Heading "Omission of locants", the Blue Book: "All locants are omitted in compounds or substituent groups
in which all substitutable positions are completely substituted or modified, for example, by hydro, in the same way";
the rule names no kind of substituent ('tetramethyldiboroxane (PIN)'; 'pentamethylhydrazinium (PIN)';
'decahydronaphthalene (PIN)'). "In case of partial substitution or modification, all numerical prefixes must be
indicated".
"""
import pytest
from rdkit import Chem

from orthonym.assembly.locant_omission import uniformly_substituted_ring
from orthonym.cli import _tiered_namer
from orthonym.validation.spelling.checks_perhalo_ring_locant import perhalo_ring_locant_check
from orthonym.validation.spelling.uniform_halogen_class import uniform_substituent_class

pytestmark = pytest.mark.opsin_gate


@pytest.mark.parametrize("smiles, name", [
    ("Cc1nc(C)c(C)nc1C", "tetramethylpyrazine"),
    ("Cc1nc(C)c(C)c(C)c1C", "pentamethylpyridine"),
    ("CC1(C)C(C)(C)C1(C)C", "hexamethylcyclopropane"),
    ("CN1C(C)(C)C1(C)C", "pentamethylaziridine"),
    ("CC1(C)OC1(C)C", "tetramethyloxirane"),
    ("CP1P(C)P(C)P(C)P1C", "pentamethylpentaphospholane"),
    ("CC(C)(C)P1P(C(C)(C)C)P(C(C)(C)C)P1C(C)(C)C", "tetra-tert-butyltetraphosphetane"),
    ("FC(F)(F)c1oc(C(F)(F)F)c(C(F)(F)F)c1C(F)(F)F", "tetrakis(trifluoromethyl)furan"),
    ("CCCCCSc1c(SCCCCC)c(SCCCCC)c2c(SCCCCC)c(SCCCCC)c(SCCCCC)c(SCCCCC)c2c1SCCCCC",
     "octakis(pentylsulfanyl)naphthalene"),
    # the group's own locants stay ('2,3-bis(2,2-dimethylpropyl)thiirene')
    ("CC(C)(C)CC1=C(CC(C)(C)C)S1", "bis(2,2-dimethylpropyl)thiirene"),
    # one suffix group on a ring of one kind of position needs no locant either ('pentafluorophenol')
    ("Oc1c(C)c(C)c(C)c(C)c1C", "pentamethylphenol"),
    ("OC(=O)c1c(C)c(C)c(C)c(C)c1C", "pentamethylbenzoic acid"),
    ("CC1=C(N=C(C(=N1)C)C=O)C", "trimethylpyrazinecarbaldehyde"),
    ("CC1(C(C1(C)C(=O)O)(C)C)C", "pentamethylcyclopropanecarboxylic acid"),
    # a bracketed ring atom takes its hydrogen atoms back by valence
    ("C[Si]1(C)C(C)(C)C1(C)C", "hexamethylsilirane"),
    ("C[As]1[As](C)[As](C)[As](C)[As]1C", "pentamethylpentarsolane"),
])
def test_a_ring_completely_substituted_by_one_group_omits_its_locants(opsin_gate, smiles, name):
    for tier in ("pin", "best-effort"):
        row = _tiered_namer("pin", tier).name_tiered(smiles)
        assert (row["name"], row["tier"], row["is_pin"]) == (name, "pin_verified", True), (tier, row["name"])


@pytest.mark.parametrize("smiles, name", [
    # the paths that omitted them before
    ("Cc1c(C)c(C)c(C)c(C)c1C", "hexamethylbenzene"),
    ("CC1(C)OO1", "dimethyldioxirane"),
    # partial substitution, two kinds of group
    ("Cc1nc(C)c(C)nc1", "2,3,5-trimethylpyrazine"),
    ("CCc1nc(C)c(C)nc1CC", "2,3-diethyl-5,6-dimethylpyrazine"),
    # a locant the parent or the suffix needs stays, so all are cited (the engine's ruling)
    ("Cc1nc(C)nc(C)n1", "2,4,6-trimethyl-1,3,5-triazine"),
    ("Oc1c(C)c(C)nc(C)c1C", "2,3,5,6-tetramethylpyridin-4-ol"),
    # a group that could be cited as a suffix: the parent choice is in question, not only the locants
    ("OCc1c(O)c(CO)c(CO)c(CO)c1CO", "2,3,4,5,6-pentakis(hydroxymethyl)phenol"),
    ("CC(=O)c1nc(C(C)=O)c(C(C)=O)nc1C(C)=O", "1-(triacetylpyrazin-2-yl)ethan-1-one"),
])
def test_names_outside_the_class_are_unchanged(opsin_gate, smiles, name):
    for tier in ("pin", "best-effort"):
        assert _tiered_namer("pin", tier).name_tiered(smiles)["name"] == name, tier


def test_the_two_readings_of_the_class_agree():
    positive = {"Cc1nc(C)c(C)nc1C": 4, "CC1(C)C(C)(C)C1(C)C": 6, "CN1C(C)(C)C1(C)C": 5, "CP1P(C)P(C)P(C)P1C": 5,
                "C[As]1[As](C)[As](C)[As](C)[As]1C": 5, "C[Si]1(C)C(C)(C)C1(C)C": 6, "Oc1c(C)c(C)c(C)c(C)c1C": 5,
                "OC(=O)c1c(C)c(C)c(C)c(C)c1C": 5, "COc1c(OC)c(OC)c2c(OC)c(OC)c(OC)c(OC)c2c1OC": 8,
                "Cc1c(C)c(C)c(C)c(C)c1C": 6,
                # ylidene groups, each joined by one double bond that takes both hydrogen atoms of its ring carbon
                # (lane L-QUINOID; the complete-substitution sentence)
                "C=C1C(=C)C1=C": 3}
    lone = {"Oc1c(C)c(C)c(C)c(C)c1C", "OC(=O)c1c(C)c(C)c(C)c(C)c1C"}
    for smiles, n in positive.items():
        mol = Chem.MolFromSmiles(smiles)
        assert uniformly_substituted_ring(mol) == uniform_substituent_class(mol) == (None, n, smiles in lone), smiles
    rows = [
            # not in the class: partial, two kinds, a halogen (the halogen class), a label, stereo, a ring group, a
            # suffix group inside a group, a charge, two fragments, groups that could be a suffix
            "Cc1nc(C)c(C)nc1", "CCc1nc(C)c(C)nc1CC", "Clc1nc(Cl)c(Cl)nc1Cl", "[2H]C([2H])([2H])c1nc(C)c(C)nc1C",
            "C[C@H]1C(C)(C)C1(C)C", "c1ccccc1-c1oc(-c2ccccc2)c(-c2ccccc2)c1-c1ccccc1",
            "OC(=O)Cc1nc(CC(=O)O)c(CC(=O)O)nc1CC(=O)O", "C[n+]1c(C)c(C)c(C)c(C)c1C",
            "Cc1nc(C)c(C)nc1C.O", "OCc1c(O)c(CO)c(CO)c(CO)c1CO", "CC(=O)c1nc(C(C)=O)c(C(C)=O)nc1C(C)=O",
            "CNc1nc(NC)c(NC)nc1NC", "N#CCc1nc(CC#N)c(CC#N)nc1CC#N",
            # an N-formyl hydrogen is substitutable (only an aldehyde's is not), in both readings
            "O=CN1C(C)(C)C1(C)C", "O=CN1N(C)N1C", "O=CN1N(C)N(C)N1C", "O=CN1N(C)N(C)N(C)N1C"]
    for smiles in rows:
        mol = Chem.MolFromSmiles(smiles)
        assert uniformly_substituted_ring(mol) is None and uniform_substituent_class(mol) is None, smiles


def test_the_cited_form_is_read_with_the_structure():
    pyrazine = Chem.MolFromSmiles("Cc1nc(C)c(C)nc1C")
    failure = perhalo_ring_locant_check(pyrazine, "2,3,5,6-tetramethylpyrazine")
    assert failure is not None and "'tetramethylpyrazine'" in str(failure)
    assert perhalo_ring_locant_check(pyrazine, "tetramethylpyrazine") is None
    furan = Chem.MolFromSmiles("FC(F)(F)c1oc(C(F)(F)F)c(C(F)(F)F)c1C(F)(F)F")
    assert perhalo_ring_locant_check(furan, "2,3,4,5-tetrakis(trifluoromethyl)furan") is not None
    # a locant left after the group is essential: no failure
    triazine = Chem.MolFromSmiles("Cc1nc(C)nc(C)n1")
    assert perhalo_ring_locant_check(triazine, "2,4,6-trimethyl-1,3,5-triazine") is None


@pytest.mark.parametrize("smiles, name", [
    # an adduct component keeps its cited name (the twin is made for the caller's input only) and the check lowers it:
    # the adduct is named below the PIN, as for the halogen class
    ("OC(=O)C(=O)O.Cc1nc(C)c(C)nc1C", "oxalic acid\u20142,3,5,6-tetramethylpyrazine (1/1)"),
    ("OC(=O)C(=O)O.Oc1c(F)c(F)c(F)c(F)c1F", "oxalic acid\u20142,3,4,5,6-pentafluorophenol (1/1)"),
])
def test_an_adduct_with_a_component_in_the_class_is_named_below_the_pin(opsin_gate, smiles, name):
    assert _tiered_namer("pin", "pin").name_tiered(smiles)["tier"] == "abstain"
    row = _tiered_namer("pin", "best-effort").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (name, "systematic_verified")


def test_a_hydro_prefix_set_is_not_read_as_the_group():
    from orthonym.validation.spelling.uniform_halogen_class import _any_prefix_spelling
    assert _any_prefix_spelling("2,3,5,6-tetramethylpyrazine", 4, False) == "tetramethylpyrazine"
    assert _any_prefix_spelling("1,2,3,4-tetrahydronaphthalene", 4, False) is None
    assert _any_prefix_spelling("1,2,3,4-tetradehydronaphthalene", 4, False) is None
