"""A methanamine-type name always cites the carbon locant '1' (USER ruling 2026-12-18).

(the Blue Book): "Numerical locants, including '1' in the case of amines derived from mononuclear
parent hydrides, are used to denote substitution on atoms of the parent hydride and 'N' locants for substitution on the
nitrogen atom for amines named by method (1)"; '1,1-dimethyl-N-phenylsilanimine (PIN)'. The book examples that
omit the locant on a fully substituted nitrogen ('cyano-N,N-dimethylmethanamine N-oxide (PIN)';
'(Z)-N-hydroxy(4-chlorophenyl)(phenyl)methanimine (PIN)') are overruled by the user.

The rule has two homes, the locant decision (``assembly.locant_omission.mononuclear_parent_locant_required``) and the
spelling check (``validation.spelling.checks_one_carbon_parent``), and the N-oxide writer names its base amine as the
whole parent of '<amine> N-oxide' (``composer._named_without_oxide``), so its '1' follows the amine. A substituent prefix
built from an amine piece keeps no locant ('[(dimethylamino)(phenyl)methyl]'). OPSIN 2.9.0 reads every name below to its
input (pin_verified). With the rule taken out of the locant decision the amine rows lose the '1'; with the whole-parent
naming taken out the N-oxide row does.
"""
import pytest

from orthonym import Orthonym

pytestmark = pytest.mark.opsin_gate

PINS = [
    ("CN(C)Cc1ccccc1", "N,N-dimethyl-1-phenylmethanamine"),
    ("C[N+](C)(C)Cc1ccccc1", "N,N,N-trimethyl-1-phenylmethanaminium"),
    ("C(=NCc1ccccc1)(C1CC1)c1ccccc1", "N-benzyl-1-cyclopropyl-1-phenylmethanimine"),
    ("CN(C)C(F)(F)F", "1,1,1-trifluoro-N,N-dimethylmethanamine"),
    ("CN(C)[C@H](C1CC1)c1ccccc1", "(1R)-1-cyclopropyl-N,N-dimethyl-1-phenylmethanamine"),
    ("C[N+](C)([O-])Cc1ccccc1", "N,N-dimethyl-1-phenylmethanamine N-oxide"),
    ("C[N+](C)([O-])C(c1ccccc1)c1ccccc1", "N,N-dimethyl-1,1-diphenylmethanamine N-oxide"),
    # the isotope descriptor agrees with the secondary amine, which cited the '1' before
    ("[2H]C([2H])(N(C)C)c1ccccc1", "N,N-dimethyl-1-phenyl(2H2)methanamine"),
    ("[2H]C([2H])(NC)c1ccccc1", "N-methyl-1-phenyl(2H2)methanamine"),
]
# unchanged: a chalcogen suffix, a prefix from an amine piece, no carbon group (the two-oxide row: test_lambda_azanyl_prefix)
CONTROLS = [
    ("OC(c1ccccc1)C1CC1", "cyclopropyl(phenyl)methanol"),
    ("CN(C)C(c1ccccc1)c1ccc(cc1)C(=O)O", "4-[(dimethylamino)(phenyl)methyl]benzoic acid"),
    ("C[N+](C)(C)[O-]", "N,N-dimethylmethanamine N-oxide"),
    ("CN(C)C=O", "dimethylformamide"),
]


@pytest.mark.unit
@pytest.mark.parametrize("smiles,name", PINS + CONTROLS)
def test_the_carbon_locant_of_a_methanamine_type_name(smiles, name):
    row = Orthonym(style="pin").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (name, "pin_verified"), row
