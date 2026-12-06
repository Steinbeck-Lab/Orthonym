"""A substituted prefix takes 'bis', 'tris', ... ('bis(3-formyl-4-nitrophenyl) sulfate'), never 'di', 'tri', ... or 'di-('.

The rule at the Blue Book: "The numerical prefixes 'bis', 'tris', 'tetrakis', etc. are used to indicate a
multiplicity of: (a) compound or complex (i.e. substituted) prefixes"; heading "General methodology", (c)
"any component which is substituted automatically requires use of the multiplicative forms 'bis', 'tris', etc.";
heading "GENERAL METHODOLOGY", "Compound and mixed substituent prefixes require the derived multiplying
terms 'bis', 'tris', 'tetrakis'"; 'R′-peroxy' prefixes are formed additively (heading "Peroxides, disulfides, diselenides, and ditellurides");
the rule at: "No hyphen is placed after a numerical prefix cited in front of a compound substituent
enclosed by parentheses".
"""
import pytest

from orthonym.assembly.naming_utils import is_substituted_substituent
from orthonym.validation.spelling.checks_marks import multiplying_prefix_check
from tests.support.pin_tiers import assert_pin_at_both_tiers

pytestmark = pytest.mark.unit

PIN_ROWS = [
    ("O=S(=O)(Oc1ccc([N+](=O)[O-])c(C=O)c1)Oc1ccc([N+](=O)[O-])c(C=O)c1", "bis(3-formyl-4-nitrophenyl) sulfate"),
    ("O=P(Oc1ccc(C(C)=O)cc1OC)(Oc1ccc(C(C)=O)cc1OC)Oc1ccc(C(C)=O)cc1OC", "tris(4-acetyl-2-methoxyphenyl) phosphate"),
    ("C(C(C(C(C(C(C(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)OC(=O)C(=O)OCC(C(C(C(C(C(F)F)(F)F)(F)F)(F)F)(F)F)(F)F",
     "bis(2,2,3,3,4,4,5,5,6,6,7,7-dodecafluoroheptyl) oxalate"),
    ("CC(C)(C)P(P1P(P(C(C)(C)C)C(C)(C)C)P(P(C(C)(C)C)C(C)(C)C)P1P(C(C)(C)C)C(C)(C)C)C(C)(C)C",
     "tetrakis(di-tert-butylphosphanyl)tetraphosphetane"),
    ("CC(C)(C)OOc1ccc(OOC(C)(C)C)cc1", "1,4-bis(tert-butylperoxy)benzene"),
    ("CC(C)(OOC(C)(C)C)OOC(C)(C)C", "2,2-bis(tert-butylperoxy)propane"),
    # the decorated-ring writer's record alone decides these (the bare-string reader calls the names simple)
    ("CCCC(=O)c1ccc(OS(=O)(=O)Oc2ccc(C(=O)CCC)cc2C)c(C)c1", "bis(4-butanoyl-2-methylphenyl) sulfate"),
    ("CCC(=O)c1ccc(OP(=O)(Oc2ccc(C(=O)CC)cc2Cl)Oc2ccc(C(=O)CC)cc2Cl)c(Cl)c1",
     "tris(2-chloro-4-propanoylphenyl) phosphate"),
    # locant-free hydro prefixes take 'bis' as the located ones do ('bis(4,5-dihydrothiophen-2-yl)...(PIN)')
    ("O=P(O)(OC1CC2CC1C1CCCC21)OC1CC2CC1C1CCCC21", "bis(octahydro-1H-4,7-methanoinden-5-yl) hydrogen phosphate"),
    # unchanged
    ("O=S(=O)(Oc1ccc(C)cc1)Oc1ccc(C)cc1", "bis(4-methylphenyl) sulfate"),
    ("CC(C)OC(=O)C(=O)OC(C)C", "di(propan-2-yl) oxalate"),
    ("CC(C)(C)P(C(C)(C)C)c1ccccc1", "di-tert-butyl(phenyl)phosphane"),
]


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles,pin", PIN_ROWS)
def test_the_multiplier_of_a_substituted_prefix(smiles, pin):
    assert_pin_at_both_tiers(smiles, pin)


# the bare-string reader, for writers that pass no record: True = substituted ('bis'), False = simple ('di')
READER = {
    "3-formyl-4-nitrophenyl": True, "2-benzoyl-4-chlorophenyl": True,              # acyl first, then a locant
    "2,2,3,3,4,4,5,5,6,6,7,7-dodecafluoroheptyl": True, "heptadecafluoro-2-iodoundecyl": True,   # 11 and up
    "methylperoxy": True, "tert-butylperoxy": True,                                    # R-peroxy
    "di-tert-butylphosphanyl": True, "di-tert-butylamino": True,                       # multiplier before italic
    "4-chloro-2-methylphenyl": True, "nonafluorobutyl": True,                          # read so before
    "propan-2-yl": False, "dodecyl": False, "tridecyl": False, "tetradecyl": False, "icosyl": False,
    "hydroperoxy": False, "tert-butyl": False, "di-tert-butyl": False, "1,3-thiazol-2-yl": False,
    "benzenesulfonyl": False, "benzenesulfinyl": False, "acetyl": False, "formyl": False, "1H-imidazol-1-yl": False,
    "cyclohexanecarbonyl": False, "disulfanyl": False,
    "undecafluoropentyl": True, "pentadecafluoroheptyl": True, "nonadecafluorononyl": True,  # 11 and up
    "acetylperoxy": False, "benzoylperoxy": False,     # acyl-peroxy: a peroxy ester as a prefix, not read here (lead)
}

HYDRO = {"octahydro-1H-4,7-methanoinden-5-yl": True, "(2R)-decahydronaphthalen-2-yl": True, "decahydronaphthalen-2-yl": True, "2,3-dihydro-1H-indol-1-yl": True,
         "1H-imidazol-1-yl": False, "2,4,6-trihydroxyphenyl": False, "hexahydroxycyclohexyl": False, "hydroperoxy": False}


@pytest.mark.parametrize("name,hydro", HYDRO.items())
def test_the_hydro_prefix_reader(name, hydro):
    from orthonym.assembly.naming_utils import carries_hydro_prefix
    assert carries_hydro_prefix(name) is hydro


@pytest.mark.parametrize("name,substituted", READER.items())
def test_the_bare_string_reader(name, substituted):
    assert bool(is_substituted_substituent(name)) is substituted


FAILS = [
    "bis(3-formyl-4-nitrophenyl) sulfate".replace("bis", "di"),
    "tri(4-acetyl-2-methoxyphenyl) phosphate",
    "di(2,2,3,3,4,4,5,5,6,6,7,7-dodecafluoroheptyl) oxalate",
    "2,2,4,4,6,6,8,8-octa(tert-butylperoxy)-1,3,5,7,2,4,6,8-tetroxatetrasilocane",
    "1,4-di-(tert-butylperoxy)benzene",
    "1,4-di-[(2S)-butan-2-yl]benzene",                   # no hyphen before any enclosing mark
    "1,2,3,4,5,6,7-hepta(2-chloroethyl)heptane",          # a multiplier past 'hexa'
    "di[(2R)-decahydronaphthalen-2-yl] hydrogen phosphate",
]
PASSES = [
    "di(propan-2-yl) disulfite", "bis(4-methylphenyl) sulfate", "di-tert-butyl oxalate", "dimethyl sulfate",
    "cyclohexane-1,1-di[(14C)carboxylic acid]",          # a multiplied suffix, printed PIN
    "benzene-1,3,5-tri([13C]carboxylic acid)",            # printed PIN
    "3,3'-(1,4-phenylene)di(propan-1-ol)", "1,1'-oxydi(cyclohexane-1-carboxylic acid)",
    "di(benzenesulfinyl)acetic acid", "1,4-di(benzenesulfonyl)piperazine", "di(1H-imidazol-1-yl)methanethione",
]


@pytest.mark.parametrize("name", FAILS)
def test_the_check_fails_a_simple_multiplier_before_a_substituted_group(name):
    assert multiplying_prefix_check(None, name) is not None


@pytest.mark.parametrize("name", PASSES)
def test_the_check_passes_the_right_names(name):
    assert multiplying_prefix_check(None, name) is None


def test_the_halogen_chain_writer_records_a_substituted_group():
    from rdkit import Chem
    from orthonym.assembly.prefix_derivation import derivation_of
    from orthonym.assembly.substituent_naming import name_substituent_fragment
    mol = Chem.MolFromSmiles("CC(=O)OCC(F)(F)F")
    alkyl = [4, 5, 6, 7, 8]                                # the 2,2,2-trifluoroethyl group, attached at atom 4
    name = name_substituent_fragment(mol, alkyl, 4, [0, 1, 2, 3])
    assert name == "2,2,2-trifluoroethyl" and derivation_of(name).substituted


@pytest.mark.opsin_gate
def test_a_multiplied_acyl_peroxy_group_ships_no_pin():
    """'1,2-di(acetylperoxy)ethane' names a peroxy ester on the wrong parent; the lane keeps it below the PIN (lead)."""
    from orthonym.cli import _tiered_namer
    row = _tiered_namer("pin", "pin").name_tiered("CC(=O)OOCCOOC(C)=O")
    assert row["tier"] != "pin_verified", row
