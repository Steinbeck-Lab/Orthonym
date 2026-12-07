"""PIN class program, the rest (lane PINC): names that are valid and read back but are no PIN, so the PIN tier
declines them and the best-effort tier keeps them read back (``assert_declined_at_default``); each row has the
controls of the same class that stay PINs.

* Added hydrogen at a ring nitrogen: "'Added indicated hydrogen'" (the Blue Book), "used to introduce a
  free valence, a radical or an ionic center, or a principal characteristic group into a fully unsaturated ... fused
  polycyclic system in the absence of, or lack of, sufficient hydrogen atoms ... or on equivalent heteroatoms such as
  -N=": '1-(3,4-dihydroquinolin-1(2H)-yl)ethan-1-one (PIN)' (the plan's rows are and),
  not '1-(1,2,3,4-tetrahydroquinolin-1-yl)ethan-1-one'. 'hydro' covers the other positions.
* Chalcone: under KETONES, Retained names, "The name 'chalcone' is the only retained name as a
  preferred IUPAC name and is limited to ring substitution only by characteristic groups lower than 'ketone'",
  "2',4'-dihydroxy-3,3'-dimethoxychalcone (PIN)"; '4-[(1E)-3-(2,4-dihydroxyphenyl)-3-oxoprop-1-en-1-yl]
  benzamide (PIN) (not 2',4'-dihydroxychalcone-4-carboxamide)'.
* Parent chain of two amide chains:, '3-[5-(3-amino-2-methyl-3-oxopropyl)-2-methylphenyl]-N-methyl
  propanamide (PIN) [not 2-methyl-3-{4-methyl-3-[3-(methylamino)-3-oxopropyl]phenyl}propanamide; the locant set
  'N,3' in the PIN is lower than '2,3']'; '(b) has the greater number of skeletal atoms'.
* Diacyl chalcogen chain:, '1-[(acetylperoxy)sulfanyl]ethan-1-one (PIN) {not 1-[(acetylsulfanyl)
  peroxy]ethan-1-one; the PIN has the lower alphanumerical order}'; with two chains of different length the
  longer one is the parent, '1-[(acetylsulfanyl)peroxy]propan-1-one (PIN)'.
* Halides and pseudohalides of noncarbon oxoacids:, '(CH3)2N-P(O)(NCO)Cl N,N-dimethylphosphor
  amidisocyanatidic chloride (PIN)'; an organoantimony acid halide keeps the functional class PIN
  ('diphenylstibinous isocyanate (PIN)') over the lone example (user
  decision 2026-11-01);
  'diphenylstibinous isocyanate (PIN)'.
* Arsinate and stibinate esters: and its examples are those of the phosphates, phosphonates and
  related compounds of phosphorus; no rule sentence or example covers an arsenic or antimony acid, so the descriptor
  form 'methyl (S)-[methyl(phenyl)arsinate]' is no verified PIN (the placement of the descriptor in the phosphonate
  diesters, 'ethyl methyl (R)-(methylphosphonate)', is ASSUMED from the phosphinate example, which the book prints).
* Amine oxides:, "amine and imine oxides are named by method (1) and all other amino groups, if present,
  are named as substituent groups by using the prefix 'amino'", '3,5-bis(dimethylamino)-N,N-dimethylpentan-1-amine N-oxide
  (PIN)', '2-(3-carbamoyl-5-carboxyphenyl)ethan-1-amine N-oxide (PIN)'.
* '-dithioperoxol':, Table 6.1, 'ethanedithioperoxol (PIN)',
  'benzene-1,4-bis(dithioperoxolate) (PIN)'; 'bis(disulfanyl) ... (not
  didisulfanyl)'; the prefix 'disulfanyl' of a group that is not the principal one, '3,4-bis(disulfanyl)benzamide (PIN)'
  .
"""
import pytest

from tests.support.pin_tiers import assert_declined_at_default, assert_pin_at_both_tiers

pytestmark = pytest.mark.opsin_gate

DECLINED_ROWS = [
    "NC(=O)CCc1ccc(/C=C/C(=O)NC)cc1",          # the N-methylamide chain has the multiple bond
    # built as the PIN, tests/unit/rules/test_acid_halide_pseudohalide_infix.py
    #
    "CO[As@](C)(=O)c1ccccc1",
    #
    "CN(C)CCC(CC[N+](C)(C)[O-])N(C)C",
    "CN(C)CCCCC[N+](C)(C)[O-]",
    "NC(=O)c1cc(CC[NH2+][O-])cc(C(=O)O)c1",
]
# '3,4-dihydroquinoline-1(2H)-carboxylic acid' is built as the PIN: tests/unit/rules/test_ring_nitrogen_suffix.py
# The -SSH rows are built as PINs: tests/unit/rules/test_ring_dithioperoxol.py

# The ring-nitrogen prefixes of are built since lane PINREST: the retained 'hydro' stem is not used for
# a free valence on the nitrogen of a hydroquinoline, hydroisoquinoline or hydroquinoxaline, and the fusion-name
# builder writes the added hydrogen. The first row is the book's own PIN (under); the others are the
# same rule on the isomer, the homologue and the diaza analogue, each read back by an independent OPSIN call.
ADDED_HYDROGEN_PINS = [
    ("CC(=O)N1CCCc2ccccc21", "1-(3,4-dihydroquinolin-1(2H)-yl)ethan-1-one"),
    ("CCC(=O)N1CCCc2ccccc21", "1-(3,4-dihydroquinolin-1(2H)-yl)propan-1-one"),
    ("CC(=O)N1CCc2ccccc2C1", "1-(3,4-dihydroisoquinolin-2(1H)-yl)ethan-1-one"),
    ("CC(=O)N1CCNc2ccccc21", "1-(3,4-dihydroquinoxalin-1(2H)-yl)ethan-1-one"),
]

CONTROL_ROWS = [
    ("CN1CCCc2ccccc21", "1-methyl-1,2,3,4-tetrahydroquinoline"),            # the nitrogen is a prefix site: no added hydrogen
    ("NC1CCCc2ccccc21", "1,2,3,4-tetrahydronaphthalen-1-amine"),            # a carbon site
    ("O=C(/C=C/c1ccccc1)c1ccccc1", "chalcone"),                              #
    ("O=C(/C=C\\c1ccccc1)c1ccccc1", "(2Z)-1,3-diphenylprop-2-en-1-one"),     # chalcone is the (E) isomer only
    ("COc1cccc(/C=C/C(=O)c2ccc(O)c(OC)c2O)c1", "2',4'-dihydroxy-3,3'-dimethoxychalcone"),   # (PIN)
    ("NC(=O)CCCc1ccccc1CCC(=O)N(C)C", "4-{2-[3-(dimethylamino)-3-oxopropyl]phenyl}butanamide"),   # the longer chain
    ("CC(=O)OOSC(C)=O", "1-[(acetylperoxy)sulfanyl]ethan-1-one"),            #
    ("CN(C)P(=O)(Cl)Cl", "N,N-dimethylphosphoramidic dichloride"),
    ("C[Sb](C)N=C=O", "dimethylstibinous isocyanate"),                      #
    ("ClP(c1ccccc1)c1ccccc1", "diphenylphosphinous chloride"),               #
    # over the lone example (user decision 2026-11-01)
    ("C=[CH][Sb]([Br])[CH]=C", "diethenylstibinous bromide"),
    ("Cl[Sb](c1ccccc1)c1ccccc1", "diphenylstibinous chloride"),
    ("C[N+](C)(C)[O-]", "N,N-dimethylmethanamine N-oxide"),                  #
    ("CCSS", "ethanedithioperoxol"),                                         #
    ("SSCC(=O)O", "disulfanylacetic acid"),                                  # the acid is senior: the prefix stands
    ("OCCSS", "2-disulfanylethan-1-ol"),
]


@pytest.mark.parametrize("smiles", DECLINED_ROWS)
def test_declined_at_the_pin_tier_and_kept_below(smiles):
    assert_declined_at_default(smiles)


# the producer builds these on the senior chain, that of the N-methylamide, and the check reads which amide the name
# is built on: the PIN ships ('3-[5-(3-amino-2-methyl-3-oxopropyl)-2-methylphenyl]-N-methylpropanamide (PIN)')
SENIOR_AMIDE_CHAIN_PINS = [
    ("CNC(=O)CCc1cc(CC(C)C(N)=O)ccc1C", "3-[5-(3-amino-2-methyl-3-oxopropyl)-2-methylphenyl]-N-methylpropanamide"),
    ("CNC(=O)CCc1ccccc1CC(C)C(N)=O", "3-[2-(3-amino-2-methyl-3-oxopropyl)phenyl]-N-methylpropanamide"),
    # the N-methylamide chain is the longer one
    ("NC(=O)CCc1ccccc1CCCC(=O)NC", "4-[2-(3-amino-3-oxopropyl)phenyl]-N-methylbutanamide"),
    # equal chains, the N-methylamide has more prefixes
    ("NC(=O)CCc1ccc(CCC(=O)NC)cc1", "3-[4-(3-amino-3-oxopropyl)phenyl]-N-methylpropanamide"),
]


@pytest.mark.parametrize("smiles,pin", SENIOR_AMIDE_CHAIN_PINS)
def test_the_senior_amide_chain_name_is_the_pin(smiles, pin):
    assert_pin_at_both_tiers(smiles, pin)


@pytest.mark.parametrize("smiles,pin", ADDED_HYDROGEN_PINS)
def test_added_hydrogen_at_the_ring_nitrogen_is_the_pin(smiles, pin):
    assert_pin_at_both_tiers(smiles, pin)


@pytest.mark.parametrize("smiles,pin", CONTROL_ROWS)
def test_the_class_controls_stay_pins(smiles, pin):
    assert_pin_at_both_tiers(smiles, pin)


@pytest.mark.parametrize("smiles,pin", [
    # no name 'acenaphthene' stands in the Blue Book ('acenaphthylene (PIN)'); the hydro compound is named with
    # 'hydro' prefixes, as the substituted compounds already were
    ("C1Cc2cccc3cccc1c23", "1,2-dihydroacenaphthylene"),
    ("Clc1ccc2CCc3cccc1c23", "5-chloro-1,2-dihydroacenaphthylene"),
])
def test_acenaphthene_is_named_by_hydro_prefixes(smiles, pin):
    assert_pin_at_both_tiers(smiles, pin)
