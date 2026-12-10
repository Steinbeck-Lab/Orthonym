"""A lone stereodescriptor on a name unit that cites no numeric locant is written bare ('(E)-', '(S)-'); a unit that
cites numeric locants keeps the locanted form ('(1E)-', '(1R)-').

Book (the Blue Book):
- (heading "NAMING OF STEREOISOMERS"): stereodescriptors "are preceded by a numerical or letter locant to
  describe the position of the stereogenic unit when such locants are present".
- (heading "Descriptors 'E' and 'Z' to denote double bonds linked to heteroatoms"): "No locant is required
  before the stereodescriptor when none is present in a name"; '(Z)-diphenyldiazene (PIN)',
  '(Z)-N-hydroxy(4-chlorophenyl)(phenyl)methanimine (PIN)'.
-: "When no locant is required in the name of the chiral compound, no locant is necessary before the
  stereodescriptor"; '[(R)-germyl(methoxy)(methylsulfanyl)methyl]silane (PIN) (the locant '1' is related to the
  digraph; it is not required in the name)'.
- kept locanted: '[(1R)-1-chloropropyl]benzene (PIN)', '(1E)-1-[...]-N-[...]methanimine (PIN)';
  "Chain locants are used when double bonds are 'exo' to the chain".
USER decision 2026-12-09 ("bare if no numbers"): the rule above, for the parent and for one enclosed prefix; a unit
with numeric locants keeps the locanted form; an exocyclic double bond on a chain keeps its chain locant; ring parents
and blocks of several descriptors are out of scope.
"""
import pytest

from orthonym.rules.descriptor_locant import (
    descriptor_block,
    lone_descriptor,
    own_level,
    unit_cites_numeric_locant,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("unit, cites", [
    ("phenyldiazenyl", False),
    ("(4-nitrophenyl)diazenyl", False),
    ("[4-(1H-1,3-benzimidazol-2-yl)phenyl]diazenyl", False),
    ("tert-butyldiazenyl", False),
    ("hydroxy[(2S)-piperidin-2-yl]methyl", False),
    ("[(1S)-cyclohex-2-en-1-yl](hydroxy)methyl", False),
    ("{[(2-chlorobenzamido)acetyl]hydrazinylidene}methyl", False),
    ("N-butylethanimine", False),
    ("N,N-dimethyl-N'-pentylethanimidamide", False),
    ("N-(2,2,2-trifluoroethyl)ethanimine", False),     # the numbers of an enclosed substituent
    ("1-chloropropyl", True),
    ("prop-1-en-1-yl", True),
    ("2-phenylethen-1-yl", True),
    ("N-hydroxypropan-1-imine", True),
    ("2-chloro-N-methylethanimine", True),
    ("N-methylbut-2-enimidic acid", True),
])
def test_a_unit_cites_a_numeric_locant_only_at_its_own_level(unit, cites):
    assert unit_cites_numeric_locant(unit) is cites


def test_the_own_level_drops_every_enclosed_part_at_any_depth():
    assert own_level("{(1S)-[(1S)-cyclohex-2-en-1-yl](hydroxy)methyl}") == ""
    assert own_level("[(1S)-cyclohex-2-en-1-yl](hydroxy)methyl") == "methyl"
    assert own_level("4-{[4-(1H-indol-3-yl)phenyl]diazenyl}aniline") == "4-aniline"


@pytest.mark.parametrize("unit, cites", [
    ("phenyl(1-15N)diazenyl", True),                    # the locant of an isotopic descriptor of the unit itself
    ("N-methyl(2-13C)ethanimidic acid", True),
    ("N'-methyl(2,2,2-2H3)ethanimidamide", True),
    ("phenyl(15N2)diazenyl", False),                    # a mass number and a count are not locants
    ("N-(13C)methylethanimidic acid", False),
    ("[4-(1-13C)ethylphenyl]diazenyl", False),          # inside an enclosed substituent: not the unit's
])
def test_the_locants_of_an_isotopic_descriptor_of_the_unit_are_its_locants(unit, cites):
    assert unit_cites_numeric_locant(unit) is cites


def test_a_bonding_number_is_not_a_locant():
    assert not unit_cites_numeric_locant("tetrafluoro-λ5-phosphanyl")
    assert unit_cites_numeric_locant("1λ6-thiolan-3-yl")


@pytest.mark.parametrize("locant, code, unit, block", [
    # bare: locant 1 on a unit without numeric locants
    (1, "E", "phenyldiazenyl", "(E)-"),
    (1, "Z", "N-methylethanimidic acid", "(Z)-"),
    (1, "S", "hydroxy[(2S)-piperidin-2-yl]methyl", "(S)-"),
    # kept: the unit cites numeric locants
    (1, "E", "2-phenylethen-1-yl", "(1E)-"),
    (1, "R", "1-chloropropyl", "(1R)-"),
    (1, "E", "N-hydroxypropan-1-imine", "(1E)-"),
    # kept: another locant on a number-free unit (the controls of the decision)
    (2, "E", "(piperidin-3-ylidene)acetate", "(2E)-"),       # exo double bond on a chain
    (2, "E", "(butan-2-ylidene)hydrazinyl", "(2E)-"),
    ("8a", "R", "octahydroindolizine", "(8aR)-"),            # a ring parent
])
def test_a_lone_descriptor_is_bare_at_locant_one_on_a_number_free_unit(locant, code, unit, block):
    assert lone_descriptor(locant, code, unit) == block


@pytest.mark.parametrize("word, misplaced", [
    ("(S)-6-hydroxy-5,6,7,8-tetrahydronaphthalen-2-yl", True),      # the unit cites numbers: its locant is required
    ("(R,S)-hydroxy(phenyl)methyl", True),                            # several descriptors without locants
    ("{(S)-hydroxy[(2S)-piperidin-2-yl]methyl}", False),             # a number-free unit: bare by the rule
    ("2-[(S)-hydroxy{(2R,3R)-2-methyloxiran-2-yl}methyl]-3-oxononyl", False),
    ("[(1R)-1-chloropropyl]", False),
])
def test_a_bare_descriptor_is_misplaced_only_on_a_unit_that_cites_numbers(word, misplaced):
    """The guard of ``decomposition.fragment_assembly._alcohol_structural_group`` reads the same rule: it declines
    an alcohol group word whose bare descriptor stands on a unit that needs its locant, not one that is bare by
    the Blue Book."""
    from orthonym.rules.descriptor_locant import misplaced_bare_descriptor
    assert misplaced_bare_descriptor(word) is misplaced


def test_a_block_of_several_descriptors_keeps_its_locants():
    assert descriptor_block([(1, "S"), (2, "R")], "hydroxymethyl") == "(1S,2R)-"
    assert descriptor_block([], "methyl") == ""
    assert descriptor_block([(1, "S")], "hydroxy(phenyl)methyl") == "(S)-"


# ---------------------------------------------------------------------------------------------------------------
# The writers, end to end: every row is read back to the molecule's full key by OPSIN and is pin_verified at the
# pin and the best-effort tier (``assert_pin_at_both_tiers``).
# ---------------------------------------------------------------------------------------------------------------

BARE = [
    # an organyl diazenyl prefix (``substituent_naming._diazenyl_prefix``)
    ("Nc1ccc(cc1)/N=N/c1ccc(cc1)[N+](=O)[O-]", "4-[(E)-(4-nitrophenyl)diazenyl]aniline"),
    ("c1ccc2[nH]c(-c3ccc(/N=N/c4ccc(-c5nc6ccccc6[nH]5)cc4)cc3)nc2c1",
     "2-(4-{(E)-[4-(1H-1,3-benzimidazol-2-yl)phenyl]diazenyl}phenyl)-1H-1,3-benzimidazole"),
    ("CC(C)(C)/N=N/c1ccccc1C#N", "2-[(E)-tert-butyldiazenyl]benzonitrile"),
    # a one-carbon chain prefix with an exocyclic C=N (``terminal_fragment._terminal_fragment_name_impl``)
    ("C1=CC=C(C(=C1)/C=N/NC(=O)CNC(=O)C2=CC=CC=C2Cl)OC(=O)C3=CC=C(C=C3)Cl",
     "2-[(E)-{[(2-chlorobenzamido)acetyl]hydrazinylidene}methyl]phenyl 4-chlorobenzoate"),
    ("C1CCC(C1)NC(=O)COC2=CC=C(C=C2)/C(=N/O)/C3=CC=CC=C3",
     "N-cyclopentyl-2-{4-[(E)-(hydroxyimino)(phenyl)methyl]phenoxy}acetamide"),
    # the 'methylidene' part of an imino group (``terminal_fragment._ylidene_part_name``)
    ("CN(C)c1ccc(/C=N/c2ccc(OCCCCCCCCCCC(=O)O)cc2)cc1",
     "11-[4-({(E)-[4-(dimethylamino)phenyl]methylidene}amino)phenoxy]undecanoic acid"),
    ("CC(C)(C)C(=O)OCN1C(=O)C2=C(C=CN2)N=C1/N=C/N(C)C",
     "(2-{[(E)-(dimethylamino)methylidene]amino}-4-oxo-4,5-dihydro-3H-pyrrolo[3,2-d]pyrimidin-3-yl)methyl"
     " 2,2-dimethylpropanoate"),
    # one R/S centre of a one-carbon prefix (``substituent_naming._add_substituent_stereo_text``),
    # cf. '3-[(S)-(cyclopenta-1,4-dien-1-yl)(hydroxy)methyl]...' (PIN) (the Blue Book)
    ("C1CCN[C@@H](C1)[C@H](C2=CC(=C(C=C2)O)O)O", "4-{(S)-hydroxy[(2S)-piperidin-2-yl]methyl}benzene-1,2-diol"),
    ("C1C[C@@H](CC=C1)[C@H](N)P(=O)(O)O", "{(R)-amino[(1S)-cyclohex-3-en-1-yl]methyl}phosphonic acid"),
    ("C=C[C@H]1CN2CC[C@H]1C[C@H]2[C@H](O)c1ccnc2ccc(O)cc12",
     "4-{(R)-[(2S,4S,5R)-5-ethenyl-1-azabicyclo[2.2.2]octan-2-yl](hydroxy)methyl}quinolin-6-ol"),
    # inside the alcohol of an ester: the alcohol group word is offered with its bare descriptor
    # (``decomposition.fragment_assembly._has_unlocanted_cip_descriptor``)
    ("C=C(C(=O)[C@H](COC(C)=O)[C@H](O)[C@@]1(C)O[C@@H]1[C@@H](C)/C=C\\C)[C@@H](O)CC(=O)CC",
     "(2R,5S)-5-hydroxy-2-[(S)-hydroxy{(2R,3R)-2-methyl-3-[(2S,3Z)-pent-3-en-2-yl]oxiran-2-yl}methyl]-4-methylidene-"
     "3,7-dioxononyl acetate"),
    # the one-carbon alcohol of an ester word (``polyfunctional.name_polyfunctional``)
    ("COc1ccc([C@@H](OC(C)=O)c2ccccc2)c(CO)c1", "(S)-[2-(hydroxymethyl)-4-methoxyphenyl](phenyl)methyl acetate"),
]


@pytest.mark.parametrize("smiles, attach, prefix", [
    ("CC/N=N/c1ccccc1", 2, "(E)-phenyldiazenyl"),
    ("CC/N=N\\c1ccccc1", 2, "(Z)-phenyldiazenyl"),
    ("OCC/N=N/C", 3, "(E)-methyldiazenyl"),
])
def test_the_terminal_fragment_diazenyl_group_cites_its_geometry_bare(smiles, attach, prefix):
    """``terminal_fragment._book_group_fragment`` writes the organyl diazenyl group as
    ``substituent_naming._diazenyl_prefix`` does: 'diazenyl' cites no numeric locant."""
    from rdkit import Chem
    from orthonym.rules.terminal_fragment import terminal_fragment_name
    mol = Chem.MolFromSmiles(smiles)
    frag = set(range(attach, mol.GetNumAtoms()))
    assert terminal_fragment_name(mol, frag, attach).name == prefix


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, pin", BARE)
def test_a_lone_descriptor_on_a_number_free_unit_is_bare(smiles, pin, opsin_gate):
    from tests.support.pin_tiers import assert_pin_at_both_tiers
    assert_pin_at_both_tiers(smiles, pin)


#: the parent: the C=N of the principal characteristic group on a chain parent whose name cites no numeric locant
#: (``_handler_shared._generate_stereodescriptors`` offers the bare form; the general-acyclic and imine writers of the
#: complete name take it)
BARE_PARENT = [
    ("C/C=N/CCCC", "(E)-N-butylethanimine"),
    ("C/C=N\\C1=CC=CC=N1", "(Z)-N-(pyridin-2-yl)ethanimine"),
    ("C/C(O)=N/C", "(Z)-N-methylethanimidic acid"),
    ("CC(C)C/N=C(/C)\\O", "(Z)-N-(2-methylpropyl)ethanimidic acid"),
    ("C/C(=N/N)O", "(Z)-ethanehydrazonic acid"),
    # an amidine (``amidine_stereo.amidine_cn_descriptor``)
    ("CN(C)/C=N/C(C)(C)C", "(E)-N'-tert-butyl-N,N-dimethylmethanimidamide"),
    ("CCC(C)/N=C/N(C)C", "(E)-N'-(butan-2-yl)-N,N-dimethylmethanimidamide"),
    ("CCCCC/N=C(\\C)N(C)C", "(E)-N,N-dimethyl-N'-pentylethanimidamide"),
]


def _isomeric_read_back(name, smiles):
    """OPSIN's reading of ``name`` is the input as an isomeric SMILES (the full key cannot see the configuration of
    the C=N of an imidic or hydrazonic acid: its hydrogen is mobile)."""
    from tests.support.rt_assert import _canon, _independent_parse
    read = _independent_parse(name, smiles)
    return bool(read) and _canon(read) == _canon(smiles)


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, pin", BARE_PARENT)
def test_the_lone_descriptor_of_a_number_free_parent_is_bare(smiles, pin, opsin_gate):
    from tests.support.pin_tiers import assert_pin_at_both_tiers
    assert_pin_at_both_tiers(smiles, pin)
    assert _isomeric_read_back(pin, smiles), (smiles, pin)


#: controls: the locanted form stays where the unit cites numeric locants, where the descriptor has another locant
#: (an exocyclic double bond on a chain), on a ring parent and on the writers this rule does not reach
KEPT = [
    ("CC/C=N/O", "(1E)-N-hydroxypropan-1-imine"),
    ("ClC/C=N/C", "(1E)-2-chloro-N-methylethan-1-imine"),
    ("CCC/C=N/C", "(1E)-N-methylbutan-1-imine"),
    ("O/N=C(/S)CCc1ccccc1", "(1E)-N-hydroxy-3-phenylpropanimidothioic acid"),
    ("CC[C@@H](Cl)c1ccccc1", "[(1R)-1-chloropropyl]benzene"),                       #
    ("OC(=O)c1ccc(/C=C/c2ccccc2)cc1", "4-[(1E)-2-phenylethen-1-yl]benzoic acid"),     # a chain prefix with locants
    ("OC[C@H](O)c1ccccc1", "(1R)-1-phenylethane-1,2-diol"),
    ("CCOC(=O)/C=C/1\\CCCNC1", "ethyl (2E)-(piperidin-3-ylidene)acetate"),
    ("CC1=CC=CC=C1/C(=N\\OC)/C(=O)OC", "methyl (2E)-(methoxyimino)(2-methylphenyl)acetate"),
    ("C1CCN2CCC[C@@H]2C1", "(8aS)-octahydroindolizine"),
]

# a hydrazinyl prefix with an exo C=N: unjudged (the Blue Book bare vs "preceded by the locant
# indicating its point of attachment"); the name is kept as before, without a PIN claim in this file
UNJUDGED_KEPT_NAME = [
    ("CC/C(C)=N/Nc1nc(C)cc(O)n1", "2-[(2E)-(butan-2-ylidene)hydrazinyl]-6-methylpyrimidin-4-ol"),
]


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", UNJUDGED_KEPT_NAME)
def test_an_unjudged_unit_keeps_its_name(smiles, name, opsin_gate):
    from orthonym.cli import _tiered_namer
    assert _tiered_namer("pin", "best-effort").name_tiered(smiles)["name"] == name


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, pin", KEPT)
def test_the_locanted_form_stays_where_the_rule_does_not_apply(smiles, pin, opsin_gate):
    from tests.support.pin_tiers import assert_pin_at_both_tiers
    assert_pin_at_both_tiers(smiles, pin)


@pytest.mark.opsin_gate
def test_the_ester_of_the_senior_acid_is_no_longer_blocked_by_a_bare_descriptor(opsin_gate):
    """An ester of two acids takes the senior acid as the anion. Heading "Polyesters derived from multiple acids and
    multiple 'alcoholic' components" (the Blue Book): '1-{2-[2-(acetyloxy)-1-(formyloxy)ethyl]cyclohexyl}-2-
    (propanoyloxy)ethyl butanoate (PIN)'; '4-[(3-ethoxy-3-oxopropanoyl)oxy]phenyl methyl butanedioate (PIN)
    (not ethyl 4-[(4-methoxy-4-oxobutanoyl)oxy]phenyl propanedioate; butanedioic acid is preferred to propanedioic
    acid'. Heading "SENIORITY OF ACYCLIC CHAINS (THE PRINCIPAL CHAIN)": "(b) has the greater number
    of skeletal atoms", so 2-methylprop-2-enoic acid (a chain of three) is senior to acetic acid. Its alcohol
    group word '(S)-[...][...]methyl' is bare by the rule of this module; the guard of the alcohol group word used to
    decline every bare '(S)', so the acetate name '(2S)-3-{(1S)-[...][(2-methylprop-2-enoyl)oxy]methyl}-...-2-yl
    acetate' shipped instead (lane bdl, 2026-12-09: a PIN label the lead has to confirm; the pick had judged the
    acetate spelling with a bare descriptor). Read back to the full key by OPSIN (``assert_pin_at_both_tiers``)."""
    from tests.support.pin_tiers import assert_pin_at_both_tiers
    assert_pin_at_both_tiers(
        "C=C(C)C(=O)O[C@H](C1=C(C)C(=O)O[C@@H]1OC(C)=O)[C@@]1(C)C(C=O)=CCC[C@@H]1C",
        "(S)-[(2S)-2-(acetyloxy)-4-methyl-5-oxo-2,5-dihydrofuran-3-yl][(1R,6S)-2-formyl-1,6-dimethylcyclohex-2-en-1-yl]"
        "methyl 2-methylprop-2-enoate")


@pytest.mark.opsin_gate
def test_an_exocyclic_c_c_on_a_one_carbon_prefix_keeps_its_chain_locant(opsin_gate):
    """Control: a double bond 'exo' to a chain keeps the chain locant ("Chain locants are used when double bonds are
    'exo' to the chain", the Blue Book; USER decision 2026-12-09); the ring-ylidene methyl prefix is unchanged
    (a name below the PIN, tests/unit/rules/test_ring_ylidene_parent.py)."""
    from tests.support.pin_tiers import name_breadth
    smiles = "CC1=N/C(=C\\C2=CC=C(N2)C)/C=C1"
    b = name_breadth(smiles)
    assert b["name"] == "2-methyl-5-[(1Z)-(5-methyl-2H-pyrrol-2-ylidene)methyl]-1H-pyrrole", b


#: an isotopically modified compound is named on its skeleton and its descriptors are spliced in afterwards, so its
#: writers keep the locanted form ("if isotopic modification requires a locant to specify its position, then all
#: locants must be specified and none are omitted", the Blue Book): unchanged from before this rule
KEPT_LABELLED = [
    ("OC(=O)c1ccc(cc1)/[15N]=N/c1ccccc1", "4-[(1E)-phenyl(1-15N)diazenyl]benzoic acid"),
    ("[13CH3]/C(O)=N/C", "(1Z)-N-methyl(2-13C)ethanimidic acid"),
    ("[2H]C([2H])([2H])/C(N)=N/C", "(1Z)-N'-methyl(2,2,2-2H3)ethanimidamide"),
]


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, pin", KEPT_LABELLED)
def test_an_isotopically_modified_compound_keeps_the_locanted_descriptor(smiles, pin, opsin_gate):
    from tests.support.pin_tiers import assert_pin_at_both_tiers
    assert_pin_at_both_tiers(smiles, pin)


@pytest.mark.opsin_gate
@pytest.mark.parametrize("labelled_first", [True, False])
def test_a_labelled_twin_and_its_plain_twin_are_named_alike_in_either_order(labelled_first, opsin_gate):
    """Determinism: the skeleton of a labelled compound is the plain twin's SMILES, named inside the isotopic scope;
    one namer gives each twin its own form whichever is named first (the scope is part of every memo key)."""
    from orthonym import Orthonym
    from orthonym.cli import _emit_tier_flags
    namer = Orthonym(style="pin", **_emit_tier_flags("pin"))
    pairs = [("OC(=O)c1ccc(cc1)/[15N]=N/c1ccccc1", "4-[(1E)-phenyl(1-15N)diazenyl]benzoic acid",
              "OC(=O)c1ccc(cc1)/N=N/c1ccccc1", "4-[(E)-phenyldiazenyl]benzoic acid"),
             ("[13CH3]/C(O)=N/C", "(1Z)-N-methyl(2-13C)ethanimidic acid", "C/C(O)=N/C", "(Z)-N-methylethanimidic acid")]
    for lab, lab_name, plain, plain_name in pairs:
        order = [(lab, lab_name), (plain, plain_name)]
        for smiles, name in (order if labelled_first else order[::-1]):
            assert namer.name_tiered(smiles)["name"] == name, smiles
