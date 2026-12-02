"""PIN class program, Task 12: functional-replacement acid suffixes and retained acid stems
(IMIDIC_SUFFIX, THIOACID, ACETO_STEM).

(A) Hyphens in a substituted fused-ring prefix. (the Blue Book) "Hyphens
    are used in substitutive names:" (a) to separate locants from words, (b) after a
    closing mark followed by a locant, (c) between locants and an opening mark, (d)
    between italic and Roman letters. No hyphen goes between a prefix and a stem that
    opens with a Roman letter or a bracket: '3,4-dihydro[1,3]dioxolo[...]',
    'N,N,N,1-tetramethylquinolin-1-ium-3-aminium (PIN)'.
    ``data/fused_heterocycles.py:get_substituted_fused_het_prefix``.
(B) Retained two-carbon stems. "The following names are preferred
    IUPAC names, with unlimited substitution ... CH3-CN acetonitrile (PIN) ethanenitrile"
    ; its one substitutable position is C-2, so its locants are omitted
    : '(3-bromophenyl)acetonitrile (PIN)',
    'hydrazinylacetonitrile (PIN)', 'cyclopropyl(fluoro)acetonitrile (PIN)'
    . "Only the following five names are preferred IUPAC
    names and can be substituted in the same way as corresponding amides" -- 'acetohydrazide
    (PIN)'; 'N-methylacetohydrazide (PIN) (not
    1-acetyl-1-methylhydrazine)'. Its chalcogen, imidic and hydrazonic analogues
    are named systematically: 'ethanimidohydrazide (PIN) (not
    acetimidohydrazide)'. ``assembly/handlers/_handler_shared.py:
    _assemble_fragments`` and ``rules/polyfunctional.py:name_polyfunctional``.
(C) Imidic and hydrazonic acids modified by S, Se, Te, and their esters.
    : 'CH3-CH2-C(=NH)-SH propanimidothioic acid (PIN)',
    'CH3-CH2-CH2-C(=NNH2)-SeH butanehydrazonoselenoic acid (PIN)',
    'N-hydroxycyclohexanecarboximidoselenoic acid (PIN)'
    ranks '-C(=NH)-SH carboximidothioic acid' and '-C(=NH)-SeH
    carboximidoselenoic acid' after the imidic acid. "names of
    esters are all derived from acids modified by functional replacement whose
    substitutive names are systematically formed": 'ethyl propanehydrazonate (PIN)'
    , 'methyl benzenecarboximidothioate (PIN)'.
    "Functional replacement of one of the -OH groups of carbonic acid by various atoms
    or groups is expressed by the following infixes: fluorido, -F; chlorido, -Cl; ...":
    'Cl-C(=NH)-OH carbonochloridimidic acid (PIN)'; infixes in alphabetical
    order, the 'o' of an infix elided before a vowel.
    ``perception/functional_groups.py`` (imidothioic_acid ... hydrazonotelluroic_acid;
    hydroximic_acid with an S/Se/Te acid), ``assembly/handlers/imidic_ester.py`` (the esters),
    ``rules/inorganic_acids.py:name_carbonic_frn_family``.
(D) Thioacids.: 'benzene-1,2-dicarbodithioic acid (PIN) (not
    tetrathiophthalic acid)'; 'HS-CS- dithiocarboxy (preferred prefix)'.
    : 'CH3-S-CO-CO-S-CH3 S,S-dimethyl ethanebis(thioate) (PIN)'
    ; 'thioic acid' takes 'bis'. "Names
    of acyl groups derived from carboxylic acids modified by functional replacement are
    all denoted by the ending 'oyl'", enclosed by "Parentheses are used
    to clarify a modification made by functional replacement prefixes": '4-(ethanethioyl)-
    benzoic acid (PIN)', '2-[amino(sulfanylidene)ethanethioyl]benzoic acid
    (PIN)'. The plan's '(thiocarboxy)formic acid' for O=C(O)C(O)=S is
    the name of H{S/O}C-COOH, the acid whose chalcogen position is undetermined (
    ); with the position known, "combinations of prefixes such as 'hydroxy- and
    sulfanylidene-' ... are used in acyclic compounds": 'HO-CS-COOH
    hydroxy(sulfanylidene)acetic acid (PIN)', which the engine names
    already (a protection row). ``rules/benzene.py``, ``assembly/handlers/
    chalcogen_ester.py``, ``assembly/substituent_naming.py:acid_name_to_acyl_prefix``.
"""
import pytest

from tests.support.pin_tiers import (
    assert_not_pin_labelled,
    assert_pin_at_both_tiers,
)

pytestmark = pytest.mark.opsin_gate

HYPHEN_ROWS = [
    ("CC1=CC=CN2C1=NC=C2CO", "(8-methylimidazo[1,2-a]pyridin-3-yl)methanol"),
    ("CC1=CC=CN2C1=NC=C2CC(=O)O", "(8-methylimidazo[1,2-a]pyridin-3-yl)acetic acid"),
    ("CC1=CC=CN2C1=NC=C2CCC#N", "3-(8-methylimidazo[1,2-a]pyridin-3-yl)propanenitrile"),
    ("FC(F)(F)C1=CC=CN2C1=NC=C2CO",
     "[8-(trifluoromethyl)imidazo[1,2-a]pyridin-3-yl]methanol"),
    ("Cc1cc2ccsc2nc1CO", "(5-methylthieno[2,3-b]pyridin-6-yl)methanol"),
]
HYPHEN_NOT_PIN_ROWS = [
    ("CC1=CC=CN2C1=NC=C2CO", "(8-methyl-imidazo[1,2-a]pyridin-3-yl)methanol"),
    ("Cc1cc2ccsc2nc1CO", "(5-methyl-thieno[2,3-b]pyridin-6-yl)methanol"),
]


@pytest.mark.parametrize("smiles,pin", HYPHEN_ROWS)
def test_fused_ring_prefix_hyphen_pin(smiles, pin):
    assert_pin_at_both_tiers(smiles, pin)


@pytest.mark.parametrize("smiles,non_pin", HYPHEN_NOT_PIN_ROWS)
def test_fused_ring_prefix_hyphen_not_pin(smiles, non_pin):
    assert_not_pin_labelled(smiles, non_pin)


def test_fused_ring_prefix_keeps_the_locant_hyphen():
    # a stem that opens with a locant keeps its hyphen
    from tests.support.pin_tiers import name_default
    d = name_default("Cc1ccc2[nH]ccc2c1CCO")
    assert "(5-methyl-1H-indol-4-yl)" in (d.get("name") or ""), d


ACETO_ROWS = [
    ("CC(=O)N(C)N", "N-methylacetohydrazide"),                                 #
    ("CC(=O)NNC", "N'-methylacetohydrazide"),
    ("NNC(=O)Cc1ccccc1", "2-phenylacetohydrazide"),
    ("NNC(=O)CCl", "2-chloroacetohydrazide"),
    ("CCCCC[C@@H]1[C@H](CC[C@@H]1O)CC(=O)NN",
     "2-[(1R,2R,3S)-3-hydroxy-2-pentylcyclopentyl]acetohydrazide"),           # milestone1500
    ("N#CCc1cccc(Br)c1", "(3-bromophenyl)acetonitrile"),                       #
    ("N#CCNN", "hydrazinylacetonitrile"),                                      #
    ("N#CC(F)C1CC1", "cyclopropyl(fluoro)acetonitrile"),                       #
    ("CC1=CC=CN2C1=NC=C2CC#N", "(8-methylimidazo[1,2-a]pyridin-3-yl)acetonitrile"),
    ("N#CCc1ccccc1", "phenylacetonitrile"),
    ("N#CCN1CCOCC1", "(morpholin-4-yl)acetonitrile"),
    ("N#CC(F)(F)c1ccccc1", "difluoro(phenyl)acetonitrile"),
]
ACETO_NOT_PIN_ROWS = [
    ("CC(=O)N(C)N", "N-methylethanehydrazide"),
    ("N#CCc1cccc(Br)c1", "(3-bromophenyl)ethanenitrile"),
    ("N#CCNN", "hydrazinylethanenitrile"),
    ("CC1=CC=CN2C1=NC=C2CC#N", "(8-methyl-imidazo[1,2-a]pyridin-3-yl)ethanenitrile"),
]
# the boundary: the retained stems that stay, and the analogues that are systematic
ACETO_CONTROL_ROWS = [
    ("CC#N", "acetonitrile"),
    ("CC(=O)NN", "acetohydrazide"),
    ("CC(=S)NN", "ethanethiohydrazide"),
    ("CC(=N)NN", "ethanimidohydrazide"),                                      #
    ("NC(=O)Cc1ccccc1", "2-phenylacetamide"),
    ("OC(=O)Cc1ccccc1", "phenylacetic acid"),
    ("N#CCC#N", "propanedinitrile"),
]


@pytest.mark.parametrize("smiles,pin", ACETO_ROWS + ACETO_CONTROL_ROWS)
def test_retained_two_carbon_stem_pin(smiles, pin):
    assert_pin_at_both_tiers(smiles, pin)


@pytest.mark.parametrize("smiles,non_pin", ACETO_NOT_PIN_ROWS)
def test_retained_two_carbon_stem_not_pin(smiles, non_pin):
    assert_not_pin_labelled(smiles, non_pin)


IMIDIC_ROWS = [
    ("CCC(=N)S", "propanimidothioic acid"),                                   #
    ("CCCC([SeH])=NN", "butanehydrazonoselenoic acid"),                       #
    ("ON=C([SeH])C1CCCCC1", "N-hydroxycyclohexanecarboximidoselenoic acid"),  #
    ("N=C(O)Cl", "carbonochloridimidic acid"),                                #
    ("CCOC(CC)=NN", "ethyl propanehydrazonate"),                              #
    ("CSC(=N)c1ccccc1", "methyl benzenecarboximidothioate"),                  #
    ("N=C(S)C1CCCCC1", "cyclohexanecarboximidothioic acid"),
    ("SC(=N)c1ccccc1", "benzenecarboximidothioic acid"),
    ("SC(=N)c1ccc(Cl)cc1", "4-chlorobenzene-1-carboximidothioic acid"),
    ("ON=C(S)C", "N-hydroxyethanimidothioic acid"),
    ("N=C(O)Br", "carbonobromidimidic acid"),
    ("N=C(S)Cl", "carbonochloridimidothioic acid"),
    ("CSC(=N)C", "methyl ethanimidothioate"),
    ("CCOC(C)=NN", "ethyl ethanehydrazonate"),
    ("CCSC(=N)c1ccc(Cl)cc1", "ethyl 4-chlorobenzene-1-carboximidothioate"),
    ("CSC(=N)C1CCCCC1", "methyl cyclohexanecarboximidothioate"),
    ("CSC(=N)Cc1ccccc1", "methyl 2-phenylethanimidothioate"),
    # demoted at a chain end: the simple prefix pair
    ("N=C(S)CCC(=O)O", "4-imino-4-sulfanylbutanoic acid"),
    ("NN=C(S)CCC(=O)O", "4-hydrazinylidene-4-sulfanylbutanoic acid"),
    ("CSC(=N)CCC(=O)O", "4-imino-4-(methylsulfanyl)butanoic acid"),
]
IMIDIC_NOT_PIN_ROWS = [
    ("CCC(=N)S", "1-iminopropane-1-thiol"),
    ("CCCC([SeH])=NN", "1-hydrazinylidenebutane-1-selenol"),
    ("ON=C([SeH])C1CCCCC1", "cyclohexyl(hydroxyimino)methaneselenol"),
    ("N=C(O)Cl", "1-chloromethanimidic acid"),
    ("CCOC(CC)=NN", "(1-ethoxypropylidene)hydrazine"),
    ("CSC(=N)c1ccccc1", "1-(methylsulfanyl)-1-phenylmethanimine"),
    # ranks the carbothioic O-acid above the carboximidothioic acid, and the
    # esters follow their acids: the thionoester is the parent, 'O-methyl (ethylsulfanyl)
    # (imino)ethanethioate (PIN)'; perception has no group for it, so the imidothioate is not named
    ("CCSC(=N)C(=S)OC", "ethyl 2-methoxy-2-sulfanylideneethanimidothioate"),
]
# the boundary: the classes around these that keep their names
IMIDIC_CONTROL_ROWS = [
    ("CC(=N)O", "ethanimidic acid"),
    ("CC(=S)O", "ethanethioic O-acid"),
    ("ON=C(O)C", "N-hydroxyethanimidic acid"),
    ("NC(=N)S", "carbamimidothioic acid"),                                    #
    ("N=C(O)S", "carbonimidothioic acid"),                                    #
    ("ClC(=O)O", "carbonochloridic acid"),
    ("CCOC(C)=N", "ethyl ethanimidate"),
    ("N=C(O)CCC(=O)O", "4-hydroxy-4-iminobutanoic acid"),
]


@pytest.mark.parametrize("smiles,pin", IMIDIC_ROWS + IMIDIC_CONTROL_ROWS)
def test_chalcogen_imidic_acid_pin(smiles, pin):
    assert_pin_at_both_tiers(smiles, pin)


@pytest.mark.parametrize("smiles,non_pin", IMIDIC_NOT_PIN_ROWS)
def test_chalcogen_imidic_acid_not_pin(smiles, non_pin):
    assert_not_pin_labelled(smiles, non_pin)


# 'N-hydroxycyclohexanecarboximidoselenoic acid (PIN)': with an acyl group that
# has a prefix of its own the 'N-hydroxy' is cited among the prefixes. That is built now:
# ``tests/unit/rules/test_pin_hydroximic_acids.py`` (the indole row, which this file used to pin as
# declined at the default tier, is its ``test_the_indole_row_is_the_pin_not_a_thiol``).


THIOACID_ROWS = [
    ("S=C(S)c1ccccc1C(=S)S", "benzene-1,2-dicarbodithioic acid"),             #
    ("O=C(O)C(O)=S", "hydroxy(sulfanylidene)acetic acid"),                    #
    ("CSC(=O)C(=O)SC", "S,S-dimethyl ethanebis(thioate)"),                    #
    ("NC(=S)C(=S)c1ccccc1C(=O)O", "2-[amino(sulfanylidene)ethanethioyl]benzoic acid"),
    ("CC(=S)c1ccc(C(=O)O)cc1", "4-(ethanethioyl)benzoic acid"),               #
    ("S=C(S)c1ccccc1", "benzenecarbodithioic acid"),
    ("S=C(S)c1ccc(Cl)cc1", "4-chlorobenzene-1-carbodithioic acid"),
    ("S=C(S)c1ccc(C(=O)O)cc1", "4-(dithiocarboxy)benzoic acid"),
    ("CSC(=O)CC(=O)SC", "S,S-dimethyl propanebis(thioate)"),
    ("C[Se]C(=O)C(=O)[Se]C", "Se,Se-dimethyl ethanebis(selenoate)"),
    ("CCC(=S)c1ccc(C(=O)O)cc1", "4-(propanethioyl)benzoic acid"),
]
THIOACID_NOT_PIN_ROWS = [
    ("S=C(S)c1ccccc1C(=S)S", "1,2-di[sulfanyl(sulfanylidene)methyl]benzene"),
    ("O=C(O)C(O)=S", "(thiocarboxy)formic acid"),
    ("CSC(=O)C(=O)SC", "S-methyl (methylsulfanyl)(oxo)ethanethioate"),
    ("NC(=S)C(=S)c1ccccc1C(=O)O", "2-(2-amino-1,2-disulfanylideneethyl)benzoic acid"),
]
THIOACID_CONTROL_ROWS = [
    ("O=C(S)c1ccccc1", "benzenecarbothioic S-acid"),
    ("S=C(S)C1CCCCC1", "cyclohexanecarbodithioic acid"),
    ("CSC(=O)C", "S-methyl ethanethioate"),
    ("CC(=S)c1ccccc1", "1-phenylethane-1-thione"),
    ("CC(=O)c1ccc(C(=O)O)cc1", "4-acetylbenzoic acid"),
]


@pytest.mark.parametrize("smiles,pin", THIOACID_ROWS + THIOACID_CONTROL_ROWS)
def test_thioacid_pin(smiles, pin):
    assert_pin_at_both_tiers(smiles, pin)


@pytest.mark.parametrize("smiles,non_pin", THIOACID_NOT_PIN_ROWS)
def test_thioacid_not_pin(smiles, non_pin):
    assert_not_pin_labelled(smiles, non_pin)
