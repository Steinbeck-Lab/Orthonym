"""The skeletal replacement ('a') reading of onium cations with branches, and the acid-parent 'a' name beside a cation.

"### SKELETAL REPLACEMENT ('a') NOMENCLATURE FOR CATIONS" (the Blue Book): "Method (1) gives preferred
IUPAC names" ('3,12-dimethyl-6,9-dioxa-3,12-dithiatetradecane-3,12-diium (PIN)'). What lies off the 'a' chain is a
prefix, a ring too ('4-cyclohexyl-8-methyl-4-oxo-3,5-dioxa-8-thia-4λ5-phosphatetradecan-8-ium iodide (PIN)'). The
reader used to require every atom of the cation to be a chain atom, so an acetamido, phenyl or carboxy branch hid the
chain and the substitutive name kept the PIN label. Beside a cation an amide nitrogen or an ester oxygen is no unit of the
chain (user ruling 2026-12-18), an amine nitrogen is one. The parent is chosen by "CHOICE OF A PARENT STRUCTURE" in
order: (a) the most cationic centres, then (c) the most senior ones (P > As > S); a centre off the chain is a prefix. Beside a
cation the acid or ester is a prefix and the cation the parent ('3-ethoxy-N,N,N-trimethyl-3-oxopropan-1-aminium bromide (PIN)'; '4-carboxy-1-methylpyridin-1-ium
chloride (PIN)'), so an 'a' name with the acid or ester as its parent is not the PIN.
"""
import pytest
from rdkit import Chem

from orthonym.validation.spelling import checks_skeletal_chain as sk

pytestmark = pytest.mark.unit

# the onium chain read through a branch off it; the substitutive name is no PIN
READ = [
    ("C[S+](C)CCOCCOCCOCCNC(=O)C", "(2-{2-[2-(2-acetamidoethoxy)ethoxy]ethoxy}ethyl)di(methyl)sulfanium"),
    ("C[S+](C)CCOCCOCCOCCNC(=O)C.[I-]", "(2-{2-[2-(2-acetamidoethoxy)ethoxy]ethoxy}ethyl)di(methyl)sulfanium iodide"),
    ("C[P+](C)(C)CCOCCOCCOCCNC(=O)C", "(2-{2-[2-(2-acetamidoethoxy)ethoxy]ethoxy}ethyl)tri(methyl)phosphanium"),
    ("C[S+](C)CCOCCOCCOCCc1ccccc1", "dimethyl(2-{2-[2-(2-phenylethoxy)ethoxy]ethoxy}ethyl)sulfanium"),
    ("C[S+](C)CCOCCOCCNCC", "(2-{2-[2-(ethylamino)ethoxy]ethoxy}ethyl)di(methyl)sulfanium"),
    ("C[S+](C)CCOCCOCCOCC(C)C(=O)O", "(2-{2-[2-(2-carboxypropoxy)ethoxy]ethoxy}ethyl)di(methyl)sulfanium"),
    ("c1ccc([P+](c2ccccc2)(c2ccccc2)CCOCCOCCOC)cc1", "{2-[2-(2-methoxyethoxy)ethoxy]ethyl}tri(phenyl)phosphanium"),
]

# read too: the chain holds a centre of the senior element; what lies off it is a prefix
READ_MORE = [
    "C[S+](C)CCOCC(COCC[S+](C)C)OCC[S+](C)C",       # three sulfonium centres, two on the chain
    "C[S+](C)CCOCC(C[S+](C)C)COCCOC",                # a sulfonium centre off the chain
    "C[P+](C)(C)CCOCCOCCOCC(C)C[S+](C)C",            # the phosphonium on the chain, the sulfonium off it
    "C[S+](C)CCOCCOCC[As](C)CC",                     # a neutral As unit ('arsa')
    "c1ccc([As+](c2ccccc2)(c2ccccc2)CCOCCOCCOC)cc1", # an arsonium chain end
    "C[S+](C)CCOCCOCCOCCc1ccc([N+](=O)[O-])cc1",     # a nitro group off the chain is neutral
    "C[S+](C)CCOCCOCCOCCC.CC(=O)[O-]",               # a carbon anion beside the cation
    "C[S+](C)CCOCCOCCOCCC.CS(=O)(=O)[O-]",
    "CC[S+](C)CCOCC(C[P+](C)(C)C)OCC[S+](C)CC",      # two sulfonium centres outnumber the phosphonium: (a) before (c)
    "C[Se+](C)CCOCCOCCOCC",                          # a selenonium centre
    "C[P+](C)(C)CCOCCOCCOCCCC1CCC[S+]1C",            # a phosphonium chain beats a sulfonium ring ((c))
]

NOT_READ = [
    "C[S+](C)CCOC(=O)CCOCCOC",              # the fourth unit only through an ester oxygen (ruling 2026-12-18)
    "C[S+](C)CCOCCOCCNC(=O)C",              # the fourth unit only through an amide nitrogen (ruling 2026-12-18)
    "C[S+](C)CCOCC(C[P+](C)(C)C)COCCOC",    # one P off the chain against one S on it: (c) P > S
    "CCOCC[S+](C)CC[N+](C)(C)CCOCC",        # an aminium beside the sulfonium
    "C[S+]1CCOCCOCCOCC1",                   # the centre in a ring
    "CCOP(OCC)OCCOCC[S+](C)C",              # an -O-P-O- run, not read here
    "C[S+](C)CCOCCOCC",                     # three units
    "C[S+](C)CCOC1CCC(OCCOC)CC1",           # a ring atom between the units
    "C[S+](CCOCCOCCOC)[CH-]C(C)=O",         # a net-neutral ylide: no cationic part
    "C[S+](C)CCOCCOCCOCC[S+](C)[CH-]C(C)=O",  # a cation with an ylide centre
    "c1ccccc1[S+](c1ccccc1)CCOCCOCCOCCOC",  # S ends no chain
    "C[S+](C)CCOCCOCCOCCC1C[Se+](C)CC[Se+](C)C1",  # a ring with two centres is the parent ((a))
    "C[S+](C)CCOCCOCCOCCCC1CCC[S+]1C",      # a ring centre ties the chain centre: the ring is the parent
]


@pytest.mark.parametrize("smiles, name", READ)
def test_an_onium_chain_is_read_through_a_branch_off_it(smiles, name):
    mol = Chem.MolFromSmiles(smiles)
    assert sk.onium_a_chain_applies(mol)
    assert sk.onium_a_chain_name_check(mol, name) is not None


@pytest.mark.parametrize("smiles", READ_MORE)
def test_an_onium_chain_with_a_centre_or_a_neutral_group_off_it_is_read(smiles):
    assert sk.onium_a_chain_applies(Chem.MolFromSmiles(smiles))


@pytest.mark.parametrize("smiles", NOT_READ)
def test_an_onium_chain_is_not_read(smiles):
    assert not sk.onium_a_chain_applies(Chem.MolFromSmiles(smiles))


@pytest.mark.parametrize("smiles", ["C[S+](C)CCOCCOCCOCCC", "CC[S+](C)CCOCCOCC[S+](C)CC"])
def test_the_plain_onium_chains_are_read_as_before(smiles):
    assert sk.onium_a_chain_applies(Chem.MolFromSmiles(smiles))


SALT = "C[S+](C)CCOCCOCCOCCC.COCCOCCOCCOCC(=O)[O-]"


def test_the_a_block_of_the_anion_word_does_not_hide_a_substitutive_cation_name():
    mol = Chem.MolFromSmiles(SALT)
    assert sk.onium_a_chain_name_check(
        mol, "dimethyl{2-[2-(2-propoxyethoxy)ethoxy]ethyl}sulfanium 3,6,9,12-tetraoxatridecanoate") is not None
    assert sk.onium_a_chain_name_check(
        mol, "2-methyl-5,8,11-trioxa-2-thiatetradecan-2-ium 3,6,9,12-tetraoxatridecanoate") is None


def test_the_book_pin_of_an_onium_chain_passes():
    mol = Chem.MolFromSmiles("CC[S+](C)CCOCCOCC[S+](C)CC")
    assert sk.onium_a_chain_name_check(mol, "3,12-dimethyl-6,9-dioxa-3,12-dithiatetradecane-3,12-diium") is None


@pytest.mark.opsin_gate
def test_the_pin_tier_declines_the_substitutive_onium_name(opsin_gate):
    from orthonym.cli import _tiered_namer
    assert _tiered_namer("pin", "pin").name_tiered(READ[0][0])["tier"] != "pin_verified"


# --- the acid-parent 'a' name beside a cation --------------------------------------------------------------------

AMINIUM_ESTER = "C[N+](C)(C)CC(=O)NCC(=O)NCC(=O)NCC(=O)NCC(=O)OC"
ESTER_PARENT_A = "methyl 4,7,10,13-tetraoxo-14-(trimethylazaniumyl)-3,6,9,12-tetraazatetradecan-1-oate"


def test_beside_a_cation_the_acid_parent_a_name_is_no_pin():
    mol = Chem.MolFromSmiles(AMINIUM_ESTER)
    assert sk.names_an_a_acid_parent(ESTER_PARENT_A) and sk._senior_carbons(mol)
    failure = sk.a_chain_cation_parent_check(mol, ESTER_PARENT_A)
    assert failure is not None and failure.rule == "P-41" and "cation" in failure.detail
    # the 'a' check itself keeps its verdict, so an acyl prefix built from such an acid keeps its label
    assert sk.a_chain_name_check(mol, ESTER_PARENT_A) is None


def test_the_cation_parent_check_is_registered():
    from orthonym.validation import pin_spelling as ps
    assert sk.a_chain_cation_parent_check in ps._REGISTRY["P-41"]


@pytest.mark.parametrize("smiles, name", [
    # no cation
    ("CNCC(=O)NCC(=O)NCC(=O)NCC(=O)NCC(=O)OC",
     "methyl 14-(methylamino)-4,7,10,13-tetraoxo-3,6,9,12-tetraazatetradecan-1-oate"),
    # a zwitterion: the anion is senior to the cation
    ("[NH3+]CC(=O)NCC(=O)NCC(=O)NCC(=O)NC(CC(=O)O)C(=O)[O-]",
     "2-(carboxymethyl)-15-azaniumyl-4,7,10,13-tetraoxo-3,6,9,12-tetraazapentadecan-1-oate"),
    # an anion
    ("COC(=O)CNC(=O)CNC(=O)CNC(=O)CNC(=O)CCC(=O)[O-]",
     "17-methoxy-4,7,10,13,16-pentaoxo-5,8,11,14-tetraazaheptadecan-1-oate"),
    # two parts: the acid is the parent of its own part
    ("CNCC(=O)NCC(=O)NCC(=O)NCC(=O)NCC(=O)OC.C[N+](C)(C)C",
     "methyl 14-(methylamino)-4,7,10,13-tetraoxo-3,6,9,12-tetraazatetradecan-1-oate"),
])
def test_without_a_lone_cation_the_acid_parent_a_name_passes(smiles, name):
    mol = Chem.MolFromSmiles(smiles)
    assert sk.names_an_a_acid_parent(name) and sk._senior_carbons(mol)
    assert sk.a_chain_cation_parent_check(mol, name) is None


def test_a_cation_with_an_unpaired_anion_is_no_lone_cation():
    # net +1, but a carboxylate beside the two aminium groups: the anion keeps today's verdict (the name is read for its
    # 'a' block only)
    mol = Chem.MolFromSmiles("C[N+](C)(C)CC(=O)NCC(=O)NCC(=O)NCC(=O)NC(CC(=O)[O-])C(=O)OCC[N+](C)(C)C")
    name = ("2-(trimethylazaniumyl)ethyl 2-(carboxylatomethyl)-4,7,10,13-tetraoxo-14-(trimethylazaniumyl)-"
            "3,6,9,12-tetraazatetradecan-1-oate")
    assert Chem.GetFormalCharge(mol) > 0 and sk._unpaired_charges(mol) == {1, -1}
    assert sk.names_an_a_acid_parent(name) and sk._senior_carbons(mol)
    assert sk.a_chain_cation_parent_check(mol, name) is None


def test_a_net_neutral_molecule_is_no_lone_cation():
    # a nitronate reads as paired, so the aminium is the one unpaired charge; the molecule is neutral (the name is read
    # for its 'a' block only)
    mol = Chem.MolFromSmiles("C[N+](C)(C)CCOCCOCCOCCOC(=O)CC=[N+]([O-])[O-]")
    name = "14-(trimethylazaniumyl)-3,6,9,12-tetraoxatetradecyl 3-[oxido(oxo)-λ5-azanylidene]propanoate"
    assert sk.names_an_a_acid_parent(name) and sk._senior_carbons(mol) and sk._unpaired_charges(mol) == {1}
    assert sk.a_chain_cation_parent_check(mol, name) is None


@pytest.mark.parametrize("smiles, signs", [
    ("CC[S+](C)C", {1}),
    ("[O-]C(=O)C", {-1}),
    ("C[N+](C)(C)[N-]C(C)=O", {1, -1}),       # an aminimide is an ion pair
    ("C[N+](=O)[O-]", set()),                 # a nitro group is neutral
    ("C[N+](C)(C)[O-]", set()),               # an N-oxide is neutral
    ("C[S+](C)[CH-]C(C)=O", set()),           # a sulfonium ylide drawn S+ C- reads as paired (its S)
])
def test_the_unpaired_charges(smiles, signs):
    mol = Chem.MolFromSmiles(smiles)
    assert sk._unpaired_charges(mol) == signs
    assert sk._ion_or_radical(mol) == bool(signs)
