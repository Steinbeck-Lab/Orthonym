"""The parent among benzene rings that one amine nitrogen joins ('N-phenylaniline').

The book order (``rules.benzene_parent_choice.amine_tie``): the number of amine suffixes, their locants (the Blue Book),
the number of prefixes with the N-substituents counted ('4-methoxy-N-phenylaniline (PIN)'), the lower
locant set, an italic letter lower than a numeral, the lower locants in order of citation (
'2-bromo-N-(4-bromo-2-chlorophenyl)-4-chloroaniline (PIN) ... '2,N,4' in the PIN is lower than '4,N,2''),
then the earlier name, where the italic N is a locant and not a letter. Each ring that the nitrogen joins
carries the suffix: its numbering and prefixes come from the structure, not from the names the collector gives. Before
this the choice was the name earlier in alphanumerical order, the 'N' read as a letter, so the left-hand names of the
rows below shipped as false PINs. A ring that ties and sits in a ring assembly makes the assembly the parent:
the name on a single ring is no PIN.
"""
import pytest

from orthonym import Orthonym

pytestmark = [pytest.mark.opsin_gate, pytest.mark.roundtrip]

PINS = [
    # book rows
    ("c1ccccc1Nc1ccccc1", "N-phenylaniline"),
    ("Clc1ccc(Nc2ccc(Cl)cc2)cc1", "4-chloro-N-(4-chlorophenyl)aniline"),
    ("COc1ccc(Nc2ccccc2)cc1", "4-methoxy-N-phenylaniline"),
    ("Brc1cc(Cl)ccc1Nc1ccc(Br)cc1Cl", "2-bromo-N-(4-bromo-2-chlorophenyl)-4-chloroaniline"),
    # 'N,4' is lower than '4,N' (were '4-bromo-N-(4-chlorophenyl)aniline', '4-methoxy-N-(4-nitrophenyl)aniline', ...)
    ("Clc1ccc(Nc2ccc(Br)cc2)cc1", "N-(4-bromophenyl)-4-chloroaniline"),
    ("Brc1ccc(Nc2ccc(Cl)cc2)cc1", "N-(4-bromophenyl)-4-chloroaniline"),
    ("COc1ccc(Nc2ccc([N+](=O)[O-])cc2)cc1", "N-(4-methoxyphenyl)-4-nitroaniline"),
    ("[O-][N+](=O)c1ccc(Nc2ccc(OC)cc2)cc1", "N-(4-methoxyphenyl)-4-nitroaniline"),
    ("CCc1ccc(Nc2ccc(C)cc2)cc1", "N-(4-ethylphenyl)-4-methylaniline"),
    ("Cc1ccc(Nc2ccc(CC)cc2)cc1", "N-(4-ethylphenyl)-4-methylaniline"),
    ("Fc1ccc(Nc2ccc(I)cc2)cc1", "N-(4-fluorophenyl)-4-iodoaniline"),
    ("CC(C)(C)c1ccc(Nc2ccc(Cl)cc2)cc1", "N-(4-tert-butylphenyl)-4-chloroaniline"),
    ("Clc1ccc(Nc2ccc(Oc3ccccc3)cc2)cc1", "N-(4-chlorophenyl)-4-phenoxyaniline"),
    ("[O-][N+](=O)c1ccc(Nc2ccc(Oc3ccccc3)cc2)cc1", "N-(4-nitrophenyl)-4-phenoxyaniline"),
    ("[O-][N+](=O)c1ccc(Nc2ccc(C(C)(C)C)cc2)cc1", "N-(4-tert-butylphenyl)-4-nitroaniline"),
    ("Cc1ccc(Nc2ccc(C(C)C)cc2)cc1", "N-(4-methylphenyl)-4-(propan-2-yl)aniline"),
    ("C[C@H](OC)c1ccc(Nc2ccc([N+](=O)[O-])cc2)cc1", "N-{4-[(1S)-1-methoxyethyl]phenyl}-4-nitroaniline"),
    ("O=[N+]([O-])c1ccc(Nc2ccc(CC3CCCCC3)cc2)cc1", "N-[4-(cyclohexylmethyl)phenyl]-4-nitroaniline"),
    # the lower locant set: '3,4,N' before '3,5,N'
    ("Cc1cc(C)cc(Nc2ccc(Cl)c(Cl)c2)c1", "3,4-dichloro-N-(3,5-dimethylphenyl)aniline"),
    # the earlier name, the italic N not a letter ('chlorochloromethylphenyl...' before 'chloromethylchlorophenyl...'),
    # and square brackets around an N-aryl whose name holds round ones (were '4-(chloromethyl)-N-(4-chlorophenyl)aniline')
    ("Clc1ccc(Nc2ccc(CCl)cc2)cc1", "4-chloro-N-[4-(chloromethyl)phenyl]aniline"),
    ("Brc1ccc(Nc2ccc(CBr)cc2)cc1", "4-bromo-N-[4-(bromomethyl)phenyl]aniline"),
    ("COc1ccc(Nc2ccc(COC)cc2)cc1", "4-methoxy-N-[4-(methoxymethyl)phenyl]aniline"),
    # rows the choice keeps
    ("Nc1ccc(Nc2ccc(N)c(C)c2)c(C)c1", "N1-(4-amino-3-methylphenyl)-2-methylbenzene-1,4-diamine"),
    ("Nc1ccc(Nc2ccc(N)c(Br)c2)cc1Cl", "N4-(4-amino-3-bromophenyl)-2-chlorobenzene-1,4-diamine"),
    ("CO[C@H](CCCC(C)C)c1ccc(Nc2ccc(Cl)cc2)cc1", "N-(4-chlorophenyl)-4-[(1R)-1-methoxy-5-methylhexyl]aniline"),
]

NOT_PIN = [
    # a ring that ties is in a ring assembly: the biphenyl is the parent (was pin_verified
    # 'N-([1,1'-biphenyl]-4-yl)-2,4-dimethylaniline')
    "Cc1ccc(Nc2ccc(-c3ccccc3)cc2)c(C)c1",
    "Clc1ccc(Nc2ccc(-c3ccccc3)cc2)cc1",
    "Clc1cc(Cl)c(Nc2ccc(-c3ccccc3)cc2)c(Cl)c1",
    # the parent the criteria choose has an N-aryl group the namer does not build: the other ring's name ships below
    # the PIN (were pin_verified '4-(methanesulfonyl)-N-(4-nitrophenyl)aniline', ...)
    "[O-][N+](=O)c1ccc(Nc2ccc(S(C)(=O)=O)cc2)cc1",
    "[O-][N+](=O)c1ccc(Nc2ccc(N3CCOCC3)cc2)cc1",
    "[O-][N+](=O)c1ccc(Nc2ccc(Cc3ccc(Cl)cc3)cc2)cc1",
    "CO[C@H](CCCC(C)C)c1ccc(Nc2ccc([N+](=O)[O-])cc2)cc1",
    "O=[N+]([O-])c1ccc(Nc2ccc(N=C=S)cc2)cc1",           # PIN 'N-(4-isothiocyanatophenyl)-4-nitroaniline' (L-NARYL)
    # a prefix without a name: no comparison, the choice made before, no new PIN
    "CN(c1ccc(Cl)cc1)c1ccc(C)cc1",
    "Clc1ccc(N(c2ccccc2)c2ccc(C)cc2)cc1",
    "Cc1ccc(Nc2ccc(OCc3ccccc3)cc2)cc1",
    "Cc1ccc(Nc2ccc(S(=O)(=O)c3ccccc3)cc2)cc1",
]


@pytest.fixture(scope="module")
def namer():
    return Orthonym()


@pytest.mark.parametrize("smiles,pin", PINS)
def test_the_criteria_choose_the_parent(namer, smiles, pin):
    row = namer.name_tiered(smiles)
    assert (row["tier"], row["name"]) == ("pin_verified", pin)


@pytest.mark.parametrize("smiles", NOT_PIN)
def test_no_pin_where_the_choice_is_not_made(namer, smiles):
    assert namer.name_tiered(smiles)["tier"] != "pin_verified"


def test_an_italic_letter_locant_is_not_a_letter_of_the_name():
    from orthonym.rules.benzene import _alphanumerical_name_key as key
    assert key("4-chloro-N-[4-(chloromethyl)phenyl]aniline") < key("4-(chloromethyl)-N-(4-chlorophenyl)aniline")
    # the digit of 'N1' stays among the locants
    assert key("N1-(4-amino-3-methylphenyl)-2-methylbenzene-1,4-diamine")[1][0] == 1


def test_a_stereo_block_keeps_its_s():
    # a letter locant never follows a digit or a prime: the 'S' of '(1R,2S,3aS,7aS)' stays in the name, so 'R' still
    # precedes 'S' (the Blue Book)
    from orthonym.rules.benzene_parent_choice import LETTER_LOCANT_RE
    for block in ("(1R,2S,3aS,7aS)-", "(1'R,2S,3'S)-", "(2S,3'S)-"):
        assert LETTER_LOCANT_RE.sub("", block) == block
    assert LETTER_LOCANT_RE.sub("", "N1-ethyl-N,N'-dimethyl-S-propyl") == "1-ethyl-,'-dimethyl--propyl"


def test_the_verdict_flags_are_context_variables():
    # a timeout restores every module-level ContextVar (orthonym.wallclock); a plain flag left set would bring back the
    # choice made before, with its PIN label
    import contextvars
    import orthonym.rules.benzene_parent_choice as choice
    assert isinstance(choice._IN_TIE, contextvars.ContextVar)
    assert isinstance(choice._TIE_MEMO, contextvars.ContextVar)


def test_an_oligo_arylamine_keeps_the_choice_made_before():
    # ten rings tie on the number of amine suffixes: no verdict (cost), the choice made before stands
    from rdkit import Chem
    from orthonym.rules.benzene_parent_choice import UNDECIDED, _amine_tie
    smiles = "Clc1ccc(cc1)" + "Nc1ccc(cc1)" * 10 + "Nc1ccc(Br)cc1"
    assert _amine_tie(Chem.MolFromSmiles(smiles), "secondary_amine")[0] == UNDECIDED


@pytest.mark.parametrize("smiles", [
    # a suffix on a single ring tied with a ring of a ring assembly: the assembly is the senior parent (
    # the Blue Book), the single-ring name is no PIN (was pin_verified '4-[(4'-hydroxy[1,1'-biphenyl]-4-yl)methyl]
    # phenol'); best-effort keeps the name
    "Oc1ccc(Cc2ccc(cc2)-c2ccc(O)cc2)cc1",
    "OC(=O)c1ccc(Cc2ccc(cc2)-c2ccc(cc2)C(O)=O)cc1",
])
def test_a_ring_assembly_beside_a_tied_ring_gives_no_pin(namer, smiles):
    assert namer.name_tiered(smiles)["tier"] != "pin_verified"
    from orthonym.cli import _emit_tier_flags
    assert not Orthonym(style="pin", **_emit_tier_flags("best-effort")).name_tiered(smiles)["name"].startswith("unknown")
