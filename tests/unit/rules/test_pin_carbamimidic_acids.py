"""N-substituted carbamimidic acids get their PIN on the retained parent, with the locants N and N'.

The Blue Book retains 'carbamimidic acid' for H2N-C(=NH)-OH as the preferred IUPAC name, substituted on its nitrogen atoms
('N-ethyl-N-methylcarbamimidic acid (PIN)'; "Carbonic acid", the Blue Book), and modifies it by
chalcogen atoms "in the same way as 'carbamic acid'" ('carbamimidothioic acid (PIN)'; the Blue Book).
"Substitution of formic acid is not recommended for generation of these names" (the Blue Book).
"In preferred IUPAC names, derivatives of carbamimidic acid are named using the locants N and N′", N for the amino and N′
for the imino nitrogen ("Isourea and its derivatives", the Blue Book); the chalcogen analogues
likewise (the Blue Book).

The rows are the rules' own for compounds the book does not print. Each name is read back by OPSIN to the input's full
InChIKey and to its isomeric SMILES: the key does not see which nitrogen carries the hydrogen, so N and N' are checked on
the drawing.
"""
from types import SimpleNamespace

import pytest
from rdkit import Chem

from orthonym.assembly.carbamimidic_acid_names import carbamimidic_unit
from orthonym.perception.functional_groups import detect_functional_groups
from orthonym.rules.seniority import get_principal_group
from tests.support.pin_tiers import assert_pin_at_both_tiers, name_breadth, name_default
from tests.support.rt_assert import _canon, _independent_parse

pytestmark = pytest.mark.opsin_gate

PIN_ROWS = [
    ("CNC(=N)S", "N-methylcarbamimidothioic acid"),
    ("CN=C(N)S", "N'-methylcarbamimidothioic acid"),                                   # the imino N only
    ("Cc1ccccc1NC(S)=Nc1ccccc1", "N-(2-methylphenyl)-N'-phenylcarbamimidothioic acid"),
    ("CN(C)C(=N)O", "N,N-dimethylcarbamimidic acid"),                                   # the O acid (no group key)
    ("CNC(=N)[SeH]", "N-methylcarbamimidoselenoic acid"),                               # the Se acid
    ("CNC(=NC)S", "N,N'-dimethylcarbamimidothioic acid"),                               # one prefix on both N's
    ("OCCNC(=N)S", "N-(2-hydroxyethyl)carbamimidothioic acid"),                         # a group inside an N-group
    ("CC(=O)CCN=C(N)S", "N'-(3-oxobutyl)carbamimidothioic acid"),
    ("COc1ccc(NC(=N)S)cc1", "N-(4-methoxyphenyl)carbamimidothioic acid"),
    ("Cc1cccc(NC(=N)S)n1", "N-(6-methylpyridin-2-yl)carbamimidothioic acid"),         # a heteroaryl first atom
    ("O=[N+]([O-])c1ccc(NC(=N)S)cc1", "N-(4-nitrophenyl)carbamimidothioic acid"),     # a nitro charge is allowed
]

# rows the new branch declines: each keeps the name another producer gives, at both tiers
DECLINED = [
    "C1CCN(C1)C(=N)S",                       # a ring nitrogen
    "N=C(S)NN",                              # N-N on the amino N: 'hydrazinecarboximidic acid'
    "CN(O)C(=N)S",                           # N-O
    "N=C(S)NC(N)=O",                         # a carbamoyl group: a condensed carbonic acid
    "COC(=O)NC(=N)S",                        # an alkoxycarbonyl group
    "N=C(N)N=C(S)Nc1ccc(Cl)cc1",             # a carbamimidoyl group
    "CCC(C)N(C#N)C(=N)S",                    # a cyano group
    "OC(=O)CNC(=N)S",                        # a carboxylic acid
    "OP(O)(=O)OCCNC(=N)S",                   # a phosphate monoester (an acid without an 'acid' key)
    "CC(O)=NCCNC(=N)S",                      # an N-substituted imidic acid (class 7a)
    "C[N+](C)(C)CCNC(=N)S",                  # a cation
    "C[C@H](NC(=N)S)c1ccccc1",               # a stereocentre
    "C/C=C/CNC(=N)S",                        # a double-bond configuration in an N-group
    "C/N=C(/N)S",                            # a configuration of the acid's own C=N
    "CCOC(=O)CNC(=N)S",                      # an ester ranks first in perception: not this slice
    "CC(=O)NCCNC(=N)S",                      # an amide ranks first in perception: not this slice
    "[2H]C([2H])([2H])NC(=N)S",              # a nuclide label
    "CN[13C](=N)S",
    "SC(=N)NCCNC(=N)S",                      # two acid groups
    "CNC(=N)S.CC(N)=O",                      # a component of an adduct
    "[Na+].CNC(=N)[S-]",                     # a salt
    "CNC(=N)S.I",                            # an HX adduct (reaches the handler whole)
    "Cc1cccc(Cl)c1NC(O)=NCCCN(C)C.Cl",
    "CSC(=S)NC(=N)S",                        # the carbamate producer's row at best-effort (a dithiocarbamate group)
    "CN=C(S)Nc1cc(=O)n(C)c(=O)n1C",          # an aromatic-drawn ring with an exocyclic C=O: its prefix lacks hydro
    "N=C(S)Nc1nc(=N)nc(O)[nH]1",             # prefixes ('2,6-dioxopyrimidin-4-yl'), so it is not cited here
    "CN=C(S)NC1=CC(=O)N(C)C(=O)N1C",         # the same ring in a Kekulé drawing (perceived aromatic)
    "C[NH2+]C(=N)[S-]",                      # zwitterion drawings: the neutral copy has the input's formula
    "[NH3+]CCNC(=N)[S-]",
    "C[NH+]=C(N)[S-]",
    "COP(=O)(OC)OCCNC(=N)S",                 # a phosphate triester in an N-group (the prefix block declines it)
]


def _isomeric_read_back(name, smiles):
    """True iff OPSIN reads ``name`` to the input's ISOMERIC canonical SMILES (the full key does not see which
    nitrogen of -C(=N-R)-NR2 carries the hydrogen)."""
    read = _independent_parse(name, smiles)
    return bool(read) and _canon(read) == _canon(smiles)


def _features(smiles):
    mol = Chem.MolFromSmiles(smiles)
    fg = detect_functional_groups(mol)
    return SimpleNamespace(mol=mol, functional_groups=fg, principal_group=get_principal_group(mol, fg)[0])


@pytest.mark.parametrize("smiles,pin", PIN_ROWS)
def test_carbamimidic_acid_pin_at_both_tiers(smiles, pin):
    assert_pin_at_both_tiers(smiles, pin)
    assert _isomeric_read_back(pin, smiles), pin


def test_n_and_n_prime_follow_the_drawing():
    """The amino N is 'N', the imino N is "N'": the two tautomers of one constitution get different names, each read
    back to its own drawing (a swap of the two roles fails here)."""
    a, b = name_default("CNC(=N)S"), name_default("CN=C(N)S")
    assert (a["name"], b["name"]) == ("N-methylcarbamimidothioic acid", "N'-methylcarbamimidothioic acid")
    assert _isomeric_read_back(a["name"], "CNC(=N)S") and _isomeric_read_back(b["name"], "CN=C(N)S")
    assert not _isomeric_read_back(a["name"], "CN=C(N)S")


@pytest.mark.parametrize("smiles", DECLINED)
def test_declined_rows_keep_another_producers_name(smiles):
    for res in (name_default(smiles), name_breadth(smiles)):
        assert res.get("producer") != "inner:carbamic_acid", res
        assert "carbamimidothioic acid" not in (res.get("name") or "") or res.get("producer") == "outer:inorganic_acid", res


# declined after the unit: a mixture, a labelled input (by the route), and the phosphate triester (the prefix block
# names no N-group holding the phosphate, so the handler returns None and the phosphate ester producer names it, as today)
_NOT_BY_THE_UNIT = {"COP(=O)(OC)OCCNC(=N)S"}


@pytest.mark.parametrize("smiles", [s for s in DECLINED if "." not in s and "[2H]" not in s and "[13C]" not in s
                                    and s not in _NOT_BY_THE_UNIT])
def test_the_unit_declines_by_structure(smiles):
    assert carbamimidic_unit(_features(smiles)) is None


@pytest.mark.parametrize("smiles,stem", [("CNC(=N)S", "carbamimidothioic acid"), ("CN(C)C(=N)O", "carbamimidic acid"),
                                         ("CNC(=N)[SeH]", "carbamimidoselenoic acid")])
def test_the_unit_reads_the_chalcogen_from_the_atom(smiles, stem):
    unit = carbamimidic_unit(_features(smiles))
    assert unit is not None and unit[0] == stem


@pytest.mark.parametrize("smiles,name", [
    ("NC(=N)S", "carbamimidothioic acid"), ("NC(=N)O", "carbamimidic acid"), ("NC(=N)[SeH]", "carbamimidoselenoic acid"),
    ("NC(S)=NN", "carbamohydrazonothioic acid"),
    ("CSC(=NC)NC", "methyl N,N'-dimethylcarbamimidothioate"),        # the ester builder shares the N/N' block
])
def test_parents_and_esters_unchanged(smiles, name):
    for res in (name_default(smiles), name_breadth(smiles)):
        assert (res.get("name"), res.get("tier")) == (name, "pin_verified"), res


def test_a_name_that_does_not_read_back_is_not_returned(monkeypatch):
    """The branch returns its name only when OPSIN reads it back to the input; else None, and the next handler names
    the molecule (a wrong N-prefix must not shadow it)."""
    from orthonym.assembly import carbamimidic_acid_names as can
    from orthonym.assembly.handlers import imidate
    features = _features("CNC(=N)S")
    assert can.carbamimidic_acid_name(features) == "N-methylcarbamimidothioic acid"
    monkeypatch.setattr(imidate, "carbamimidic_n_prefix", lambda *a: "N-ethyl-")
    assert can.carbamimidic_acid_name(features) is None


def test_a_mixture_is_declined_whole():
    assert carbamimidic_unit(_features("CNC(=N)S.I")) is None


def test_a_kekule_drawing_gets_the_same_name():
    assert name_default("CC1=NC(NC(=N)S)=CC=C1")["name"] == name_default("Cc1cccc(NC(=N)S)n1")["name"] \
        == "N-(6-methylpyridin-2-yl)carbamimidothioic acid"
