"""Esters of the boron acids and of the phosphorus(III) acids with carbon groups on the centre take their functional
class names at the PIN tier (``rules/boron_phosphorus_esters.py``, asked by ``inorganic_acids.name_inorganic_acid``).

Heading "Esters of mononuclear noncarbon oxoacids" (the Blue Book): "Esters of mononuclear noncarbon acids are
named in the same way as esters of organic acids ... Alkyl groups, aryl groups, etc. are cited as separate words, in
alphanumerical order when more than one, and followed by the name of the appropriate anion": 'methyl
diphenylphosphinite (PIN)', 'phenyl dimethylborinate (PIN)', 'methyl bis(1-hydroxybutan-2-yl)borinate
(PIN)'. The boron acid names "are preferred IUPAC names for deriving the names of the corresponding salts,
esters, or anhydrides". The carbon groups on the centre are cited as on the acid, 'methyl(phenyl)phosphinic
acid (PIN)'. The book places the descriptor of a stereogenic phosphorus before the anion word for the
four-coordinate esters only ('methyl (S)-[methyl(phenyl)phosphinate] (PIN)'); its one three-coordinate ester
writes no marks ('ethyl (R)-4-nitrobenzene-1-sulfinate (PIN)'), so a stereogenic P(III) ester name is contested
and ships below the PIN label.

Each PIN row is read back by OPSIN to the input's full standard InChIKey outside the engine (``name_is_rt_exact``).
"""
import pytest
from rdkit import Chem

from orthonym.cli import _tiered_namer
from orthonym.rules.boron_phosphorus_esters import name_boron_phosphorus_ester
from tests.support.rt_assert import name_is_rt_exact

pytestmark = pytest.mark.unit

PINS = {
    # the book's examples
    "COP(c1ccccc1)c1ccccc1": "methyl diphenylphosphinite",
    "CB(C)Oc1ccccc1": "phenyl dimethylborinate",
    "CCC(CO)B(OC)C(CC)CO": "methyl bis(1-hydroxybutan-2-yl)borinate",
    # one row per stem
    "COB(OC)OC": "trimethyl borate",
    "COB(OC)c1ccccc1": "dimethyl phenylboronate",
    "CCOP(OCC)c1ccccc1": "diethyl phenylphosphonite",
    "COP(C)C": "methyl dimethylphosphinite",
    # mixed owners: separate words in alphanumerical order
    "CCOB(OC)OC": "ethyl dimethyl borate",
    "CCOB(OC)c1ccccc1": "ethyl methyl phenylboronate",
    "CCOP(OC)c1ccccc1": "ethyl methyl phenylphosphonite",
    # mixed carbon groups on the centre: the second and later groups enclosed, a locant encloses the first one too
    "COB(c1ccccc1)c1ccc(Br)cc1": "methyl (4-bromophenyl)(phenyl)borinate",
    "COB(C1CC1)c1cccc(F)c1": "methyl cyclopropyl(3-fluorophenyl)borinate",
    "COP(C)c1ccccc1": "methyl methyl(phenyl)phosphinite",
    "Cc1ccc(P(OC)OC)cc1": "dimethyl (4-methylphenyl)phosphonite",
    # multiplied owners and carbon groups
    "CC(C)OB(OC(C)C)OC(C)C": "tri(propan-2-yl) borate",
    "CC(C)(C)OB(OC(C)(C)C)OC(C)(C)C": "tri-tert-butyl borate",
    "FC(F)(F)COP(OCC(F)(F)F)c1ccccc1": "bis(2,2,2-trifluoroethyl) phenylphosphonite",
    "COB(c1ccc(F)cc1)c1ccc(F)cc1": "methyl bis(4-fluorophenyl)borinate",
    # groups of a class below the esters are prefixes of the owner (the book's 1-hydroxybutan-2-yl above)
    "CB(C)OCCN": "2-aminoethyl dimethylborinate",
    "CB(C)OCCO": "2-hydroxyethyl dimethylborinate",
    "CB(C)OCCS": "2-sulfanylethyl dimethylborinate",
    "CB(C)OCCC(=O)C": "3-oxobutyl dimethylborinate",          # as '3-oxobutyl bromate (PIN)'
    "CB(C)OCCC#N": "2-cyanoethyl dimethylborinate",
    "CB(C)OCC=NO": "2-(hydroxyimino)ethyl dimethylborinate",  # an oxime N-OH is no acid
    "CB(C)Oc1ccccn1": "pyridin-2-yl dimethylborinate",
    "CB(C)Oc1ccc(cc1)[N+]([O-])=O": "4-nitrophenyl dimethylborinate",
    # stereo in an owner or a carbon group
    "C[C@H](OP(c1ccccc1)c1ccccc1)c1ccccc1": "(1S)-1-phenylethyl diphenylphosphinite",
    "B(/C=C\\CCCCCC)(OC(C)C)OC(C)C": "di(propan-2-yl) [(1Z)-oct-1-en-1-yl]boronate",
}

#: a stereogenic P(III) centre: the producer writes the descriptor before the anion word, and the name ships below the
#: PIN label (contested spelling, module docstring)
STEREO_P_BELOW = {
    "CO[P@](C)c1ccccc1": "methyl (R)-[methyl(phenyl)phosphinite]",
    "CO[P@@](C)c1ccccc1": "methyl (S)-[methyl(phenyl)phosphinite]",
    "CO[P@](OCC)c1ccccc1": "ethyl methyl (R)-(phenylphosphonite)",
}

#: rows with a PIN today that keep name and tier: a cyclic ester (a heterocycle), the infix esters of an amide or a
#: halide of the acid, a phosphite (its own producer) and a mixed anhydride
KEPT = {
    "CC1(C)OB(OC)OC1(C)C": "2-methoxy-4,4,5,5-tetramethyl-1,3,2-dioxaborolane",
    "COP1OCCO1": "2-methoxy-1,3,2-dioxaphospholane",
    "COP(OC)N(C)C": "dimethyl N,N-dimethylphosphoramidite",
    "COP(Cl)OC": "dimethyl phosphorochloridite",
    "COP(OC)OC": "trimethyl phosphite",
    "CC(=O)OB(C)C": "acetic dimethylborinic anhydride",
    # an amine oxide outranks the ester (the Blue Book): its name is built on the parent amine, which a nested
    # call names, and that piece keeps its substitutive name
    "CB(C)OCc1cccc[n+]1[O-]": "2-{[(dimethylboranyl)oxy]methyl}pyridine 1-oxide",
}

#: a carboxylic ester is the senior class: the borinic ester named by a nested call for the alcohol part gives the
#: molecule no PIN (the order of two ester classes in one molecule is not built here)
NO_PIN = ["B(C)(C1=CC=CC=C1)OCCCOC(=O)C"]

#: SMILES -> why the producer declines it
DECLINED = {
    "OB(C)OC": "an OH on the centre (a partial ester, an acid)",
    "CO[PH]C": "an H on the centre",
    "CSB(C)C": "S on the centre",
    "COB(C)SC": "S on the centre beside an ester group (a thio acid ester)",
    "COB(C)Cl": "a halide on the centre",
    "COP(C)N": "N on the centre",
    "COB(C)C#N": "a cyanide on the centre (a replacement infix, :35702)",
    "COB1CCCC1": "a ring centre",
    "COP1CCCCC1": "a ring centre",
    "COP(=C)=C": "double bonds on the centre (not a phosphorus(III) acid)",
    "CB(C)OC#N": "a cyanic anhydride on the ester O",
    "CB(C)OSC": "a sulfenyl group on the ester O (the owner is no carbon group)",
    "CB(C)OC(C)=NC": "an imidoyl group on the ester O (an anhydride)",
    "CB(C)OCCOP(C)C": "a second centre",
    "COP(OC)OC": "a phosphite (its own producer)",
    "OC(=O)CCOB(C)C": "a carboxylic acid",
    "CC(=O)OCCOB(C)C": "a carboxylic ester",
    "CB(C)OCCC(=O)Cl": "an acid halide",
    "CB(C)OCCOS(C)(=O)=O": "an ester of a noncarbon oxoacid",
    "CB(C)OCCOS(=O)(=O)OC": "a sulfate ester",
    "CB(C)OCCO[N+](=O)[O-]": "a nitrate ester",
    "CB(C)OCCON(=O)=O": "a nitrate ester, uncharged drawing",
    "CB(C)OCCON=O": "a nitrite ester",
    "CB(C)OCCSO": "a sulfenic acid",
    "CB(C)OCC[Si](C)(C)O": "an acid of a noncarbon centre (a silanol)",
    "CB(C)OCCN(O)O": "an azonous acid (:54514)",
    "CB(C)OCCNC(=O)OC": "a carbamate ester",
    "CB(C)OCCOC(N)=O": "a carbamate O-ester",
    "CB(C)OCCOC(C)=NC": "an imidic ester",
    "CB(C)OCCSC(C)=O": "a thioester",
    "CB(C)OCCC(=O)OC(C)=O": "a carboxylic anhydride",
    "CB(C)OCCO[Si](OC)(OC)OC": "an ester of silicic acid",
    "CB(C)OCCOCl": "an ester of hypochlorous acid",
    "CB(C)OCCSOC": "an ester of a sulfenic acid",
    "CB(C)OCCOC#N": "a cyanate",
    "CB(C)OCCSC#N": "a thiocyanate",
    "CB(C)OCCS(=O)(=O)Cl": "a sulfonyl halide",
    "CB(C)OCCC(=O)F": "an acyl fluoride",
    "CB(C)OCCC(=O)C#N": "an acyl cyanide",
    "CB(C)OCCC(=S)C#N": "a thioacyl cyanide (a pseudohalide the principal group reads as a nitrile)",
    "CB(C)OCC[N+](C)(C)C": "a cation",
    "CB(C)OCC[N+](C)(C)[O-]": "an amine oxide (a zwitterion)",
    "CB(C)OC[CH2]": "a radical",
    "[11B](C)(C)OC": "an isotope label",
    "CB(C)OCC[As](C)C": "an element outside the class",
    "CB(C)OC.CCO": "a second part",
}


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", PINS.items())
def test_the_pin(opsin_gate, smiles, name):
    row = _tiered_namer("pin", "pin").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (name, "pin_verified")
    assert name_is_rt_exact(name, smiles)


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", PINS.items())
def test_best_effort_gives_the_pin(opsin_gate, smiles, name):
    row = _tiered_namer("pin", "best-effort").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (name, "pin_verified")


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", KEPT.items())
def test_a_pin_of_today_is_kept(opsin_gate, smiles, name):
    for tier in ("pin", "best-effort"):
        row = _tiered_namer("pin", tier).name_tiered(smiles)
        assert (row["name"], row["tier"]) == (name, "pin_verified")


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles", NO_PIN)
def test_no_pin_from_a_piece_named_by_a_nested_call(opsin_gate, smiles):
    assert _tiered_namer("pin", "pin").name_tiered(smiles)["tier"] != "pin_verified"


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", STEREO_P_BELOW.items())
def test_a_stereogenic_phosphorus_ester_ships_below_the_pin(opsin_gate, smiles, name):
    assert _tiered_namer("pin", "pin").name_tiered(smiles)["tier"] != "pin_verified"
    row = _tiered_namer("pin", "best-effort").name_tiered(smiles)
    assert row["name"] == name and row["tier"] != "pin_verified", row
    assert name_is_rt_exact(name, smiles)


@pytest.mark.parametrize("smiles, name", list(PINS.items()) + list(STEREO_P_BELOW.items()))
def test_the_producer_names(smiles, name):
    assert name_boron_phosphorus_ester(Chem.MolFromSmiles(smiles)) == name


@pytest.mark.parametrize("best_effort", [False, True])
@pytest.mark.parametrize("smiles, why", DECLINED.items())
def test_the_producer_declines(smiles, why, best_effort):
    """At the best-effort tier the substituent namer spells more owners ('2-(dihydroxyamino)ethyl',
    '2-(methoxysulfanyl)ethyl'), so there the producer's own reading of the senior groups is all that declines."""
    from orthonym.metrics.provenance import best_effort_ctx
    token = best_effort_ctx.set(best_effort)
    try:
        assert name_boron_phosphorus_ester(Chem.MolFromSmiles(smiles)) is None, why
    finally:
        best_effort_ctx.reset(token)


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, why", [(s, w) for s, w in DECLINED.items() if s not in KEPT])
def test_no_ester_pin_for_a_declined_molecule(opsin_gate, smiles, why):
    row = _tiered_namer("pin", "pin").name_tiered(smiles)
    words = (row["name"] or "").split()
    assert not (row["tier"] == "pin_verified" and words and words[-1].endswith(
        ("borate", "boronate", "borinate", "phosphonite", "phosphinite"))), (why, row)


@pytest.mark.parametrize("token, ok", [
    ("2-phenylethyl", True),
    ("unknown organic compound", False),     # a refusal sentinel
    ("substituent", False),                  # the substituent namer's placeholder
    ("methyl ethyl", False),                 # two words
    ("(1S)-1-phenylethyl", False),           # a descriptor the fragment does not hold
])
def test_an_owner_token_is_one_word_with_its_own_stereo(token, ok):
    from orthonym.rules.boron_phosphorus_esters import _token_ok
    mol = Chem.MolFromSmiles("CB(C)OCCc1ccccc1")
    assert _token_ok(mol, token, set(range(4, mol.GetNumAtoms())), True) is ok


def test_a_token_that_drops_a_stereocentre_is_refused():
    from orthonym.rules.boron_phosphorus_esters import _token_ok
    mol = Chem.MolFromSmiles("C[C@H](OB(C)C)c1ccccc1")
    owner = {0, 1} | set(range(6, mol.GetNumAtoms()))
    assert _token_ok(mol, "(1S)-1-phenylethyl", owner, True)
    assert not _token_ok(mol, "1-phenylethyl", owner, True)


def test_a_stereogenic_centre_the_writer_leaves_bare_is_refused(monkeypatch):
    """A tagged stereogenic phosphorus whose descriptor the writer does not place is declined, not named bare (a
    name without it is the other enantiomer's too); a tagged centre that is no stereo unit is named bare."""
    import orthonym.rules.phosphorus as phosphorus
    monkeypatch.setattr(phosphorus, "_acid_word_with_descriptor", lambda mol, idx, word: word)
    assert name_boron_phosphorus_ester(Chem.MolFromSmiles("CO[P@](C)c1ccccc1")) is None
    assert name_boron_phosphorus_ester(Chem.MolFromSmiles("CO[P@](OC)c1ccccc1")) == "dimethyl phenylphosphonite"


@pytest.mark.opsin_gate
def test_the_order_of_naming_does_not_change_a_name(opsin_gate):
    """The producer names only the caller's molecule: a piece named first by a nested call (the parent amine of the
    N-oxide) and the same molecule given by the caller get their own names in either order."""
    nm = _tiered_namer("pin", "pin")
    pair = ("CB(C)OCc1ccccn1", "CB(C)OCc1cccc[n+]1[O-]")
    first = [nm.name_tiered(s)["name"] for s in pair]
    second = [nm.name_tiered(s)["name"] for s in reversed(pair)]
    assert first == second[::-1] == ["(pyridin-2-yl)methyl dimethylborinate",
                                     "2-{[(dimethylboranyl)oxy]methyl}pyridine 1-oxide"]
