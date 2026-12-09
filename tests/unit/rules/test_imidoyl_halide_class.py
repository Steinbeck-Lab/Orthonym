"""Imidoyl, N-oxy imidoyl, hydrazonoyl, thioyl and selenoyl halides take their functional class names at the PIN tier
(``rules/imidoyl_halide_class.py``, tried by ``assembly/handlers/imidoyl_thioyl_halide.py``).

Heading "Acyl halides from suffix acids" (the Blue Book): such halides "are named by citing the name of the acyl
group ... followed by the name(s) of the specific class(es) as a separate word(s)": 'cyclohexanecarboximidoyl chloride
(PIN)', 'cyclohexanecarbothioyl chloride (PIN)'. The acyl groups are the systematic ones, 'benzene-
carboximidoyl', 'ethanehydrazonoyl (preferred prefix)', 'N-hydroxybenzenecarboximidoyl (preferred
prefix)', 'ethaneselenoyl (preferred prefix)', 'benzenecarbothioyl (preferred prefix)'. A
group on the terminal nitrogen of a hydrazonoyl group takes the plain locant N (the book letters the substitutable
nitrogens only: "Preferred IUPAC names use the locants N, N′, and N′′ as shown", heading "Amidrazones"). Heading "Descriptors 'E' and 'Z' to denote double bonds
linked to heteroatoms": "No locant is required before the stereodescriptor when none is present in a name"
, '(Z)-N-hydroxy(4-chlorophenyl)(phenyl)methanimine (PIN)'; with numeric locants the chain carbon is
cited, '(1E)-1-[...]-N-[...]methanimine (PIN)'; the carbon of a 'carbo...' suffix has no locant.

Each PIN row is read back by OPSIN to the input's full standard InChIKey outside the engine (``name_is_rt_exact``).
"""
from types import SimpleNamespace

import pytest
from rdkit import Chem

from orthonym.cli import _tiered_namer
from orthonym.rules import imidoyl_halide_class as producer
from tests.support.rt_assert import name_is_rt_exact

pytestmark = pytest.mark.unit

#: SMILES -> PIN
PINS = {
    # the book's names and acyl groups first
    "ClC(=N)C1CCCCC1": "cyclohexanecarboximidoyl chloride",
    "ClC(=S)C1CCCCC1": "cyclohexanecarbothioyl chloride",
    "ClC(=N)c1ccccc1": "benzenecarboximidoyl chloride",
    "ON=C(Cl)c1ccccc1": "N-hydroxybenzenecarboximidoyl chloride",
    "CC(Cl)=NN": "ethanehydrazonoyl chloride",
    "CC(=[Se])Cl": "ethaneselenoyl chloride",
    "ClC(=S)c1ccccc1": "benzenecarbothioyl chloride",
    # one row per arm
    "CC(Cl)=Nc1ccccc1": "N-phenylethanimidoyl chloride",
    "CC(Cl)=NO": "N-hydroxyethanimidoyl chloride",
    "CON=C(Cl)C": "N-methoxyethanimidoyl chloride",
    "CC(Cl)=NNc1ccccc1": "N-phenylethanehydrazonoyl chloride",
    "CC(Br)=NN(C)C": "N,N-dimethylethanehydrazonoyl bromide",
    "ClC(=S)c1ccc(Cl)cc1": "4-chlorobenzene-1-carbothioyl chloride",
    "ClC(=[Se])c1ccccc1": "benzenecarboselenoyl chloride",
    # a substituted ring: its locants and the locant of the suffix; a prefix on the ring and on N multiplied together
    "ON=C(Cl)c1ccc(Cl)cc1": "4-chloro-N-hydroxybenzene-1-carboximidoyl chloride",
    "Clc1ccc(C(Cl)=Nc2ccccc2)cc1": "4-chloro-N-phenylbenzene-1-carboximidoyl chloride",
    "CN=C(Cl)c1ccc(C)cc1": "N,4-dimethylbenzene-1-carboximidoyl chloride",
    # a substituted chain; a perhalo chain with an N locant cites every locant, one without keeps none
    "ClC(=NO)C(=O)c1ccccc1": "N-hydroxy-2-oxo-2-phenylethanimidoyl chloride",
    "FC(F)(F)C(Cl)=Nc1ccccc1": "2,2,2-trifluoro-N-phenylethanimidoyl chloride",
    "FC(F)(F)C(Cl)=S": "trifluoroethanethioyl chloride",
    # each halogen
    "IC(=Nc1ccccc1)c1ccccc1": "N-phenylbenzenecarboximidoyl iodide",
    "FC(=Nc1ccccc1)CCC": "N-phenylbutanimidoyl fluoride",
    # the hydrazonoyl halides the engine named as hydrazinylidene alkanes with the PIN label before the class check
    "CC(Cl)=NNc1ccc(Br)cc1[N+](=O)[O-]": "N-(4-bromo-2-nitrophenyl)ethanehydrazonoyl chloride",
    "CCCC(Br)=NNc1ccc([N+](=O)[O-])cc1": "N-(4-nitrophenyl)butanehydrazonoyl bromide",
}

#: the configuration of the C=N: bare with no numeric locant in the name (an N locant, or a locant inside enclosing
#: marks, is none) and on a 'carbo...' suffix; '(1Z)' on a chain whose name has a numeric locant
STEREO = {
    "C/C(Cl)=N/c1ccccc1": "(Z)-N-phenylethanimidoyl chloride",
    "C/C(Cl)=N\\c1ccccc1": "(E)-N-phenylethanimidoyl chloride",
    "C/C(Cl)=N/c1ccc(Cl)cc1": "(Z)-N-(4-chlorophenyl)ethanimidoyl chloride",
    "CO/N=C(/C)Cl": "(Z)-N-methoxyethanimidoyl chloride",
    "O/N=C(\\Cl)c1ccccc1": "(Z)-N-hydroxybenzenecarboximidoyl chloride",
    "O/N=C(/Cl)c1ccccc1": "(E)-N-hydroxybenzenecarboximidoyl chloride",
    "O/N=C(\\Cl)c1ccc(Cl)cc1": "(Z)-4-chloro-N-hydroxybenzene-1-carboximidoyl chloride",
    "Cl/C(=N\\c1ccccc1)c1cccnc1": "(Z)-N-phenylpyridine-3-carboximidoyl chloride",
    "FC(F)(F)/C(Cl)=N/c1ccccc1": "(1Z)-2,2,2-trifluoro-N-phenylethanimidoyl chloride",
    "CC(=O)/C(Br)=N/Nc1ccc([N+](=O)[O-])cc1": "(1Z)-N-(4-nitrophenyl)-2-oxopropanehydrazonoyl bromide",
}

#: rows with a PIN today that keep name and tier: a ring C=N (the acyl carbon in a ring), a senior acyl chloride ("first
#: in the order of the corresponding acid", the Blue Book: the carboxylic acid before its imidic acid), and the
#: bare parents of the older producer
KEPT = {
    "ClC1=NCCC1": "5-chloro-3,4-dihydro-2H-pyrrole",
    "ClC1=NOCC1": "3-chloro-4,5-dihydro-1,2-oxazole",
    "ClC1=NNC(C)C1": "3-chloro-5-methyl-4,5-dihydro-1H-pyrazole",
    "O=C(Cl)C(Cl)=NNc1ccc([N+](=O)[O-])cc1": "chloro[(4-nitrophenyl)hydrazinylidene]acetyl chloride",
    "N=C(Cl)CCC(=O)Cl": "4-chloro-4-iminobutanoyl chloride",
    "CC(=O)Cl": "acetyl chloride",
    "CC(Cl)=N": "ethanimidoyl chloride",
    "CCC(=N)Cl": "propanimidoyl chloride",
}

#: SMILES -> why the producer declines it (before it names a proxy compound)
DECLINED = {
    # a senior ester the shared list does not read
    "N#COc1ccc(cc1)C(Cl)=Nc1ccccc1": "a cyanate ester",
    "N#CSc1ccc(cc1)C(Cl)=NO": "a thiocyanate ester",
    "COP(C)c1ccc(cc1)C(Cl)=NO": "a phosphinite ester",
    "CB(C)Oc1ccc(cc1)C(Cl)=NO": "a borinate ester",
    # carbonic types: a heteroatom on the acyl carbon
    "CN(C)C(Cl)=NO": "carbonic type (N on the acyl carbon)",
    "CSC(Cl)=NO": "carbonic type (S on the acyl carbon)",
    "COC(Cl)=Nc1ccccc1": "carbonic type (O on the acyl carbon)",
    "ClC(Cl)=Nc1ccccc1": "carbonic type (a second halogen)",
    "ClC(Cl)=S": "carbonic type (thiocarbonyl dichloride)",
    "NC(Cl)=NO": "carbonic type (amino)",
    "ClC(=S)N(C)C": "carbonic type (thiocarbamoyl)",
    "ClC(=S)OC": "carbonic type (thiocarbonate)",
    "O=C(Cl)CCC(Cl)=NO": "an acyl chloride as well",
    "ClS(=O)(=O)CCC(Cl)=NO": "a sulfonyl chloride as well",
    "ClC(=S)c1ccc(C(Cl)=NO)cc1": "a second centre",
    "N#CC(=NO)CCC(Cl)=NO": "an imidoyl cyanide as well",
    "N#CC(Cl)=Nc1ccccc1": "R is a cyano group (a carbonic acid derivative)",
    "N#CC(=S)F": "R is a cyano group (thioyl)",
    "ClC=Nc1ccccc1": "R is a hydrogen atom",
    "ClC1=NCCC1": "the acyl carbon in a ring",
    "O=C(/N=C(\\Cl)C(F)(F)F)c1ccccc1": "an acyl group on the nitrogen",
    "N#C/N=C(\\Cl)c1ccccc1": "a cyano group on the nitrogen",
    "CC(Cl)=NS(=O)(=O)c1ccc(C)cc1": "a sulfonyl group on the nitrogen",
    "CC(Cl)=NP(C)(C)=O": "a phosphorus atom on the nitrogen",
    "FC(=NBr)C(F)(F)F": "a halogen on the nitrogen",
    "CC(=O)ON=C(Cl)c1ccccc1": "an acyl group on the oxygen (an oxime ester)",
    "CN(C)C(=O)ON=C(C)Cl": "a carbamoyl group on the oxygen",
    "CS(=O)(=O)ON=C(C)Cl": "a sulfonyl group on the oxygen",
    "CC(Cl)=NO[Si](C)(C)C": "a silyl group on the oxygen",
    "CC(Cl)=NN=C(C)C": "an azine",
    "CC(Cl)=NNC(C)=O": "an acyl group on the terminal nitrogen",
    "CC(Cl)=NN1CCCC1": "the terminal nitrogen in a ring",
    "CC(Cl)=Nc1cc[nH]c1": "a ring NH",
    "ClC(=NO)c1cccn1C": "a pyrrole-type nitrogen in the ring of R",
    "OC(=O)CCC(Cl)=NO": "an acid",
    "CCOC(=O)CC(Cl)=NO": "an ester",
    "CC(=O)OC(=O)CC(Cl)=NO": "an anhydride",
    "NC(=O)CCC(Cl)=NO": "another amide group",
    "C[C@H](O)C(Cl)=Nc1ccccc1": "a stereocentre",
    "C/C=C/C(Cl)=Nc1ccccc1": "another configured double bond",
    "CC(Cl)=Nc1ccc(cc1)[N+](C)(C)C": "a cation",
    "CC(Cl)=Nc1ccccc1.Cl": "a second part",
    "C[13C](Cl)=Nc1ccccc1": "an isotope label",
    "[CH2]C(Cl)=Nc1ccccc1": "a radical",
    "CC(=[Te])Cl": "a tellurium analogue (not built)",
}

#: the lower-class names of the class the spelling check of the class still fails (the Blue Book)
LOWER_CLASS = {
    "CC(Cl)=Nc1ccccc1": "1-chloro-1-(phenylimino)ethane",
    "CC(Cl)=NNc1ccccc1": "1-chloro-1-(phenylhydrazinylidene)ethane",
    "ON=C(Cl)c1ccccc1": "[chloro(hydroxyimino)methyl]benzene",
    "ClC(=S)c1ccc(Cl)cc1": "1-chloro-4-[chloro(sulfanylidene)methyl]benzene",
}


def _features(smiles: str):
    """What the producer reads of a molecule: its principal group (by the chalcogen of the centre) and the molecule."""
    mol = Chem.MolFromSmiles(smiles)
    group = "imidoyl_halide"
    for atom in mol.GetAtoms():
        if atom.GetDegree() == 1 and atom.GetSymbol() in ("S", "Se") and atom.GetBonds()[0].GetBondTypeAsDouble() == 2:
            group = {"S": "carbothioyl_halide", "Se": "carboselenoyl_halide"}[atom.GetSymbol()]
    return SimpleNamespace(principal_group=group, mol=mol)


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", list(PINS.items()) + list(STEREO.items()))
def test_the_pin(opsin_gate, smiles, name):
    row = _tiered_namer("pin", "pin").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (name, "pin_verified")
    assert name_is_rt_exact(name, smiles)


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", list(PINS.items()) + list(STEREO.items()))
def test_best_effort_gives_the_pin(opsin_gate, smiles, name):
    row = _tiered_namer("pin", "best-effort").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (name, "pin_verified")


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", KEPT.items())
def test_a_pin_of_today_is_kept(opsin_gate, smiles, name):
    for tier in ("pin", "best-effort"):
        row = _tiered_namer("pin", tier).name_tiered(smiles)
        assert (row["name"], row["tier"]) == (name, "pin_verified")


@pytest.mark.parametrize("smiles, why", DECLINED.items())
def test_the_producer_declines_before_it_names_a_proxy(monkeypatch, smiles, why):
    """Each structural guard alone declines: the proxy namer is a stub that would give a name, and is never asked."""
    asked = []
    monkeypatch.setattr(producer, "_strict_name", lambda smi: asked.append(smi) or "N-phenylacetamide")
    assert producer.name_imidoyl_halide_class(_features(smiles)) is None, why
    assert not asked, why


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, why", [(s, w) for s, w in DECLINED.items() if s not in KEPT])
def test_no_class_name_for_a_declined_molecule(opsin_gate, smiles, why):
    row = _tiered_namer("pin", "pin").name_tiered(smiles)
    assert not (row["tier"] == "pin_verified" and any(
        (row["name"] or "").endswith(f"{acyl} {word}") for acyl in ("imidoyl", "hydrazonoyl", "thioyl", "selenoyl")
        for word in ("fluoride", "chloride", "bromide", "iodide"))), (why, row)


def test_a_piece_of_the_callers_molecule_is_not_named(monkeypatch):
    """A nested call names a piece of the caller's molecule (the benzene substituent walk asks for the -N=C(R)Cl
    branch): the producer declines it, so the piece keeps the name it had."""
    import orthonym.namer
    asked = []
    monkeypatch.setattr(producer, "_strict_name", lambda smi: asked.append(smi) or "N-phenylacetamide")
    monkeypatch.setattr(orthonym.namer, "_caller_input", lambda: "CC(Cl)=Nc1ccc(cc1)C(C)(C)C")
    assert producer.name_imidoyl_halide_class(_features("CC(Cl)=Nc1ccccc1")) is None
    assert not asked
    monkeypatch.setattr(orthonym.namer, "_caller_input", lambda: "CC(Cl)=Nc1ccccc1")
    assert producer.name_imidoyl_halide_class(_features("CC(Cl)=Nc1ccccc1")) == "N-phenylethanimidoyl chloride"


@pytest.mark.parametrize("record, holds", [("record_non_pin_fragment", "holds_non_pin_record"),
                                           ("record_non_pin_label", "holds_non_pin_record"),
                                           ("record_uncertified_pin_name", None)])
def test_a_proxy_name_below_the_pin_keeps_the_class_name_below_it(monkeypatch, record, holds):
    """A proxy name the strict path recorded as never a PIN's (a part the general engine built, a label below the PIN,
    an uncertified PIN form) passes that record to the class name built from it."""
    from orthonym.metrics import provenance

    def strict(smi):
        getattr(provenance, record)("N-phenylacetamide")
        return "N-phenylacetamide"

    provenance.clear_provenance()
    try:
        monkeypatch.setattr(producer, "_strict_name", strict)
        name = producer.name_imidoyl_halide_class(_features("CC(Cl)=Nc1ccccc1"))
        assert name == "N-phenylethanimidoyl chloride"
        if holds:
            assert getattr(provenance, holds)(name)
        else:
            assert name in provenance.get_provenance()["uncertified_pin_names"]
    finally:
        provenance.clear_provenance()


@pytest.mark.parametrize("smiles, name", list(PINS.items()) + list(STEREO.items()))
def test_the_class_check_passes_the_class_name(smiles, name):
    from orthonym.validation.spelling.checks_imidoyl_pseudohalide import imidoyl_pseudohalide_class_check
    assert imidoyl_pseudohalide_class_check(Chem.MolFromSmiles(smiles), name) is None


@pytest.mark.parametrize("smiles, name", LOWER_CLASS.items())
def test_the_class_check_still_fails_a_lower_class_name(smiles, name):
    from orthonym.validation.spelling.checks_imidoyl_pseudohalide import imidoyl_pseudohalide_class_check
    assert imidoyl_pseudohalide_class_check(Chem.MolFromSmiles(smiles), name) is not None


@pytest.mark.parametrize("amide, suffix, substituted, acyl", [
    ("N-phenylacetamide", "imidoyl", False, ("N-phenylethanimidoyl", True)),
    ("N-phenylacetamide", "hydrazonoyl", False, ("N-phenylethanehydrazonoyl", True)),
    ("2-oxopropanamide", "hydrazonoyl", False, ("2-oxopropanehydrazonoyl", True)),
    ("N-hydroxy-2-methylpropanamide", "imidoyl", False, ("N-hydroxy-2-methylpropanimidoyl", True)),
    ("N-phenylbut-2-enamide", "imidoyl", False, ("N-phenylbut-2-enimidoyl", True)),
    ("N-hydroxybenzamide", "imidoyl", False, ("N-hydroxybenzenecarboximidoyl", False)),
    ("4-chloro-N-hydroxybenzamide", "imidoyl", True, ("4-chloro-N-hydroxybenzene-1-carboximidoyl", False)),
    ("N-(4-nitrophenyl)benzamide", "hydrazonoyl", False, ("N-(4-nitrophenyl)benzenecarbohydrazonoyl", False)),
    ("N-phenylpyridine-3-carboxamide", "imidoyl", False, ("N-phenylpyridine-3-carboximidoyl", False)),
    ("N-hydroxycyclohexanecarboxamide", "imidoyl", False, ("N-hydroxycyclohexanecarboximidoyl", False)),
    # declined: a multiplied suffix, the other retained names, a lettered N with a prime, another suffix, and a ring
    # whose locants do not say what the structure says
    ("butanediamide", "imidoyl", False, None),
    ("benzene-1,4-dicarboxamide", "imidoyl", True, None),
    ("N-methylformamide", "imidoyl", False, None),
    ("N,N'-dimethyloxamide", "imidoyl", False, None),
    ("N-phenylcyanamide", "imidoyl", False, None),
    ("N'-phenylbenzohydrazide", "hydrazonoyl", False, None),
    ("N'-methylpyridine-3-carboxamide", "imidoyl", False, None),
    ("N-phenylethanethioamide", "imidoyl", False, None),
    ("benzenesulfonamide", "imidoyl", False, None),
    ("N-hydroxybenzamide", "imidoyl", True, None),
    ("4-chlorobenzamide", "imidoyl", False, None),
])
def test_the_acyl_group_from_the_amide_name(amide, suffix, substituted, acyl):
    assert producer._acyl_from_amide(amide, suffix, substituted) == acyl


@pytest.mark.parametrize("halide, word, suffix, substituted, acyl", [
    ("trifluoroacetyl chloride", "chloride", "thioyl", False, ("trifluoroethanethioyl", True)),
    ("oxo(phenyl)acetyl chloride", "chloride", "thioyl", False, ("oxo(phenyl)ethanethioyl", True)),
    ("propanoyl chloride", "chloride", "selenoyl", False, ("propaneselenoyl", True)),
    ("2,4-dichloro-5-methylbenzoyl chloride", "chloride", "thioyl", True,
     ("2,4-dichloro-5-methylbenzene-1-carbothioyl", False)),
    ("benzoyl chloride", "chloride", "selenoyl", False, ("benzenecarboselenoyl", False)),
    ("pyridine-2-carbonyl chloride", "chloride", "thioyl", False, ("pyridine-2-carbothioyl", False)),
    ("formyl chloride", "chloride", "thioyl", False, None),
    ("oxamoyl chloride", "chloride", "thioyl", False, None),
    ("carbonocyanidoyl fluoride", "fluoride", "thioyl", False, None),
    ("acetyl chloride", "bromide", "thioyl", False, None),
    ("ethyl 3-chloro-3-oxopropanoate", "chloride", "thioyl", False, None),
])
def test_the_acyl_group_from_the_acyl_halide_name(halide, word, suffix, substituted, acyl):
    assert producer._acyl_from_acyl_halide(halide, word, suffix, substituted) == acyl


@pytest.mark.parametrize("text, cited", [
    ("N-(4-chlorophenyl)ethanimidoyl chloride", False),
    ("N-hydroxyethanimidoyl chloride", False),
    ("2,2,2-trifluoro-N-phenylethanimidoyl chloride", True),
    ("N-phenylbut-2-enimidoyl chloride", True),
])
def test_a_numeric_locant_outside_enclosing_marks(text, cited):
    assert producer._numeric_locant_at_top(text) is cited
