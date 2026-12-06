"""A ring parent whose every substitutable position holds the same halogen omits the locants of that halogen.

Heading "Omission of locants", the Blue Book: "All locants are omitted in compounds or substituent
groups in which all substitutable positions are completely substituted or modified, for example, by hydro, in the same
way. Except for hydrogen atoms attached to chalcogen atoms, such as in acids, alcohols, and to the carbon atoms of formyl
groups (aldehydes), all hydrogen atoms are considered substitutable"; 'heptafluorobutanoic acid (PIN)'.

Only the names in which no locant is left once those locants go are changed (or a lone '1' on benzene, which no isomer
needs). When the parent or a suffix keeps a locant the structure needs ('2,4,6-trichloro-1,3,5-triazine',
'2,3,5,6-tetrafluorobenzene-1,4-dicarboxylic acid'), the book cites the prefix locants in '1,2,3-trimethyltrisulfan-
2-ium (PIN)' and omits them in 'heptamethyltrisilan-2-ylium (PIN)'; the engine's ruling "an
essential locant left restores them all" (test_p14_3_4_5_parent_scope.py) stands, and those names are not changed.
"""
import pytest
from rdkit import Chem

from orthonym.assembly.locant_omission import uniformly_halogenated_ring
from orthonym.assembly.uniform_halogen_twin import locant_free_spelling
from orthonym.cli import _tiered_namer
from orthonym.validation.spelling.checks_perhalo_ring_locant import perhalo_ring_locant_check
from orthonym.validation.spelling.uniform_halogen_class import _multiplier, uniform_halogen_class

pytestmark = pytest.mark.opsin_gate


@pytest.mark.parametrize("smiles, name", [
    # the cited form was labelled a PIN (the parent is not in the old word table)
    ("C12=C3C4=C(C(=C1C(=C(C(=C2C(=C(C3=C(C(=C4F)F)F)F)F)F)F)F)F)F", "decafluoropyrene"),
    ("Brc2c1Oc3c(Oc1c(Br)c(Br)c2Br)c(Br)c(Br)c(Br)c3Br", "octabromooxanthrene"),
    ("C1(C(C(C(OC(C1(F)F)(F)F)(F)F)(F)F)(F)F)(F)F", "dodecafluorooxepane"),
    ("Fc1c(F)c(F)c(F)c(S)c1F", "pentafluorobenzenethiol"),
    # the cited form was declined at the PIN tier and nothing else was built
    ("C12=C(C(=C(C(=C1Cl)Cl)Cl)Cl)C(=C(C(=C2Cl)Cl)Cl)Cl", "octachloronaphthalene"),
    ("C1(=C(C(=NC(=C1Cl)Cl)Cl)Cl)Cl", "pentachloropyridine"),
    ("C1(=C(C(=C(C(=C1F)F)F)F)F)O", "pentafluorophenol"),
    ("C1(=C(C(=C(C(=C1F)F)F)F)F)C(=O)O", "pentafluorobenzoic acid"),
    ("C1(=C(C(=C(C(=C1F)F)S(=O)(=O)O)F)F)F", "pentafluorobenzenesulfonic acid"),
    # every position modified by hydro and then substituted alike ('decahydronaphthalene (PIN)')
    ("FC12C(F)(F)C(F)(F)C(F)(F)C(F)(F)C1(F)C(F)(F)C(F)(F)C(F)(F)C2(F)F", "octadecafluorodecahydronaphthalene"),
    # one suffix on a ring with one kind of substitutable hydrogen needs no locant ('pyrazinecarboxylic acid (PIN)',
    #)
    ("OC(=O)c1nc(Cl)c(Cl)nc1Cl", "trichloropyrazinecarboxylic acid"),
    ("OC(=O)C1(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C1(F)F", "undecafluorocyclohexanecarboxylic acid"),
    # the hydrogen of a peroxol sits on a chalcogen ('ethaneperoxol (PIN)')
    ("OOc1c(F)c(F)c(F)c(F)c1F", "pentafluorobenzeneperoxol"),
])
def test_a_uniformly_halogenated_ring_omits_its_locants(opsin_gate, smiles, name):
    for tier in ("pin", "best-effort"):
        row = _tiered_namer("pin", tier).name_tiered(smiles)
        assert (row["name"], row["tier"], row["is_pin"]) == (name, "pin_verified", True), (tier, row["name"])
        # the twin is a respelling of the producer's name: the producer's record follows it
        assert row["producer"], tier


@pytest.mark.parametrize("smiles, name", [
    ("Fc1c(F)c(F)c(F)c(F)c1F", "hexafluorobenzene"),
    # a locant the structure needs stays, so every locant is cited (engine ruling, contested in the book)
    ("C1(=NC(=NC(=N1)Cl)Cl)Cl", "2,4,6-trichloro-1,3,5-triazine"),
    ("OC(=O)c1c(F)c(F)c(C(=O)O)c(F)c1F", "2,3,5,6-tetrafluorobenzene-1,4-dicarboxylic acid"),
    ("FC(F)(F)C(F)(F)C(F)(F)O", "1,1,2,2,3,3,3-heptafluoropropan-1-ol"),
    # partial substitution: the N-H atoms are substitutable
    ("Nc1c(F)c(F)c(F)c(F)c1F", "2,3,4,5,6-pentafluoroaniline"),
    ("NC(=O)c1c(F)c(F)c(F)c(F)c1F", "2,3,4,5,6-pentafluorobenzamide"),
    # not in the same way: another prefix, another ring system
    ("OC(=O)c1c(O)c(Br)c(Br)c(Br)c1Br", "2,3,4,5-tetrabromo-6-hydroxybenzoic acid"),
    ("Fc1c(F)c(F)c2c(F)c(F)c(-c3c(F)c(F)c(F)c(F)c3F)c(F)c2c1F",
     "1,2,3,4,5,6,8-heptafluoro-7-(pentafluorophenyl)naphthalene"),
    ("CC(=O)c1c(F)c(F)c(F)c(F)c1F", "1-(pentafluorophenyl)ethan-1-one"),
    # an oxime keeps its N locant ('N-hydroxypropan-1-imine (PIN)'), so every locant is cited
    ("ON=C1C(Cl)(Cl)C(Cl)(Cl)C(Cl)(Cl)C(Cl)(Cl)C1(Cl)Cl", "2,2,3,3,4,4,5,5,6,6-decachloro-N-hydroxycyclohexan-1-imine"),
    ("ON=C1C(F)(F)C(F)(F)C1(F)F", "2,2,3,3,4,4-hexafluoro-N-hydroxycyclobutan-1-imine"),
    # the suffix locant is essential on pyridine
    ("Oc1c(F)c(F)nc(F)c1F", "2,3,5,6-tetrafluoropyridin-4-ol"),
    # a descriptor that needs a locant: "all locants must be specified and none are omitted" (the Blue Book)
    ("C1(=C(C(=[14C](C(=C1Cl)Cl)O)Cl)Cl)Cl", "2,3,4,5,6-pentachloro(1-14C)phenol"),
    # a fusion descriptor stays in the name (contested, as a locant left)
    ("Clc1c(Cl)c(Cl)c2c(c1Cl)oc1c(Cl)c(Cl)c(Cl)c(Cl)c12", "1,2,3,4,6,7,8,9-octachlorodibenzo[b,d]furan"),
])
def test_names_outside_the_forced_class_are_unchanged(opsin_gate, smiles, name):
    for tier in ("pin", "best-effort"):
        assert _tiered_namer("pin", tier).name_tiered(smiles)["name"] == name, tier


def test_the_class_is_decided_on_the_structure():
    def found(smiles):
        return uniformly_halogenated_ring(Chem.MolFromSmiles(smiles))
    assert found("Oc1c(F)c(F)c(F)c(F)c1F") == ("fluoro", 5, True)
    assert found("Clc1nc(Cl)c(Cl)c(Cl)c1Cl") == ("chloro", 5, False)
    # pyrazine has one kind of substitutable hydrogen: 'pyrazinecarboxylic acid (PIN)'
    assert found("OC(=O)c1nc(Cl)c(Cl)nc1Cl") == ("chloro", 3, True)
    assert found("Oc1c(F)c(F)nc(F)c1F") == ("fluoro", 4, False)    # pyridine: three kinds
    # out of the class: a stereodescriptor, an isotope, an N-H, a second ring system, a halogen off the ring, two
    # kinds of suffix group, an oxime (its -OH is on N, not on a ring carbon)
    for smiles in ("F[C@]12C(F)(F)C(F)(F)C(F)(F)C(F)(F)[C@@]1(F)C(F)(F)C(F)(F)C(F)(F)C2(F)F",
                   "Clc1c(Cl)c(Cl)c([14CH0]O)c(Cl)c1Cl", "Nc1c(F)c(F)c(F)c(F)c1F",
                   "Fc1c(F)c(F)c(-c2c(F)c(F)c(F)c(F)c2F)c(F)c1F", "FC(F)(F)c1c(F)c(F)c(F)c(F)c1F",
                   "OC(=O)c1c(O)c(Br)c(Br)c(Br)c1Br", "ON=C1C(F)(F)C(F)(F)C1(F)F"):
        assert found(smiles) is None, smiles


_CLASS_ROWS = [
    "Oc1c(F)c(F)c(F)c(F)c1F", "Clc1nc(Cl)c(Cl)c(Cl)c1Cl", "OC(=O)c1nc(Cl)c(Cl)nc1Cl", "Oc1c(F)c(F)nc(F)c1F",
    "OOc1c(F)c(F)c(F)c(F)c1F", "FC12C(F)(F)C(F)(F)C(F)(F)C(F)(F)C1(F)C(F)(F)C(F)(F)C(F)(F)C2(F)F",
    "OC(=O)C1(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C1(F)F", "O=C1C(F)(F)C(F)(F)C1(F)F", "FN1C(F)(F)C(F)(F)OC(F)(F)C1(F)F",
    "C12=C3C4=C(C(=C1C(=C(C(=C2C(=C(C3=C(C(=C4F)F)F)F)F)F)F)F)F)F", "Clc1c(Cl)c(Cl)c2c(c1Cl)oc1c(Cl)c(Cl)c(Cl)c(Cl)c12",
    "F[C@]12C(F)(F)C(F)(F)C(F)(F)C(F)(F)[C@@]1(F)C(F)(F)C(F)(F)C(F)(F)C2(F)F", "Clc1c(Cl)c(Cl)c([14CH0]O)c(Cl)c1Cl",
    "Nc1c(F)c(F)c(F)c(F)c1F", "Fc1c(F)c(F)c(-c2c(F)c(F)c(F)c(F)c2F)c(F)c1F", "FC(F)(F)c1c(F)c(F)c(F)c(F)c1F",
    "OC(=O)c1c(O)c(Br)c(Br)c(Br)c1Br", "ON=C1C(F)(F)C(F)(F)C1(F)F", "Oc1c(O)c(Br)c(Br)c(Br)c1Br",
    "N#Cc1c(F)c(F)c(F)c(F)c1F", "O=Cc1c(Cl)c(Cl)c(Cl)c(Cl)c1Cl", "OS(=O)(=O)c1c(F)c(F)c(F)c(F)c1F",
    "[O-]c1c(F)c(F)c(F)c(F)c1F", "Oc1c(F)c(F)c(F)c(F)c1F.Cl", "Sc1c(Cl)c(Cl)c(Cl)c(Cl)c1Cl",
    # a halogen on a ring N or P that the parent gives back no hydrogen for (indicated hydrogen, lambda convention)
    "C1(=C(N(C(=C1Cl)Cl)Cl)Cl)Cl", "N1=P(N=P(N=P1(Cl)Cl)(Cl)Cl)(Cl)Cl", "C1(=NC(=NP(=N1)(Cl)Cl)Cl)Cl",
    "C1(=O)N(C(=O)N(C(=O)N1Cl)Cl)Cl"]


def test_the_spelling_package_and_the_namer_decide_the_class_alike():
    # two readings, neither importing the other: the check's own RDKit one and the namer's
    for smiles in _CLASS_ROWS:
        mol = Chem.MolFromSmiles(smiles)
        assert uniform_halogen_class(mol) == uniformly_halogenated_ring(mol), smiles


def test_the_multipliers_are_the_simple_ones():
    from orthonym.data.chain_names import multiplying_prefix
    assert all(_multiplier(n) == multiplying_prefix(n) for n in range(2, 100))


def test_only_the_forced_form_loses_its_locants():
    assert locant_free_spelling("2,3,4,5,6-pentafluorobenzene-1-thiol", ("fluoro", 5, True)) == "pentafluorobenzenethiol"
    assert locant_free_spelling("2,3,4,5,6-pentafluorobenzoic acid", ("fluoro", 5, True)) == "pentafluorobenzoic acid"
    # a locant or a fusion descriptor left: the name keeps every locant
    assert locant_free_spelling("2,4,6-trichloro-1,3,5-triazine", ("chloro", 3, False)) is None
    assert locant_free_spelling("2,3,5,6-tetrafluoropyridin-4-ol", ("fluoro", 4, False)) is None
    assert locant_free_spelling("1,2,3,4,6,7,8,9-octachlorodibenzo[b,d]furan", ("chloro", 8, False)) is None
    # a letter locant left is a locant the structure needs
    assert locant_free_spelling("2,2,3,3-tetrafluoro-N-hydroxycyclobutan-1-imine", ("fluoro", 4, True)) is None
    assert locant_free_spelling("3,5,6-trichloro-N,N-dimethylpyrazine-2-carboxamide", ("chloro", 3, True)) is None
    # the locant set must have one entry for each halogen atom
    assert locant_free_spelling("2,3,4,5-pentafluorophenol", ("fluoro", 5, True)) is None


def test_the_cited_form_of_any_ring_parent_is_read_with_the_structure():
    mol = Chem.MolFromSmiles("C12=C3C4=C(C(=C1C(=C(C(=C2C(=C(C3=C(C(=C4F)F)F)F)F)F)F)F)F)F")
    cited = "1,2,3,4,5,6,7,8,9,10-decafluoropyrene"
    assert perhalo_ring_locant_check(mol, cited) is not None
    assert perhalo_ring_locant_check(mol, "decafluoropyrene") is None
    assert perhalo_ring_locant_check(None, cited) is None     # 'pyrene' is not in the word table
    triazine = Chem.MolFromSmiles("C1(=NC(=NC(=N1)Cl)Cl)Cl")
    assert perhalo_ring_locant_check(triazine, "2,4,6-trichloro-1,3,5-triazine") is None


_OCTACHLORO = "C12=C(C(=C(C(=C1Cl)Cl)Cl)Cl)C(=C(C(=C2Cl)Cl)Cl)Cl"
_CITED = "1,2,3,4,5,6,7,8-octachloronaphthalene"


def _twin(name, smiles, caller, *, component=False, recorded=(), parsed=None, monkeypatch=None):
    import contextvars

    from orthonym import namer
    from orthonym.assembly import uniform_halogen_twin as twin
    from orthonym.metrics import provenance as pv
    if parsed is not None:
        import orthonym.validation.opsin_roundtrip as rt
        monkeypatch.setattr(rt, "opsin_parse", lambda name, *a, **k: parsed)

    def run():
        pv.clear_provenance()
        for part in recorded:
            pv.record_non_pin_label(part)
        if component:
            twin.COMPONENT_FRAME.set(True)
        namer._CALLER_INPUT.smiles = caller
        try:
            return twin.uniform_halogen_name(name, smiles)
        finally:
            namer._CALLER_INPUT.smiles = None
    return contextvars.copy_context().run(run)


@pytest.mark.opsin_gate
def test_the_twin_is_made_for_the_callers_input_only(opsin_gate, monkeypatch):
    assert _twin(_CITED, _OCTACHLORO, _OCTACHLORO) == "octachloronaphthalene"
    # another drawing named for the input, an adduct component, a name below the PIN: the name is kept
    assert _twin(_CITED, _OCTACHLORO, _OCTACHLORO + ".Cl") == _CITED
    assert _twin(_CITED, _OCTACHLORO, _OCTACHLORO, component=True) == _CITED
    assert _twin(_CITED, _OCTACHLORO, _OCTACHLORO, recorded=[_CITED]) == _CITED


def test_the_twin_must_read_back_to_the_input(monkeypatch):
    # OPSIN reads the locant-free form to another structure: the name is kept
    assert _twin(_CITED, _OCTACHLORO, _OCTACHLORO, parsed="Clc1ccccc1", monkeypatch=monkeypatch) == _CITED
