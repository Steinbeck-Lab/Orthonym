"""A ring completely substituted by one kind of suffix group omits the suffix locants.

Heading "Omission of locants" (the Blue Book): "All locants are omitted in compounds or substituent groups in which
all substitutable positions are completely substituted or modified, for example, by hydro, in the same way. Except for
hydrogen atoms attached to chalcogen atoms, such as in acids, alcohols, and to the carbon atoms of formyl groups
(aldehydes), all hydrogen atoms are considered substitutable"; 'benzenehexol (PIN)'. The rule names no kind of
group, so a suffix group counts: 'benzenehexacarboxylic acid', 'cyclopropanetrione' (a ring CH2 modified by '=O'),
'cyclobutanoctol' (each CH2 carries two). A locant the parent still needs keeps all of them ('1,3,5-triazine-2,4,6-
tricarbonitrile', the Blue Book), and an N-H left is substitutable ('pyrazine-2,3,5,6-tetracarboxamide').
"""
import pytest
from rdkit import Chem

from orthonym.assembly import locant_omission as lo
from orthonym.cli import _tiered_namer
from orthonym.validation.spelling import uniform_halogen_class as uhc
from orthonym.validation.spelling.checks_group_count import _name_group
from orthonym.validation.spelling.checks_perhalo_ring_locant import perhalo_ring_locant_check

POSITIVE = {
    "OC(=O)c1c(C(O)=O)c(C(O)=O)c(C(O)=O)c(C(O)=O)c1C(O)=O": "benzenehexacarboxylic acid",
    "N#Cc1c(C#N)c(C#N)c(C#N)c(C#N)c1C#N": "benzenehexacarbonitrile",
    "Sc1c(S)c(S)c(S)c(S)c1S": "benzenehexathiol",
    "OS(=O)(=O)c1c(S(O)(=O)=O)c(S(O)(=O)=O)c(S(O)(=O)=O)c(S(O)(=O)=O)c1S(O)(=O)=O": "benzenehexasulfonic acid",
    "ClC(=O)c1c(C(Cl)=O)c(C(Cl)=O)c(C(Cl)=O)c(C(Cl)=O)c1C(Cl)=O": "benzenehexacarbonyl hexachloride",
    "ClS(=O)(=O)c1c(S(Cl)(=O)=O)c(S(Cl)(=O)=O)c(S(Cl)(=O)=O)c(S(Cl)(=O)=O)c1S(Cl)(=O)=O": "benzenehexasulfonyl hexachloride",
    "OC(=O)c1nc(C(O)=O)c(C(O)=O)nc1C(O)=O": "pyrazinetetracarboxylic acid",
    "N#Cc1nc(C#N)c(C#N)nc1C#N": "pyrazinetetracarbonitrile",
    "OC(=O)c1oc(C(O)=O)c(C(O)=O)c1C(O)=O": "furantetracarboxylic acid",
    "O=Cc1oc(C=O)c(C=O)c1C=O": "furantetracarbaldehyde",
    "OC(=O)c1sc(C(O)=O)c(C(O)=O)c1C(O)=O": "thiophenetetracarboxylic acid",
    "N#CC1(C#N)OC1(C#N)C#N": "oxiranetetracarbonitrile",
    "O=C1OC1=O": "oxiranedione",
    "O=C1C(=O)C1=O": "cyclopropanetrione",
    "O=C1C(=O)C(=O)C(=O)C1=O": "cyclopentanepentone",
    "O=C1C(=O)C(=O)C(=O)C(=O)C1=O": "cyclohexanehexone",
    "S=C1C(=S)C(=S)C(=S)C(=S)C1=S": "cyclohexanehexathione",
    "O=C1OC(=O)C(=O)C1=O": "oxolanetetrone",
    "OC(=O)C1(C(O)=O)C(C(O)=O)(C(O)=O)C1(C(O)=O)C(O)=O": "cyclopropanehexacarboxylic acid",
    # gem-diols; the 'e' before a vowel-initial complete suffix goes (the Blue Book)
    "OC1(O)C(O)(O)C(O)(O)C1(O)O": "cyclobutanoctol",
    "OC1(O)C(O)(O)C(O)(O)C(O)(O)C1(O)O": "cyclopentanedecol",
    "OC1(O)C(O)(O)C(O)(O)C(O)(O)C(O)(O)C1(O)O": "cyclohexanedodecol",
    "Oc1c(O)c(O)c2c(O)c(O)c(O)c(O)c2c1O": "naphthalenoctol",
    "C12=C3C(=C(C(=C1C(=C(C2=C(C(=C3O)O)O)O)O)O)O)O": "acenaphthylenoctol",
}
IONS = {
    "[O-]C(=O)c1c(C([O-])=O)c(C([O-])=O)c(C([O-])=O)c(C([O-])=O)c1C([O-])=O": "benzenehexacarboxylate",
    "[Na+].[Na+].[Na+].[Na+].[Na+].[Na+].[O-]C(=O)c1c(C([O-])=O)c(C([O-])=O)c(C([O-])=O)c(C([O-])=O)c1C([O-])=O":
        "hexasodium benzenehexacarboxylate",
    "[Ca+2].[Ca+2].[Ca+2].[O-]C(=O)c1c(C([O-])=O)c(C([O-])=O)c(C([O-])=O)c(C([O-])=O)c1C([O-])=O":
        "tricalcium benzenehexacarboxylate",
    "[Na+].[Na+].[Na+].[Na+].[Na+].[Na+].[O-]S(=O)(=O)c1c(S([O-])(=O)=O)c(S([O-])(=O)=O)c(S([O-])(=O)=O)"
    "c(S([O-])(=O)=O)c1S([O-])(=O)=O": "hexasodium benzenehexasulfonate",
    # each ion is its own unit: the cation keeps its locant
    "[O-]C(=O)c1oc(C([O-])=O)c(C([O-])=O)c1C([O-])=O.c1cc[nH+]cc1.c1cc[nH+]cc1.c1cc[nH+]cc1.c1cc[nH+]cc1":
        "tetrakis(pyridin-1-ium) furantetracarboxylate",
}
UNCHANGED = {
    # an N-H is substitutable
    "NC(=O)c1nc(C(N)=O)c(C(N)=O)nc1C(N)=O": "pyrazine-2,3,5,6-tetracarboxamide",
    # a locant the parent needs keeps all of them
    "N#Cc1nc(C#N)nc(C#N)n1": "1,3,5-triazine-2,4,6-tricarbonitrile",
    "O=C1OC(=O)c2c1c1C(=O)OC(=O)c21": "cyclobuta[1,2-c:3,4-c']difuran-1,3,4,6-tetrone",
    # a C-H is left on every ring carbon
    "OC1C(O)C(O)C(O)C(O)C1O": "cyclohexane-1,2,3,4,5,6-hexol",
    # the benzene writer already omits them
    "Oc1c(O)c(O)c(O)c(O)c1O": "benzenehexol",
    # an ester's alkyl group is another unit, with substitutable hydrogen
    "COC(=O)c1oc(C(=O)OC)c(C(=O)OC)c1C(=O)OC": "tetramethyl furan-2,3,4,5-tetracarboxylate",
    # a part-ionised anion is no anion of the completely substituted parent (both isomers share one InChIKey)
    "[Na+].[Na+].[Na+].OC(=O)c1c(C([O-])=O)c(C(O)=O)c(C([O-])=O)c(C(O)=O)c1C([O-])=O":
        "trisodium 2,4,6-tricarboxybenzene-1,3,5-tricarboxylate",
    "[Na+].[Na+].[Na+].OC(=O)c1c(C(O)=O)c(C(O)=O)c(C([O-])=O)c(C([O-])=O)c1C([O-])=O":
        "trisodium 4,5,6-tricarboxybenzene-1,2,3-tricarboxylate",
    "[Na+].OC(=O)c1c(C(O)=O)c(C(O)=O)c(C(O)=O)c(C(O)=O)c1C([O-])=O": "sodium 2,3,4,5,6-pentacarboxybenzoate",
    # a cation keeps its own locants (its N-H and C-H are substitutable), whatever its anion's word does
    "C1C[NH2+]CC[NH2+]1.[S-]c1nnc([S-])s1": "piperazine-1,4-diium 1,3,4-thiadiazole-2,5-bis(thiolate)",
    # a sulfonyl halide beside a senior suffix stays in the prefix class
    "OC(=O)c1c(S(Cl)(=O)=O)c(S(Cl)(=O)=O)c(S(Cl)(=O)=O)c(S(Cl)(=O)=O)c1S(Cl)(=O)=O":
        "pentakis(chlorosulfonyl)benzoic acid",
    # more groups than the group-count check reads from an elided multiplier ('icosol'): no class
    "OC1(O)" + "C(O)(O)" * 9 + "C1(O)O":
        "cycloundecane-1,1,2,2,3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11-docosol",
}


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [*POSITIVE.items(), *IONS.items()])
def test_a_ring_completely_substituted_by_one_suffix_group_omits_the_locants(opsin_gate, smiles, name):
    for tier in ("pin", "best-effort"):
        row = _tiered_namer("pin", tier).name_tiered(smiles)
        assert (row["name"], row["tier"]) == (name, "pin_verified"), (tier, row["name"], row["tier"])


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", UNCHANGED.items())
def test_names_that_keep_their_locants(opsin_gate, smiles, name):
    for tier in ("pin", "best-effort"):
        assert _tiered_namer("pin", tier).name_tiered(smiles)["name"] == name, tier


@pytest.mark.parametrize("smiles", [*POSITIVE, *UNCHANGED, "NC(=O)c1ccccc1", "CC1=C(C)C(=O)C(C)=C(C)C1=O",
                                    "FC(F)(F)c1c(C(F)(F)F)c(C(F)(F)F)c(C(F)(F)F)c(C(F)(F)F)c1C(F)(F)F",
                                    "O=C(O)C1=C(C(=O)O)C(=O)C1=O", "OOc1c(OO)c(OO)c(OO)c(OO)c1OO",
                                    "Cc1nc(C)c(C)nc1C", "[2H]C(=O)c1oc(C=O)c(C=O)c1C=O"])
def test_the_two_readings_of_the_class_agree(smiles):
    mol = Chem.MolFromSmiles(smiles)
    assert lo.uniform_suffix_ring(mol) == uhc.uniform_suffix_class(mol)
    assert lo.SUFFIX_CLASS == uhc.SUFFIX_CLASS


def test_the_class():
    found = uhc.uniform_suffix_class
    assert found(Chem.MolFromSmiles("O=C1C(=O)C1=O")) == (uhc.SUFFIX_CLASS, 3, False)
    assert found(Chem.MolFromSmiles("OC1(O)C(O)(O)C(O)(O)C1(O)O")) == (uhc.SUFFIX_CLASS, 8, False)
    for smiles in ("NC(=O)c1nc(C(N)=O)c(C(N)=O)nc1C(N)=O",     # N-H left
                   "O=C(O)C1=C(C(=O)O)C(=O)C1=O",              # two kinds of group
                   "Cc1nc(C)c(C)nc1C",                         # no suffix group: the prefix class's
                   "OC1C(O)C(O)C(O)C(O)C1O",                   # C-H left
                   "[2H]C(=O)c1oc(C=O)c(C=O)c1C=O",            # an isotope
                   "FC(F)(F)OC(=O)c1oc(C(=O)OC(F)(F)F)c(C(=O)OC(F)(F)F)c1C(=O)OC(F)(F)F"):  # an ester
        assert found(Chem.MolFromSmiles(smiles)) is None, smiles


def test_a_salt_of_the_class():
    salt = uhc.salt_class
    full = Chem.MolFromSmiles("[Na+].[Na+].[Na+].[Na+].[Na+].[Na+].[O-]C(=O)c1c(C([O-])=O)c(C([O-])=O)c(C([O-])=O)"
                              "c(C([O-])=O)c1C([O-])=O")
    part = Chem.MolFromSmiles("[Na+].[Na+].[Na+].OC(=O)c1c(C([O-])=O)c(C(O)=O)c(C([O-])=O)c(C(O)=O)c1C([O-])=O")
    decide = lambda m: uhc.uniform_halogen_class(m) or uhc.uniform_suffix_class(m)  # noqa: E731
    assert salt(full, decide=decide) == (uhc.SUFFIX_CLASS, 6, False)
    assert salt(part, decide=decide) is None


def test_the_spelling():
    cls = (uhc.SUFFIX_CLASS, 6, False)
    spell = uhc.locant_free_spelling
    assert spell("benzene-1,2,3,4,5,6-hexacarboxylic acid", cls) == "benzenehexacarboxylic acid"
    assert spell("cyclohexane-1,2,3,4,5,6-hexone", cls) == "cyclohexanehexone"
    assert spell("benzene-1,2,3,4,5,6-hexacarbonyl hexachloride", cls) == "benzenehexacarbonyl hexachloride"
    assert spell("hexasodium benzene-1,2,3,4,5,6-hexacarboxylate", cls, ion_word=True) == \
        "hexasodium benzenehexacarboxylate"
    assert spell("hexakis(pyridin-1-ium) benzene-1,2,3,4,5,6-hexacarboxylate", cls, ion_word=True) == \
        "hexakis(pyridin-1-ium) benzenehexacarboxylate"
    # the multiplier must be the one for n; a locant left keeps them all
    assert spell("benzene-1,2,3,4,5,6-pentacarboxylic acid", cls) is None
    assert spell("cyclohexa-2,5-diene-1,2,3,4,5,6-hexone", cls) is None
    assert spell("1H-indene-1,2,3,4,5,6-hexol", cls) is None
    assert spell("2,3,4,5,6,7-hexachloro-benzene", cls) is None
    # only an anion word ('...ate', '...ide') is spelt: a cation keeps its own locants
    assert spell("piperazine-1,4-diium 1,3,4-thiadiazole-2,5-bis(thiolate)", (uhc.SUFFIX_CLASS, 2, False),
                 ion_word=True) is None
    # a bracket or a letter locant left keeps them all
    assert uhc._suffix_spelling("spiro[cyclobutane-cyclopropane]-1,1,2,2-tetrol", 4) is None
    assert spell("benzene-1,2,3,4,5,6-hexacarbothioic S-acid", cls) is None


def test_the_cited_form_is_no_pin():
    mol = Chem.MolFromSmiles("OC(=O)c1c(C(O)=O)c(C(O)=O)c(C(O)=O)c(C(O)=O)c1C(O)=O")
    assert perhalo_ring_locant_check(mol, "benzene-1,2,3,4,5,6-hexacarboxylic acid") is not None
    assert perhalo_ring_locant_check(mol, "benzenehexacarboxylic acid") is None
    amide = Chem.MolFromSmiles("NC(=O)c1nc(C(N)=O)c(C(N)=O)nc1C(N)=O")
    assert perhalo_ring_locant_check(amide, "pyrazine-2,3,5,6-tetracarboxamide") is None


def test_the_group_count_reads_an_elided_multiplier():
    # 'hexa' + 'one' -> 'hexone', 'dodeca' + 'ol' -> 'dodecol' (not 'dec' + 'ol')
    assert _name_group("cyclohexanehexone") == ("ketone", 6)
    assert _name_group("cyclopentanepentone") == ("ketone", 5)
    assert _name_group("cyclohexanedodecol") == ("alcohol", 12)
    assert _name_group("cyclopentanedecol") == ("alcohol", 10)
    assert _name_group("benzenehexol") == ("alcohol", 6)
    assert _name_group("cyclodecaneicosol") == ("alcohol", 20)
    # 'henicos' (21) and 'tricos' (23) hold 'icos' but are not 20
    assert _name_group("cycloundecanehenicosol") != ("alcohol", 20)
    assert _name_group("cyclododecanetricosol") != ("alcohol", 20)


def test_a_sulfonyl_halide_is_in_both_classes():
    acid = Chem.MolFromSmiles("OC(=O)c1c(S(Cl)(=O)=O)c(S(Cl)(=O)=O)c(S(Cl)(=O)=O)c(S(Cl)(=O)=O)c1S(Cl)(=O)=O")
    assert lo.uniformly_substituted_ring(acid) == uhc.uniform_substituent_class(acid) == (None, 5, True)
    whole = Chem.MolFromSmiles("ClS(=O)(=O)c1c(S(Cl)(=O)=O)c(S(Cl)(=O)=O)c(S(Cl)(=O)=O)c(S(Cl)(=O)=O)c1S(Cl)(=O)=O")
    assert uhc.uniform_suffix_class(whole) == (uhc.SUFFIX_CLASS, 6, False)
    # the producer's suffix name decides the spelling: the check reads the cited form as no PIN
    assert perhalo_ring_locant_check(whole, "benzene-1,2,3,4,5,6-hexasulfonyl hexachloride") is not None
    assert perhalo_ring_locant_check(acid, "2,3,4,5,6-pentakis(chlorosulfonyl)benzoic acid") is not None
