"""The CIP dialect judge (``validation/cip_dialect.py``; still-unnamed PubChem plan of 2026-11-11, Topic 2b).

"Mancude rings and ring systems" (the Blue Book): "For mancude heterocycles, each duplicate atom is
given an atomic number that is the mean of what it would have if the double bonds were located at each of the possible
positions." OPSIN 2.9.0 lacks the averaging (dan2097/opsin#349), so it reads a correct name as the other configuration
at a unit that rule decides. The best-effort tier ships such a name when the twin with the letters of those units
swapped reads back to the input, labelled ``systematic_verified``; the default tier declines it.
"""
import pytest
from rdkit import Chem

from orthonym import Orthonym
from orthonym.perception.stereo import assign_stereochemistry
from orthonym.validation.cip_dialect import cip_dialect_name, dialect_units

pytestmark = pytest.mark.opsin_gate

# the three examples of dan2097/opsin#349
EX1 = "Fc1cccc(F)c1-c1cc2c(nn1)[C@@]1(c3ccnc(Cl)n3)CC[C@@H]2C1"
EX2 = "CCOC(=O)[C@@H]1C2[C@@H]1[C@@H]1C=C[C@H]2[C@@H](C(=O)O)[C@H]1C(=O)OC"
EX3 = "CN1C(=O)[C@H]2[C@H](CC=C3[C@H]2C[C@@]2(Cl)C(=O)N(CBr)C(=O)[C@@]2(Cl)[C@H]3c2ccc(O)cc2)C1=O"
EX1_FLAT = "8-(2-chloropyrimidin-4-yl)-3-(2,6-difluorophenyl)-5,6,7,8-tetrahydro-5,8-methanocinnoline"
EX1_NAME = "(5R,8S)-8-(2-chloropyrimidin-4-yl)-3-(2,6-difluorophenyl)-5,6,7,8-tetrahydro-5,8-methanocinnoline"


def _record(smiles):
    mol = Chem.MolFromSmiles(smiles)
    assign_stereochemistry(mol)
    return mol


def test_example_1_ships_at_best_effort():
    row = Orthonym(general_fallback=True, general_fallback_unverified=True,
                   allow_aromatic_general=True).name_tiered(EX1)
    assert (row["name"], row["tier"], row["verified"]) == (EX1_NAME, "systematic_verified", "opsin_cip_dialect")


def test_example_1_declines_at_the_default_tier():
    assert Orthonym().name_tiered(EX1)["tier"] != "pin_verified"


def test_the_judge_on_example_1():
    assert dialect_units(_record(EX1)) == {("atom", 14): "S"}
    assert cip_dialect_name(EX1_FLAT, EX1) == (EX1_NAME, "1_units")


@pytest.mark.parametrize("smiles", [EX2, EX3])
def test_examples_2_and_3_have_no_dialect_unit(smiles):
    """OPSIN's reading of these differs by something other than the averaging rule: D is empty, no name."""
    assert dialect_units(_record(smiles)) == {}


def test_no_dialect_unit_without_a_mancude_ring():
    assert dialect_units(_record("C[C@H](O)[C@@H](N)CC")) == {}


def test_declined_when_rdkit_disagrees_at_a_dialect_unit(monkeypatch):
    """The judge removes OPSIN's cross-check exactly at D; rdCIPLabeler must hold it there."""
    import orthonym.validation.cip_dialect as judge
    monkeypatch.setattr(judge, "_rdkit_labels", lambda mol: {("atom", 14): "R"})
    assert cip_dialect_name(EX1_FLAT, EX1) is None


def test_declined_when_the_twin_does_not_read_back(monkeypatch):
    import orthonym.namer as namer
    monkeypatch.setattr(namer, "_shipped_name_round_trip", lambda name, smiles: "failed")
    assert cip_dialect_name(EX1_FLAT, EX1) is None


def test_a_substituent_descriptor_stands_in_front_of_its_prefix():
    """NAMING OF STEREOISOMERS (the Blue Book): "When they relate to substituent groups, they are cited
    at the front of the corresponding prefix" (CID 176863122)."""
    row = Orthonym(general_fallback=True, general_fallback_unverified=True,
                   allow_aromatic_general=True).name_tiered("C1CN([C@@H](C2=C1NC=N2)C3=CC4=CC=CC=C4C=N3)C(=O)C5=C6C=CC(=CN6N=C5)C7=NC=CN=C7")
    assert row["verified"] == "opsin_cip_dialect"
    # 2026-12-03 (lane fri: a fused prefix with substituents gets its tautomer check on its own side of the molecule): the prefix takes its fusion name; was '[(2S)-2-(isoquinolin-3-yl)-3,7,9-
    # triazabicyclo[4.3.0]nona-1(6),8-dien-3-yl]'. The descriptor still stands in front of its prefix.
    assert row["name"].startswith("[(4S)-4-(isoquinolin-3-yl)-1,4,6,7-tetrahydro-5H-imidazo[4,5-c]pyridin-5-yl]")


def test_a_block_that_cites_a_locant_twice_is_refused():
    from orthonym.validation.cip_dialect import stereo_locants_once
    assert not stereo_locants_once("(2S,2S,2S)-3-[(4-{2-[4-(butan-2-yl)phenyl]butan-2-yl}phenyl)amino]propane-1,2-diol")
    assert stereo_locants_once(EX1_NAME)


# CID 169166535 (fusion-carbon centre beside an isoquinolin-3-yl and an imidazole carbon) and CID 10929611 (two units):
# the units the judge finds are the ones where OPSIN's reading differs from the input, and rdCIPLabeler, which the
# judge only consults at D, labels the input with the name's letter there (checked here without the judge)
MANCUDE_CONFLICTS = [
    ("CC(C)(C)C1=NC=C(O1)C(=O)N2CCC3=C([C@@H]2C4=CC5=CC=CC=C5C=N4)N=CN3",
     # 2026-12-03 (lane fri: a fused prefix with substituents gets its tautomer check on its own side of the molecule): the prefix takes its fusion name (was '3,7,9-triazabicyclo[4.3.0]...')
     "(2-tert-butyl-1,3-oxazol-5-yl)[(4R)-4-(isoquinolin-3-yl)-1,4,6,7-tetrahydro-5H-imidazo[4,5-c]pyridin-5-yl]"
     "methanone", {16: ("R", "S")}),
    ("C1C[C@H]2C3=NC4=CC5=C(C=C4N=C3[C@@H]1C6=NC(=C(N=C26)C#N)C#N)N=C7[C@@H]8CC[C@H](C7=N5)C9=NC(=C(N=C89)C#N)C#N",
     None, {26: ("S", "R"), 29: ("R", "S")}),
]


@pytest.mark.parametrize("smiles, name, differ", MANCUDE_CONFLICTS)
def test_a_mancude_conflict_ships_the_name_of_record(smiles, name, differ):
    from rdkit.Chem import rdCIPLabeler
    from orthonym.namer import _validity_gate_name_to_opsin_smiles
    row = Orthonym(general_fallback=True, general_fallback_unverified=True,
                   allow_aromatic_general=True).name_tiered(smiles)
    assert row["tier"] == "systematic_verified" and row["gate_outcome"] == f"cip_dialect_verified:{len(differ)}_units"
    assert name is None or row["name"] == name

    def labels(mol):
        rdCIPLabeler.AssignCIPLabels(mol)
        return {a.GetIdx(): a.GetProp("_CIPCode") for a in mol.GetAtoms() if a.HasProp("_CIPCode")}
    given = Chem.MolFromSmiles(smiles)
    read = Chem.MolFromSmiles(_validity_gate_name_to_opsin_smiles(row["name"]))
    assert Chem.MolToSmiles(given, isomericSmiles=False) == Chem.MolToSmiles(read, isomericSmiles=False)
    match = read.GetSubstructMatch(given, useChirality=False)
    mine, opsin = labels(Chem.Mol(given)), labels(Chem.Mol(read))
    assert {i: (mine[i], opsin[match[i]]) for i in mine if mine[i] != opsin.get(match[i])} == differ


# ---- anionic rings (USER decision 2026-12-17, lane c9; C9-REVIEW.md) ----

_BE = dict(general_fallback=True, general_fallback_unverified=True, allow_aromatic_general=True)
PYRROLIDE = "O[C@H](C1=C[N-]C=C1)(C1=CC=CC=C1)"
# the part "(...)(hydroxy)methyl" cites no number locant, so the descriptor has none (USER ruling 2026-12-07; the book
# PIN of the same shape: '3-[(S)-(cyclopenta-1,4-dien-1-yl)(hydroxy)methyl]cyclopenta-2,4-dien-1-ide', the Blue Book)
PYRROLIDE_NAME = "[(R)-(3-azacyclopenta-1,4-dien-3-id-1-yl)(hydroxy)methyl]benzene"


def test_the_book_example_takes_the_book_letter():
    """(the Blue Book): '3-[(S)-(cyclopenta-1,4-dien-1-yl)(hydroxy)methyl]cyclopenta-2,4-dien-1-ide
    (PIN)', the anion averaged over its five Kekule structures ("24/5 = 4.8")."""
    mol = _record("C1(=CCC=C1)[C@H](C1=C[CH-]C=C1)O")
    assert mol.GetAtomWithIdx(5).GetProp("_CIPCode") == "S"


@pytest.mark.parametrize("smiles", [PYRROLIDE, "C1=CC(=CN1)[C@@H](O)C1=CC=CC=C1".replace("N1", "[N-]1")])
def test_a_pyrrolide_ships_the_letter_of_record(smiles):
    """The unit is decided by one five-membered anion ring of four carbons and an N-: the judge ships centres' letter
    without rdCIPLabeler, whose letter there depends on the atom order (two spellings, one name)."""
    row = Orthonym(**_BE).name_tiered(smiles)
    assert (row["name"], row["tier"], row["verified"]) == (PYRROLIDE_NAME, "systematic_verified", "opsin_cip_dialect")


@pytest.mark.parametrize("smiles, letter", [
    ("O[C@H](C1=CC(=O)[N-]C1=O)(C1=CC=CC=C1)", "(1S)"),               # maleimide anion
    ("O[C@H](C1=CC=C[N-]C1=O)(C1=CC=CC=C1)", "(1S)"),                 # 2-oxopyridin-1-ide (was (1R))
    ("O[C@H](C1=CC2=C(C=C1)C(=O)[N-]C2=O)(C1=CC=CC=C1)", "(S)"),     # phthalimide anion (was (1R))
])
def test_an_imide_or_lactam_anion_takes_the_letter_of_its_nh_form(smiles, letter):
    """The carbonyl carbons are held (perception.centres_mancude), so the letter is the one of the NH compound
    ('3-[(S)-hydroxy(phenyl)methyl]pyridin-2(1H)-one', pin_verified), and OPSIN reads the name back itself."""
    row = Orthonym(**_BE).name_tiered(smiles)
    assert letter in row["name"] and row["tier"] == "systematic_verified" and row["verified"] != "opsin_cip_dialect"


@pytest.mark.parametrize("smiles", [
    "O[C@H](C1=C[N-]C2=CC=CC=C12)(C1=CC=CC=C1)",                      # indolide: fused anion
    "O[C@H](C1=CC2=C(C=C1)[N-]C1=CC=CC=C12)(C1=CC=CC=C1)",            # carbazolide (shipped (1R) before)
    "O[C@H](C1=C[N-]C=N1)(C1=CC=CN1)",                                # imidazolide: a second nitrogen
])
def test_another_anionic_ring_is_not_judged(smiles):
    """No witness holds the letter of record there (the book's mean is given for the five-carbon anion; rdCIPLabeler's
    letter on an anionic ring depends on the atom order): the judge declines."""
    row = Orthonym(**_BE).name_tiered(smiles)
    assert row["verified"] != "opsin_cip_dialect"



# ---- review of lane c9 (a review, 2026-12-17): the cases the shared mean of centres gets wrong are not judged ----

@pytest.mark.parametrize("smiles", [
    # the book's mean at a pyrrolide C2 is 5.2, at C3/C4/N 4.8; centres gives one value, and boron (5) lies between
    "O[C@H](C1=CC=C[N-]1)C(N)(C)B",
    "O[C@H](C1=CC=C[N-]1)C(N)(C)B(O)O",
    "O[C@H](C1=C(N(C)C)C=C[CH-]1)C1=C(C)[N-]C=C1",          # two anionic rings in one component
    "O[C@H](C1=C[N-]C2=C1CCCC2)c1ccccc1",                    # a pyrrolide with a ring fused to it
    "O[C@H](C1=C[N-]C(=O)[N-]C1=O)c1ccccc1",                 # a part with two anions (not judged)
])
def test_an_anion_the_book_mean_does_not_cover_is_not_judged(smiles):
    row = Orthonym(**_BE).name_tiered(smiles)
    assert row["verified"] != "opsin_cip_dialect"


def test_an_anionic_counter_ion_does_not_withdraw_a_neutral_component():
    """The judge reads each component apart: a neutral component keeps rdCIPLabeler as its witness beside a
    cyclopentadienide or a pyrrolide counter-ion."""
    flat = Orthonym(**_BE).name_tiered("CC(C)C1=NC2=C(CNCC2)C(=N1)/C(=C/N)/C=N")
    for ion in ("[CH-]1C=CC=C1", "C1=C[N-]C=C1"):
        row = Orthonym(**_BE).name_tiered("CC(C)C1=NC2=C(CNCC2)C(=N1)/C(=C/N)/C=N." + ion)
        assert row["tier"] == flat["tier"] == "systematic_verified"


def test_a_carbanion_with_an_exocyclic_double_bond_is_held():
    """An all-carbon anion ring with an exocyclic C=C is not mancude either (the electron pair adds a zero to the
    mean, so 'one element, nothing changes' does not hold): the carbon bearing it is held."""
    from orthonym.perception.centres_mancude import non_mancude_ring_atoms
    assert non_mancude_ring_atoms(Chem.MolFromSmiles("O[C@H](C1=CC(=C)C=C[CH-]1)C(C)(C)C")) != ()
