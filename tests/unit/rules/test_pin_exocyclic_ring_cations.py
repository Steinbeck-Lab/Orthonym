"""A ring cation whose ring carries an exocyclic double bond keeps the hydro prefixes of its ring.

A ring ketone, thione or imine leaves its ring atom without a ring double bond, so the neutral ring takes hydro prefixes
and the cation formed from it keeps them: a cation "whose degree of hydrogenation has been modified is named
by replacing the final letter 'e' of the parent hydride name, if any, by the suffix 'ium'" (
the Blue Book), as in '2,2-dimethyl-1,3-dioxo-2,3-dihydro-1H-isoindol-2-ium (PIN)'. The
'ium' is a suffix, numbered before the hydro prefixes (before (e)).

Each expected name was derived by hand from the ring atoms: the ring double bonds of the Kekule form, the ring atoms
left without one (the hydro positions), the cationic nitrogen lowest, then the hydro prefixes, then the prefixes. The
read-back cannot see these spellings (OPSIN reads '1,3-dimethyl-2-oxopyrimidin-1-ium' to the same structure), so each
name is asserted as a string.
"""
import pytest
from rdkit import Chem

from orthonym.rules.monocycle_forms import monocycle_form
from tests.support.pin_tiers import assert_pin_at_both_tiers, name_breadth, name_default

pytestmark = pytest.mark.opsin_gate

PIN_ROWS = [
    # pyrimidin-1-ium: N1=C6 and C4=C5 are the ring double bonds, C2 (=O) and N3 take the hydro prefixes
    ("Cn1ccc[n+](C)c1=O", "1,3-dimethyl-2-oxo-2,3-dihydropyrimidin-1-ium"),
    ("CN1C=CC=[N+](C)C1=O", "1,3-dimethyl-2-oxo-2,3-dihydropyrimidin-1-ium"),                 # Kekule drawing
    ("Cn1ccc[n+](C)c1=O.[I-]", "1,3-dimethyl-2-oxo-2,3-dihydropyrimidin-1-ium iodide"),
    ("Cn1ccc[n+](C)c1=O.Cn1ccc[n+](C)c1=O.O=S(=O)([O-])[O-]",
     "bis(1,3-dimethyl-2-oxo-2,3-dihydropyrimidin-1-ium) sulfate"),
    ("Cn1ccc[n+](C)c1=S.[O-][Cl+3]([O-])([O-])[O-]",
     "1,3-dimethyl-2-sulfanylidene-2,3-dihydropyrimidin-1-ium perchlorate"),
    ("Cn1cc(Br)c[n+](C)c1=O.[Br-]", "5-bromo-1,3-dimethyl-2-oxo-2,3-dihydropyrimidin-1-ium bromide"),
    # both charge forms of an unsymmetric cation give one name
    ("CC(C)[n+]1cccn(C)c1=O", "1-methyl-2-oxo-3-(propan-2-yl)-2,3-dihydropyrimidin-1-ium"),
    ("CC(C)n1ccc[n+](C)c1=O", "1-methyl-2-oxo-3-(propan-2-yl)-2,3-dihydropyrimidin-1-ium"),
    ("Cc1cc(=O)n(C)c[n+]1C", "1,3,6-trimethyl-4-oxo-3,4-dihydropyrimidin-1-ium"),
    ("Cc1cc(=O)[n+](C)cn1C", "1,3,6-trimethyl-4-oxo-3,4-dihydropyrimidin-1-ium"),
    ("C[n+]1cn(C)c(=O)s1", "2,4-dimethyl-5-oxo-4,5-dihydro-1,2,4-thiadiazol-2-ium"),
    ("C[n+]1cn(C)sc1=O", "2,4-dimethyl-5-oxo-4,5-dihydro-1,2,4-thiadiazol-2-ium"),
    # a ring N-H and a ring N-R: the charge form with the lowest locants ('ium' 1 and hydro 2,3 tie; prefixes {1,2}
    # before {2,3}, {1,2,4} before {2,3,6}), one name for both drawings
    ("Cn1ccc[nH+]c1=O", "1-methyl-2-oxo-2,3-dihydropyrimidin-1-ium"),
    ("C[n+]1ccc[nH]c1=O", "1-methyl-2-oxo-2,3-dihydropyrimidin-1-ium"),
    ("Cn1ccc(N)[nH+]c1=O", "4-amino-1-methyl-2-oxo-2,3-dihydropyrimidin-1-ium"),
    ("C[n+]1ccc(N)[nH]c1=O.[Cl-]", "4-amino-1-methyl-2-oxo-2,3-dihydropyrimidin-1-ium chloride"),
    # a stereocentre on a group keeps its descriptor in every charge form
    ("C[C@H](c1ccccn1)c1ccn(C)c(=O)[nH+]1", "1-methyl-2-oxo-4-[(1S)-1-(pyridin-2-yl)ethyl]-2,3-dihydropyrimidin-1-ium"),
    ("C[C@@H](c1ccccn1)c1ccn(C)c(=O)[nH+]1", "1-methyl-2-oxo-4-[(1R)-1-(pyridin-2-yl)ethyl]-2,3-dihydropyrimidin-1-ium"),
    ("C[C@H](c1ccccn1)c1cc[n+](C)c(=O)[nH]1", "1-methyl-2-oxo-4-[(1S)-1-(pyridin-2-yl)ethyl]-2,3-dihydropyrimidin-1-ium"),
    # other rings
    ("Cn1c[n+](C)c(=O)n(C)c1=O.[Br-]", "1,3,5-trimethyl-2,4-dioxo-2,3,4,5-tetrahydro-1,3,5-triazin-1-ium bromide"),
    ("Cn1c(=O)ccc[n+]1C", "1,2-dimethyl-3-oxo-2,3-dihydropyridazin-1-ium"),
    ("Cn1cc[n+](C)cc1=O", "1,4-dimethyl-3-oxo-3,4-dihydropyrazin-1-ium"),
    ("C[n+]1cc[nH]c(=O)c1", "1-methyl-3-oxo-3,4-dihydropyrazin-1-ium"),
    ("C[N+]1=CC(=O)ON1", "3-methyl-5-oxo-2,5-dihydro-1,2,3-oxadiazol-3-ium"),
    ("C[n+]1coc(=O)n1C", "3,4-dimethyl-5-oxo-4,5-dihydro-1,3,4-oxadiazol-3-ium"),
    ("CN1C(=O)N=[N+](C(=O)N1)C", "1,4-dimethyl-3,6-dioxo-3,4,5,6-tetrahydro-1,2,4,5-tetrazin-1-ium"),
]


@pytest.mark.parametrize("smiles,pin", PIN_ROWS)
def test_ring_cation_pin(smiles, pin):
    assert_pin_at_both_tiers(smiles, pin)


# ring cations without an exocyclic double bond on a mancude ring keep their names
KEPT_PINS = [
    ("C[n+]1ccccc1", "1-methylpyridin-1-ium"),
    ("C[N+]1(C)CCCCC1", "1,1-dimethylpiperidin-1-ium"),
    ("C[n+]1cccc2ccccc12", "1-methylquinolin-1-ium"),
    ("Cn1cc[n+](C)c1", "1,3-dimethyl-1H-imidazol-3-ium"),
    ("C[n+]1ccccc1C(=O)[O-]", "1-methylpyridin-1-ium-2-carboxylate"),
    ("C[B-]1(C)CCCCC1", "1,1-dimethylborinan-1-uide"),
    ("Cn1c(=O)n(C)c(=O)[n+](C)(C)c1=O", "1,1,3,5-tetramethyl-2,4,6-trioxo-1,3,5-triazinan-1-ium"),
    ("C[N+]1(C)C(=O)c2ccccc2C1=O", "2,2-dimethyl-1,3-dioxo-2,3-dihydro-1H-isoindol-2-ium"),        #
]


@pytest.mark.parametrize("smiles,pin", KEPT_PINS)
def test_other_ring_cations_unchanged(smiles, pin):
    assert_pin_at_both_tiers(smiles, pin)


# where the hydro form is not built (a fused ring, a form that needs indicated hydrogen, a cationic nitrogen with no ring
# double bond, a zwitterion with a carboxylate), the writer's name stays below the PIN label
BELOW_PIN = [
    ("Cn1c[n+](C)c2ccccc2c1=O.[I-]", "1,3-dimethyl-4-oxoquinazolin-1-ium iodide"),
    ("Cc1n(C)c(=O)c2ccccc2[n+]1C.[I-]", "1,2,3-trimethyl-4-oxoquinazolin-1-ium iodide"),
    ("Cn1cc(C(=O)[O-])c[n+](C)c1=O", "1,3-dimethyl-2-oxopyrimidin-1-ium-5-carboxylate"),
    ("O=[N+]1C(O)=C(N(O)C(O)=C1CC(C)C)CC(C)C", "2,4,5-trihydroxy-3,6-bis(2-methylpropyl)-1-oxopyrazin-1-ium"),
    ("C[n+]1cn(C)[nH]c1=O", "2,4-dimethyl-5-oxo-1H-1,2,4-triazol-2-ium"),
]


@pytest.mark.parametrize("smiles,name", BELOW_PIN)
def test_hydro_less_name_stays_below_the_pin(smiles, name):
    assert name_default(smiles).get("tier") != "pin_verified"
    b = name_breadth(smiles)
    assert (b.get("name"), b.get("tier")) == (name, "systematic_verified"), b


def test_cation_form_records_hydro_positions():
    """The book form of the cation ring: the cationic nitrogen 1, hydro prefixes at 2 and 3, no indicated hydrogen."""
    mol = Chem.MolFromSmiles("Cn1ccc[n+](C)c1=O")
    ring = list(mol.GetRingInfo().AtomRings()[0])
    branches = [a for a in ring for nb in mol.GetAtomWithIdx(a).GetNeighbors() if nb.GetIdx() not in ring]
    form = monocycle_form(mol, ring, branch_atoms=branches, allow_cation=True)
    cation = next(a.GetIdx() for a in mol.GetAtoms() if a.GetFormalCharge() == 1)
    assert (form.parent, form.numbering[cation], form.hydro_locants, form.indicated_hydrogen) == (
        "2,3-dihydropyrimidine", 1, (2, 3), None)


def test_every_charge_form_is_named_and_the_lowest_kept():
    """'C[n+]1ccc[nH]c1=O' drawn with the charge on N-CH3 or on N-H: each charge form has its book-form name, and the
    one with the lowest locants is the name of both drawings."""
    from orthonym.rules.exocyclic_ring_cation import _book_form_name, _lowest_book_form_name
    names = set()
    for smiles in ("C[n+]1ccc[nH]c1=O", "Cn1ccc[nH+]c1=O"):
        mol = Chem.MolFromSmiles(smiles)
        ring = list(mol.GetRingInfo().AtomRings()[0])
        cation = next(a.GetIdx() for a in mol.GetAtoms() if a.GetFormalCharge() == 1)
        names.add(_book_form_name(mol, ring, cation))
        assert _lowest_book_form_name(mol, ring, cation) == "1-methyl-2-oxo-2,3-dihydropyrimidin-1-ium"
    assert names == {"1-methyl-2-oxo-2,3-dihydropyrimidin-1-ium", "3-methyl-2-oxo-2,3-dihydropyrimidin-1-ium"}


def test_moved_charge_keeps_the_drawn_descriptors():
    """The charge form with the charge on N-CH3 has its own CIP labels: its ring bonds rank the pyrimidinyl group below
    the pyridin-2-yl group, so the same configuration reads (1S) there and (1R) in the drawing with the charge on N-H."""
    from orthonym.perception.stereo import assign_stereochemistry
    from orthonym.rules.exocyclic_ring_cation import _lowest_book_form_name
    mol = Chem.MolFromSmiles("C[C@H](c1ccccn1)c1ccn(C)c(=O)[nH+]1")
    assign_stereochemistry(mol)                 # the labels the namer gives the input before its producers run
    ring = next(list(r) for r in mol.GetRingInfo().AtomRings()
                if any(mol.GetAtomWithIdx(a).GetFormalCharge() for a in r))
    cation = next(a.GetIdx() for a in mol.GetAtoms() if a.GetFormalCharge() == 1)
    assert _lowest_book_form_name(mol, ring, cation) == (
        "1-methyl-2-oxo-4-[(1S)-1-(pyridin-2-yl)ethyl]-2,3-dihydropyrimidin-1-ium")


def test_charge_forms_rank_hydro_prefixes_before_the_other_prefixes():
    """Between two charge forms of one cation, 'low locants are given to hydro/dehydro prefixes'
    decides before (f) 'detachable alphabetized prefixes, all considered together'."""
    from orthonym.assembly.form_choice import lower_locants
    assert lower_locants("1-methyl-4-oxo-2,3-dihydropyrimidin-1-ium", "1-methyl-2-oxo-3,4-dihydropyrimidin-1-ium") == -1
    # 'hydroxy' after a locant is a prefix, not a hydro prefix
    assert lower_locants("4-hydroxy-2-methylpyrimidin-1-ium", "2-hydroxy-6-methylpyrimidin-1-ium") == -1
