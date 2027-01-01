"""Ring prefixes with an exocyclic double bond keep their hydro prefixes, added hydrogen or saturated name.

An oxo, imino or sulfanylidene prefix on a ring cited as mancude leaves that ring atom without a ring double bond, so the
ring takes hydro prefixes and indicated hydrogen: "Parent hydride with free valence 2H-isoindol-2-yl / Saturation prefix
dihydro / Substituent: =O dioxo" gives '1,3-dioxo-1,3-dihydro-2H-isoindol-2-yl (preferred prefix)' (
the Blue Book). A free valence on a ring nitrogen left without hydrogen takes 'added indicated hydrogen'
(the Blue Book), the method "preferred over the use of nondetachable hydro prefixes" (
the Blue Book), at the lowest locant "consistent with the arrangement of double bonds" (
the Blue Book), numbered before the hydro prefixes (the Blue Book). A ring left with no ring double
bond takes its saturated name ('1,3,5-triazinane-2,4,6-trione (PIN)', the Blue Book).

The read-back cannot see these spellings: OPSIN reads '1,3-dimethyl-2,6-dioxopyrimidin-4-yl' to the same structure, so
each expected name is asserted as a string.
"""
import pytest
from rdkit import Chem

from orthonym.rules.monocycle_forms import _added_hydrogen_atoms, monocycle_form
from tests.support.pin_tiers import (
    assert_not_pin_labelled,
    assert_pin_at_both_tiers,
    name_breadth,
    name_default,
)

pytestmark = pytest.mark.opsin_gate

PIN_ROWS = [
    # hydro prefixes for the ring atoms the exocyclic double bonds leave saturated
    ("CC(=O)Nc1cc(=O)n(C)c(=O)n1C", "N-(1,3-dimethyl-2,6-dioxo-1,2,3,6-tetrahydropyrimidin-4-yl)acetamide"),
    ("CC(=O)NC1=CC(=O)N(C)C(=O)N1C", "N-(1,3-dimethyl-2,6-dioxo-1,2,3,6-tetrahydropyrimidin-4-yl)acetamide"),  # Kekule
    ("CC(=O)NC1=C(C)N(C)N(C1=O)c1ccccc1", "N-(1,5-dimethyl-3-oxo-2-phenyl-2,3-dihydro-1H-pyrazol-4-yl)acetamide"),
    ("CC1=CC=C(C=C1)CN2C(=O)N=C(N2)CCCC3=CC=C(C=C3)OC(C)(C)C(=O)O",
     "2-methyl-2-[4-(3-{1-[(4-methylphenyl)methyl]-5-oxo-2,5-dihydro-1H-1,2,4-triazol-3-yl}propyl)phenoxy]propanoic acid"),
    ("CC1=CC=CC=C1C(=O)NC(C)C2=NNC(=S)N2CC=C",
     "2-methyl-N-{1-[4-(prop-2-en-1-yl)-5-sulfanylidene-4,5-dihydro-1H-1,2,4-triazol-3-yl]ethyl}benzamide"),
    ("COC(=O)C1=CC(=CC(=C1)N2C(=S)N=NN2)C(=O)OC",
     "dimethyl 5-(5-sulfanylidene-2,5-dihydro-1H-tetrazol-1-yl)benzene-1,3-dicarboxylate"),
    # the same through other callers of the stem writers: a heterocycle parent, an alkoxy prefix
    ("CCOC(=O)C1=CN=C(NC1=O)N2C(=O)C=C(N2)C",
     "ethyl 2-(3-methyl-5-oxo-2,5-dihydro-1H-pyrazol-1-yl)-6-oxo-1,6-dihydropyrimidine-5-carboxylate"),
    ("CC1=CC(=O)C(=CN1C)OCC(=O)O", "[(1,6-dimethyl-4-oxo-1,4-dihydropyridin-3-yl)oxy]acetic acid"),
    # added hydrogen at a ring nitrogen free valence (the lowest position the double bonds allow)
    ("OC(=O)Cn1c(=O)occ1", "(2-oxo-1,3-oxazol-3(2H)-yl)acetic acid"),
    ("N[C@@H](CN1OC(=O)C=C1)C(=O)O", "(2S)-2-amino-3-(5-oxo-1,2-oxazol-2(5H)-yl)propanoic acid"),
    ("C1=CC=C2C=C(C=CC2=C1)C(=O)CN3C=CSC3=N", "2-(2-imino-1,3-thiazol-3(2H)-yl)-1-(naphthalen-2-yl)ethan-1-one"),
    ("OC(=O)Cn1cnc(N)nc1=O", "(4-amino-2-oxo-1,3,5-triazin-1(2H)-yl)acetic acid"),
    ("CC(=O)OCCOCN1C(=O)NC(=O)C=N1", "2-[(3,5-dioxo-4,5-dihydro-1,2,4-triazin-2(3H)-yl)methoxy]ethyl acetate"),
    ("OC(=O)CN1C(=O)NN=CC1=O", "(3,5-dioxo-2,5-dihydro-1,2,4-triazin-4(3H)-yl)acetic acid"),         # 4(3H), not 4(2H)
    ("OC(=O)CN1C(=O)N(C)N=CC1=O", "(2-methyl-3,5-dioxo-2,5-dihydro-1,2,4-triazin-4(3H)-yl)acetic acid"),
    ("CN1N(CC(O)=O)N=CC(=O)C1=O", "(1-methyl-5,6-dioxo-5,6-dihydro-1,2,3-triazin-2(1H)-yl)acetic acid"),  # added H first
    # a ring with no ring double bond left: its saturated name
    ("C=CC(=O)OCCN1C(=O)N(C(=O)N(C1=O)CCO)CCO",
     "2-[3,5-bis(2-hydroxyethyl)-2,4,6-trioxo-1,3,5-triazinan-1-yl]ethyl prop-2-enoate"),
    ("O=c1n(C)c(=O)n(C)n1c1ccc(C(=O)O)cc1", "4-(2,4-dimethyl-3,5-dioxo-1,2,4-triazolidin-1-yl)benzoic acid"),
    ("OC(=O)CCN1C(=O)N(C)N(C)C1=O", "3-(1,2-dimethyl-3,5-dioxo-1,2,4-triazolidin-4-yl)propanoic acid"),
    ("OC(=O)CN1C(=O)C(=C)NC(=O)C1=C", "(2,5-dimethylidene-3,6-dioxopiperazin-1-yl)acetic acid"),
    ("OC(=O)CN1NC(=O)C(=C)C(=C)C1=O", "(4,5-dimethylidene-3,6-dioxo-1,2-diazinan-1-yl)acetic acid"),
    ("OC(=O)CN1N(C)C(=O)OC1=O", "(4-methyl-2,5-dioxo-1,3,4-oxadiazolidin-3-yl)acetic acid"),
    ("OC(=O)CN1N(C)C(=O)SC1=O", "(4-methyl-2,5-dioxo-1,3,4-thiadiazolidin-3-yl)acetic acid"),
    ("OC(=O)CN1C(=C)C(=C)SC1=O", "(4,5-dimethylidene-2-oxo-1,3-thiazolidin-3-yl)acetic acid"),   # exocyclic C=C too
    ("OC(=O)CN1C(=O)N(C)N(CC)C1=O", "(1-ethyl-2-methyl-3,5-dioxo-1,2,4-triazolidin-4-yl)acetic acid"),
    ("CCN1N(C)C(=O)N(CC(=O)O)C1=O", "(1-ethyl-2-methyl-3,5-dioxo-1,2,4-triazolidin-4-yl)acetic acid"),   # atom order
    ("OC(=O)CN1C(=O)N(CC)C(=O)N(C)C1=O", "(3-ethyl-5-methyl-2,4,6-trioxo-1,3,5-triazinan-1-yl)acetic acid"),
    # added hydrogen in the triazines and the tetrazine, and in a selenazole
    ("OC(=O)CN1C(C)=NC(=O)N=C1Cl", "(2-chloro-6-methyl-4-oxo-1,3,5-triazin-1(4H)-yl)acetic acid"),
    ("ClC1=NC(=O)N=C(C)N1CC(=O)O", "(2-chloro-6-methyl-4-oxo-1,3,5-triazin-1(4H)-yl)acetic acid"),       # atom order
    ("OC(=O)CN1N=C(C)N=NC1=O", "(3-methyl-6-oxo-1,2,4,5-tetrazin-1(6H)-yl)acetic acid"),
    ("OC(=O)CN1C(=O)N=CN(C)C1=O", "(3-methyl-2,6-dioxo-3,6-dihydro-1,3,5-triazin-1(2H)-yl)acetic acid"),
    ("OC(=O)Cn1cc[se]c1=O", "(2-oxo-1,3-selenazol-3(2H)-yl)acetic acid"),
    # nuclide labels on the ring
    ("O=c1occ[15n]1CC(=O)O", "[2-oxo(15N)-1,3-oxazol-3(2H)-yl]acetic acid"),
    ("CC(=O)N[13c]1cc(=O)n(C)c(=O)n1C", "N-[1,3-dimethyl-2,6-dioxo-1,2,3,6-tetrahydro(4-13C)pyrimidin-4-yl]acetamide"),
]

# rows whose ring prefix was already the book's: unchanged PINs at both tiers
KEPT_PINS = [
    ("O=c1ccn(CC(=O)O)c(=O)[nH]1", "(2,4-dioxo-3,4-dihydropyrimidin-1(2H)-yl)acetic acid"),
    ("OC(=O)Cn1ccccc1=O", "(2-oxopyridin-1(2H)-yl)acetic acid"),
    ("CC(=O)Nc1cc2ccccc2oc1=O", "N-(2-oxo-2H-1-benzopyran-3-yl)acetamide"),
    ("OC(=O)C=C1SC(=S)NC1=O", "(4-oxo-2-sulfanylidene-1,3-thiazolidin-5-ylidene)acetic acid"),
    # the four azines keep the added-hydrogen core's names in the heteroaryl writer
    ("C1=CN=C(NC1=O)NC(=O)N", "N-(6-oxo-1,6-dihydropyrimidin-2-yl)urea"),
    ("CNC(=O)NC1=C(C=NC(=O)N1)Cl", "N-(5-chloro-2-oxo-2,3-dihydropyrimidin-4-yl)-N'-methylurea"),
    ("N=C(N)Nc1c(N)nc[nH]c1=N", "N-(4-amino-6-imino-1,6-dihydropyrimidin-5-yl)guanidine"),
]


@pytest.mark.parametrize("smiles,pin", PIN_ROWS)
def test_ring_prefix_pin(smiles, pin):
    assert_pin_at_both_tiers(smiles, pin)


@pytest.mark.parametrize("smiles,pin", KEPT_PINS)
def test_right_ring_prefixes_unchanged(smiles, pin):
    assert_pin_at_both_tiers(smiles, pin)


# the false PIN goes: these producers take the ring prefix from the breadth enumerator, so best-effort spells the ring
# right below the PIN label (the PIN re-run labels a name with such a piece pin_unverified); a urea with one substituent
# is held out of the strict producer (``strict_ring_prefix._carbonic_instance``)
NO_LONGER_PIN = [
    ("NC(=O)Nc1cc(=O)n(C)c(=O)n1C", "(1,3-dimethyl-2,6-dioxopyrimidin-4-yl)urea",
     "(1,3-dimethyl-2,6-dioxo-1,2,3,6-tetrahydropyrimidin-4-yl)urea"),
]


@pytest.mark.parametrize("smiles,hydro_less,right", NO_LONGER_PIN)
def test_the_hydro_less_spelling_is_no_pin(smiles, hydro_less, right):
    assert_not_pin_labelled(smiles, hydro_less)
    b = name_breadth(smiles)
    assert (b.get("name"), b.get("tier")) == (right, "pin_unverified"), b


# the right spelling is the PIN: the group outside the ring outranks its ring ketones (the Blue Book
# class 7 acids (boronic acid, 7c, see), class 11 amides "in the order of the corresponding acids" (a urea is
# "ranked as an amide of carbonic acid"), class 16 ketones, and the lactone or cyclic amide ring is named
# as a heterocycle, class 16), so the strict producer names the ring prefix at the PIN tier
# (``strict_ring_prefix.carbonic_principal``, the attach atom in ``oxo_class_ok``)
NOW_PIN = [
    ("CCNC(=O)NC1=CC(=O)N(C(=O)N1C)C", "N-(1,3-dimethyl-2,6-dioxopyrimidin-4-yl)-N'-ethylurea",
     "N-(1,3-dimethyl-2,6-dioxo-1,2,3,6-tetrahydropyrimidin-4-yl)-N'-ethylurea"),
    ("CS(=O)(=O)Nc1cc(=O)n(C)c(=O)n1C", "N-(1,3-dimethyl-2,6-dioxopyrimidin-4-yl)methanesulfonamide",
     "N-(1,3-dimethyl-2,6-dioxo-1,2,3,6-tetrahydropyrimidin-4-yl)methanesulfonamide"),
    ("OB(O)c1cn(C)c(=O)n(C)c1=O", "(1,3-dimethyl-2,4-dioxopyrimidin-5-yl)boronic acid",
     "(1,3-dimethyl-2,4-dioxo-1,2,3,4-tetrahydropyrimidin-5-yl)boronic acid"),
    ("CC(=O)Nc1cccoc1=O", "N-(2-oxopyran-3-yl)acetamide", "N-(2-oxo-2H-pyran-3-yl)acetamide"),
]


@pytest.mark.parametrize("smiles,hydro_less,right", NOW_PIN)
def test_the_right_spelling_is_the_pin(smiles, hydro_less, right):
    assert_not_pin_labelled(smiles, hydro_less)
    assert_pin_at_both_tiers(smiles, right)


@pytest.mark.parametrize("smiles,name,tier", [
    # a ring with indicated and added hydrogen keeps its hydro spelling below the PIN label (not built)
    ("OC(=O)CN1C(=O)OC(=O)C=C1", "(2,6-dioxo-3,6-dihydro-2H-1,3-oxazin-3-yl)acetic acid", "systematic_verified"),
    # a carbocycle with an exocyclic double bond is not declined by these guards (they take heterocycles only); here the
    # quinoid ring of the group is a cyclohexadienylidene (lane L-QUINOID), so the ketone ring is the parent and the
    # ketone its suffix, as in 'cyclohexa-2,5-diene-1,4-dione (PIN)'
    ("C1=CC(=C(N)N)C=CC1=C2C=CC(=O)C=C2",
     "4-[4-(diaminomethylidene)cyclohexa-2,5-dien-1-ylidene]cyclohexa-2,5-dien-1-one", "systematic_verified"),
    # a ring N-oxide in prefix position (no PIN at either tier)
    ("CC(=O)Nc1cc[n+]([O-])c(=O)n1C", "N-(3-methyl-1-oxido-2-oxo-2,3-dihydropyrimidin-1-ium-4-yl)acetamide",
     "pin_unverified"),
])
def test_best_effort_names_unchanged(smiles, name, tier):
    assert name_default(smiles).get("tier") != "pin_verified"
    b = name_breadth(smiles)
    assert (b.get("name"), b.get("tier")) == (name, tier), b


def _ring(mol):
    return [r for r in mol.GetRingInfo().AtomRings() if len(r) == 6 or len(r) == 5][0]


def test_added_hydrogen_position_follows_the_double_bonds():
    """6-azauracil N4-yl: removing N4 and the N-H nitrogen N2 leaves C3 without a partner, so only the two carbonyl
    carbons can take the added hydrogen, and the numbering puts it at 3 ('...-4(3H)-yl')."""
    mol = Chem.MolFromSmiles("CN1C(=O)NN=CC1=O")  # N4 carries the methyl (the free-valence stand-in)
    ring = _ring(mol)
    fv = next(a for a in ring if mol.GetAtomWithIdx(a).GetSymbol() == "N" and mol.GetAtomWithIdx(a).GetDegree() == 3)
    from orthonym.rules.monocycle_forms import _cycle_order, _ring_double_bond_atoms
    order = _cycle_order(mol, ring)
    dbl = _ring_double_bond_atoms(mol, set(ring))
    sp3 = [a for a in ring if a not in dbl]
    got = sorted(_added_hydrogen_atoms(mol, order, sp3, fv))
    carbonyls = sorted(a for a in ring if mol.GetAtomWithIdx(a).GetSymbol() == "C"
                       and any(n.GetSymbol() == "O" for n in mol.GetAtomWithIdx(a).GetNeighbors()))
    assert got == carbonyls and len(got) == 2  # both carbonyl carbons, never the N-H nitrogen


def test_saturated_ring_by_exocyclic_bonds():
    mol = Chem.MolFromSmiles("CN1C(=O)N(C)C(=O)N(C)C1=O")
    ring = _ring(mol)
    form = monocycle_form(mol, ring, ring[0] if mol.GetAtomWithIdx(ring[0]).GetSymbol() == "N" else ring[1])
    assert form is not None and form.parent == "1,3,5-triazinane"
