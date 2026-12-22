"""Known non-PIN name classes ship unchanged but are never labelled pin_verified.

Each class below is a valid, round-trip-verified name whose PIN the engine does not
build yet. The name keeps shipping at the PIN tier (breadth holds), and the label says
what it is: a name-scoped provenance record (``record_non_pin_fragment``) moves it off
``pin_verified``. Controls in the same families stay ``pin_verified``.

- Von Baeyer names of fusion-nameable systems. "Five-membered ring
  requirement" (the Blue Book): "Fusion nomenclature gives preferred IUPAC
  names only to compounds having at least two rings of at least five or more members.
  [...] When fusion names are not allowed, unsaturated von Baeyer ring system names are
  preferred IUPAC names." ranks fused and bridged fused systems above
  von Baeyer systems; "the bridged fused ring name is preferred to the von Baeyer
  name"; 'decahydronaphthalene (PIN) bicyclo[4.4.0]decane'.
- Von Baeyer names of the retained parents.: "The retained names
  adamantane and cubane are used in general nomenclature and as preferred IUPAC names".
- Retained peptide names. Controller ruling (TRIAGE.md 'Controller rulings'): "D-a does
  NOT extend to peptides ... the PIN is the substitutive name";.
- NAME_EXACT stereoparents shipped through the gate's carve-out ('germacrane'): OPSIN
  cannot parse them, so they are unverified, and identifies no PIN.
- A stereoparent acid written as hydroxy + oxo ('26-hydroxy...-26-one'): (
  acids 7a before alcohols 17) makes the acid the suffix.
- Whole-graph R/S on a steroid stereoparent: "The name of a
  fundamental parent structure usually implies the absolute configuration of all
  chirality centers"; the configurations at C-8, 9, 10, 13 and 14 are implied, and
  'α/β' is the preferred way to state the rest.
- Esters cited as acyloxy prefixes with a junior suffix (the path): esters (class
  9) outrank alcohols (class 17);.
- 'quinolizidine' / 'pyrrolizidine' / 'indolizidine' (0 Blue Book hits): the parents
  are quinolizine, pyrrolizine and indolizine, and
  saturated compounds take 'hydro' prefixes. The bare parents left
  this list in LO3 (the PIN builder's name is offered in place of the catalogue name and
  ships as the PIN: 'octahydro-2H-quinolizine', 'hexahydro-1H-pyrrolizine',
  'octahydroindolizine', see ``_CONTROLS``); a substituted one whose arm the builder cannot
  spell ('(quinolizidin-1-yl)methanol') still ships the catalogue name.
- A bare '(R)-'/'(S)-' on a substituent whose name carries locants:
  "In preferred IUPAC names, stereodescriptors, preceded by a locant, must be
  cited"; only a group with no locants drops it; '[(1R)-1-chloropropyl]benzene
  (PIN)'.
"""
import re

import pytest
from rdkit import Chem

from orthonym import Orthonym
from orthonym.jvm_budget import jvm_slots
from orthonym.rules.polycyclic import (
    fusion_nomenclature_applies,
    retained_von_baeyer_parent,
)
from tests.support.rt_assert import name_is_rt_exact
from tests.support.default_tier import (  # noqa: E402
    declined_pin_row,
    default_tier_rule_applies,
)

# Default tier: the paper, Methods, "Tiers" (L73): "The default configuration emits a
# name only when the pipeline can build the preferred IUPAC name (PIN); otherwise, it
# declines." User decision 2026-09-30 ("Ship it in 1.0.2"): a name the code records
# as not the PIN is declined at the default tier with NO_VERIFIED_PIN; for the
# molecules below the test asserts that decline, the strict path's name and label,
# and the same name at the best-effort tier (tests/support/default_tier.py).
DEFAULT_TIER_DECLINES = frozenset({
    "CC(=O)OCC(C)OC(=O)CC",
    "CC12CCC(=O)C=C1C=CC1[C@@H]2CCC2(C)[C@H]1CCC21CCC(=O)O1",
    "CCCCC/C=C\\C/C=C\\CCCCCCCC(=O)O[C@H](COCCCCCCCCCCCCCCCCCC)COC(=O)CCCCCCCCCCCCCCCCCCCCCCC",
    "CCCCCCCC/C=C\\CCCCCCCC(=O)O[C@H](CO)COC(=O)CCCCCCCCCCCCCCCCC",
    "CCOCC(COC(C)=O)OC(C)=O",
    "NC12CC3CC(CC(C3)C1)C2",
    "N[C@@H](Cc1ccccc1)C(=O)N[C@@H](CCC(=O)O)C(=O)N[C@@H](CC(=O)O)C(=O)O",
    "OC(=O)C12C3C4C1C5C2C3C45",
    "OC1C2CC3CC1CC(O)(C3)C2",
    "OCC1CCCN2CCCCC12",
})
# ... whose best-effort name is another one (it reads back exactly). lane/l17 item 2, the glycerol 1-ether 2,3-diester: the
# default tier's name cites both esters as prefixes of the ether ('...-1-(octadecyloxy)-3-(tetracosanoyloxy)propane':
# its pipeline name for the alcohol word is the carbon count 'nonatriacontyl', another molecule, so the weave builds it).
# The best-effort tier's pipeline spells the alcohol word with the substituent primitive and names the ester as an ester,
# '...-3-(octadecyloxy)propyl tetracosanoate' (OPSIN reads it back to the input). General methodology
# (the Blue Book): "All preferred IUPAC names for esters are named by functional class nomenclature"
# class 9 esters rank above ethers' substituents, so the ester is the parent, as Esters cited as
# prefixes asks only for "another group ... that has priority for citation as the principal group".
# (lane lqg) the default tier names it as an ester too now ('...-3-(octadecyloxy)propyl tetracosanoate', _DEMOTED below):
# its probe name, another molecule, no longer ends the split at the PIN tier, so no row is named otherwise here
BEST_EFFORT_NAMES_IT_OTHERWISE: frozenset = frozenset()


def _declined_pin_row(smiles):
    return declined_pin_row(
        smiles, best_effort_same=smiles not in BEST_EFFORT_NAMES_IT_OTHERWISE)


def _row(smiles):
    if smiles in DEFAULT_TIER_DECLINES and default_tier_rule_applies():
        return _declined_pin_row(smiles)
    with jvm_slots(1, purpose="test-non-pin-class-labels"):
        return Orthonym(style="pin").name_tiered(smiles)


_DEMOTED = [
    # von Baeyer names of fusion-nameable systems (canary DK-VBFUSED; TRIAGE rows 89/90). The epoxy-bridged
    # diterpene diol of TRIAGE row 89 left this list in lane DT5 (2026-11-01, change-asserted-value): its
    # bridged fused name is built now and ships pin_verified (tests/unit/rules/test_dt5_ring_ladder.py,
    # ``BRIDGED_WITH_SMALL_RING``), as (the Blue Book) asks: "No mancude ring, so a phane
    # name is not allowed; the bridged fused ring name is preferred to the von Baeyer name."
    # wp7 change-asserted-value: 'dimethyl' keys at 'methyl', before 'oxo';
    # the primed locants are locants. Was "...-5,6'-dioxo-9',13'-dimethylspiro[...]".
    # OPSIN 2.9.0 full-InChIKey exact.
    # quick-wins F-Q1: '0^2,7.0^11,15' before '0^4,9.0^13,17'
    ("CC12CCC(=O)C=C1C=CC1[C@@H]2CCC2(C)[C@H]1CCC21CCC(=O)O1",
     "(1'S,11'S)-2',15'-dimethyl-5,5'-dioxospiro[oxolane-2,14'-tetracyclo[8.7.0.0^2,7."
     "0^11,15]heptadeca-6,8-diene]"),
    # von Baeyer name of cubane (canary DK-ADAM). The two adamantane rows left this list in lane lamd (2026-12-17,
    # change-asserted-value): 'adamantane-1,4-diol' and 'adamantan-1-amine' ship pin_verified (the
    # retained parent; tests/unit/rules/test_retained_adamantane.py); cubane stays here, its locant omission
    # is not built.
    ("OC(=O)C12C3C4C1C5C2C3C45", "pentacyclo[4.2.0.0^2,5.0^3,8.0^4,7]octane-1-carboxylic acid"),
    # retained peptide names, also inside an acyl prefix (canary DK-PEP)
    # (Pro-Ala-Ala left this list in j7: the tripeptide substitutive PIN is built,
    # '(2S)-2-{(2S)-2-[(2S)-pyrrolidine-2-carboxamido]propanamido}propanoic acid',
    # pinned in tests/integration/test_stereo_benchmark.py)
    ("N[C@@H](Cc1ccccc1)C(=O)N[C@@H](CCC(=O)O)C(=O)N[C@@H](CC(=O)O)C(=O)O",
     "(S)-(phenylalanylglutamylamino)butanedioic acid"),
    # (stereoparent acid as hydroxy + oxo, canary DK-ACIDPFX: left this list in j7 --
    # the steroid producer cites the acid as the '-26-oic acid' suffix,
    # '(25S)-3-oxo-5α-cholestan-26-oic acid' (the Blue Book), kept
    # at the PIN tier by the controller ruling on names; pinned in
    # tests/unit/rules/test_j7_defects_misc.py)
    # (the whole-graph R/S pregna-1,4-diene row of canary DK-P101CIP left this list, NPL 2026-11-01:
    # INTRODUCTION, the Blue Book "PINs are not identified for the compounds in this Chapter", so the route
    # offers the systematic name, a pin_verified row of ``_NPL_SYSTEMATIC`` below)
    # (canary DK-GLYSUB is a method (1) PIN now: tests/unit/rules/test_partial_polyester_method_1.py)
    # Suite fix j4 (TRIAGE g3 C10b): polyol esters cited as acyloxy prefixes on the
    # bare hydride -- the decomposition weave (glycerol diester ether) and the
    # rules.esters.name_polyol_polyester fallback.;
    # "Method (1) generates preferred IUPAC names".
    # change-asserted-value (lane lqg): was '...-1-(octadecyloxy)-3-(tetracosanoyloxy)propane' (the esters as prefixes of
    # the ether); the probe name of another molecule no longer ends the split at the PIN tier, so the ester is the
    # parent as asks. Still no PIN: two different anions on one alcoholic component take method (1)
    #. Independent check: the best-effort tier gave this same name before the change (the
    # comment above BEST_EFFORT_NAMES_IT_OTHERWISE) and the row's read-back is asserted below. Mutation: with the probe
    # rule back at the wider tiers only, the old name returns.
    ("CCCCC/C=C\\C/C=C\\CCCCCCCC(=O)O[C@H](COCCCCCCCCCCCCCCCCCC)COC(=O)"
     "CCCCCCCCCCCCCCCCCCCCCCC",
     "(2R)-2-{[(9Z,12Z)-octadeca-9,12-dienoyl]oxy}-3-(octadecyloxy)propyl tetracosanoate"),
    ("CCOCC(COC(C)=O)OC(C)=O", "1,2-bis(acetyloxy)-3-ethoxypropane"),
    # a diol with two different acids takes method (2) of "When anions are different, two methods are used"
    # (the Blue Book, example '2,3-bis(acetyloxy)propyl propanoate'): the senior (longer) acid is the
    # anion, the other ester a prefix of the organyl group; acceptable, not the PIN ('propane-1,2-diyl acetate propanoate')
    ("CC(=O)OCC(C)OC(=O)CC", "1-(acetyloxy)propan-2-yl propanoate"),
    # catalog names with no Blue Book standing (the three saturated parents left this list in LO3:
    # the builder's PIN is offered in place of the catalogue name, see _CONTROLS below)
    ("OCC1CCCN2CCCCC12", "(quinolizidin-1-yl)methanol"),
    # (rest-of-suite s16, '4-[(S)-2-amino-2-carboxyethoxy]-4-oxobutanoic acid', left this
    # list in decision A part 2, 2026-09-27: the substituent's own numbering now reaches
    # the stereo emitter and the row ships its PIN '4-[(2S)-2-amino-2-carboxyethoxy]-4-
    # oxobutanoic acid' at pin_verified -- pinned in tests/integration/test_stereo_benchmark.py)
]


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles,expected", _DEMOTED)
def test_known_non_pin_class_ships_demoted(smiles, expected):
    row = _row(smiles)
    assert row["name"] == expected
    assert row["tier"] not in ("pin_verified", "abstain") and not row["is_pin"]
    assert name_is_rt_exact(expected, smiles)


@pytest.mark.opsin_gate
@pytest.mark.usefixtures("np_producer_only")   # NPL 2026-11-01: the list name is the fallback; the label is the subject
def test_carveout_stereoparent_is_labelled_by_its_list_identity():
    # 'germacrane' ships through the np_stereoparent carve-out: OPSIN cannot parse it.
    # It is a name of the natural-product list, matched by the exact structure
    # (Table 10.1 (c) terpenes, the Blue Book) and its label says so:
    # verified 'identity' (the exact structure match, not an OPSIN verdict). It is no PIN:
    # INTRODUCTION (the Blue Book) "Preferred IUPAC names (PINs) are not
    # identified for the compounds in this Chapter." The paper's run and the
    # decision of 2026-09-30 (c) labelled it pin_verified; the lead decided on 2026-10-17 (the user
    # delegating it to the Blue Book) that this class is systematic_verified. The name is unchanged
    # (OPSIN reads none, below); mutation: the tier assertion fails on the commit before.
    # Since 2026-11-02 (user decision "decide what the Blue Book says") the PIN tier declines the list name (it is
    # no PIN, the sentence above), so the row is the strict path's (the emission rule switched off).
    from tests.support.default_tier import assert_default_tier_declines, strict_path_row
    assert_default_tier_declines("CC(C)[C@@H]1CC[C@H](C)CCC[C@H](C)CC1")
    row = strict_path_row("CC(C)[C@@H]1CC[C@H](C)CCC[C@H](C)CC1")
    assert row["name"] == "germacrane"
    assert row["opsin"] == "unverified"
    assert row["tier"] == "systematic_verified" and row["verified"] == "identity", row
    assert row["is_pin"] is False, row


_CONTROLS = [
    # LO3: (the Blue Book) "Preferred IUPAC names for the partially saturated and
    # fully saturated compounds are formed by using 'hydro' prefixes"
    # "Total hydrogenation is indicated by the appropriate multiplicative prefixes ... but locants
    # are omitted"; 'quinolizidine' / 'pyrrolizidine' / 'indolizidine' have 0 hits in the book. OPSIN
    # 2.9.0 reads the three names back to the inputs. ASSUMED: '2H' for quinolizine (1H cannot exist).
    ("C1CCN2CCCCC2C1", "octahydro-2H-quinolizine"),
    ("C1CC2CCCN2C1", "hexahydro-1H-pyrrolizine"),
    ("C1CCN2CCCC2C1", "octahydroindolizine"),
    ("C1CC2CCC1C2", "bicyclo[2.2.1]heptane"),                    # the Blue Book
    ("C1CC2CC1C1CC21", "tricyclo[3.2.1.0^2,4]octane"),           # cf. the Blue Book
    ("C12C3C1C1C2C31", "tetracyclo[2.2.0.0^2,6.0^3,5]hexane"),   # the Blue Book
    ("CC1(C)C2CCC1(C)C(=O)C2", "1,7,7-trimethylbicyclo[2.2.1]heptan-2-one"),
    ("C1CCC2CCCCC2C1", "decahydronaphthalene"),                   # the Blue Book
    ("C1CCC2CCCC2C1", "octahydro-1H-indene"),
    ("C12CC3CC(C1)CC(C3)C2", "adamantane"),                       # the Blue Book
    ("C12C3C4C1C5C2C3C45", "cubane"),                             # the Blue Book
    ("C[C@H](N)C(=O)N[C@@H](C)C(=O)O", "(2S)-2-[(2S)-2-aminopropanamido]propanoic acid"),
    # (the 5β-androstane-3β,17β-diol control moved to ``_NPL_SYSTEMATIC``, NPL 2026-11-01)
    ("CC(=O)OC[C@@H](O)COC(C)=O", "2-hydroxypropane-1,3-diyl diacetate"),
    ("CC(=O)OCC(COC(C)=O)OC(C)=O", "propane-1,2,3-triyl triacetate"),  # the Blue Book
    ("CC[C@@H](Cl)c1ccccc1", "[(1R)-1-chloropropyl]benzene"),       # the Blue Book
    # the bridged fused PIN ("the bridged fused ring name is preferred to
    # the von Baeyer name"), since S2c-1 named on the benzo-name parent 1,2-benzodioxocine
    ("CC1(C)CC=C[C@]2(C)OO[C@@H]3C[C@@]12CC[C@H]3O",
     "(3R,4R,6aS,10aS)-7,7,10a-trimethyl-3,4,5,6,8,10a-hexahydro-7H-3,6a-methano-1,2-benzodioxocin-4-ol"),
]


# NPL 2026-11-01: INTRODUCTION (the Blue Book) "Preferred IUPAC names (PINs) are not identified for the
# compounds in this Chapter"; the route offers the systematic name of Chapters to first. These two
# steroid rows were a demoted class and a control with a name; each is now a systematic PIN, pin_verified,
# read back by OPSIN 2.9.0 to the full InChIKey.
_NPL_SYSTEMATIC = [
    ("C[C@]12CC[C@H]3[C@@H](CC[C@@H]4C[C@@H](O)CC[C@@]43C)[C@@H]1CC[C@@H]2O",
     "(3S,5R,8R,9S,10S,13S,14S,17S)-10,13-dimethylhexadecahydro-1H-cyclopenta[a]phenanthrene-3,17-diol"),
    ("C[C@H]1C[C@H]2[C@@H]3CCC4=CC(=O)C=C[C@]4(C)[C@@]3(Cl)[C@@H](O)C[C@]2(C)[C@@]1(O)C(=O)CO",
     "(8S,9R,10S,11S,13S,14S,16S,17R)-9-chloro-11,17-dihydroxy-17-(hydroxyacetyl)-10,13,16-trimethyl-"
     "6,7,8,9,10,11,12,13,14,15,16,17-dodecahydro-3H-cyclopenta[a]phenanthren-3-one"),
]


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles,expected", _NPL_SYSTEMATIC)
def test_steroid_rows_now_systematic_pins(smiles, expected):
    row = _row(smiles)
    assert row["name"] == expected and row["tier"] == "pin_verified" and row["is_pin"], row
    assert name_is_rt_exact(expected, smiles)


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles,expected", _CONTROLS)
def test_controls_stay_pin_verified(smiles, expected):
    row = _row(smiles)
    assert row["name"] == expected and row["tier"] == "pin_verified" and row["is_pin"]


# ---------------------------------------------------------------------------------
# The ring criterion itself, on skeletons rebuilt from von Baeyer descriptors
# (main ring, main bridge, then each secondary bridge 'n^i,j').
# ---------------------------------------------------------------------------------

def _skeleton(descriptor):
    parts = re.fullmatch(r"\w*?cyclo\[(.*)\]", descriptor).group(1).split(".")
    a, b, c = (int(x) for x in parts[:3])
    bonds = [(k, k + 1) for k in range(1, a + b + 2)] + [(a + b + 2, 1)]
    top, prev = a + b + 2, 1
    for _ in range(c):
        top += 1
        bonds.append((prev, top))
        prev = top
    bonds.append((prev, a + 2))
    for sec in parts[3:]:
        length, i, j = (int(x) for x in re.fullmatch(r"(\d+)\^(\d+),(\d+)", sec).groups())
        prev = i
        for _ in range(length):
            top += 1
            bonds.append((prev, top))
            prev = top
        bonds.append((prev, j))
    rw = Chem.RWMol()
    for _ in range(top):
        rw.AddAtom(Chem.Atom(6))
    for x, y in bonds:
        rw.AddBond(x - 1, y - 1, Chem.BondType.SINGLE)
    mol = rw.GetMol()
    Chem.SanitizeMol(mol)
    return mol


@pytest.mark.parametrize("descriptor,expected", [
    ("bicyclo[4.4.0]", True),             # decahydronaphthalene (PIN), the Blue Book
    ("bicyclo[3.3.0]", True),             # octahydropentalene
    ("bicyclo[12.4.0]", True),            # dodecahydrobenzo[14]annulene (PIN), the Blue Book
    ("tricyclo[12.3.1.0^5,10]", True),    # methanobenzo[13]annulene (PIN), the Blue Book
    ("tricyclo[5.2.1.0^2,6]", True),      # hexahydro-1H-4,7-methanoindene (PIN), the Blue Book
    ("tricyclo[4.4.2.0^2,7]", True),      # 4,8-ethanopyrano[4,3-c]pyran (PIN), the Blue Book
    ("bicyclo[4.1.0]", False),            # the Blue Book (one ring of five or more)
    ("bicyclo[4.2.0]", False),            # the Blue Book
    ("bicyclo[3.2.0]", False),
    ("bicyclo[2.2.1]", False),
    ("tricyclo[3.3.1.1^3,7]", False),     # adamantane skeleton (bridged, not fused)
    ("tetracyclo[3.2.0.0^2,7.0^4,6]", False),   # the Blue Book (the 5-rings share 3 atoms)
    ("pentacyclo[4.2.0.0^2,5.0^3,8.0^4,7]", False),  # cubane, the Blue Book
    ("tetracyclo[2.2.0.0^2,6.0^3,5]", False),        # the Blue Book
    ("tricyclo[3.2.1.0^2,4]", False),                # the Blue Book
])
def test_fusion_nomenclature_applies_on_bb_skeletons(descriptor, expected):
    mol = _skeleton(descriptor)
    ring_atoms = {a.GetIdx() for a in mol.GetAtoms()}
    assert fusion_nomenclature_applies(mol, ring_atoms) is expected


def test_retained_von_baeyer_parent_is_all_carbon_only():
    ada = Chem.MolFromSmiles("C12CC3CC(C1)CC(C3)C2")
    assert retained_von_baeyer_parent(ada, set(range(ada.GetNumAtoms()))) == "adamantane"
    cub = Chem.MolFromSmiles("C12C3C4C1C5C2C3C45")
    assert retained_von_baeyer_parent(cub, set(range(cub.GetNumAtoms()))) == "cubane"
    aza = Chem.MolFromSmiles("C1C2CC3CC1NC(C2)C3")
    assert retained_von_baeyer_parent(aza, set(range(aza.GetNumAtoms()))) is None
