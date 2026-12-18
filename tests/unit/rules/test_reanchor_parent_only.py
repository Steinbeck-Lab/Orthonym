"""The stereo re-anchor renumbers the parent's atoms only.

A descriptor is "preceded by a numerical or letter locant ... when such locants are present" (the Blue Book):
the descriptor of a substituent's centre stays with the substituent. OPSIN's atom-to-locant map of a name also numbers
a substituent's own atoms ('3-oxiranyl-1H-indole': the oxirane carbon is its '2'), so a re-anchor on that whole map put
the substituent's descriptor at the front of the parent's name ('(2R)-3-oxiranyl-1H-indole', read back by OPSIN only
because the molecule has one centre). Such a name carries no PIN label.
"""
import pytest

from orthonym.cli import _tiered_namer

pytestmark = pytest.mark.unit


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [
    # the hoisted '(2R)-3-oxiranyl-1H-indole' never ships as a PIN; the ring-yl writer cites the descriptor inside its
    # own prefix (the Blue Book, 'oxiranyl' without a locant:)
    ("c1ccc2c([C@@H]3CO3)c[nH]c2c1", "3-[(R)-oxiranyl]-1H-indole"),
    ("C1[C@@H](O1)COC2=CC=CC3=C2C=CC=N3", "5-{[(R)-oxiranyl]methoxy}quinoline"),
])
def test_a_substituent_descriptor_is_not_cited_at_the_front(opsin_gate, smiles, name):
    row = _tiered_namer("pin", "pin").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (name, "pin_verified")


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [
    ("N#Cc1cccc([C@@H]2CO2)c1", "3-[(R)-oxiranyl]benzonitrile"),
])
def test_the_substituent_descriptor_inside_its_marks_keeps_the_pin(opsin_gate, smiles, name):
    row = _tiered_namer("pin", "pin").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (name, "pin_verified")


# a descriptor block inside a multiplied prefix is cited once per copy: '5,7-bis[(2E)-3,7-dimethylocta-2,6-dien-1-yl]'
# carries two E descriptors; counted once, the parent block was declined and the whole-map re-anchor hoisted the two
# E at the front ('(1R,2E,2'E,5R,7R)-...-5,7-bis[3,7-dimethylocta-2,6-dien-1-yl]-...', a false PIN)
@pytest.mark.parametrize("name, count", [
    ("(1R,5R,7R)-3-(3,4-dihydroxybenzoyl)-5,7-bis[(2E)-3,7-dimethylocta-2,6-dien-1-yl]-4-hydroxy", 5),
    ("14,23-di[(2S)-butan-2-yl]", 2),
    ("bis{4-[(1R)-1-hydroxyethyl]phenyl}", 2),
    ("(2R,3S)-2,3-dihydroxybutanedioic acid", 2),
])
def test_a_multiplied_block_counts_once_per_copy(name, count):
    from orthonym.rules.stereochemistry import count_expressed_stereo_descriptors
    assert count_expressed_stereo_descriptors(name) == count


@pytest.mark.opsin_gate
def test_the_e_descriptor_stays_inside_the_multiplied_prefix(opsin_gate):
    row = _tiered_namer("pin", "pin").name_tiered(r"CC(C)=CCC/C(C)=C/C[C@@H]1C[C@@]2(C/C=C(\C)CCC=C(C)C)C(=O)[C@](CC=C(C)C)(C(=O)C(C(=O)c3ccc(O)c(O)c3)=C2O)C1(C)C")
    assert (row["name"], row["tier"]) == ("(1R,5R,7R)-3-(3,4-dihydroxybenzoyl)-5,7-bis[(2E)-3,7-dimethylocta-2,6-dien-1-yl]-4-hydroxy-8,8-dimethyl-1-(3-methylbut-2-en-1-yl)bicyclo[3.3.1]non-3-ene-2,9-dione", "pin_verified")


# The re-anchor's map numbers a substituent's atoms too, for a double bond as for a centre, and with no builder's map
# (a ring parent the handler numbered without one) every unit is on it: '(3Z,6R,7S)-7-[3-...-3-(methoxyimino)-2-
# oxopropyl]-...' cited the oxime of the 7-substituent as the parent's C-3, '(1R,2S,4S)-N-(bicyclo[2.2.1]heptan-2-yl)-
# ...purin-6-amine' the centres of the prefix; OPSIN reads both back (it tries a front descriptor on every group) and
# both were pin_verified. (the Blue Book): "When they relate to substituent groups, they are cited at the
# front of the corresponding prefix." The scope placement of the stereo-free name replaces such a block.
CEPHEM_ACID = r"CO/N=C(/C1=NSC(=N1)N)\C(=O)C[C@H]2[C@H]3CCC(=C(N3C2=O)C(=O)O)SC6=NN=CS6"
CEPHEM_ESTER = r"CO/N=C(/C1=NSC(=N1)N)\C(=O)C[C@H]2[C@H]3CCC(=C(N3C2=O)C(=O)OC(c4ccccc4)c5ccccc5)SC6=NN=CS6"
_CEPHEM = ("(6R,7S)-7-[(3Z)-3-(5-amino-1,2,4-thiadiazol-3-yl)-3-(methoxyimino)-2-oxopropyl]-8-oxo-3-[(1,3,4-thiadiazol-"
           "2-yl)sulfanyl]-1-azabicyclo[4.2.0]oct-2-ene-2-carbox")


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [
    (CEPHEM_ACID, _CEPHEM + "ylic acid"),
    (CEPHEM_ESTER, "diphenylmethyl " + _CEPHEM + "ylate"),
])
def test_a_substituent_double_bond_is_cited_in_its_prefix(opsin_gate, smiles, name):
    # the PIN tier ships no hoisted block; the wider tiers cite the Z in its prefix (below the PIN: the inner prefix
    # is a breadth piece) -- named twice in one process: a second naming served from the memo keeps the same row
    for _ in range(2):
        assert _tiered_namer("pin", "pin").name_tiered(smiles)["tier"] != "pin_verified"
        for tier in ("valid", "complete", "best-effort"):
            row = _tiered_namer("pin", tier).name_tiered(smiles)
            assert row["name"] == name and row["tier"] != "pin_verified", (tier, row)


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [
    # no builder's map: the three centres are the prefix's
    ("Cn1cnc2c(N[C@H]3C[C@H]4CC[C@@H]3C4)ncnc21", "N-[(1R,2S,4S)-bicyclo[2.2.1]heptan-2-yl]-9-methyl-9H-purin-6-amine"),
    # the front composition '(3E)-diethyl {1-[3-...' is replaced by the same placement: the right PIN stays
    ("CCOP(=O)(C(C)C1=C/C(=N/OS(=O)(=O)C)/CCC1)OCC",
     "diethyl {1-[(3E)-3-{[(methanesulfonyl)oxy]imino}cyclohex-1-en-1-yl]ethyl}phosphonate"),
])
def test_the_scope_placement_keeps_the_pin(opsin_gate, smiles, name):
    for _ in range(2):
        row = _tiered_namer("pin", "pin").name_tiered(smiles)
        assert (row["name"], row["tier"]) == (name, "pin_verified")


@pytest.mark.opsin_gate
def test_a_hoisted_block_with_no_placement_ships_below_the_pin(opsin_gate):
    # no placement reads back ('(1E,...)' is the E of the inner ylidene): the name stays, below the PIN
    smiles = r"C1C2C/C(=N\NC(=O)CCCCCC(=O)N/N=C\3/C4CC(C3)CC4)/C(C1)C2"
    row = _tiered_namer("pin", "best-effort").name_tiered(smiles)
    assert row["name"].startswith("(1E,2E)-2-({7-[(bicyclo[2.2.1]heptan-2-ylidene)hydrazinyl]") and not row["is_pin"]


# "Lowest set of locants" (the Blue Book): "Primed locants are placed immediately after the corresponding
# unprimed locants in a set arranged in ascending order" ('(1(1′)E,3E,3′E)-3,3′-diethylidene-1,1′-bi(cyclobutylidene)',
#). The placement's key read the prime as text, so "'" sorted before the descriptor letter: '(1''E,1'E,1E)-'.
@pytest.mark.parametrize("texts, ordered", [
    (["1''E", "1E", "1'E"], ["1E", "1'E", "1''E"]),
    (["4aR", "4'S", "4R", "5S", "3R"], ["3R", "4R", "4'S", "4aR", "5S"]),
    (["12S", "2R", "10R"], ["2R", "10R", "12S"]),
])
def test_primed_descriptors_follow_their_unprimed_locant(texts, ordered):
    from orthonym.rules.prefix_stereo import _descriptor_key
    assert sorted(texts, key=_descriptor_key) == ordered


# One block in a multiplied substituent prefix reaches every copy, so the copies' descriptors are cited once, inside
# the prefix: (the Blue Book) "When they relate to substituent groups, they are cited at the front of the
# corresponding prefix"; '(2R,3r,4R,5s,6R)-2,6-dichloro-3,5-bis[(1S)-1-chloroethyl]heptan-4-ol (PIN)',
# 'di[(E)-ethylidene]'. The placement used to fall through to the name front, where OPSIN gives the primed
# locant to the copy ('(1E,1'E,1''E)-2,2,3-tri(cyclodec-1-en-1-yl)propanoate', '(1R,1'R,2S,2'S,4S,4'S)-2,6-bis[...]',
# pin_verified). OPSIN 2.9.0 reads each name below back to the input's key.
NORBORNYL_BIS_O = "Cn1cnc2c(O[C@H]3C[C@H]4CC[C@@H]3C4)nc(O[C@H]3C[C@H]4CC[C@@H]3C4)nc21"
NORBORNYL_MIRROR_O = "Cn1cnc2c(O[C@H]3C[C@H]4CC[C@@H]3C4)nc(O[C@@H]3C[C@@H]4CC[C@H]3C4)nc21"


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [
    (NORBORNYL_BIS_O, "2,6-bis{[(1R,2S,4S)-bicyclo[2.2.1]heptan-2-yl]oxy}-9-methyl-9H-purine"),
    ("Cn1cnc2c(N([C@H]3C[C@H]4CC[C@@H]3C4)[C@H]3C[C@H]4CC[C@@H]3C4)ncnc21",
     "N,N-di[(1R,2S,4S)-bicyclo[2.2.1]heptan-2-yl]-9-methyl-9H-purin-6-amine"),
])
def test_the_copies_of_a_multiplied_prefix_cite_one_block_inside_it(opsin_gate, smiles, name):
    for tier in ("pin", "best-effort"):
        row = _tiered_namer("pin", tier).name_tiered(smiles)
        assert (row["name"], row["tier"]) == (name, "pin_verified"), (tier, row)


@pytest.mark.opsin_gate
def test_a_multiplied_ring_prefix_cites_its_descriptor_inside_the_prefix(opsin_gate):
    smiles = r"C1CCC/C=C(\CCCC1)/CC(C(=O)[O-])(/C/2=C/CCCCCCCC2)/C/3=C/CCCCCCCC3"
    for tier in ("valid", "best-effort"):
        row = _tiered_namer("pin", tier).name_tiered(smiles)
        assert row["name"] == "2,2,3-tri[(1E)-cyclodec-1-en-1-yl]propanoate", (tier, row)


@pytest.mark.opsin_gate
def test_copies_with_different_descriptors_get_no_pin(opsin_gate):
    # mirror-image copies have no multiplied form ('bis[(1r,4r)-4-methylcyclohexyl][(1s,4s)-4-methylcyclohexyl]phosphane',
    #): the front block '(1S,1'R,2R,2'S,4R,4'S)-2,6-bis[...]' rests on which copy OPSIN primes
    assert not _tiered_namer("pin", "pin").name_tiered(NORBORNYL_MIRROR_O)["is_pin"]
    row = _tiered_namer("pin", "best-effort").name_tiered(NORBORNYL_MIRROR_O)
    assert row["tier"] != "pin_verified" and not row["is_pin"], row


@pytest.mark.opsin_gate
def test_a_multiplied_parent_keeps_its_descriptors_at_the_front(opsin_gate):
    # the units of the multiplied parent of a multiplicative name stand at the front with primed locants:
    # '(2S,2′S)-2,2′-{oxybis[(1E)-ethene-2,1-diyl-4,1-phenylene]}dipropanoic acid (PIN)'
    row = _tiered_namer("pin", "pin").name_tiered("C[C@@H]1CCCCN1CCN1CCCC[C@H]1C")
    assert (row["name"], row["tier"]) == ("(2R,2'R)-1,1'-(ethane-1,2-diyl)bis(2-methylpiperidine)", "pin_verified")


@pytest.mark.parametrize("name, place, expected", [
    ("N-[cyclopropyl(phenyl)methyl]acetamide", 3, False),        # the part's own level cites no locant
    ("N-(butan-2-yl)acetamide", 3, True),
    ("(9-methyl-9H-purin-6-yl)(phenyl)methanol", 0, False),      # locants only inside enclosed sub-parts
    ("9-methyl-9H-purine", 0, True),
    ("2-(bicyclo[2.2.1]heptan-2-yl)", 3, True),                  # '[2.2.1]' is no locant, '-2-' is
    ("oxiranyl", 0, False),
    ("N-methylethanimidic acid", 0, False),                       # a letter locant is no number locant
    ("2H-pyran", 0, False),                                       # indicated hydrogen is no number locant
])
def test_a_part_cites_a_number_locant(name, place, expected):
    from orthonym.rules.prefix_stereo import _part_cites_number_locant
    assert _part_cites_number_locant(name, place) is expected


@pytest.mark.parametrize("name, anchor, expected", [
    ("2,6-bis[(bicyclo[2.2.1]heptan-2-yl)oxy]-9-methyl-9H-purine", "(bicyclo", True),
    ("2,2,3-tri(cyclodec-1-en-1-yl)propanoate", "tri(", True),
    ("2,2'-{oxybis[ethene-2,1-diyl-4,1-phenylene]}dipropanoic acid", "bis[", True),
    ("1,1'-(ethane-1,2-diyl)bis(2-methylpiperidine)", "bis(", False),   # the multiplied parent
    ("4,4'-oxydi(cyclohexane-1-carboxylic acid)", "di(", False),
    ("di(propan-2-yl) butanedioate", "di(", False),                   # an alcohol component word
    ("N-(butan-2-yl)acetamide", "N-(", False),
])
def test_a_place_inside_a_multiplied_substituent_prefix(name, anchor, expected):
    from orthonym.rules.prefix_stereo import _in_multiplied_prefix
    place = name.index(anchor) + (1 if anchor.startswith("(") else len(anchor))
    assert _in_multiplied_prefix(name, place) is expected


@pytest.mark.parametrize("flat, smiles, name", [
    # USER ruling 2026-12-07: a descriptor carries a locant exactly when the stereo-free name does
    ("N-[cyclopropyl(phenyl)methyl]acetamide", "CC(=O)N[C@@H](C1CC1)c1ccccc1", "N-[(S)-cyclopropyl(phenyl)methyl]acetamide"),
    ("N-(butan-2-yl)acetamide", "CC(=O)N[C@@H](C)CC", "N-[(2S)-butan-2-yl]acetamide"),
])
def test_the_placement_cites_a_locant_only_where_the_part_does(flat, smiles, name):
    from orthonym.rules.prefix_stereo import scope_placement
    assert scope_placement(flat, smiles) == name
