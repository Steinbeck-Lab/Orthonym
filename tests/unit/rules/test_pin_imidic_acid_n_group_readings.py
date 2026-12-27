"""An imidic acid whose N-substituent holds a heteroatom or a group of its own (lane liminol).

"Substitutive nomenclature, suffix mode" (the Blue Book): "Preferred names of imidic acids
are those derived from systematic substitutive preferred IUPAC names of carboxylic acids"; "SENIORITY ORDER FOR
CLASSES", Table 4.1 class 7a: the imidic acids rank with the acids, above the esters (class 9), the
amides (class 11), the ketones, the alcohols and the amines. So R-C(=N-R')-OH is the imidic acid with R' cited
as an N-prefix, the groups of R' inside that prefix (as on an amide's N: 'N,4-dimethyl-N-(3-methylphenyl)benzamide
(PIN)').

The group is read so in a second reading only (``assembly.two_readings``): the strict reading (today's) names every
molecule first, and the relaxed reading's row is taken where it is the PIN, or a higher tier at a wider tier. A row
is the rules' own for a compound the book does not print; each is read back by OPSIN to the input's full InChIKey and
to its isomeric SMILES (the key does not see which tautomer of the group is drawn).
"""
import pytest
from rdkit import Chem

from orthonym import Orthonym
from orthonym.assembly import two_readings
from orthonym.cli import _emit_tier_flags
from orthonym.assembly.two_readings import relaxed_active, relaxed_reading, triggers
from orthonym.perception.functional_groups import detect_functional_groups

from tests.support.pin_tiers import assert_pin_at_both_tiers, name_breadth, name_default
from tests.support.rt_assert import name_is_rt_exact

pytestmark = pytest.mark.opsin_gate

# the relaxed reading's PINs: one row for each kind of group on the N
RELAXED_ROWS = [
    ("CC(O)=NCCO", "N-(2-hydroxyethyl)ethanimidic acid"),                         # hydroxy
    ("OC=NCCOC", "N-(2-methoxyethyl)methanimidic acid"),                          # ether
    ("CC(O)=NCCN", "N-(2-aminoethyl)ethanimidic acid"),                           # amino
    ("CC(O)=NCCS", "N-(2-sulfanylethyl)ethanimidic acid"),                        # thiol: cited once
    ("CC(O)=NCC(=O)C", "N-(2-oxopropyl)ethanimidic acid"),                        # oxo
    ("CC(O)=NCC(N)=O", "N-(2-amino-2-oxoethyl)ethanimidic acid"),                 # carboxamide
    ("CC(O)=NCC(F)(F)F", "N-(2,2,2-trifluoroethyl)ethanimidic acid"),             # halogen
    ("CC(S)=Nc1ccc(Br)cc1", "N-(4-bromophenyl)ethanimidothioic acid"),            # an S acid, a halogen on an aryl
    ("COc1ccc(N=C(C)S)cc1", "N-(4-methoxyphenyl)ethanimidothioic acid"),          # an ether on an aryl
    ("C=CC(C)N=C(C)S", "N-(but-3-en-2-yl)ethanimidothioic acid"),                 # a double bond of its own
    ("CC(O)=NC1CCOCC1", "N-(oxan-4-yl)ethanimidic acid"),                         # a heterocycle
    ("OC(=NCCO)c1ccccc1", "N-(2-hydroxyethyl)benzenecarboximidic acid"),          # a benzene parent
    # a ring parent: the best-effort route named it '{hydroxy[(2-hydroxyethyl)imino]methyl}cyclohexane' in the
    # relaxed reading; the PIN tier's choice is the wider tier's too
    ("OC(=NCCO)C1CCCCC1", "N-(2-hydroxyethyl)cyclohexanecarboximidic acid"),
]


def _isomeric_read_back(name, smiles):
    """True iff OPSIN reads ``name`` to the input's ISOMERIC canonical SMILES (the full key does not see which
    tautomer of -C(=N-R)-XH is drawn)."""
    from tests.support.rt_assert import _canon, _independent_parse
    read = _independent_parse(name, smiles)
    return bool(read) and _canon(read) == _canon(smiles)


def _best_effort():
    return Orthonym(style="pin", **_emit_tier_flags("best-effort"))


def _strict(namer, smiles):
    """The strict reading's row: the entry method as it was before the step wrapped it."""
    return two_readings._INNER["name_tiered"](namer, smiles)


@pytest.mark.parametrize("smiles,pin", RELAXED_ROWS)
def test_the_relaxed_reading_gives_the_pin(smiles, pin):
    assert_pin_at_both_tiers(smiles, pin)
    assert _isomeric_read_back(pin, smiles), (smiles, pin)


def test_a_wider_tier_takes_a_higher_tier_of_the_relaxed_reading():
    """The sulfo group is cited by the general route only: no PIN, and the best-effort row rises from the sulfonic
    acid name ('2-[(1-hydroxyethylidene)amino]ethane-1-sulfonic acid', systematic) to the acid's name."""
    smiles = "CC(O)=NCCS(=O)(=O)O"
    assert name_default(smiles).get("tier") != "pin_verified"
    row = name_breadth(smiles)
    assert (row.get("name"), row.get("tier")) == ("N-(2-sulfoethyl)ethanimidic acid", "pin_unverified"), row
    assert name_is_rt_exact(row["name"], smiles)


@pytest.mark.parametrize("smiles", [
    "CC(O)=NC1CCN(Cc2ccccc2)CC1",      # the relaxed reading has no PIN producer for it: today's name stands
    "CC(O)=Nc1ccc([O-])cc1",           # the anion's route meets the acid: today's phenolate name stands
    "CC(O)=NCCS(=O)(=O)O.CC([O-])=NCCS(=O)(=O)[O-].[Ca+2]",   # a salt that has no name in the relaxed reading
])
def test_a_relaxed_reading_that_is_not_better_leaves_todays_name(smiles):
    assert triggers(smiles)
    for namer in (Orthonym(), _best_effort()):
        assert namer.name_tiered(smiles) == _strict(namer, smiles), smiles
        assert namer._two_readings_outcome not in two_readings.RELAXED_OUTCOMES, smiles


def test_a_tie_of_tiers_keeps_todays_name():
    """At a wider tier the relaxed row is taken only for a higher tier: this adduct's relaxed best-effort name has the
    tier of today's name and another spelling, and today's name stands."""
    smiles = "CC(O)=NCCN.Cl"
    namer = _best_effort()
    assert namer.name_tiered(smiles) == _strict(_best_effort(), smiles)
    assert namer._two_readings_outcome == "strict"


def test_a_pin_of_the_strict_reading_is_not_read_again():
    """The base PIN of the adduct names the ester first; it stays at both tiers (a false PIN by the class order,
    lead L-IMINOLESTER, kept in this lane), and the two tiers give one name."""
    smiles = "CC(=O)OC[C@H](N)C(O)=NCCSC(C)=O.O=C(O)C(F)(F)F"
    pin, breadth = name_default(smiles), name_breadth(smiles)
    assert pin.get("tier") == "pin_verified" and pin.get("name") == breadth.get("name"), (pin, breadth)
    assert pin.get("name") == _strict(Orthonym(), smiles).get("name")


def test_a_heavy_strict_naming_ends_the_step(monkeypatch):
    """Over the work line the strict row stands: a gained row then keeps today's name."""
    import orthonym.assembly.label_check_line as lcl
    monkeypatch.setattr(lcl, "LABEL_CHECK_WORK_LINE", 0)
    namer = Orthonym()
    assert namer.name_tiered("CC(O)=NCCS") == _strict(Orthonym(), "CC(O)=NCCS")
    assert namer._two_readings_outcome == "strict-heavy"


def test_the_step_line_ends_the_wider_step(monkeypatch):
    monkeypatch.setattr(two_readings, "STEP_LINE", 0)
    namer = _best_effort()
    assert namer.name_tiered("CC(O)=NCCS") == _strict(_best_effort(), "CC(O)=NCCS")
    assert namer._two_readings_outcome == "strict-line"


def test_a_heavy_strict_pin_naming_ends_the_wider_step(monkeypatch):
    import orthonym.assembly.label_check_line as lcl
    monkeypatch.setattr(lcl, "LABEL_CHECK_WORK_LINE", 0)
    monkeypatch.setattr(two_readings, "STEP_LINE", 10 ** 6)
    namer = _best_effort()
    assert namer.name_tiered("CC(O)=NCCS") == _strict(_best_effort(), "CC(O)=NCCS")
    assert namer._two_readings_outcome == "strict-heavy-pin"


@pytest.mark.parametrize("smiles", [
    "CC(O)=[NH+]CCO.[Cl-]",            # an iminium: no trigger
    "CC(O[Na])=NCCO",                  # a covalent sodium imidate: no trigger
    "CC([Se-])=NCCO.[Na+]",            # a selenolate: no trigger
    "CC(OC(C)=O)=NCCO",                # no acid site; its naming names 'CC(O)=NCCO' nested
])
def test_a_row_the_trigger_misses_opens_no_step(smiles, monkeypatch):
    """The step opens at the outermost naming of a trigger row only; a nested naming of a triggering structure
    inside another molecule is a strict naming."""
    calls = []
    real = two_readings._choose
    monkeypatch.setattr(two_readings, "_choose", lambda *a, **k: calls.append(a[0]) or real(*a, **k))
    assert not triggers(smiles)
    for namer in (Orthonym(), _best_effort()):
        namer.name_tiered(smiles)
    assert calls == [], smiles


@pytest.mark.parametrize("method", ["name", "name_tiered", "name_with_confidence", "name_with_tree"])
def test_every_entry_method_gives_the_relaxed_pin(method):
    smiles, pin = "CC(O)=NCCO", "N-(2-hydroxyethyl)ethanimidic acid"
    result = getattr(Orthonym(), method)(smiles)
    name = result if method == "name" else (result.name if method == "name_with_tree" else result.get("name"))
    assert name == pin, result
    if method == "name_with_confidence":       # the record has the shape of any other molecule's
        assert sorted(result) == sorted(Orthonym().name_with_confidence("CC(O)=NCC")), result


def test_an_entry_method_whose_relaxed_name_differs_keeps_its_strict_result(monkeypatch):
    """The other entry methods return the relaxed reading's result only when it carries the chosen row's name."""
    real = two_readings._INNER["name"]
    monkeypatch.setitem(two_readings._INNER, "name",
                        lambda namer, *a, **k: "another name" if relaxed_active() else real(namer, *a, **k))
    smiles = "CC(O)=NCCO"
    assert Orthonym().name(smiles) == real(Orthonym(), smiles)


def test_an_entry_method_names_a_heavy_molecule_once(monkeypatch):
    """The other entry methods name in the strict reading first; over the work line that result is the answer and no
    tiered naming follows."""
    import orthonym.assembly.label_check_line as lcl
    monkeypatch.setattr(lcl, "LABEL_CHECK_WORK_LINE", 0)
    calls = []
    real = two_readings._tiered
    monkeypatch.setattr(two_readings, "_tiered", lambda *a, **k: calls.append(1) or real(*a, **k))
    namer = Orthonym()
    namer.name("CC(O)=NCCO")
    assert calls == [] and namer._two_readings_outcome == "strict-heavy"


def test_the_switch_is_off_by_default_and_keys_perception():
    """Perception of one molecule object differs by the reading and is cached apart: the strict reading never sees
    the relaxed one's groups."""
    mol = Chem.MolFromSmiles("CC(O)=NCCO")
    assert not relaxed_active()
    assert "n_substituted_imidic_acid" not in detect_functional_groups(mol)
    with relaxed_reading():
        assert relaxed_active()
        assert "n_substituted_imidic_acid" in detect_functional_groups(mol)
    assert "n_substituted_imidic_acid" not in detect_functional_groups(mol)


def test_a_fresh_frame_keeps_the_reading():
    from orthonym.assembly.fragment_naming import name_in_fresh_frame
    assert name_in_fresh_frame(relaxed_active) is False
    with relaxed_reading():
        assert name_in_fresh_frame(relaxed_active) is True


@pytest.mark.parametrize("smiles", [
    "CC(O)=NCC[NH3+]",                 # a charged atom in the N-substituent (the aminium keeps its name)
    "C/C(O)=N/CCO",                    # a configured C=N
    "OC(=NCCO)CCC(=N)O",               # two acid sites
    "N#CC(S)=Nc1ccc(OC)cc1",           # a cyano carbon beside the acid carbon (a carbonic acid derivative)
    "OC(=NCCO)c1ccncc1",               # a heterocyclic parent
    "OC(=NCCO)c1ccc2ccccc2c1",         # a fused parent
    "CC(O)=NCCC(S)=N",                 # a second acid site, the S acid in the N-substituent
    "CC(O)=NCCNC(O)=N",                # a second acid site, a carbamimidic acid in the N-substituent
])
def test_the_limits_of_the_relaxed_reading(smiles):
    with relaxed_reading():
        assert "n_substituted_imidic_acid" not in detect_functional_groups(Chem.MolFromSmiles(smiles)), smiles


def test_the_n_substituent_group_is_not_cited_again_as_a_parent_prefix():
    """'sulfanyl-N-(2-sulfanylethyl)ethanimidic acid' was the relaxed reading's name before the parent's prefixes
    left the N-substituent's groups out (``handlers._handler_shared._outside_n_substituent``)."""
    with relaxed_reading():
        row = Orthonym().name_tiered("CC(O)=NCCS")
    assert (row.get("name"), row.get("tier")) == ("N-(2-sulfanylethyl)ethanimidic acid", "pin_verified"), row


def test_the_step_opens_only_for_an_outermost_pin_style_naming_read_back_by_opsin(monkeypatch):
    from orthonym.namer import _BOOK_RETRY_OWNED
    import orthonym.tiers as tiers
    namer = Orthonym()
    assert two_readings._applies(namer, "CC(O)=NCCO")
    token = _BOOK_RETRY_OWNED.set(True)
    try:
        assert not two_readings._applies(namer, "CC(O)=NCCO")
    finally:
        _BOOK_RETRY_OWNED.reset(token)
    forced = Orthonym()
    forced._principal_group_override = "primary_alcohol"
    assert not two_readings._applies(forced, "CC(O)=NCCO")
    monkeypatch.setattr(tiers, "verification_active", lambda: False)
    assert not two_readings._applies(namer, "CC(O)=NCCO")


def test_a_naming_inside_another_opens_no_step(monkeypatch):
    """Only the outermost naming opens the step: a naming called while another is open (a nested name(), the PIN
    tier asked from inside a wider naming) reads the switch it is called in."""
    from orthonym.assembly import fragment_naming, label_check_line
    namer = Orthonym()
    assert two_readings._applies(namer, "CC(O)=NCCO")
    monkeypatch.setattr(label_check_line._state, "depth", 1, raising=False)
    assert not two_readings._applies(namer, "CC(O)=NCCO")
    monkeypatch.setattr(label_check_line._state, "depth", 0, raising=False)
    monkeypatch.setattr(fragment_naming, "name_scope_depth", lambda: 1)
    assert not two_readings._applies(namer, "CC(O)=NCCO")


def test_a_strict_pin_ends_the_wider_step_at_once():
    """A pin_verified strict row is the wider tier's row with no further naming."""
    namer = _best_effort()
    namer.name_tiered("CC(=O)OC[C@H](N)C(O)=NCCSC(C)=O.O=C(O)C(F)(F)F")
    assert namer._two_readings_outcome == "strict-pin"


def test_a_relaxed_pin_read_back_only_by_a_twin_spelling_is_not_taken():
    """The relaxed PIN row is taken only when its own string reads back (``pin_first._pin_tier_row``'s test): the
    isotope name of this row reads back only through a twin spelling, so today's row stands."""
    smiles = "CC(O)=NCCO[2H]"
    namer = Orthonym()
    row = namer.name_tiered(smiles)
    assert namer._two_readings_outcome == "strict", row
    assert row == _strict(Orthonym(), smiles)


@pytest.mark.parametrize("kwargs", [{"raise_on_limit": True}, {"on_failure": "raise"}])
def test_a_raising_call_raises_only_when_the_strict_reading_stands(kwargs):
    """A call that raises when it names nothing gets the relaxed PIN where the step takes it, and raises as today
    where the step keeps the strict reading."""
    from orthonym.errors import OrthonymLimitError
    assert Orthonym().name("CC(O)=NCCO", **kwargs) == "N-(2-hydroxyethyl)ethanimidic acid"
    with pytest.raises(OrthonymLimitError):
        Orthonym().name("CC(O)=NC1CCN(Cc2ccccc2)CC1", **kwargs)


def test_a_wider_tier_takes_no_relaxed_row_at_pin_verified(monkeypatch):
    """Where the PIN tier's strict row is a PIN and the wider strict row is not, no relaxed wider row stands in for
    the PIN tier's name."""
    rows = iter([({"tier": "pin_verified", "name": "strict PIN"}, 1), ({"tier": "pin_verified", "name": "relaxed"}, 1)])
    monkeypatch.setattr(two_readings, "_tiered", lambda *a, **k: next(rows))
    first = {"tier": "systematic_verified", "name": "today"}
    row, how, _engine = two_readings._wider_step(_best_effort(), ("CC(O)=NCCO",), {}, first, 1)
    assert (row, how) == (first, "strict")


def test_a_reading_the_step_does_not_take_leaves_no_record(monkeypatch):
    """The namer's records of its last naming are the returned naming's."""
    real = two_readings._tiered

    def later(namer, *a, **k):
        out = real(namer, *a, **k)
        namer._last_probe_record = "a later reading"
        return out
    monkeypatch.setattr(two_readings, "_tiered", later)
    namer = Orthonym()
    namer.name_tiered("CC(O)=NC1CCN(Cc2ccccc2)CC1")
    assert namer._two_readings_outcome == "strict"
    assert not hasattr(namer, "_last_probe_record")


def test_an_entry_method_at_a_wider_tier_ends_at_the_step_line(monkeypatch):
    monkeypatch.setattr(two_readings, "STEP_LINE", 0)
    calls = []
    real = two_readings._tiered
    monkeypatch.setattr(two_readings, "_tiered", lambda *a, **k: calls.append(1) or real(*a, **k))
    namer = _best_effort()
    namer.name("CC(O)=NCCO")
    assert calls == [] and namer._two_readings_outcome == "strict-line"
