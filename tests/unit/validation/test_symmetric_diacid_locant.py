"""The one substitution of a symmetric propanedioic or butanedioic acid cites no locant in the PIN; a monosubstituted
symmetric butanedioate (dianion, salt, diester) has two readings and no PIN.

Heading "Omission of locants" (the Blue Book), the symmetric-parent rule: "The locant is omitted in
monosubstituted symmetrical parent hydrides or parent compounds where there is only one kind of substitutable
hydrogen"; 'chlorobutanedioic acid (PIN)'; "All locants are omitted for parent compounds when all
substitutable hydrogen atoms have the same locant". A chiral acid or propanedioate
is left open: the book prints both forms on the acetic parent. The book's
'diacetic 2-methylbutanedioic dianhydride (PIN)' keeps the locant on a symmetric derivative of a
monosubstituted butanedioic acid, so the butanedioate has two readings.
"""
import pytest
from rdkit import Chem

from orthonym.cli import _tiered_namer
from orthonym.validation.spelling.checks_symmetric_diacid import symmetric_diacid_locant_check as check

pytestmark = pytest.mark.unit

# a locant on the substitution, or a both-readings butanedioate: no PIN
FLAGGED = {
    "OC(=O)CC(c1ccccc1)C(=O)O": "2-phenylbutanedioic acid",
    "OC(=O)CC(=C)C(=O)O": "2-methylidenebutanedioic acid",
    "CC(C(=O)[O-])C(=O)[O-]": "2-methylpropanedioate",
    "CCOC(=O)C(C)C(=O)OCC": "diethyl 2-methylpropanedioate",
    "O=C([O-])C(C(=O)[O-])c1ccccc1.[Na+].[Na+]": "disodium 2-phenylpropanedioate",
    "C(C(C(=O)[O-])O)C(=O)[O-]": "2-hydroxybutanedioate",
    "C(C(C(=O)[O-])O)C(=O)[O-].[Mg+2]": "magnesium 2-hydroxybutanedioate",
    "COC(=O)CC(Cc1ccccc1)C(=O)OC": "dimethyl 2-benzylbutanedioate",
    # a descriptor inside a prefix does not touch the parent's locant; a propanedioate C-2 is never a stereocentre
    "OC(=O)CC(C(=O)O)C[C@H](C)O": "2-[(2R)-2-hydroxypropyl]butanedioic acid",
    # a front descriptor with no stereocentre at C-2 does not shelter the locant
    "OC(=O)C(C(=O)O)c1ccccc1": "(2S)-2-phenylpropanedioic acid",
    "COc1cc(/C=C/C(=O)OC(C(=O)[O-])C(=O)[O-])cc(OC)c1O":
        "2-{[(2E)-3-(4-hydroxy-3,5-dimethoxyphenyl)prop-2-enoyl]oxy}propanedioate",
    # the butanedioate without the locant is the other reading
    "C(C(C(=O)[O-])O)C(=O)[O-].[Na+].[Na+]": "disodium hydroxybutanedioate",
    "COC(=O)CC(C)C(=O)OC": "dimethyl methylbutanedioate",
}

# the PIN spelling, and names outside the group
PASS = {
    "OC(=O)CC(c1ccccc1)C(=O)O": "phenylbutanedioic acid",
    "OC(=O)CC(Cl)C(=O)O": "chlorobutanedioic acid",
    "CC(C(=O)[O-])C(=O)[O-]": "methylpropanedioate",
    "CCOC(=O)C(C)(CC)C(=O)OCC": "diethyl ethyl(methyl)propanedioate",
    "OC(=O)CCC(=O)O": "butanedioic acid",
    # amides keep the locant (their N-H is substitutable): '2-methylpropanediamide (PIN)'
    "NC(=O)CC(C)C(N)=O": "2-methylbutanediamide",
    # two substitutions on butanedioic acid, a hydrogen salt and a mixed ester (the positions differ), pentanedioic acid
    "OC(=O)C(O)C(O)C(=O)O": "2,3-dihydroxybutanedioic acid",
    "OC(=O)CC(C)C(=O)[O-].[Na+]": "sodium hydrogen 2-methylbutanedioate",
    "CCOC(=O)CC(C)C(=O)OC": "1-ethyl 4-methyl 2-methylbutanedioate",
    "CCCOC(=O)CC(C)C(=O)OC(C)C": "4-propyl 1-(propan-2-yl) 2-methylbutanedioate",
    "OC(=O)CCC(C)C(=O)O": "2-methylpentanedioic acid",
    # isotopically labelled: left to the labelled-name rules
    "[13CH3]C(CC(=O)O)C(=O)O": "2-(13C)methylbutanedioic acid",
}


# a stereocentre at C-2 adds no locant: a descriptor takes one "when such locants are present" (user decision
# 2026-12-07), so the bare spelling is the PIN and the locanted one is not; a C-2 ylidene's E/Z takes its chain locant
# (an exo double bond); the butanedioate anion keeps its two-reading verdict
STEREO_PIN = {
    "O[C@@H](CC(=O)O)C(=O)O": "(S)-hydroxybutanedioic acid",
    "N[C@@H](CC(=O)O)C(=O)O": "(S)-aminobutanedioic acid",
    "O=C(O)C/C(=C\\c1ccccc1)C(=O)O": "(2E)-2-benzylidenebutanedioic acid",
}
STEREO_LOCANTED = {
    "O[C@@H](CC(=O)O)C(=O)O": "(2S)-2-hydroxybutanedioic acid",
    "N[C@@H](CC(=O)O)C(=O)O": "(2S)-2-aminobutanedioic acid",
}


@pytest.mark.parametrize("smiles, name", STEREO_PIN.items())
def test_the_bare_descriptor_spelling_passes(smiles, name):
    assert check(Chem.MolFromSmiles(smiles), name) is None, name


@pytest.mark.parametrize("smiles, name", STEREO_LOCANTED.items())
def test_a_locanted_chiral_acid_fails(smiles, name):
    assert check(Chem.MolFromSmiles(smiles), name) is not None, name


@pytest.mark.parametrize("smiles, name", [
    ("CCOC(=O)C/C(=C/c1ccccc1)C(=O)OCC", "diethyl (2Z)-2-benzylidenebutanedioate"),
    ("[O-]C(=O)C/C(=C/c1ccccc1)C(=O)[O-]", "(2Z)-2-benzylidenebutanedioate"),
])
def test_an_ylidene_e_z_forces_the_locant_on_the_butanedioate_too(smiles, name):
    """"Chain locants are used when double bonds are 'exo' to the chain": one spelling, so no contest."""
    assert check(Chem.MolFromSmiles(smiles), name) is None


def test_a_stereo_butanedioate_keeps_two_readings():
    assert check(Chem.MolFromSmiles("O[C@H](CC(=O)[O-])C(=O)[O-]"), "(2R)-2-hydroxybutanedioate") is not None


@pytest.mark.parametrize("smiles, name", FLAGGED.items())
def test_the_locanted_or_two_reading_name_fails(smiles, name):
    assert check(Chem.MolFromSmiles(smiles), name) is not None


@pytest.mark.parametrize("smiles, name", PASS.items())
def test_the_pin_spelling_and_names_outside_the_group_pass(smiles, name):
    assert check(Chem.MolFromSmiles(smiles), name) is None


# an acyloxy or carbamate carbonyl reaches C-2 through O or N: no second diacid, in either atom order
ACYLOXY_ORDERS = [("CC(=O)OC(CC(=O)O)C(=O)O", "OC(=O)C(OC(C)=O)CC(=O)O"),
                  ("O=C(OC(CC(=O)O)C(=O)O)c1ccccc1", "OC(=O)CC(OC(=O)c1ccccc1)C(=O)O")]


@pytest.mark.parametrize("pair", ACYLOXY_ORDERS)
def test_the_reader_does_not_depend_on_atom_order(pair):
    names = {"CC(=O)OC(CC(=O)O)C(=O)O": "2-(acetyloxy)butanedioic acid",
             "O=C(OC(CC(=O)O)C(=O)O)c1ccccc1": "2-(benzoyloxy)butanedioic acid"}
    name = names[pair[0]]
    assert all(check(Chem.MolFromSmiles(smiles), name) is not None for smiles in pair)


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles", [s for pair in ACYLOXY_ORDERS for s in pair])
def test_no_pin_label_for_a_locanted_acyloxy_butanedioic_acid(opsin_gate, smiles):
    row = _tiered_namer("pin", "pin").name_tiered(smiles)
    assert not (row["tier"] == "pin_verified" and "2-" in (row["name"] or "")[:3]), (row["name"], row["tier"])


# a ring on the chain parent is a substitution, not part of the parent compound: the producer now omits the locant
ACID_PINS = {
    "OC(=O)CC(c1ccccc1)C(=O)O": "phenylbutanedioic acid",
    "OC(=O)CC(Cc1ccccc1)C(=O)O": "benzylbutanedioic acid",
    "Cc1nccn1C(CC(=O)O)C(=O)O": "(2-methyl-1H-imidazol-1-yl)butanedioic acid",
    # aldehyde hydrogen is not substitutable either
    "O=CC(=CCC1C(=C)CCCC1(C)C)CC=O": "[2-(2,2-dimethyl-6-methylidenecyclohexyl)ethylidene]butanedial",
}
# the same change leaves parents with more than one kind of substitutable hydrogen alone
CONTROLS = {
    "OCCc1ccccc1": "2-phenylethan-1-ol",
    "OC(=O)CC(C)c1ccccc1": "3-phenylbutanoic acid",
    "OC(=O)CC(c1ccccc1)c1ccccc1": "3,3-diphenylpropanoic acid",
}


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", {**ACID_PINS, **CONTROLS}.items())
def test_chain_parent_with_a_ring_substituent(opsin_gate, smiles, name):
    row = _tiered_namer("pin", "pin").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (name, "pin_verified")


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles", ["C(C(C(=O)[O-])O)C(=O)[O-]", "COC(=O)CC(Cc1ccccc1)C(=O)OC"])
def test_no_pin_label_for_the_butanedioate(opsin_gate, smiles):
    row = _tiered_namer("pin", "pin").name_tiered(smiles)
    assert row["tier"] != "pin_verified", (row["name"], row["tier"])


@pytest.mark.opsin_gate
def test_no_pin_label_for_a_locanted_propanedioate(opsin_gate):
    """'methylpropanedioate' is the PIN; the engine writes '2-methylpropanedioate' today (a missing PIN), which must
    not carry the label."""
    row = _tiered_namer("pin", "pin").name_tiered("CC(C(=O)[O-])C(=O)[O-]")
    assert not (row["tier"] == "pin_verified" and (row["name"] or "").startswith("2-")), (row["name"], row["tier"])


# a ring prefix written without its locant keeps the nesting order of its enclosing marks, "{[({[( )]})]}"
# (the Blue Book): acetic acid has one kind of substitutable hydrogen, so the locant-free spelling is the one cited
UNLOCANTED_MARKS = {
    "(3-(trifluoromethyl)quinolin-6-yl)": "[3-(trifluoromethyl)quinolin-6-yl]",
    "(2-[(2,6-dichlorophenyl)amino]phenyl)": "{2-[(2,6-dichlorophenyl)amino]phenyl}",
    "((2S)-2-chloropropanamido)": "[(2S)-2-chloropropanamido]",
    "(4-methylphenyl)": "(4-methylphenyl)",
    "(4-cyano[1,1'-biphenyl]-4-yl)": "(4-cyano[1,1'-biphenyl]-4-yl)",
}


@pytest.mark.parametrize("name, expected", UNLOCANTED_MARKS.items())
def test_the_locant_free_ring_prefix_keeps_the_nesting_order(name, expected):
    from orthonym.assembly.composer import _render_prefix_without_locants
    assert _render_prefix_without_locants(name, 1) == expected


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [
    ("OC(=O)Cc1ccc2ncc(C(F)(F)F)cc2c1", "[3-(trifluoromethyl)quinolin-6-yl]acetic acid"),
])
def test_an_acetic_acid_with_a_nested_ring_prefix_keeps_its_pin(opsin_gate, smiles, name):
    row = _tiered_namer("pin", "pin").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (name, "pin_verified")


# the producer writes the bare descriptor with the omitted locant, on both routes (polyfunctional: amino, hydroxy,
# acetamido; general chain: phenyl, benzyl, a peptide prefix with its own stereocentre)
CHIRAL_PINS = {
    "N[C@@H](CC(=O)O)C(=O)O": "(S)-aminobutanedioic acid",
    "O[C@@H](CC(=O)O)C(=O)O": "(S)-hydroxybutanedioic acid",
    "CC(=O)N[C@@H](CC(=O)O)C(=O)O": "(S)-acetamidobutanedioic acid",
    "OC(=O)C[C@@H](c1ccccc1)C(=O)O": "(S)-phenylbutanedioic acid",
    "OC(=O)C[C@@H](Cc1ccccc1)C(=O)O": "(R)-benzylbutanedioic acid",
    "NCCCC[C@H](N)C(=O)N[C@@H](CC(=O)O)C(=O)O": "(S)-[(2S)-2,6-diaminohexanamido]butanedioic acid",
    # the same producers for a prefix the walk renders outside the functional-group loop
    "CC(=O)NC(CC(=O)O)C(=O)O": "acetamidobutanedioic acid",
    "O=C(O)CC(N1C(=O)c2ccccc2C1=O)C(=O)O": "(1,3-dioxo-1,3-dihydro-2H-isoindol-2-yl)butanedioic acid",
    # a carboxy or a C=C inside the substitution belongs to it, not to the parent compound
    "C(CNC(CC(=O)O)C(=O)O)C(=O)O": "[(2-carboxyethyl)amino]butanedioic acid",
    "O=C(O)C[C@H](NC(=O)/C=C/c1ccc(O)cc1)C(=O)O": "(S)-[(2E)-3-(4-hydroxyphenyl)prop-2-enamido]butanedioic acid",
    # the locant-free spelling keeps the enclosing marks of the locanted one
    "C1CCC(CC1)C(=O)N[C@@H](CC(=O)O)C(=O)O": "(S)-(cyclohexanecarboxamido)butanedioic acid",
}
# not this change: the acetic arm omits its own locant; the book keeps the locant on the dianhydride; a
# labelled molecule is left to the labelled-name rules; a C-2 ylidene's E/Z. (A chiral monosubstituted oxirane,
# '(2R)-2-methyloxirane', keeps a locant its stereo-free twin 'methyloxirane' omits: the same ruling makes it a false
# PIN of the ring route, left to a later change, so it is not pinned here.)
UNCHANGED = {
    "C1CCC(CC1)C(=O)NCC(=O)O": "(cyclohexanecarboxamido)acetic acid",
    "CC(=O)OC(=O)C[C@H](C)C(=O)OC(C)=O": "diacetic (2S)-2-methylbutanedioic dianhydride",
    "N[C@@H](CC(=O)O)[13C](=O)O": "(2S)-2-amino(1-13C)butanedioic acid",
    "O=C(O)C/C(=C\\c1ccccc1)C(=O)O": "(2E)-2-benzylidenebutanedioic acid",
}


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", UNCHANGED.items())
def test_names_outside_the_change_keep_their_spelling(opsin_gate, smiles, name):
    row = _tiered_namer("pin", "pin").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (name, "pin_verified")


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", CHIRAL_PINS.items())
def test_a_chiral_or_amido_symmetric_diacid_has_its_pin(opsin_gate, smiles, name):
    row = _tiered_namer("pin", "pin").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (name, "pin_verified")


# the parent compound of the licence takes the attachment atom's hydrogen back, so a bracket atom of the parent hydride
# ('[SiH]') is no radical any more: a monosubstituted homogeneous ring of one kind of substitutable hydrogen cites no
# locant ('chlorodisiloxane'); a ring with two kinds of atom keeps it
SILICON = {
    "C[SiH]1[SiH2][SiH2][SiH2][SiH2][SiH2]1": "methylhexasilinane",
    "C[SiH]1[SiH2][SiH2][SiH2]1": "methyltetrasiletane",
    "C[SiH]1CCCCC1": "1-methylsilinane",
}


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", SILICON.items())
def test_a_monosubstituted_silicon_ring_hydride(opsin_gate, smiles, name):
    row = _tiered_namer("pin", "pin").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (name, "pin_verified")
