"""Peptide names inside the PIN path: the systematic name of a peptide drawn without stereo, the amino-acid amido
words, and the 'a' chain of an acyl group on a ring nitrogen.

Decision A (2026-09-26): the substitutive name is the PIN of a peptide with fewer than four skeletal amide nitrogens
(the Blue Book: method (1) "generates preferred IUPAC names"). The handler's PIN-path attempt names
such a peptide; a second visit of the handler inside that attempt used to offer the peptide module's own systematic
name, spliced from the residue names. For a stereo-free dipeptide the splice is the same string as the PIN path's
name, and the record that keeps a peptide-module name below the PIN then lowered the PIN path's name too
('2-(2-aminopropanamido)propanoic acid' declined while '(2S)-2-[(2S)-2-aminopropanamido]propanoic acid' was a PIN). For
other molecules the splice entered the name with its own spelling ('glycinamido' for the PIN path's '2-aminoacetamido',
; no PIN is identified for the Chapter names).

An acyl group bonded to a ring through its amide nitrogen and holding four or more amide nitrogens is an 'a' chain
("since four heteroatoms are also present in the N-substituent group, it must
also be named by skeletal replacement ('a') nomenclature"): its substitutive name is not the PIN, with or without a
double bond between the chain's carbons.
"""
import pytest
from rdkit import Chem

from orthonym.validation.spelling import checks_skeletal_chain as sk
from orthonym.validation.spelling.checks_natural_products import chapter_p10_name_is_no_pin

pytestmark = pytest.mark.unit


# --- the amido words of the amino-acid names -------------------------------------------------------------

@pytest.mark.parametrize("word", [
    "alaninamido", "argininamido", "cysteinamido", "glycinamido", "histidinamido", "isoleucinamido", "leucinamido",
    "lysinamido", "methioninamido", "phenylalaninamido", "prolinamido", "serinamido", "threoninamido",
    "tryptophanamido", "tyrosinamido", "valinamido",
])
def test_an_amino_acid_amido_word_is_no_pin(word):
    failure = chapter_p10_name_is_no_pin(None, f"methyl 2-({word})-3-methylbutanoate")
    assert failure is not None and failure.rule == "P-100"


@pytest.mark.parametrize("name", [
    "methyl 2-(2-aminoacetamido)-3-methylbutanoate",
    "N-(methanesulfinamido)benzamide",
    "2-(diphenylphosphinamido)acetic acid",
    "2-(2-aminopropanamido)propanoic acid",
])
def test_a_systematic_amido_word_is_not_read_as_one(name):
    assert chapter_p10_name_is_no_pin(None, name) is None


# --- an 'a' chain in an acyl group on a ring nitrogen -------------------------------------------------------------

R8 = ("C/C=C(/NC(=O)CCCCCCCCC)C(=O)N/C(=C/C)C(=O)N[C@@H](C(=O)N[C@H](C(=O)Nc1ccc(C(=O)N[C@H](C(=O)O)[C@@H](C)O)cc1)"
      "c1ccc(O)cc1)[C@@H](O)C(C)C")
R8_NAME = ("(2S,3R)-2-(4-{(2S)-2-[(2R,3S)-2-{(2E)-2-[(2E)-2-decanamidobut-2-enamido]but-2-enamido}-3-hydroxy-4-"
           "methylpentanamido]-2-(4-hydroxyphenyl)acetamido}benzamido)-3-hydroxybutanoic acid")
R8_DHB_ONLY = ("C/C=C(/NC(=O)CCCCCCCCC)C(=O)N/C(=C/C)C(=O)NC(C)C(=O)NC(C)C(=O)Nc1ccc(C(=O)NC(C(=O)O)C(C)O)cc1")
R8_SAT = ("CCC(NC(=O)CCCCCCCCC)C(=O)NC(CC)C(=O)N[C@@H](C(=O)N[C@H](C(=O)Nc1ccc(C(=O)N[C@H](C(=O)O)[C@@H](C)O)cc1)"
          "c1ccc(O)cc1)[C@@H](O)C(C)C")
R8_SAT_NAME = ("(2S,3R)-2-(4-{(2S,5R)-8,11-diethyl-5-[(1S)-1-hydroxy-2-methylpropyl]-2-(4-hydroxyphenyl)-4,7,10,13-"
               "tetraoxo-3,6,9,12-tetraazadocosan-1-amido}benzamido)-3-hydroxybutanoic acid")


@pytest.mark.parametrize("smiles", [R8, R8_DHB_ONLY, R8_SAT])
def test_an_acyl_chain_of_four_amide_nitrogens_on_a_ring_is_an_a_chain(smiles):
    assert sk.a_acyl_chain_on_ring_applies(Chem.MolFromSmiles(smiles))


def test_its_substitutive_name_is_no_pin():
    failure = sk.a_acyl_chain_on_ring_name_check(Chem.MolFromSmiles(R8), R8_NAME)
    assert failure is not None and failure.rule == "P-51.4.1.1"


def test_its_a_name_passes():
    assert sk.a_acyl_chain_on_ring_name_check(Chem.MolFromSmiles(R8_SAT), R8_SAT_NAME) is None


@pytest.mark.parametrize("smiles", [
    "CC(=O)NC(C)C(=O)NC(C)C(=O)Nc1ccc(C(=O)O)cc1",                  # two amide N in the acyl chain: substitutive
    "CC(=O)NCC(=O)NCC(=O)N1CCCC1",                                 # three: substitutive
    "C(CC(C(=O)O)NC(=O)C(CS)NC(=O)C(CO)NC(=O)C(CC(=O)N)N)CN=C(N)N",  # no ring: the whole-chain reading decides
    "OC(=O)c1ccc(NC(=O)CCOCCOCC)cc1",                                # two ether O: no 'a' chain
])
def test_a_shorter_or_ringless_chain_is_not_read(smiles):
    assert not sk.a_acyl_chain_on_ring_applies(Chem.MolFromSmiles(smiles))


# Without a group senior to amides an amide of the chain is the principal characteristic group, and
# counts only heteroatoms outside it: Bz-Gly4-piperidide has three in its N-substituent
BZ_GLY4_PIPERIDIDE = "O=C(NCC(=O)NCC(=O)NCC(=O)NCC(=O)N1CCCCC1)c1ccccc1"
BZ_GLY4_PIPERIDIDE_NAME = ("N-[2-oxo-2-({2-oxo-2-[(2-oxo-2-{[2-oxo-2-(piperidin-1-yl)ethyl]amino}ethyl)amino]ethyl}"
                           "amino)ethyl]benzamide")
HEXANOYL_GLY4_INDOLINE = "CCCCCC(=O)NCC(=O)NCC(=O)NCC(=O)NCC(=O)N1CCc2ccccc21"
HEXANOYL_GLY4_INDOLINE_NAME = ("N-[2-({2-[(2-{[2-(2,3-dihydro-1H-indol-1-yl)-2-oxoethyl]amino}-2-oxoethyl)amino]-2-"
                               "oxoethyl}amino)-2-oxoethyl]hexanamide")


# a Gln residue on the acyl side is a 'pentanediamide' (two amide suffixes), senior to the one-amide parents outside
AC_HQSG_PV_NH2 = ("CC(=O)NC(C(=O)N[C@@H](CCC(N)=O)C(=O)N[C@@H](CO)C(=O)NCC(=O)N1CCC[C@H]1C(=O)N[C@H](C(N)=O)C(C)C)"
                  "c1c[nH]cn1")


@pytest.mark.parametrize("smiles", [
    BZ_GLY4_PIPERIDIDE, HEXANOYL_GLY4_INDOLINE, AC_HQSG_PV_NH2,
    # a hydrazide ranks below amides (the Blue Book): the chain's own amide stays the principal group
    "CCCCCC(=O)NCC(=O)NCC(=O)NCC(=O)NCC(=O)N1CCC(CC1)C(=O)NN",
    "CCCCCC(=O)NCC(=O)NCC(=O)NCC(=O)NCC(=O)Nc1ccc(cc1)C(=O)NN",
])
def test_no_acyl_chain_is_read_when_its_own_amide_may_be_the_principal_group(smiles):
    assert not sk.a_acyl_chain_on_ring_applies(Chem.MolFromSmiles(smiles))


@pytest.mark.parametrize("smiles", [
    "O=C(NCC(=O)NCC(=O)NCC(=O)NCC(=O)N1CCC(C(=O)O)CC1)c1ccccc1",        # an acid on the ring
    "CC(=O)NCC(=O)NCC(=O)NCC(=O)NCC(=O)Nc1ccc(C(N)=O)cc1",            # the ring carboxamide is the principal group
    "C/C=C(/NC(=O)CCCCCCC)C(=O)N/C(=C/C)C(=O)N[C@@H](C(=O)N[C@H](C(=O)Nc1ccc(C(N)=O)cc1)c1ccc(O)cc1)[C@@H](O)C(C)C",
])
def test_beside_an_acid_or_an_outside_principal_amide_the_chain_is_an_a_chain(smiles):
    assert sk.a_acyl_chain_on_ring_applies(Chem.MolFromSmiles(smiles))


# --- the PIN path's names (gate on: what a caller gets) -------------------------------------------------------------

def _pin_row(smiles):
    from orthonym.cli import _tiered_namer
    return _tiered_namer("pin", "pin").name_tiered(smiles)


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [
    ("NC(C)C(=O)NC(C)C(=O)O", "2-(2-aminopropanamido)propanoic acid"),
    ("NC(C)C(=O)NC(C)C(=O)OC", "methyl 2-(2-aminopropanamido)propanoate"),
    ("N[C@@H](C)C(=O)N[C@@H](C)C(=O)O", "(2S)-2-[(2S)-2-aminopropanamido]propanoic acid"),
    ("NCC(=O)NC(C)C(=O)NC(C)C(=O)O", "2-[2-(2-aminoacetamido)propanamido]propanoic acid"),
    ("CC(C(C(=O)O)NC(=O)C(C)NC(=O)C(CO)N)O",
     "2-[2-(2-amino-3-hydroxypropanamido)propanamido]-3-hydroxybutanoic acid"),
    ("CC(C)C(C(=O)OCC1CN2C(O1)CC2=O)NC(=O)CN",
     "(7-oxo-4-oxa-1-azabicyclo[3.2.0]heptan-3-yl)methyl 2-(2-aminoacetamido)-3-methylbutanoate"),
])
def test_a_short_peptide_has_its_substitutive_pin(smiles, name):
    row = _pin_row(smiles)
    assert (row["name"], row["tier"]) == (name, "pin_verified")


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [
    (BZ_GLY4_PIPERIDIDE, BZ_GLY4_PIPERIDIDE_NAME), (HEXANOYL_GLY4_INDOLINE, HEXANOYL_GLY4_INDOLINE_NAME),
])
def test_an_amide_principal_group_keeps_its_substitutive_pin(smiles, name):
    row = _pin_row(smiles)
    assert (row["name"], row["tier"]) == (name, "pin_verified")


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles", [R8, R8_DHB_ONLY])
def test_the_pin_tier_declines_an_acyl_a_chain_named_substitutively(smiles):
    assert _pin_row(smiles)["tier"] == "abstain"
