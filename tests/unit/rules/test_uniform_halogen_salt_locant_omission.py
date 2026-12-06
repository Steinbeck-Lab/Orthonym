"""A salt or anion of a ring completely substituted by one halogen omits the halogen locants, as its parent does.

Heading "Omission of locants", the Blue Book (all locants are omitted when all substitutable positions are
completely substituted in the same way); heading "SALTS OF HYDROXY COMPOUNDS, HYDROPEROXY COMPOUNDS AND THEIR
CHALCOGEN ANALOGUES",: "phenoxide ... retained as preferred IUPAC names and may be substituted in the same way as
the corresponding alcohols"; 'lithium phenoxide (PIN)'; heading "Anions derived from acids"
, the anion name replaces 'ic acid' by 'ate', 'benzenesulfonate (PIN)'.
"""
import pytest
from rdkit import Chem

from orthonym.assembly.locant_omission import uniformly_halogenated_ring
from orthonym.cli import _tiered_namer
from orthonym.validation.spelling.checks_perhalo_ring_locant import perhalo_ring_locant_check
from orthonym.validation.spelling.uniform_halogen_class import salt_class

pytestmark = pytest.mark.opsin_gate


@pytest.mark.parametrize("smiles, name", [
    # the cited form was labelled a PIN
    ("[Na+].[O-]c1c(F)c(F)c(F)c(F)c1F", "sodium pentafluorophenoxide"),
    ("[Zn+2].[O-]c1c(Cl)c(Cl)c(Cl)c(Cl)c1Cl.[O-]c1c(Cl)c(Cl)c(Cl)c(Cl)c1Cl", "zinc bis(pentachlorophenoxide)"),
    ("[O-]c1c(Cl)c(Cl)c(Cl)c(Cl)c1Cl", "pentachlorophenoxide"),
    ("[Na+].[S-]c1c(Cl)c(Cl)c(Cl)c(Cl)c1Cl", "sodium pentachlorobenzenethiolate"),
    ("[K+].[O-]S(=O)(=O)C1(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C1(F)F", "potassium undecafluorocyclohexanesulfonate"),
    # the cited form was below the PIN at best-effort
    ("[Na+].[O-]C(=O)c1c(F)c(F)c(F)c(F)c1F", "sodium pentafluorobenzoate"),
    # each ion is its own unit: an organic cation keeps its own locants ("all locants must be cited for the parent
    # structure or that structural unit", the Blue Book)
    ("c1cc[nH+]cc1.[O-]c1c(F)c(F)c(F)c(F)c1F", "pyridin-1-ium pentafluorophenoxide"),
    ("CCCC[NH3+].[O-]c1c(F)c(F)c(F)c(F)c1F", "butan-1-aminium pentafluorophenoxide"),
    ("CC(C)[NH3+].[O-]c1c(F)c(F)c(F)c(F)c1F", "propan-2-aminium pentafluorophenoxide"),
    ("C[n+]1ccccc1.[O-]c1c(F)c(F)c(F)c(F)c1F", "1-methylpyridin-1-ium pentafluorophenoxide"),
    ("CCCCCCCCCCCCCCCCCC[N+](C)(C)C.C1(=C(C(=C(C(=C1Cl)Cl)Cl)Cl)Cl)[O-]",
     "N,N,N-trimethyloctadecan-1-aminium pentachlorophenoxide"),
    # RDKit gives a lone Cu2+ unpaired electrons; it is no radical of the anion
    ("[Cu+2].[O-]c1c(Cl)c(Cl)c(Cl)c(Cl)c1Cl.[O-]c1c(Cl)c(Cl)c(Cl)c(Cl)c1Cl", "copper bis(pentachlorophenoxide)"),
    ("Fc1c(F)c(F)c([S-])c(F)c1F.Fc1c(F)c(F)c([S-])c(F)c1F.[Cu+2]", "copper bis(pentafluorobenzenethiolate)"),
])
def test_a_salt_of_a_uniformly_halogenated_ring_omits_its_locants(opsin_gate, smiles, name):
    for tier in ("pin", "best-effort"):
        row = _tiered_namer("pin", tier).name_tiered(smiles)
        assert (row["name"], row["tier"], row["is_pin"]) == (name, "pin_verified", True), (tier, row["name"])


@pytest.mark.parametrize("smiles, name", [
    # a locant the anion needs stays, so every locant is cited
    ("[Na+].[O-]c1c(Cl)c(Cl)nc(Cl)c1Cl", "sodium 2,3,5,6-tetrachloropyridin-4-olate"),
    ("O=C([O-])c1nc(Cl)c(Cl)c(Cl)c1Cl.[Na+]", "sodium 3,4,5,6-tetrachloropyridine-2-carboxylate"),
    ("O=C([O-])c1c(Br)c(Br)c(Br)c(Br)c1C(=O)[O-].[Na+].[Na+]", "disodium 3,4,5,6-tetrabromobenzene-1,2-dicarboxylate"),
    # a cation of the ring (its N-H is substitutable, and '-1-ium' needs its locant)
    ("Br.Brc1nc(Br)c(Br)c(Br)c1Br", "2,3,4,5,6-pentabromopyridin-1-ium bromide"),
])
def test_salts_outside_the_forced_class_are_unchanged(opsin_gate, smiles, name):
    for tier in ("pin", "best-effort"):
        assert _tiered_namer("pin", tier).name_tiered(smiles)["name"] == name, tier


@pytest.mark.parametrize("smiles, name", [
    # a second kind of anion: the producers order the anion words with their locants, so the locant-free word would
    # stand out of alphanumerical order ('calcium pentafluorobenzoate chloride'); the name stays below the PIN
    ("[Ca+2].[Cl-].[O-]C(=O)c1c(F)c(F)c(F)c(F)c1F", "calcium 2,3,4,5,6-pentafluorobenzoate chloride"),
    ("[Ca+2].[Br-].[O-]S(=O)(=O)c1c(F)c(F)c(F)c(F)c1F", "calcium 2,3,4,5,6-pentafluorobenzene-1-sulfonate bromide"),
    ("[Na+].[O-]C(=O)c1c(F)c(F)c(F)c(F)c1F.[Na+].[Cl-]", "disodium 2,3,4,5,6-pentafluorobenzoate chloride"),
    # a radical cation of a nonmetal (RDKit gives '[NH2+]' two unpaired electrons, as it gives '[Cu+2]' one)
    ("[NH2+].[O-]S(=O)(=O)c1c(F)c(F)c(F)c(F)c1F", "azanylium 2,3,4,5,6-pentafluorobenzene-1-sulfonate"),
])
def test_salts_the_change_declines_keep_their_name_below_the_pin(opsin_gate, smiles, name):
    assert _tiered_namer("pin", "pin").name_tiered(smiles)["tier"] != "pin_verified"
    row = _tiered_namer("pin", "best-effort").name_tiered(smiles)
    assert (row["name"], row["is_pin"]) == (name, False), row["name"]


def test_the_salt_class_is_read_on_the_anion_parent():
    def found(smiles, decide=None):
        return salt_class(Chem.MolFromSmiles(smiles), decide)
    for decide in (None, uniformly_halogenated_ring):
        assert found("[Na+].[O-]c1c(F)c(F)c(F)c(F)c1F", decide) == ("fluoro", 5, True)
        assert found("[O-]S(=O)(=O)c1c(F)c(F)c(F)c(F)c1F.[Ba+2].[O-]S(=O)(=O)c1c(F)c(F)c(F)c(F)c1F", decide) == \
            ("fluoro", 5, True)
        # no salt: a neutral input, a neutral member of the class beside the anion (an adduct), a label anywhere (also
        # on the cation), a zwitterion in the mixture
        for smiles in ("Oc1c(F)c(F)c(F)c(F)c1F", "Oc1c(F)c(F)c(F)c(F)c1F.[Na+].[Cl-]",
                       "[Na+].[O-]c1c(F)c(F)c(F)c(F)c1F.Oc1c(F)c(F)c(F)c(F)c1F",
                       "[Na+].[O-]c1c(F)c(F)c(F)c(F)c1[18F]", "[2H]C([2H])([2H])[N+](C)(C)C.[O-]c1c(F)c(F)c(F)c(F)c1F",
                       "[Na+].[O-]c1c(F)c(F)c(F)c(F)c1F.C[N+](C)(C)CC(=O)[O-]"):
            assert found(smiles, decide) is None, smiles
        # two different anion parents of the class
        assert found("[Na+].[Na+].[O-]c1c(F)c(F)c(F)c(F)c1F.[O-]c1c(Cl)c(Cl)c(Cl)c(Cl)c1Cl", decide) is None
        # a second kind of anion (a halide, an acetate, a hydride, a cyclopentadienide), a nonmetal radical cation
        for smiles in ("[Ca+2].[Cl-].[O-]c1c(F)c(F)c(F)c(F)c1F", "[Ba+2].CC(=O)[O-].[O-]c1c(Cl)c(Cl)c(Cl)c(Cl)c1Cl",
                       "[Na+].[Na+].[H-].[O-]c1c(F)c(F)c(F)c(F)c1F", "[Fe+2].[cH-]1cccc1.[O-]c1c(F)c(F)c(F)c(F)c1F",
                       "[NH2+].[O-]S(=O)(=O)c1c(F)c(F)c(F)c(F)c1F", "[CH2+].[O-]c1c(F)c(F)c(F)c(F)c1F"):
            assert found(smiles, decide) is None, smiles
        # a lone metal cation with unpaired electrons is no radical of the salt
        assert found("[Cu+2].[O-]c1c(Cl)c(Cl)c(Cl)c(Cl)c1Cl.[O-]c1c(Cl)c(Cl)c(Cl)c(Cl)c1Cl", decide) == ("chloro", 5, True)


def test_the_cited_form_of_a_salt_is_read_with_the_structure():
    mol = Chem.MolFromSmiles("[Na+].[O-]c1c(F)c(F)c(F)c(F)c1F")
    assert perhalo_ring_locant_check(mol, "sodium 2,3,4,5,6-pentafluorophenoxide") is not None
    assert perhalo_ring_locant_check(mol, "sodium pentafluorophenoxide") is None
    pyridinolate = Chem.MolFromSmiles("[Na+].[O-]c1c(Cl)c(Cl)nc(Cl)c1Cl")
    assert perhalo_ring_locant_check(pyridinolate, "sodium 2,3,5,6-tetrachloropyridin-4-olate") is None
    # the check reads the anion's own word: the cation's '-2-' is no locant of the anion
    aminium = Chem.MolFromSmiles("CC(C)[NH3+].[O-]c1c(F)c(F)c(F)c(F)c1F")
    failure = perhalo_ring_locant_check(aminium, "propan-2-aminium 2,3,4,5,6-pentafluorophenoxide")
    assert failure is not None and "propan-2-aminium pentafluorophenoxide" in str(failure)
    assert perhalo_ring_locant_check(aminium, "propan-2-aminium pentafluorophenoxide") is None
