"""A ring sulfur heterone of a fused ring system is built by the fused-ketone builder (``bridged_fused_pin.build_fused``).

Heterones "are named in the same way as ketones" (heterones, the Blue Book); a ring -SO- or -SO2- takes the suffix
'-one' on the heterocycle with its λ sulfur (thioketone oxides). The fused parent, its numbering, hydro prefixes
and indicated or added hydrogen come from the same builder as '7-bromo-3-methyl-3,4-dihydro-1,4-benzoxazepin-5(2H)-one':
the site takes two hydrogen atoms of its λ parent hydride per =O; added hydrogen where the λ parent has no indicated
hydrogen (the sultam '1λ6-naphtho[1,8-cd][1,2]thiazole-1,1(2H)-dione (PIN)'); the λ token
joins the benzo heteroatom locants ('1λ4,5-benzodithiepine (PIN)').
"""
import pytest
from rdkit import Chem

from orthonym.rules.bridged_fused_pin import heterone


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [
    # indicated hydrogen at the site, aromatic remainder (the shape of '5H-λ6-thianthrene-5,5-dione (PIN)')
    ("O=S1(=O)c2ccccc2-c2cc(N)ccc21", "2-amino-5H-5λ6-dibenzo[b,d]thiophene-5,5-dione"),
    # indicated hydrogen at the site and hydro prefixes (the 8-membered library ring)
    ("O=S1(=O)NC(C)CCOc2ccc(Br)cc21", "9-bromo-3-methyl-2,3,4,5-tetrahydro-1H-6,1λ6,2-benzoxathiazocine-1,1-dione"),
    # added hydrogen on the nitrogen beside the site (the printed sultam's shape), a bare amino as a prefix
    ("O=S1(=O)NC(C)COc2ccc(Br)cc21", "8-bromo-3-methyl-3,4-dihydro-5,1λ6,2-benzoxathiazepine-1,1(2H)-dione"),
    ("O=S1(=O)NC(C)COc2ccc(N)cc21", "8-amino-3-methyl-3,4-dihydro-5,1λ6,2-benzoxathiazepine-1,1(2H)-dione"),
    # added hydrogen on a farther nitrogen and on a carbon
    ("Clc1ccc2c(c1)Nc1ccccc1S2(=O)=O", "2-chloro-5λ6-phenothiazine-5,5(10H)-dione"),
    ("O=S1c2ccccc2Cc2cccc(Cl)c21", "4-chloro-10λ4-thioxanthen-10(9H)-one"),
    # the heterone and a ring C=O in one suffix set
    ("O=C1c2ccccc2CS(=O)(=O)c2ccccc21", "5H-5λ6-dibenzo[b,e]thiepine-5,5,11(6H)-trione"),
    # a pyridine ring system with no ketone-class =O: the heterone system holds the principal groups and is the parent
    ("O=S1(=O)N(Cc2ccccn2)CCc2ccccc21", "2-[(pyridin-2-yl)methyl]-3,4-dihydro-1λ6,2-benzothiazine-1,1(2H)-dione"),
    # the first-cited prefix takes the lower locant on a tie: 'chloro' before 'hydroxy' (the numbering criteria)
    ("C1=CC2=C(C=C1O)S(=O)(=O)C3=C(N2)C=CC(=C3)Cl", "3-chloro-7-hydroxy-5λ6-phenothiazine-5,5(10H)-dione"),
    # a nitro group is a compulsory prefix of a neutral compound, no ionic centre
    ("CC1=NS(=O)(=O)c2cc([N+](=O)[O-])ccc2N1", "3-methyl-7-nitro-1λ6,2,4-benzothiadiazine-1,1(4H)-dione"),
    # the parent systems take the same spelling and label as their derivatives (the builder answers first)
    ("O=S1(=O)c2ccccc2Nc2ccccc21", "5λ6-phenothiazine-5,5(10H)-dione"),
    ("O=S1(=O)c2ccccc2Cc2ccccc21", "10λ6-thioxanthene-10,10(9H)-dione"),
    ("O=S1c2ccccc2Cc2ccccc21", "10λ4-thioxanthen-10(9H)-one"),
])
def test_the_fused_ring_sulfur_heterone_is_the_pin(opsin_gate, smiles, name):
    from orthonym import Orthonym
    row = Orthonym(style="pin").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (name, "pin_verified")


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles", [
    "O=[Se]1(=O)NC(C)COc2ccc(Br)cc21",                # selenium: by analogy, below the PIN
    "O=S1(=O)c2ccccc2S(=O)(=O)c2ccccc21",             # two sites in one ring system: not built here
    "CN=S1(=O)CCOc2ccccc21",                          # a sulfoximine is no heterone site
    "OC(=O)CN1CCOc2ccc(Br)cc2S1(=O)=O",               # a senior class: the acid is the parent
    "[O-]C(=O)CN1CCOc2ccc(Br)cc2S1(=O)=O.[Na+]",      # an ion
    "Cc1sc(C)c2c1COS(=O)C2",                          # indicated hydrogen away from the site beside added hydrogen
    "C[Si]1(C2=CC=CC=C2S(=O)(=O)C3=CC=CC=C31)C",      # a ring silicon beside the site
    "O=S1(=O)c2ccccc2Nc2ccc(C=S)cc21",                # a thioaldehyde: aldehydes and chalcogen analogues rank first
    "O=S1Cc2ccccc2SC1",                               # a parent spelled '2H,4H-': no heterone built on it
    "O=S1(=O)Cc2ccccc2OC1",
])
def test_route_b_leaves_these_to_the_other_producers(opsin_gate, smiles):
    from orthonym import Orthonym
    assert Orthonym(style="pin").name_tiered(smiles)["tier"] != "pin_verified"


def _system(smiles):
    mol = Chem.MolFromSmiles(smiles)
    from orthonym.rules.bridged_fused_pin import selection
    return mol, selection.ring_system(mol)


def test_a_site_is_admitted_only_inside_its_own_build():
    mol, system = _system("O=S1(=O)NC(C)COc2ccc(Br)cc21")
    assert heterone.heterone_sites(mol, system)
    assert heterone.sites(mol, system) is None              # outside build_fused: today's decline
    with heterone.admitted(mol, system):
        assert heterone.sites(mol, system)
        assert heterone.admits(mol, system)
        other = Chem.MolFromSmiles("O=S1(=O)NC(C)COc2ccc(Br)cc21")
        assert heterone.sites(other, system) is None        # another molecule (a nested substituent call) is not


def test_a_sulfone_site_asks_four_hydrogen_atoms():
    from collections import Counter
    from orthonym.rules.bridged_fused_pin import _lacking
    mol, system = _system("O=S1(=O)NC(C)COc2ccc(Br)cc21")
    s = next(iter(heterone.heterone_sites(mol, system)))
    with heterone.admitted(mol, system):
        from orthonym.rules.bridged_fused_pin import principal_suffix
        got = principal_suffix(mol, system)
    assert got[0] == "suffix" and got[1] == "one" and got[2] == Counter({s: 2}) and len(got[3]) == 2
    # a site with two =O asks its four hydrogen atoms through ``heterone.lacking``; a ketone carbon keeps the old rule
    import orthonym.rules.bridged_fused_pin.heterone as het
    seen = []
    orig = het.lacking
    het.lacking = lambda state, atoms, extra=frozenset(): seen.append(dict(atoms)) or frozenset()
    try:
        _lacking(None, "one", got[2])
    finally:
        het.lacking = orig
    assert seen == [{s: 2}]


def test_a_heterone_system_with_every_ketone_class_group_is_the_parent_before_ring_seniority():
    """A pyridine ring outranks the benzoxathiepine by ring seniority, but the heterone system holds every principal
    characteristic group: the parent has the maximum number of them before ring seniority is asked."""
    from orthonym.rules.bridged_fused_pin import _other_ring_systems_are_junior, selection
    mol = Chem.MolFromSmiles("O=S1(=O)CCCOc2cc(-c3ccccn3)ccc21")
    system = selection.ring_system(mol)
    assert not _other_ring_systems_are_junior(mol, system)
    with heterone.admitted(mol, system):
        assert _other_ring_systems_are_junior(mol, system)
    keto = Chem.MolFromSmiles("O=S1(=O)CCCOc2cc(-c3ccc(=O)[nH]c3)ccc21")     # the pyridinone has a ketone-class =O
    ksys = selection.ring_system(keto)
    with heterone.admitted(keto, ksys):
        assert not _other_ring_systems_are_junior(keto, ksys)


def test_a_charged_molecule_has_no_admitted_site():
    """An ion's parent holds its ionic centre, which ranks above the ketone class: no heterone suffix here."""
    mol = Chem.MolFromSmiles("C[N+](C)(C)CCN1CCOc2ccc(Br)cc2S1(=O)=O")
    from orthonym.rules.bridged_fused_pin import selection
    system = selection.ring_system(mol)
    assert heterone.heterone_sites(mol, system)
    with heterone.admitted(mol, system):
        assert heterone.sites(mol, system) is None


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [
    # the neutral skeleton of an ion keeps the heterone as a prefix: the ionic centre is the parent
    ("[NH3+]c1ccc2c(c1)S(=O)(=O)c1ccccc1-2.[Cl-]",
     "8,8-dioxo-8λ6-thiatricyclo[7.4.0.0^2,7]trideca-1(13),2,4,6,9,11-hexaen-5-aminium chloride"),
    ("[O-]c1ccc2c(c1)S(=O)(=O)c1ccccc1-2", "8,8-dioxo-8λ6-thiatricyclo[7.4.0.0^2,7]trideca-1(13),2,4,6,9,11-hexaen-5-olate"),
])
def test_an_ion_keeps_its_ionic_suffix(opsin_gate, smiles, name):
    from orthonym import Orthonym
    from orthonym.tiers import emit_tier_flags
    assert Orthonym(style="pin", **emit_tier_flags("best-effort")).name_tiered(smiles)["name"] == name


@pytest.mark.parametrize("smiles", [
    "O=[Se]1(=O)NC(C)COc2ccc(Br)cc21",
    "O=S1(=O)c2ccccc2S(=O)(=O)c2ccccc21",
    "Cc1sc(C)c2c1COS(=O)C2",
    "C[Si]1(C2=CC=CC=C2S(=O)(=O)C3=CC=CC=C31)C",
])
def test_the_builder_itself_declines(smiles):
    from orthonym.rules.bridged_fused_pin import build_fused
    assert build_fused(Chem.MolFromSmiles(smiles)) is None


def test_the_heterone_is_a_prefix_inside_a_senior_scope():
    from orthonym.assembly.memo import ion_parent_var
    from orthonym.rules.ring_pnictogen_heterone import heterone_as_prefix
    mol, system = _system("O=S1(=O)NC(C)COc2ccc(Br)cc21")
    with heterone.admitted(mol, system):
        assert heterone.sites(mol, system)
        with heterone_as_prefix():
            assert heterone.sites(mol, system) is None
        token = ion_parent_var.set(True)
        try:
            assert heterone.sites(mol, system) is None
        finally:
            ion_parent_var.reset(token)


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [
    # a ring phosphorus heterone: the phosphine oxide is a heterone with the suffix (phosphine oxides, the Blue Book);
    # a cyclic ester of a phosphorus acid is named as a heterocycle (cyclic esters, '1,3,2λ5-dioxaphosphepan-2-one')
    ("O=P1(c2ccccc2)C=Cc2ccccc21", "1-phenyl-1H-1λ5-phosphindol-1-one"),
    ("O=P1(c2ccccc2)c2ccccc2-c2ccccc21", "5-phenyl-5H-5λ5-benzo[b]phosphindol-5-one"),
    ("CP1(=O)Oc2ccccc2O1", "2-methyl-2H-1,3,2λ5-benzodioxaphosphol-2-one"),
])
def test_a_fused_ring_phosphorus_heterone_is_the_pin(opsin_gate, smiles, name):
    from orthonym import Orthonym
    row = Orthonym(style="pin").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (name, "pin_verified")


@pytest.mark.parametrize("smiles", [
    "OP1(=O)Oc2ccccc2O1",               # an OH on the site: the acid reading, not built here
    "ClP1(=O)Oc2ccccc2O1",              # a halogen on the site
    "CP1(=S)Oc2ccccc2O1",               # =S on a ring P: not built here
    "CCOP1(=O)Cc2ccccc2C1",             # an O-carbon ligand with no ring O or N beside the site
])
def test_route_b_leaves_these_phosphorus_rings_alone(smiles):
    from orthonym.rules.bridged_fused_pin import build_fused
    assert build_fused(Chem.MolFromSmiles(smiles)) is None


@pytest.mark.opsin_gate
def test_a_ring_phosphorus_without_a_double_bond_is_no_site():
    from orthonym import Orthonym
    row = Orthonym(style="pin").name_tiered("C1=CC=C2C(=C1)C=CP2c1ccccc1")
    assert (row["name"], row["tier"]) == ("1-phenyl-1H-phosphindole", "pin_verified")


@pytest.mark.opsin_gate
@pytest.mark.parametrize("parent, derivative", [
    ("O=[PH]1CC=Cc2ccccc21", "CP1(=O)CC=Cc2ccccc21"),
    ("O=[PH]1Nc2ccccc2N1", "O=P1(C)Nc2ccccc2N1"),
    ("O=[PH]1OCc2ccccc21", "CP1(=O)OCc2ccccc21"),
])
def test_a_contested_phosphorus_hydrogen_spelling_stays_below_the_pin(opsin_gate, parent, derivative):
    """Whether a P site's ligand (or kept hydrogen) is a hydro prefix of the parent or makes the suffix take added
    hydrogen is not settled by the book ('Added indicated hydrogen' vs 'naphthalen-1(2H)-one (PIN)'). A
    substituent replaces hydrogen of the parent, so the P-H parent and its P-methyl derivative share one spelling; where the
    two readings differ the name stays below the PIN (``heterone.hydrogen_reading_is_forced``)."""
    from orthonym import Orthonym
    from orthonym.tiers import emit_tier_flags
    pin = Orthonym(style="pin")
    be = Orthonym(style="pin", **emit_tier_flags("best-effort"))
    assert pin.name_tiered(parent)["tier"] != "pin_verified"
    assert pin.name_tiered(derivative)["tier"] != "pin_verified"
    import re
    a, b = be.name_tiered(parent)["name"], be.name_tiered(derivative)["name"]
    assert re.sub(r"^\d+-methyl-", "", b) == a, (a, b)


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [
    ("C[As]1(=O)C2=CC=CC=C2OC3=CC=CC=C13", "10-methyl-10H-10λ5-phenoxarsinin-10-one"),     # arsenic, forced shape
])
def test_a_forced_arsenic_heterone_is_the_pin(opsin_gate, smiles, name):
    from orthonym import Orthonym
    row = Orthonym(style="pin").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (name, "pin_verified")


@pytest.mark.parametrize("smiles", [
    "C[N+](C)(C)CCOP1(=O)Oc2ccccc2O1.[Cl-]",            # a salt
    "O=C1NC(N)=NC2=C1N=CN2C1OC2COP(=O)(O)OC2C1O",       # a cyclic nucleotide: a P-OH acid reading
    "CP1(=O)Oc2ccc3c(c2O1)OP(C)(=O)O3",                 # two P sites in one ring system
    "CP1(=O)Oc2ccccc2P1C",                              # a ring P(III) beside the site
])
def test_route_b_declines_these_phosphorus_systems(smiles):
    from orthonym.rules.bridged_fused_pin import build_fused
    assert build_fused(Chem.MolFromSmiles(smiles)) is None


def test_the_hydrogen_reading_check():
    assert heterone.hydrogen_reading_is_forced(("a",), ("a",))
    assert not heterone.hydrogen_reading_is_forced(("a",), ("b",))
    assert not heterone.hydrogen_reading_is_forced(("a",), None)
