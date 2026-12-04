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
    het.lacking = lambda state, atoms: seen.append(dict(atoms)) or frozenset()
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
