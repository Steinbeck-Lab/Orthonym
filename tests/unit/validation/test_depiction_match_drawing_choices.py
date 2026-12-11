"""The halogen check compares what the standard InChIKey does not see, on both drawings written alike: a dihydrogen
component and a metal halide's bonds are drawing choices the key already holds (PubChem 2026-12-10 run: right names of
mixtures with '[HH]' or a covalent metal halide were rejected)."""
from orthonym.assembly.halogen_drawing import relaxed_mol
from orthonym.validation.depiction_match import depiction_matches


def test_covalent_metal_halide_matches_its_ionic_read_back():
    drawn = relaxed_mol("C1CC[Cl-]C1.C1CC[Cl-]C1.Cl[Nd](Cl)Cl")
    assert depiction_matches(drawn, "[Nd+3].[Cl-].[Cl-]1CCCC1.[Cl-]1CCCC1.[Cl-].[Cl-]", halogens_only=True)


def test_dihydrogen_drawn_as_one_or_two_atoms_matches():
    assert depiction_matches(relaxed_mol("[HH].C1CC[Cl-]C1"), "[H][H].C1CC[Cl-]C1", halogens_only=True)


def test_hydrogen_on_an_over_valent_chlorine_still_differs():
    assert not depiction_matches(relaxed_mol("C[ClH-]1CCCCC1"), "C[Cl-]1CCCCC1", halogens_only=True)


def test_hydrogen_on_an_over_valent_chlorine_beside_a_metal_halide_still_differs():
    drawn = relaxed_mol("C[Cl-]1CCCCC1.Cl[Nd](Cl)Cl")
    assert not depiction_matches(drawn, "[Nd+3].[Cl-].[ClH-]1CCCCC1C.[Cl-].[Cl-]", halogens_only=True)
