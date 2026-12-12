"""A capped probe gets no functional-class N-oxide name: its name becomes a substituent prefix.

The general-engine route of a substituent names the fragment capped with a stand-in -OH and turns the name into a
prefix ('4-hydroxy-...' -> '...-4-yl'; ``substituent_enumerator._route_fragment_to_general_engine``). A ring imine
N-oxide named by functional class ('4-hydroxy-1,2,2,5,5-pentamethyl-2,5-dihydro-1H-imidazole 3-oxide') has no prefix
form, so the route declined and an organomercury compound lost its name. In a capped probe the N-oxide is named in
the prefix spelling instead ('3-oxido-...-3-ium-4-yl'); outside one the functional-class name stays
('pyridine 1-oxide').
"""
import pytest

pytestmark = [pytest.mark.unit, pytest.mark.opsin_gate]


def test_an_organomercury_n_oxide_ligand_takes_the_oxido_ium_prefix():
    from tests.support.rt_assert import name_best_effort
    row = name_best_effort("CC1(C(=[N+](C(N1C)(C)C)[O-])[Hg]Cl)C")
    assert (row["name"], row["tier"]) == (
        "(1,2,2,5,5-pentamethyl-3-oxido-2,5-dihydro-1H-imidazol-3-ium-4-yl)mercury chloride",
        "systematic_verified"), row


def test_a_capped_probe_gets_no_functional_class_n_oxide_name():
    from orthonym.namer import name_compound
    from orthonym.rules.centre_ligands import capped_probe_ctx
    capped = "CN1C(C)(C)C(O)=[N+]([O-])C1(C)C"
    assert name_compound(capped).endswith(" 3-oxide")
    token = capped_probe_ctx.set(True)
    try:
        name = name_compound(capped, general_fallback=True, general_fallback_unverified=True,
                             allow_aromatic_general=True)
    finally:
        capped_probe_ctx.reset(token)
    assert " " not in name and "3-oxido" in name and "3-ium" in name, name


def test_a_ring_n_oxide_keeps_its_functional_class_name():
    from orthonym import Orthonym
    row = Orthonym().name_tiered("C1=CC=[N+](C=C1)[O-]")
    assert (row["name"], row["tier"]) == ("pyridine 1-oxide", "pin_verified"), row
