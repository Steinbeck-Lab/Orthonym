"""A ring imine N-oxide (a non-aromatic ring C=N+-O-) cites the ring number of its nitrogen, as the aromatic ring
N-oxides do ('pyridine 1-oxide'): assembly/composer.py `_name_imine_n_oxide` with assembly/n_oxide_locant.py.

Where the book writes the oxide of a ring heteroatom by functional class it cites the ring number ('1,2-thiazinane
1-oxide', the Blue Book); a chain imine keeps the italic 'N' ('N-methylpropan-2-imine N-oxide (PIN)',
the Blue Book). With more than one N in the ring system the number is the only unambiguous spelling.
"""
import pytest

pytestmark = [pytest.mark.unit, pytest.mark.opsin_gate]


@pytest.mark.parametrize("smiles, name", [
    ("C1C=CC=[N+]1[O-]", "2H-pyrrole 1-oxide"),
    ("C1C[N+](=CC2=CC=CC=C21)[O-]", "3,4-dihydroisoquinoline 2-oxide"),
    ("C[C@H]1CCC=[N+]1[O-]", "(2S)-2-methyl-3,4-dihydro-2H-pyrrole 1-oxide"),     # the stereo descriptor stays
    ("C1C[N+]([O-])=CN1", "4,5-dihydro-1H-imidazole 3-oxide"),                   # two N: the number decides
    ("CC(C)=[N+](C)[O-]", "N-methylpropan-2-imine N-oxide"),                     # a chain imine is unchanged
    ("[O-][n+]1ccccc1", "pyridine 1-oxide"),                                      # the aromatic path is unchanged
    ("[O-][N+]1=CCCC12C=Cc3ccccc23", "3',4'-dihydrospiro[indene-1,2'-pyrrole] 1'-oxide"),   # a primed ring locant
    ("[O-][n+]1ccccc1.C[N+](C)([O-])c1ccccc1", "pyridine 1-oxide\u2014N,N-dimethylaniline N-oxide (1/1)"),
])
def test_the_pin_tier_names_the_ring_n_oxide_by_its_number(smiles, name):
    from orthonym.cli import _tiered_namer
    row = _tiered_namer("pin", "pin").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (name, "pin_verified"), row


def test_two_ring_n_oxides_keep_the_old_path():
    from orthonym.cli import _tiered_namer
    row = _tiered_namer("pin", "best-effort").name_tiered("[O-][N+]1=CC[N+]([O-])=CC1")
    assert row["name"] == "1,4-dioxido-2,5-dihydropyrazine-1,4-diium", row


def test_an_adduct_part_is_respelt_below_the_pin():
    from orthonym.cli import _tiered_namer
    row = _tiered_namer("pin", "best-effort").name_tiered("C1CC=[N+]([O-])C1.Cl")
    assert (row["name"], row["tier"]) == ("3,4-dihydro-2H-pyrrole 1-oxide—hydrogen chloride (1/1)",
                                          "systematic_verified"), row


def test_a_ring_nitrone_with_no_verified_number_keeps_the_italic_spelling(monkeypatch):
    """When no ring number verifies, the producer still names the structure ('... N-oxide'), below the PIN."""
    import orthonym.assembly.n_oxide_locant as nl
    monkeypatch.setattr(nl, "verified_oxide_locant_name", lambda *a, **k: None)
    from orthonym.cli import _tiered_namer
    row = _tiered_namer("pin", "best-effort").name_tiered("[O-][N+]1=CCCC12C=Cc3ccccc23")
    assert (row["name"], row["tier"]) == ("3',4'-dihydrospiro[indene-1,2'-pyrrole] N-oxide", "systematic_verified"), row
