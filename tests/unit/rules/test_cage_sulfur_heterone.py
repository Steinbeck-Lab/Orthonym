"""A ring -SO- or -SO2- group of a von Baeyer ring system takes the heterone suffix, like the monocycles.

"When a group -SO- or -SO2- is part of a ring system, oxygen atom(s) are expressed substitutively by the suffix '-one'
added to the name of the heterocycle in which the sulfur atoms are designated as λ4 or λ6 atoms ... This method generates
preferred IUPAC names rather than those based on functional class nomenclature ... or substitutively using parent
structures having nonstandard bonding chalcogen atoms" (thioketone oxides, the Blue Book; '5H-λ6-thianthrene-5,5-dione
(PIN)'). One -SO2- group cites its locant twice. A cation outranks the heterone, which then stays the prefix 'oxo'
('2,2-dimethyl-1,3-dioxo-2,3-dihydro-1H-isoindol-2-ium (PIN)', cationic compounds).
"""
import pytest
from rdkit import Chem

from orthonym.rules.ring_chalcogen_oxide import cage_sulfur_sites
from orthonym.rules.ring_pnictogen_heterone import cage_heterone_fg, heterone_as_prefix


def _system(smiles):
    mol = Chem.MolFromSmiles(smiles)
    ring = {a for r in mol.GetRingInfo().AtomRings() for a in r}
    return mol, ring, {a: k + 1 for k, a in enumerate(sorted(ring))}


@pytest.mark.parametrize("smiles, n_oxo", [
    ("C1CC2CCCC(C1)S2(=O)=O", 2),               # a sulfone: one site, two oxygen atoms
    ("O=S1CC2CCCC(C2)C1", 1),                   # a sulfoxide
    ("CC1(C)C2CCC13CS(=O)(=O)NC3C2", 2),        # a sultam
    ("O=S1(=O)OC2CCC(C2)O1", 2),                # a cyclic sulfate
])
def test_a_ring_sulfur_oxide_is_a_cage_site(smiles, n_oxo):
    mol, ring, _ = _system(smiles)
    sites = cage_sulfur_sites(mol, ring)
    assert sites is not None and len(sites) == 1
    (site, oxo), = sites.items()
    assert mol.GetAtomWithIdx(site).GetSymbol() == "S" and len(oxo) == n_oxo


@pytest.mark.parametrize("smiles", [
    "O=S1(=O)O[Al]2OS(=O)(=O)O[Al](O1)OS(=O)(=O)O2",   # a metal: not built here
    "C1N2CN3CP(C2)CN1S3(=O)=O",                        # a ring P(III) beside the sulfur site
    "C[Si](C)(C)C1CC2CCCC(C1)S2(=O)=O",                # silicon
    "C1CC2CCCC(C1)S2=S",                               # a ring S=S is no -SO- group
    "CN=S1(=O)C2CCCC1CCC2",                            # a sulfoximine: another exocyclic group on the sulfur
    "CS(=O)(=O)C1CC2CCCC(C1)S2(=O)=O",                 # a sulfonyl outside the ring system
    "O=S123CCC1CCC2CCC3",                              # a sulfur with four ring bonds is no -SO- group
])
def test_no_cage_sulfur_sites(smiles):
    mol, ring, _ = _system(smiles)
    assert cage_sulfur_sites(mol, ring) is None


def test_a_sulfone_cites_its_locant_twice():
    mol, ring, numbering = _system("C1CC2CCCC(C1)S2(=O)=O")
    fg_atoms = set()
    got = cage_heterone_fg(mol, ring, numbering, fg_atoms, 3)
    s = next(a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == "S")
    assert got["suffix"] == "one" and got["locants"] == [numbering[s], numbering[s]] and got["prefix_name"] == "oxo"
    assert len(fg_atoms) == 2 and all(mol.GetAtomWithIdx(i).GetSymbol() == "O" for i in fg_atoms)


@pytest.mark.parametrize("smiles", [
    "OC1CC2CCCC(C1)S2(=O)=O",                    # an alcohol: another principal group
    "CCC(=O)N1C2CC3CCC2(C3(C)C)CS1(=O)=O",       # an N-acyl sultam: another double bond
    "O=S1(=O)C2CCCC1CCC2=O",                     # a ring ketone beside the site
])
def test_a_sulfur_cage_the_helper_leaves_alone(smiles):
    mol, ring, numbering = _system(smiles)
    assert cage_heterone_fg(mol, ring, numbering, set(), 3) is None


def test_a_sulfur_cage_under_a_senior_class_or_an_ion_keeps_the_prefix():
    from orthonym.assembly.memo import ion_parent_var
    mol, ring, numbering = _system("C1CC2CCCC(C1)S2(=O)=O")
    with heterone_as_prefix():
        assert cage_heterone_fg(mol, ring, numbering, set(), 3) is None
    token = ion_parent_var.set(True)
    try:
        assert cage_heterone_fg(mol, ring, numbering, set(), 3) is None
    finally:
        ion_parent_var.reset(token)


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [
    ("C1CC2CCCC(C1)S2(=O)=O", "9λ6-thiabicyclo[3.3.1]nonane-9,9-dione"),
    ("O=S1CC2CCCC(C2)C1", "3λ4-thiabicyclo[3.3.1]nonan-3-one"),
    ("CN1CC2CN(C)CC(C1)S2(=O)=O", "3,7-dimethyl-9λ6-thia-3,7-diazabicyclo[3.3.1]nonane-9,9-dione"),
    ("O=S1(=O)C2C(Cl)C3CC(C2Cl)C31", "2,8-dichloro-7λ6-thiatricyclo[3.2.1.0^3,6]octane-7,7-dione"),
    ("O=S1(=O)CCC2CC2C1", "3λ6-thiabicyclo[4.1.0]heptane-3,3-dione"),
    ("O=S1(=O)OC2CCC(C2)O1", "2,4-dioxa-3λ6-thiabicyclo[3.2.1]octane-3,3-dione"),
    ("O=S1(=O)C2CCC1CS(=O)(=O)C2", "3λ6,8λ6-dithiabicyclo[3.2.1]octane-3,3,8,8-tetrone"),
    ("CC12CCC(C1)C[S@](=O)C2", "(3S)-1-methyl-3λ4-thiabicyclo[3.2.1]octan-3-one"),
])
def test_the_sulfur_cage_heterone_name_is_the_pin(opsin_gate, smiles, name):
    from orthonym import Orthonym
    row = Orthonym(style="pin").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (name, "pin_verified")


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [
    # the cation of a ring nitrogen: the neutral parent is named with the heterone as a prefix
    ("CN1CC2CCCC(C1)S2(=O)=O.Cl", "3-methyl-9,9-dioxo-9λ6-thia-3-azabicyclo[3.3.1]nonan-3-ium chloride"),
    ("C[NH+]1CC2CCCC(C1)S2(=O)=O.[Cl-]", "3-methyl-9,9-dioxo-9λ6-thia-3-azabicyclo[3.3.1]nonan-3-ium chloride"),
    ("CN1CC2CN(C)CC(C1)S2(=O)=O.Cl", "3,7-dimethyl-9,9-dioxo-9λ6-thia-3,7-diazabicyclo[3.3.1]nonan-3-ium chloride"),
])
def test_a_cation_keeps_the_sulfur_heterone_as_a_prefix(opsin_gate, smiles, name):
    from orthonym import Orthonym
    row = Orthonym(style="pin").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (name, "pin_verified")


@pytest.mark.opsin_gate
def test_camphorsultam_takes_the_suffix_below_the_pin():
    """The PIN of camphorsultam's ring system is a bridged fused name (the PIN vocabulary screen withholds the von Baeyer
    'tricyclo[5.2.1.0^1,5]'); best-effort gives the von Baeyer name with the suffix."""
    from orthonym import Orthonym
    from orthonym.tiers import emit_tier_flags
    smiles = "CC1(C)C2CCC13CS(=O)(=O)NC3C2"
    assert Orthonym(style="pin").name_tiered(smiles)["tier"] == "abstain"
    row = Orthonym(style="pin", **emit_tier_flags("best-effort")).name_tiered(smiles)
    assert (row["name"], row["tier"]) == (
        "10,10-dimethyl-3λ6-thia-4-azatricyclo[5.2.1.0^1,5]decane-3,3-dione", "systematic_verified")


@pytest.mark.opsin_gate
def test_an_n_acyl_camphorsultam_takes_the_amide_float_below_the_pin():
    """What ships today for an N-acyl sultam, pinned so that a change shows up. The amide float writes 'N-<acyl>-' in front
    of the heterone name of the sultam fragment, as it already does for the monocycles ('N-acetyl-1λ6,2-thiazinane-1,1-dione').
    Two defects of that float stay open: the acyl takes the ring locant ('4-propanoyl'), and it is sorted with the other
    prefixes ('10,10-dimethyl-4-propanoyl-...-3,3-dione', alphanumerical order, the Blue Book)."""
    from orthonym import Orthonym
    from orthonym.tiers import emit_tier_flags
    row = Orthonym(style="pin", **emit_tier_flags("best-effort")).name_tiered("CCC(=O)N1[C@@H]2C[C@H]3CC[C@@]2(C3(C)C)CS1(=O)=O")
    assert (row["name"], row["tier"]) == (
        "(1S,5R,7R)-N-propanoyl-10,10-dimethyl-3λ6-thia-4-azatricyclo[5.2.1.0^1,5]decane-3,3-dione", "systematic_verified")


@pytest.mark.opsin_gate
def test_a_sulfur_cage_under_a_senior_class_keeps_the_prefix():
    """A senior class elsewhere takes the suffix; the cage is a substituent or carries the ester's acid part, and its -SO2- is
    the prefix 'oxo' ('dioxo')."""
    from orthonym import Orthonym
    from orthonym.tiers import emit_tier_flags
    row = Orthonym(style="pin").name_tiered("COC(=O)C1CC2CCCC(C1)S2(=O)=O")
    assert (row["name"], row["tier"]) == ("methyl 9,9-dioxo-9λ6-thiabicyclo[3.3.1]nonane-3-carboxylate", "pin_verified")
    row = Orthonym(style="pin", **emit_tier_flags("best-effort")).name_tiered("OC(=O)CC1CC2CCCC(C1)S2(=O)=O")
    assert row["name"] == "(9,9-dioxo-9λ6-thiabicyclo[3.3.1]nonan-3-yl)acetic acid"
