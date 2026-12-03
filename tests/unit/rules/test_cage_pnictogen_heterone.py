"""A ring P or As heterone in a von Baeyer ring system takes the suffix, like the monocycles.

A cyclic ester of a phosphorus acid is named as a heterocycle, '1,3,2λ5-dioxaphosphepan-2-one (PIN)'
(the Blue Book), and the heterone takes the suffix: 'triphenyl-λ5-phosphanone (PIN) ... (not
oxotriphenyl-λ5-phosphane)'; the cage is the heterocycle's von Baeyer form, '2,6-dioxa-7-aza-1-
phosphabicyclo[2.2.2]octane (PIN)'. The book prints no cage with the suffix; the label rests on those rules.
"""
import pytest
from rdkit import Chem

from orthonym.rules.ring_pnictogen_heterone import cage_heterone_fg, heterone_as_prefix


def _system(smiles):
    mol = Chem.MolFromSmiles(smiles)
    ring = {a for r in mol.GetRingInfo().AtomRings() for a in r}
    return mol, ring, {a: k + 1 for k, a in enumerate(sorted(ring))}


@pytest.mark.parametrize("smiles", [
    "COC12COP(=O)(OC1)OC2",            # O-carbon ligands on a ring with ring O beside the site
    "CCC12COP(=S)(OC1)OC2",            # a thione
    "C1CC2CCCC(C1)P2(=O)c1ccccc1",     # a carbon ligand
])
def test_a_cage_site_gives_the_heterone_group(smiles):
    mol, ring, numbering = _system(smiles)
    fg_atoms = set()
    got = cage_heterone_fg(mol, ring, numbering, fg_atoms, 3)
    assert got is not None and got["type"] == "heterone" and got["seniority"] == 3
    assert fg_atoms and all(mol.GetAtomWithIdx(i).GetSymbol() in ("O", "S") for i in fg_atoms)


@pytest.mark.parametrize("smiles", [
    "CP1(=O)CC2C(F)C(F)C1CC2S",        # another principal group (a thiol) would number the system for itself
    "CN(C)C12COP(=O)(OC1)OC2",         # a tertiary amine
    "OC12COP(=O)(OC1)OC2",             # an alcohol
    "CC(=O)C12COP(=O)(OC1)OC2",        # a ketone outside the site (another double bond)
    "CS(=O)C12COP(=O)(OC1)OC2",        # a sulfoxide: no principal group, only the double-bond guard declines it
    "CN=NC12COP(=O)(OC1)OC2",          # an azo group, the same
    "O=[Sb]12OCC(C)(CO1)CO2",          # antimony: not a cage site
    "[Te]=P12OCC(C)(CO1)CO2",          # tellurium: not a cage site
    "CCOP1(=O)C2CCC1COC2",             # an ester ligand on a site with no ring O or N beside it
    "C1OP2OCP1(=O)CO2",                # a ring P(III) beside the site
    "P12OCC(C)(CO1)CO2",               # a ring P(III): no heterone site
])
def test_a_cage_the_helper_leaves_alone(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return
    ring = {a for r in mol.GetRingInfo().AtomRings() for a in r}
    assert cage_heterone_fg(mol, ring, {a: k + 1 for k, a in enumerate(sorted(ring))}, set(), 3) is None


def test_the_parent_of_a_senior_class_keeps_the_prefix():
    mol, ring, numbering = _system("COC12COP(=O)(OC1)OC2")
    with heterone_as_prefix():
        assert cage_heterone_fg(mol, ring, numbering, set(), 3) is None


def test_the_neutral_ring_of_an_ion_keeps_the_prefix():
    from orthonym.assembly.memo import ion_parent_var
    mol, ring, numbering = _system("COC12COP(=O)(OC1)OC2")
    token = ion_parent_var.set(True)
    try:
        assert cage_heterone_fg(mol, ring, numbering, set(), 3) is None
    finally:
        ion_parent_var.reset(token)


def test_a_thione_suffix_keeps_the_final_e_of_the_parent():
    """The final 'e' is elided before a vowel only ('octan-1-one', 'octane-1-thione')."""
    from orthonym.assembly.composer import _build_bicyclo_principal_suffix
    assert _build_bicyclo_principal_suffix({"suffix": "thione", "locants": [1], "type": "inline"}) == ("-1-thione", False)
    assert _build_bicyclo_principal_suffix({"suffix": "one", "locants": [2], "type": "inline"}) == ("-2-one", True)


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [
    ("COC12COP(=O)(OC1)OC2", "4-methoxy-2,6,7-trioxa-1λ5-phosphabicyclo[2.2.2]octan-1-one"),
    ("CCC12COP(=S)(OC1)OC2", "4-ethyl-2,6,7-trioxa-1λ5-phosphabicyclo[2.2.2]octane-1-thione"),
    ("C1CC2CCCC(C1)P2(=O)c1ccccc1", "9-phenyl-9λ5-phosphabicyclo[3.3.1]nonan-9-one"),
    ("CP1(=O)CC2CCC1CC2", "2-methyl-2λ5-phosphabicyclo[2.2.2]octan-2-one"),
])
def test_the_cage_heterone_name_is_the_pin(opsin_gate, smiles, name):
    from orthonym import Orthonym
    row = Orthonym(style="pin").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (name, "pin_verified")


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [
    # an amine oxide outranks the heterone (the Blue Book): the heterone stays 'oxo' on the N-oxide's parent
    ("[O-][N+]1(C)CC2CCC(C1)P2(=O)C", "3,8-dimethyl-8-oxo-3-aza-8λ5-phosphabicyclo[3.2.1]octane 3-oxide"),
    ("[O-][N+]1(C)CCP(C)(=O)CC1", "1,4-dimethyl-4-oxo-1,4λ5-azaphosphinane 1-oxide"),
    # the cage amine of a salt: the cation is the parent and the heterone a prefix
    ("Cl.NC12COP(=O)(OC1)OC2", "1-oxo-2,6,7-trioxa-1λ5-phosphabicyclo[2.2.2]octan-4-aminium chloride"),
])
def test_a_senior_class_keeps_the_heterone_as_a_prefix(opsin_gate, smiles, name):
    from orthonym import Orthonym
    row = Orthonym(style="pin").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (name, "pin_verified")


@pytest.mark.opsin_gate
def test_a_side_chain_amine_oxide_takes_its_functional_class_name():
    """An amine oxide on a side chain of a ring P heterone: the amine is the parent and 'N-oxide' is added (the book's
    method for amine oxides, the Blue Book); the ring heterone is a prefix of the amine."""
    from orthonym import Orthonym
    from orthonym.tiers import emit_tier_flags
    row = Orthonym(style="pin", **emit_tier_flags("best-effort")).name_tiered("CP1(=O)CCC(CC1)CC[N+](C)(C)[O-]")
    assert row["name"] == "N,N-dimethyl-2-(1-methyl-1-oxo-1λ5-phosphinan-4-yl)ethan-1-amine N-oxide", row
