"""A single ring is no parent beside a ring assembly that is senior to it.

"... The senior ring or ring system: ... (d) has the greater number of rings" (the Blue Book), and
"Seniority criteria for ring assemblies are based on the appropriate criteria for rings and ring systems given
in ": with no principal characteristic group, a ring assembly of two rings outranks a single ring
('benzo[8]annulene (PIN) > 1,1'-biphenyl (PIN)', places the assembly among the ring systems). A name built on the
single ring with the assembly as a prefix ('1-([1,1'-biphenyl]-2-yl)cyclohept-1-ene') reads back to the input, so the
read-back cannot see it; the label is taken away, the name stays at the wider tiers. The engine does not yet build the
assembly-parent name, so these rows get no PIN.
"""
import pytest

from tests.support.pin_tiers import assert_pin_at_both_tiers, name_breadth, name_default

pytestmark = pytest.mark.opsin_gate

NOT_PIN = [
    # real rows of the named set
    ("C1=C(c2ccccc2-c2ccccc2)CCCCC1", "1-([1,1'-biphenyl]-2-yl)cyclohept-1-ene"),
    ("CC1=C(C)C=C(c2ccc(-c3ccccc3)cc2)CC(c2ccc(-c3ccccc3)cc2)=C1",
     "1,6-di([1,1'-biphenyl]-4-yl)-3,4-dimethylcyclohepta-1,3,5-triene"),
    # constructed: an assembly joined directly, a ring with prefixes only, isotopes, stereo
    ("c1ccc(cc1)-c1ccc(cc1)C1CCCCCCCCCCC1", "([1,1'-biphenyl]-4-yl)cyclododecane"),
    ("C1CC1C1CC1C1CCCCC1", "([1,1'-bi(cyclopropan)]-2-yl)cyclohexane"),
    ("C1CC1C1CC1C1CCC(CC1)Cl", "1-([1,1'-bi(cyclopropan)]-2-yl)-4-chlorocyclohexane"),
    ("C1CC1C1CC1C1CCC(CC1)OCC", "1-([1,1'-bi(cyclopropan)]-2-yl)-4-ethoxycyclohexane"),
    ("C[C@H]1CCCC=C(C1)c1ccccc1-c1ccccc1", "(6S)-1-([1,1'-biphenyl]-2-yl)-6-methylcyclohept-1-ene"),
    ("C1CC1[C@@H]1C[C@H]1C1CCCCC1", "[(1S,2S)-[1,1'-bi(cyclopropan)]-2-yl]cyclohexane"),   # was pin_unverified
    ("C=C1C=CC(=C)C(=C1)C1CCC(CC1)C1CCCCC1", "1-([1,1'-bi(cyclohexan)]-4-yl)-3,6-dimethylidenecyclohexa-1,4-diene"),
]


@pytest.mark.parametrize("smiles,name", NOT_PIN)
def test_single_ring_parent_beside_a_senior_assembly_is_no_pin(smiles, name):
    assert name_default(smiles).get("tier") != "pin_verified"
    b = name_breadth(smiles)
    assert (b.get("name"), b.get("tier")) == (name, "systematic_verified"), b


# a principal characteristic group fixes the parent before ring seniority is asked; a derived skeleton named while the
# engine tests a route (a ring without its peroxol) is not the molecule asked for
KEPT_PINS = [
    ("OOC1CCC(CC1)C1CC1C1CC1", "4-([1,1'-bi(cyclopropan)]-2-yl)cyclohexane-1-peroxol"),
    ("C1CC1C1CC1C1CCC(CC1)O", "4-([1,1'-bi(cyclopropan)]-2-yl)cyclohexan-1-ol"),
    ("Cc1ccc(cc1)-c1ccccc1", "4-methyl-1,1'-biphenyl"),
    ("C1=CC=C(C=C1)CC2=CC=C(C=C2)C3=CC=CC=C3", "4-benzyl-1,1'-biphenyl"),
    ("C1CCC(CC1)CC2=CC=C(C=C2)C3=CC=CC=C3", "4-(cyclohexylmethyl)-1,1'-biphenyl"),
    # the anion suffix fixes the parent ring; a heterocycle is senior to a carbocyclic assembly (printed PIN)
    ("C1CC1C1CC1[C-]1CCCCCC1", "1-([1,1'-bi(cyclopropan)]-2-yl)cycloheptan-1-ide"),
    ("c1ccc(cc1)-c1cccc(c1)-c1cncc(c1)-c1cccc(c1)-c1ccccc1", "3,5-di([1,1'-biphenyl]-3-yl)pyridine"),
]


@pytest.mark.parametrize("smiles,pin", KEPT_PINS)
def test_assembly_parent_and_principal_group_rows_keep_their_pin(smiles, pin):
    assert_pin_at_both_tiers(smiles, pin)


@pytest.mark.xfail(strict=True, reason="listed: in an adduct with any co-component (an acid, a solvent) the component is "
                   "named in a nested frame that is not the molecule asked for, so the record does not reach it (the same "
                   "false PIN as before the lane)")
@pytest.mark.parametrize("smiles", ["C1=C(c2ccccc2-c2ccccc2)CCCCC1.CC(=O)O", "C1=C(c2ccccc2-c2ccccc2)CCCCC1.c1ccccc1"])
def test_known_false_pin_assembly_parent_in_an_adduct(smiles):
    assert name_default(smiles).get("tier") != "pin_verified"


@pytest.mark.xfail(strict=True, reason="lead L-ASSEMBLYHET: the two rings of a heterocyclic assembly get different ring "
                   "signatures (atom ranks of the whole molecule), so the record does not see '[2,2'-bipyridin]' as one "
                   "assembly; '4-(morpholin-4-yl)-2,2'-bipyridine' is the PIN by 'the greater number of rings' (:19408)")
def test_known_false_pin_heterocyclic_assembly_parent():
    assert name_default("C1COCCN1c1ccnc(c1)-c1ccccn1").get("tier") != "pin_verified"
