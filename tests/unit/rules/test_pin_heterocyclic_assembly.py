"""A heterocyclic ring assembly is one ring system when the parent is chosen.

"Seniority criteria for ring assemblies are based on the appropriate criteria for rings and ring systems given
in " (the Blue Book), and "... The senior ring or ring system: ... (d) has the greater number of
rings": '2,2'-bipyridine' (2 rings, nitrogen) outranks morpholine (1 ring, nitrogen), so the PIN of
'C1COCCN1c1ccnc(c1)-c1ccccn1' has the assembly as parent and '4-([2,2'-bipyridin]-4-yl)morpholine' is no PIN. The two rings
of such an assembly once gave two ring signatures (written in the atom ranks of the whole molecule), so the assembly was
not seen. A spiro system competes as one system: "Polycyclic systems ... (a) spiro ring system" comes before
"(g) ring assembly" when (a)-(g) of tie.
"""
import pytest
from rdkit import Chem

from orthonym.assembly.complex_ring_group import _group_signature, assembly_units, ring_groups
from tests.support.pin_tiers import assert_pin_at_both_tiers, name_breadth, name_default

pytestmark = pytest.mark.opsin_gate


def _signatures(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return [_group_signature(mol, g) for g in ring_groups(mol)]


def test_two_rings_of_one_heterocyclic_assembly_give_one_signature():
    sig = _signatures("C1COCCN1c1ccnc(c1)-c1ccccn1")
    assert sorted(sig.count(s) for s in set(sig)) == [1, 2]      # morpholine once, pyridine twice
    mol = Chem.MolFromSmiles("C1COCCN1c1ccnc(c1)-c1ccccn1")
    assert sorted(len(u) for u in assembly_units(mol, ring_groups(mol))) == [6, 12]


def test_a_metal_on_one_ring_does_not_split_the_assembly():
    sig = _signatures("Br[Mg]c1ccccc1-c1ccccc1C1CCCCC1")
    assert sig.count("c1ccccc1") == 2


def test_benzene_and_cyclohexane_stay_two():
    # the pair keeps apart ('cyclohexylbenzene (PIN)'); assemblies of one ring in two other hydro forms
    # ('1,2,3,4,5,6-hexahydro-2,2'-bipyridine (PIN)') are an open lead, not merged here
    a, b = _signatures("C1CCCCC1c1ccccc1")
    assert a != b


# the PIN label is taken away; the name stays at best-effort below the PIN label
NOT_PIN = [
    ("C1COCCN1c1ccnc(c1)-c1ccccn1", "4-([2,2'-bipyridin]-4-yl)morpholine"),
    # real rows of the named set
    ("C1CCN(CC1)C2CCN(CC2)C3=NN=C(C=C3)C4=CC=NC=C4", "3-([1,4'-bipiperidin]-1'-yl)-6-(pyridin-4-yl)pyridazine"),
    ("C1CCN(CC1)C2CCN(CC2)C3=NN=C(C=C3)C4=CN=CC=C4", "3-([1,4'-bipiperidin]-1'-yl)-6-(pyridin-3-yl)pyridazine"),
    ("C1=CC=NC(=C1)C2=NC=CC(=C2)C3=C4C=CC5=C6C4=C(C=C3)C=CC6=C(C=C5)C7=CC(=NC=C7)C8=CC=CC=N8",
     "4-[6-([2,2'-bipyridin]-4-yl)pyren-1-yl]-2-(pyridin-2-yl)pyridine"),
    # constructed: oxygen rings; spiro systems with fewer atoms than the assembly (11 against 12, 9 against 10)
    ("C1CCOC1C1OCCC1C1CCOCC1", "4-([2,2'-bioxolan]-3-yl)oxane"),
    ("C1CCC2(CC1)CCNC(C2)c1ccnc(c1)-c1ccccn1", "2-([2,2'-bipyridin]-4-yl)-3-azaspiro[5.5]undecane"),
    ("C1CC2(CO1)CC(CO2)C1CCOC1C1OCCC1", "3-([2,2'-bioxolan]-3-yl)-1,7-dioxaspiro[4.4]nonane"),
    # a spiro parent junior to the assembly (8 atoms against 12): the best-effort name is written on a pyridine ring
    # (lead L-ASSEMBLYSPIRO: the assembly-parent name is not built for these)
    ("C1CCC12CNC(C2)c1ccnc(c1)-c1ccccn1", "4-(6-azaspiro[3.4]octan-7-yl)-2-(pyridin-2-yl)pyridine"),
    ("N1CCC12CNC(C2)c1ccnc(c1)-c1ccccn1", "4-(1,6-diazaspiro[3.4]octan-7-yl)-2-(pyridin-2-yl)pyridine"),
    # the spiro system is senior, but a ring on a chain keeps the spiro writer away and the name is built on the
    # benzofuran, which the assembly outranks
    ("C1(c3cc4ccccc4o3)CCC2(CC1)OCC(CO2)Cc1ccoc1-c1ccco1",
     "2-{3-[([2,2'-bifuran]-3-yl)methyl]-1,5-dioxaspiro[5.5]undecan-9-yl}-1-benzofuran"),
    # a senior spiro system whose writer falls back: the name sits on the naphthalene, junior to the biphenyl
    ("C1CCC2(CC1)C(C)CC1(CC2Cl)CCC(CC1)c1ccc2cc(ccc2c1)-c1ccc(cc1)-c1ccccc1",
     "2-([1,1'-biphenyl]-4-yl)-6-(15-chloro-8-methyldispiro[5.2.5^9.2^6]hexadecan-3-yl)naphthalene"),
    # carbocyclic assemblies, fused and partly saturated, cited by a name that splits them
    ("C1CCCCC1c1ccc2ccccc2c1-c1ccc2ccccc2c1", "2-(2-cyclohexylnaphthalen-1-yl)naphthalene"),
    ("C1CCCCC1C1CCC=C(C1)C1CCCC=C1", "1-(cyclohex-2-en-1-yl)-5-cyclohexylcyclohex-1-ene"),
]


@pytest.mark.parametrize("smiles,name", NOT_PIN)
def test_single_ring_beside_a_senior_heterocyclic_assembly_is_no_pin(smiles, name):
    assert name_default(smiles).get("tier") != "pin_verified"
    b = name_breadth(smiles)
    assert (b.get("name"), b.get("tier")) == (name, "systematic_verified"), b


# the assembly writer names these on the assembly (rings joined to it through a chain only; a ring bonded to it directly
# is declined), the real rows included
NEW_PINS = [
    ("c1ccccc1C=Cc1ccnc(c1)-c1ccccn1", "4-(2-phenylethen-1-yl)-2,2'-bipyridine"),
    ("c1ccccc1CN1CCC(CC1)N1CCCCC1", "1'-benzyl-1,4'-bipiperidine"),
    ("Fc1ccc(cc1)CN1CCC(CC1)N1CCCCC1", "1'-[(4-fluorophenyl)methyl]-1,4'-bipiperidine"),
    ("COc1ccc(CN2CCC(CC2)N2CCCCC2)c(OC)c1C", "1'-[(2,4-dimethoxy-3-methylphenyl)methyl]-1,4'-bipiperidine"),
    ("c1ccccc1COc1ccnc(c1)-c1ccccn1", "4-(benzyloxy)-2,2'-bipyridine"),
    ("C1CCOCC1Cc1ccoc1-c1ccco1", "3-[(oxan-3-yl)methyl]-2,2'-bifuran"),   # was '3-[([2,2'-bifuran]-3-yl)methyl]oxane'
    ("C1CCOCC1CC1CCOC1C1OCCC1", "3-[(oxan-3-yl)methyl]-2,2'-bioxolane"),  # was '3-[([2,2'-bioxolan]-3-yl)methyl]oxane'
]


@pytest.mark.parametrize("smiles,pin", NEW_PINS)
def test_heterocyclic_assembly_is_the_parent(smiles, pin):
    assert_pin_at_both_tiers(smiles, pin)


# kept: a spiro system senior by rings or atoms or, on a full tie, by its type; a fused or senior system beside the
# assembly; a heterocycle beside a carbocyclic assembly; the carbocyclic twin of the spiro rows (a PIN the record took
# away when it compared one ring of the spiro system)
KEPT_PINS = [
    ("C1CCC2(CC1)OCC(CO2)c1ccoc1-c1ccco1", "3-([2,2'-bifuran]-3-yl)-1,5-dioxaspiro[5.5]undecane"),
    ("C1CCC2(CC1)OCC(CO2)C1CCOC1C1OCCC1", "3-([2,2'-bioxolan]-3-yl)-1,5-dioxaspiro[5.5]undecane"),
    ("C1CCC2(CC1)SCC(CS2)c1ccsc1-c1cccs1", "3-([2,2'-bithiophen]-3-yl)-1,5-dithiaspiro[5.5]undecane"),
    ("C1CCC2(CC1)SCC(CS2)C1CCSC1C1SCCC1", "3-([2,2'-bithiolan]-3-yl)-1,5-dithiaspiro[5.5]undecane"),
    ("C1CCC2(CC1)CCC1(CC2)OCC(CO1)c1ccoc1-c1ccco1", "3-([2,2'-bifuran]-3-yl)-1,5-dioxadispiro[5.2.5^9.2^6]hexadecane"),
    ("C1CCC2(C1)OCC(CO2)C1CCOC1C1OCCC1", "8-([2,2'-bioxolan]-3-yl)-6,10-dioxaspiro[4.5]decane"),
    ("C1CCC2(CC1)OCC(O2)c1ccoc1-c1ccco1", "2-([2,2'-bifuran]-3-yl)-1,4-dioxaspiro[4.5]decane"),
    ("C1CC1C1CC1C1CCC2(CC1)CCCC2", "8-([1,1'-bi(cyclopropan)]-2-yl)spiro[4.5]decane"),
    # a third ring system outranks each ring of the spiro system but not the whole system (11 atoms against 10 and 9)
    ("C1(c3cc4ccccc4o3)CCC2(CC1)OCC(CO2)c1ccoc1-c1ccco1",
     "9-(1-benzofuran-2-yl)-3-([2,2'-bifuran]-3-yl)-1,5-dioxaspiro[5.5]undecane"),
    ("C1(c3cc4ccccc4s3)CCC2(CC1)SCC(CS2)c1ccsc1-c1cccs1",
     "9-(1-benzothiophen-2-yl)-3-([2,2'-bithiophen]-3-yl)-1,5-dithiaspiro[5.5]undecane"),
    ("C1(c3cc4ccccc4o3)CCC2(CC1)OCC(O2)c1ccoc1-c1ccco1",
     "8-(1-benzofuran-2-yl)-2-([2,2'-bifuran]-3-yl)-1,4-dioxaspiro[4.5]decane"),
    ("C1(C3CCCCCCC3)CCC2(CC1)CCC(CC2)C1CC1C1CC1", "3-([1,1'-bi(cyclopropan)]-2-yl)-9-cyclooctylspiro[5.5]undecane"),
    ("c1ccc2c(c1)OCC(O2)COc1ccoc1-c1ccco1", "2-{[([2,2'-bifuran]-3-yl)oxy]methyl}-2,3-dihydro-1,4-benzodioxine"),
    ("c1ccc2c(c1)oc1c(COc3ccsc3-c3cccs3)cccc12", "4-{[([2,2'-bithiophen]-3-yl)oxy]methyl}dibenzo[b,d]furan"),
    ("C1c2ccccc2Oc2c(COc3ccoc3-c3ccco3)cccc12", "4-{[([2,2'-bifuran]-3-yl)oxy]methyl}-9H-xanthene"),
    ("C1CC1C1CC1c1ccccn1", "2-([1,1'-bi(cyclopropan)]-2-yl)pyridine"),
    ("C=Cc1ccnc(c1)-c1ccccn1", "4-ethenyl-2,2'-bipyridine"),
]


@pytest.mark.parametrize("smiles,pin", KEPT_PINS)
def test_senior_system_beside_a_heterocyclic_assembly_keeps_its_pin(smiles, pin):
    assert_pin_at_both_tiers(smiles, pin)


def test_spiro_parent_senior_to_the_assembly_by_atoms_is_named_below_the_pin_where_it_was():
    # 3-oxaspiro[5.5]undecane (11 atoms) is senior to 2,2'-bifuran (10); the writer of the assembly declines
    smiles = "O1CCC2(CC1)CCC(CC2)OCc1ccoc1-c1ccco1"
    assert name_default(smiles).get("tier") != "pin_verified"
    b = name_breadth(smiles)
    assert (b.get("name"), b.get("tier")) == ("9-[([2,2'-bifuran]-3-yl)methoxy]-3-oxaspiro[5.5]undecane",
                                              "systematic_verified"), b


@pytest.mark.xfail(strict=True, reason="lead: a ring P-H is perceived as the principal group 'secondary_phosphine', so the "
                   "junior-ring record returns before it compares the ring with the senior '2,2'-bithiophene'")
def test_known_false_pin_phosphinane_beside_a_heterocyclic_assembly():
    assert name_default("s1cccc1-c1sccc1C1CCPCC1").get("tier") != "pin_verified"
