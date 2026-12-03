"""A decorated fused-ring prefix gets its tautomer check on its own side of the molecule.

The standard InChIKey does not tell the 1H from the 2H tautomer of a ring N-H / N= pair, so the fusion prefix builder
reads its '-yl' name back as a radical and compares fixed-hydrogen InChIs. A prefix with substituents of its own (a
decorated prefix) used to be declined outright, as the read-back compared the whole molecule; it is now compared with
the substituent side of the molecule (the bond to the parent capped with hydrogen), the name read without its
stereodescriptors (the comparison does not read stereo, and OPSIN reads no radical name with a descriptor on its
free-valence atom). A fused ring system of two or more rings of five or more members takes a fusion name, not a von
Baeyer name, as its preferred name (the Blue Book).
"""
import pytest
from rdkit import Chem

import orthonym.rules.bridged_fused_pin as bfp


def _ring_atoms(mol):
    return {a for ring in mol.GetRingInfo().AtomRings() for a in ring}


@pytest.mark.parametrize("smiles, side", [
    ("OC(=O)Cc1ccc2[nH]ncc2c1", "c1ccc2[nH]ncc2c1"),               # bare side: the ring system alone
    ("OC(=O)Cc1cc(Cl)c2[nH]ncc2c1", "Clc1cccc2cn[nH]c12"),          # the side keeps its own substituent
    ("OC(=O)Cc1ccc2c(=O)[nH]ccc2c1", "O=c1[nH]ccc2ccccc12"),        # and its exocyclic =O
])
def test_the_side_hydride_is_the_substituent_side_capped_at_the_parent(smiles, side):
    mol = Chem.MolFromSmiles(smiles)
    got = bfp._side_hydride(mol, _ring_atoms(mol), frozenset({3}))
    assert Chem.MolToSmiles(got) == Chem.MolToSmiles(Chem.MolFromSmiles(side))


def test_a_side_that_reaches_every_atom_is_no_side():
    mol = Chem.MolFromSmiles("c1ccc2[nH]ncc2c1")
    assert bfp._side_hydride(mol, _ring_atoms(mol), frozenset()) is None


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, good, bad", [
    ("OC(=O)Cc1ccc2n[nH]cc2c1", "2H-indazol-5-yl", "1H-indazol-5-yl"),      # drawn as the 2H tautomer
    ("OC(=O)Cc1ccc2[nH]ncc2c1", "1H-indazol-5-yl", "2H-indazol-5-yl"),      # drawn as the 1H tautomer
])
def test_the_check_tells_the_drawn_tautomer_from_the_other(opsin_gate, smiles, good, bad):
    mol = Chem.MolFromSmiles(smiles)
    system, exo = _ring_atoms(mol), frozenset({3})
    assert bfp._decorated_tautomer_ok(mol, system, exo, good)
    assert not bfp._decorated_tautomer_ok(mol, system, exo, bad)


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [
    # an imidazo[4,5-c]quinoline prefix with three substituents of its own; the von Baeyer form
    # '...-3,5,8-triazatricyclo[7.4.0.0^2,6]trideca-...' was the only name before
    ("CCOCC1=NC2=C(N1CC(CO)O)C3=C(C=C(C=C3)C4=CN=CC=C4)N=C2N",
     "3-[4-amino-2-(ethoxymethyl)-7-(pyridin-3-yl)-1H-imidazo[4,5-c]quinolin-1-yl]propane-1,2-diol"),
    # a stereodescriptor on the free-valence atom: the read-back reads the name without it
    ("O=C1OCC=C1[C@@H]1CCN2CCc3c([nH]c4ccccc34)[C@@H]2C1",
     "3-[(2R,12bS)-1,2,3,4,6,7,12,12b-octahydroindolo[2,3-a]quinolizin-2-yl]furan-2(5H)-one"),
])
def test_a_decorated_fused_prefix_gives_the_pin(opsin_gate, smiles, name):
    from orthonym import Orthonym
    row = Orthonym(style="pin").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (name, "pin_verified")


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [
    # once the decorated fused prefix can be named, a retained junior core (indole, 1-benzothiophene) must not take the
    # parent from the senior ring system: ring seniority, a heterocycle, a nitrogenous one, more rings
    # (the Blue Book)
    ("CC1=C(C2=C(NC3=CC=CC=C32)N=N1)C4=CN(C5=CC=CC=C54)C",
     "3-methyl-4-(1-methyl-1H-indol-3-yl)-9H-pyridazino[3,4-b]indole"),
    ("CN1C=NC2=C1C=CN=C2OCC3=CC4=CC=CC=C4S3",
     "4-[(1-benzothiophen-2-yl)methoxy]-1-methyl-1H-imidazo[4,5-c]pyridine"),
])
def test_the_senior_ring_system_stays_the_parent(opsin_gate, smiles, name):
    from orthonym import Orthonym
    row = Orthonym(style="pin").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (name, "pin_verified")


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [
    # the ring a '-ium' is added to stays the parent whatever its rank as a neutral parent: a cation outranks every
    # neutral class (the Blue Book)
    ("c1ccc2[nH+]ccc(-c3cnc4ncncc4n3)c2c1", "4-(pteridin-6-yl)quinolin-1-ium"),
    ("c1ccc2[nH+]ccc(-c3ncc4ccccc4n3)c2c1", "4-(quinazolin-2-yl)quinolin-1-ium"),
    # the neutral ring of the ion takes no decorated prefix of its own system, so a urea outside the ring does not take
    # the parent of the '-ium' name
    ("C[C@H]([C@H]1C2=CC(=C(C=C2CC[NH+]1CC3=CC(=CC=C3)F)OC)OC)NC(=O)NC(C)C",
     "(1R)-2-[(3-fluorophenyl)methyl]-6,7-dimethoxy-1-[(1R)-1-{[(propan-2-yl)carbamoyl]amino}ethyl]-"
     "1,2,3,4-tetrahydroisoquinolin-2-ium"),
])
def test_a_ring_cation_keeps_its_ring_as_the_parent(opsin_gate, smiles, name):
    from orthonym import Orthonym
    row = Orthonym(style="pin").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (name, "pin_verified")
