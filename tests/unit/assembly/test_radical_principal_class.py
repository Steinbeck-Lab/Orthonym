"""In a radical the radical is the principal class: an ester, an amide or an acid in a ring group is a prefix.

"SENIORITY ORDER FOR CLASSES", Table 4.1 (the Blue Book): '1 Radicals', '2 Radical anions', '3 Radical
cations' come before '4 Anions', '7 Acids', '9 Esters' and '11 Amides'. "" names R2N-O. by
method (1), the ring-N prefix + 'oxyl' ('(2,2,6,6-tetramethylpiperidin-1-yl)oxyl'), and "Method (1) generates
preferred IUPAC names". The strict ring-group producer (``assembly/strict_ring_prefix``) declined a group that held
an ester or an amide, read as the principal group, so the name came only from the breadth re-run and stayed
pin_unverified ('[4-(acetyloxy)-2,2,6,6-tetramethylpiperidin-1-yl]oxyl', lead L-ISO2, 2026-12-17).
"""
import pytest
from rdkit import Chem

from orthonym.assembly.strict_ring_prefix import principal_class, principal_group

pytestmark = pytest.mark.unit

ACETYLOXY_TEMPO = "CC(=O)OC1CC(C)(C)N([O])C(C)(C)C1"


def test_the_radical_atoms_are_the_principal_class():
    mol = Chem.MolFromSmiles(ACETYLOXY_TEMPO)
    oxyl = next(a.GetIdx() for a in mol.GetAtoms() if a.GetNumRadicalElectrons())
    assert principal_class(mol) == ("radical", ((oxyl,),))
    assert principal_group(mol)[0] == "ester"        # the perception alone sees the ester


def test_a_molecule_without_a_radical_keeps_its_principal_group():
    mol = Chem.MolFromSmiles("CC(=O)OC1CCNCC1")
    assert principal_class(mol) == principal_group(mol)


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [
    (ACETYLOXY_TEMPO, "[4-(acetyloxy)-2,2,6,6-tetramethylpiperidin-1-yl]oxyl"),
    ("CC1(C)CC(OC(=O)C(c2ccccc2)c2ccccc2)CC(C)(C)N1[O]",
     "{4-[(diphenylacetyl)oxy]-2,2,6,6-tetramethylpiperidin-1-yl}oxyl"),
    ("O=C(OC1CC(C)(C)N([O])C(C)(C)C1)c1ccccc1", "[4-(benzoyloxy)-2,2,6,6-tetramethylpiperidin-1-yl]oxyl"),
    ("CC(=O)NC1CC(C)(C)N([O])C(C)(C)C1", "(4-acetamido-2,2,6,6-tetramethylpiperidin-1-yl)oxyl"),
    ("OC(=O)C1=CC(C)(C)N([O])C1(C)C", "(3-carboxy-2,2,5,5-tetramethyl-2,5-dihydro-1H-pyrrol-1-yl)oxyl"),
    ("CC1(C)C=C(CO)C(C)(C)N1[O]", "[3-(hydroxymethyl)-2,2,5,5-tetramethyl-2,5-dihydro-1H-pyrrol-1-yl]oxyl"),
])
def test_a_nitroxide_with_a_group_in_its_ring_prefix_is_a_pin(smiles, name):
    from orthonym.cli import _tiered_namer
    for tier in ("pin", "best-effort"):
        row = _tiered_namer("pin", tier).name_tiered(smiles)
        assert (row["name"], row["tier"]) == (name, "pin_verified"), (tier, row)


@pytest.mark.opsin_gate
def test_the_parent_name_read_for_indicated_hydrogen_leaves_no_record():
    """The radical code names the ring's parent amine only to read its indicated hydrogen
    (``rules.radicals._indicated_h_kept``); that naming tried the general engine and its source reached the
    radical's row, so a wider tier labelled the PIN form systematic_verified (lane lrad A/B, 2026-12-17)."""
    from orthonym.cli import _tiered_namer
    smiles = "CCCCCCCCCCCCCC1(CCCC(=O)OC)OCC(C)(C)N1[O]"
    name = "[2-(4-methoxy-4-oxobutyl)-4,4-dimethyl-2-tridecyl-1,3-oxazolidin-3-yl]oxyl"
    for tier in ("pin", "valid", "complete", "best-effort"):
        row = _tiered_namer("pin", tier).name_tiered(smiles)
        assert (row["name"], row["tier"], row["source"]) == (name, "pin_verified", "pin_path"), (tier, row)


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [
    # "Table 3.2" (the Blue Book) '2,3-dihydro-1H-isoindol-2-yl (preferred prefix)'; "" indicated
    # hydrogen before the free valence: the radical code asked the ring chokepoint's enumerator fallback first, which
    # wrote '1,1,3,3-tetramethyl-1,3-dihydro-2H-isoindol-2-yl' (review rv11, 2026-12-17)
    ("CC1(C)c2ccccc2C(C)(C)N1[O]", "(1,1,3,3-tetramethyl-2,3-dihydro-1H-isoindol-2-yl)oxyl"),
    ("CC1c2ccccc2CN1[O]", "(1-methyl-2,3-dihydro-1H-isoindol-2-yl)oxyl"),
    ("OC(=O)c1ccc2c(c1)C(C)(C)N([O])C2(C)C", "(5-carboxy-1,1,3,3-tetramethyl-2,3-dihydro-1H-isoindol-2-yl)oxyl"),
    # a compound group on an acyclic N takes escalating enclosing marks
    ("[O]N(C)C1CCC(CC1)OC(C)=O", "[4-(acetyloxy)cyclohexyl](methyl)aminoxyl"),
    # a ring without a characteristic group, and two identical rings
    ("CC1(C)COCN1[O]", "(4,4-dimethyl-1,3-oxazolidin-3-yl)oxyl"),
    ("[O]N(C1CCCCC1)C1CCCCC1", "dicyclohexylaminoxyl"),
])
def test_every_tier_gives_the_book_spelling_of_the_ring_group(smiles, name):
    from orthonym.cli import _tiered_namer
    for tier in ("pin", "valid", "complete", "best-effort"):
        row = _tiered_namer("pin", tier).name_tiered(smiles)
        assert (row["name"], row["tier"]) == (name, "pin_verified"), (tier, row)


def test_the_parent_of_a_carbon_group_keeps_its_hydrogen():
    from orthonym.rules.radicals import _collect_fragment_excluding, _fragment_parent_name
    mol = Chem.MolFromSmiles("[O]N(C)C1CCC(CC1)OC(C)=O")
    n = next(a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == "N")
    ring_c = next(x.GetIdx() for x in mol.GetAtomWithIdx(n).GetNeighbors() if x.IsInRing())
    frag = sorted(_collect_fragment_excluding(mol, ring_c, {n}))
    assert _fragment_parent_name(mol, frag, ring_c) == "cyclohexyl acetate"
