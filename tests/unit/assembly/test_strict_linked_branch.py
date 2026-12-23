"""A ring group joined to its parent through N or S has a strict producer in the PIN tier's re-run.

"Names of chalcogen analogues of ethers" (the Blue Book), method (1): "by prefixing the names of the
substituent groups R'-S-, ... i.e., R'-sulfanyl ... to that of the parent hydride", '4-(phenylsulfanyl)piperidine
(PIN)'; "the prefix 'amino' is used in preferred IUPAC names ... 'anilino' is a preferred
IUPAC prefix and substitution is allowed", "'anilino' is retained as the preferred prefix for
C6H5-NH- with full substitution allowed". The strict
producer of the re-run (``assembly/strict_ring_prefix``) had a writer for a ring-rooted group and for an acyl group
only, and the purine namer's side-group tail asked the breadth producer alone, so '(6-iodo-2,3-dihydro-1-benzofuran-
5-yl)sulfanyl' on an adenine and the 'benzylamino' of a purinyl group came only from the breadth re-run and the name
stayed pin_unverified (lead L-ISO2b, lane lsox, 2026-12-17).
"""
import pytest
from rdkit import Chem

from orthonym.assembly.strict_ring_prefix import strict_linked_branch_name

pytestmark = pytest.mark.unit


def _branch(mapped):
    """(mol, fragment, joining atom) of a SMILES whose joining atom carries map number 1 and whose parent atom carries 2:
    the fragment is everything reached from the joining atom without crossing the bond to the parent atom."""
    mol = Chem.MolFromSmiles(mapped)
    root = next(a.GetIdx() for a in mol.GetAtoms() if a.GetAtomMapNum() == 1)
    parent = next(a.GetIdx() for a in mol.GetAtoms() if a.GetAtomMapNum() == 2)
    for a in mol.GetAtoms():
        a.SetAtomMapNum(0)
    frag, stack = set(), [root]
    while stack:
        a = stack.pop()
        if a in frag or a == parent:
            continue
        frag.add(a)
        stack.extend(n.GetIdx() for n in mol.GetAtomWithIdx(a).GetNeighbors())
    return mol, frag, root


@pytest.mark.parametrize("mapped, name", [
    ("CC(C)NCCCn1[c:2]([S:1]c2ccncc2)nc2c(N)ncnc21", "(pyridin-4-yl)sulfanyl"),
    ("CC(C)NCCCn1[c:2]([S:1]c2ccccc2I)nc2c(N)ncnc21", "(2-iodophenyl)sulfanyl"),
    ("CC(C)n1cnc2[c:2]([NH:1]Cc3ccccc3)nc(N[C@H](CC)CO)nc21", "benzylamino"),
])
def test_the_linked_branch_writer_names_the_group(mapped, name):
    assert strict_linked_branch_name(*_branch(mapped)) == name


def test_an_amine_nitrogen_of_the_principal_group_is_not_a_linked_branch():
    """Two amino groups on a purine are both expressed as suffixes when they can be (the maximum number of principal
    characteristic groups), so the anilino N of '8-(4-chloroanilino)-9-methyl-9H-purin-6-amine' belongs to the parent."""
    assert strict_linked_branch_name(*_branch("Nc1ncnc2c1n[c:2]([NH:1]c1ccc(Cl)cc1)n2C")) is None


@pytest.mark.parametrize("mapped", ["c1ccc([S:1][c:2]2ccccc2)cc1", "CC[CH2:2][S:1]c1ccccc1"])
def test_with_no_principal_group_the_parent_ring_must_be_outside(mapped):
    """Identical rings joined by sulfur take the multiplicative name ('1,1'-sulfanediyldibenzene (PIN)'
    method (3)); a ring comes before a chain."""
    assert strict_linked_branch_name(*_branch(mapped)) is None


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [
    ("CC(C)NCCCn1c(Sc2cc3c(cc2I)OCC3)nc2c(N)ncnc21",
     "8-[(6-iodo-2,3-dihydro-1-benzofuran-5-yl)sulfanyl]-9-{3-[(propan-2-yl)amino]propyl}-9H-purin-6-amine"),
    ("Nc1ncnc2c1nc(Sc1cc3OCOc3cc1I)n2CCCC#C",
     "8-[(6-iodo-2H-1,3-benzodioxol-5-yl)sulfanyl]-9-(pent-4-yn-1-yl)-9H-purin-6-amine"),
    ("CC(C)NCCCn1c(Sc2ccncc2)nc2c(N)ncnc21",
     "9-{3-[(propan-2-yl)amino]propyl}-8-[(pyridin-4-yl)sulfanyl]-9H-purin-6-amine"),
    ("Nc1ncnc2c1nc(Sc1nc3ccccc3s1)n2C", "8-[(1,3-benzothiazol-2-yl)sulfanyl]-9-methyl-9H-purin-6-amine"),
    ("CC(C)n1cnc2c(NCc3ccccc3)nc(N[C@H](CC)CO)nc21",
     "(2R)-2-{[6-(benzylamino)-9-(propan-2-yl)-9H-purin-2-yl]amino}butan-1-ol"),
])
def test_a_ring_group_joined_through_sulfur_or_nitrogen_is_a_pin(smiles, name):
    from orthonym.cli import _tiered_namer
    for tier in ("pin", "best-effort"):
        row = _tiered_namer("pin", tier).name_tiered(smiles)
        assert (row["name"], row["tier"]) == (name, "pin_verified"), (tier, row)


# a substituent prefix begins with the first letter of its complete name, hydro included:
# 'bis(4,5-dihydrothiophen-2-yl)di(methyl)germane (PIN)'. Without the writer the re-run builds the same
# names, and the re-run certificate keeps their PIN label (``assembly.pin_rerun.rerun_name_certified`` reads a
# '[(ring-yl)methyl]' unit): the writer shows only with the certificate off
CERTIFIED_WITHOUT_THE_WRITER = [
    ("CN(CCO)CC1=CNNC=C1", "2-{[(1,2-dihydropyridazin-4-yl)methyl](methyl)amino}ethan-1-ol"),
    ("C[C@@H](CN(C[C@@H]1CCC=CC1)C)O", "(2S)-1-({[(1R)-cyclohex-3-en-1-yl]methyl}(methyl)amino)propan-2-ol"),
]


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", CERTIFIED_WITHOUT_THE_WRITER + [
    # the parent amide is the longer chain; 'amino' + 'oxo' on a chain prefix
    ("CC1=CC(=CC=C1)NC(=O)[C@@H](C)N(C)CC(=O)NC2CC2",
     "(2R)-2-{[2-(cyclopropylamino)-2-oxoethyl](methyl)amino}-N-(3-methylphenyl)propanamide"),
])
def test_an_amino_group_with_a_ring_is_a_pin_through_the_writer(monkeypatch, smiles, name):
    # the same names were pin_unverified before the writer (a breadth piece in the re-run); with the writer off they
    # are again, so the label comes from the writer
    from orthonym import Orthonym
    from orthonym.assembly import pin_rerun
    from tests.support.linked_writer import linked_writer_off
    best = dict(style="pin", general_fallback=True, general_fallback_unverified=True, allow_aromatic_general=True)
    row = Orthonym().name_tiered(smiles)
    assert (row["name"], row["tier"]) == (name, "pin_verified"), row
    if (smiles, name) in CERTIFIED_WITHOUT_THE_WRITER:
        monkeypatch.setattr(pin_rerun, "rerun_name_certified", lambda mol, name: False)
    with linked_writer_off():
        default, breadth = Orthonym().name_tiered(smiles), Orthonym(**best).name_tiered(smiles)
    assert default["tier"] == "abstain", default
    assert (breadth["name"], breadth["tier"]) == (name, "pin_unverified"), breadth


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", CERTIFIED_WITHOUT_THE_WRITER)
def test_without_the_writer_the_certificate_ships_the_same_pin(smiles, name):
    from orthonym import Orthonym
    from tests.support.linked_writer import linked_writer_off
    with linked_writer_off():
        row = Orthonym().name_tiered(smiles)
    assert (row["name"], row["tier"]) == (name, "pin_verified"), row


@pytest.mark.opsin_gate
@pytest.mark.parametrize("tier", ["pin", "best-effort"])
def test_the_anilino_adenine_is_the_diamine_pin(tier):
    # The amine nitrogen at C8 is a principal-group instance: the PIN cites both amines as suffixes, the aryl group
    # on its nitrogen as an N8-prefix (the Blue Book: 'N1-(4-aminophenyl)-N4-phenylbenzene-1,4-
    # diamine (PIN)'), never the prefix form '8-(4-chloroanilino)-...purin-6-amine' this test kept below the PIN
    # (2026-12-17). The fused namer reads the nitrogen with the suffix namer since lane lnbr (2026-12-23).
    from orthonym.cli import _tiered_namer
    row = _tiered_namer("pin", tier).name_tiered("Nc1ncnc2c1nc(Nc1ccc(Cl)cc1)n2C")
    assert (row["tier"], row["name"]) == ("pin_verified", "N8-(4-chlorophenyl)-9-methyl-9H-purine-6,8-diamine"), row
    assert "anilino" not in row["name"]


@pytest.mark.parametrize("mapped", [
    "OCCn1cnc2c1nc(Cl)n[c:2]2[N:1](C1CCCCC1)c1ccccc1",
    "OCCn1cnc2c1nc(Cl)n[c:2]2[NH:1]c1ccc(C2CCCCC2)cc1",
    "OCCn1cnc2c1nc(Cl)n[c:2]2[N:1](C)c1ccc(C2CCCCC2)cc1",
    "OCCn1cnc2c1nc(Cl)n[c:2]2[N:1](Cc1ccccc1)c1ccccc1",
])
def test_a_benzene_ring_on_the_nitrogen_is_cited_as_anilino_or_not_at_all(mapped):
    """ 'anilino' is the preferred prefix for C6H5-NH- with full substitution allowed (
    '3-(N-methylanilino)phenol (PIN)'): the writer never spells '(phenyl)amino' (a review rv12 items 1-2)."""
    name = strict_linked_branch_name(*_branch(mapped))
    assert name is None or ("anilino" in name and "phenyl)amino" not in name and "phenyl]amino" not in name
                            and "(phenyl)" not in name), name


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [
    ("Cc1cnc(Nc2ccc(N3CCN(C)CC3)cc2)nc1Nc1cccc(S(=O)(=O)NC(C)(C)C)c1",
     "N-tert-butyl-3-({5-methyl-2-[4-(4-methylpiperazin-1-yl)anilino]pyrimidin-4-yl}amino)benzene-1-sulfonamide"),
    ("C=CC(=O)Nc1cccc(Oc2nc(Nc3ccc(N4CCN(C)CC4)cc3OC)ncc2Cl)c1",
     "N-[3-({5-chloro-2-[2-methoxy-4-(4-methylpiperazin-1-yl)anilino]pyrimidin-4-yl}oxy)phenyl]prop-2-enamide"),
    ("OCCn1cnc2c1nc(Cl)nc2N(C1CCCCC1)c1ccccc1", "2-[2-chloro-6-(N-cyclohexylanilino)-9H-purin-9-yl]ethan-1-ol"),
])
def test_an_anilino_group_is_a_pin(smiles, name):
    from orthonym.cli import _tiered_namer
    for tier in ("pin", "best-effort"):
        row = _tiered_namer("pin", tier).name_tiered(smiles)
        assert (row["name"], row["tier"]) == (name, "pin_verified"), (tier, row)


@pytest.mark.opsin_gate
def test_a_wider_tier_keeps_its_route():
    """The linked writer runs at the PIN tier only: at a wider tier Step 1c of the substituent namer would name the
    '[4-(1-benzothiophen-2-yl)pyrimidin-2-yl]amino' branch before the chokepoint's own site and the valid tier left
    the decomposition route for the general engine (a review rv12 item 3).

    The aroyl group on the ring nitrogen is a hidden amide, named as a pseudoketone: (the Blue Book)
    "Acyclic pseudoketones, including those in which the carbonyl group is linked to a heteroatom of a heterocycle
    (hidden amides, for instance), are named substitutively by using the suffix 'one'", '1-(piperidin-1-yl)propan-1-one
    (PIN)'. The wider tiers build that name on a strict producer, not on the general engine; the
    best-effort composer built the same string before."""
    from orthonym.cli import _tiered_namer
    smiles = "O=C(c1ccc(Nc2nccc(-c3cc4ccccc4s3)n2)cc1)N1CCC(N2CCCC2)CC1"
    for tier in ("valid", "complete"):
        row = _tiered_namer("pin", tier).name_tiered(smiles)
        assert row["name"] == ("(4-{[4-(1-benzothiophen-2-yl)pyrimidin-2-yl]amino}phenyl)"
                               "[4-(pyrrolidin-1-yl)piperidin-1-yl]methanone"), (tier, row)
        assert row["source"] != "general_engine", (tier, row)
