"""A ring with ring ketones beside an acyclic urea, thiourea, carbamate or thiocyanate is a prefix: the PIN is built.

"SENIORITY ORDER FOR CLASSES", Table 4.1 (the Blue Book): '9 Esters', '11 Amides' come
before '16 Ketones'. Urea "is ranked as an amide of carbonic acid"; 'propan-2-yl thiocyanate
(PIN)' is an ester. The strict ring-group producer (``assembly/strict_ring_prefix``) read
the ring ketones as the principal group, because the class table of ``rules.seniority`` does not hold urea and puts
thiocyanate after the ketones, and it read an amide or boronic acid whose match holds the ring atom it is bonded to as
a group inside the ring. Such names came only from the breadth producer and stayed pin_unverified; the PIN tier
abstained (lead L-HYDROSTRICT, 2026-12-29).
"""
import pytest
from rdkit import Chem

from orthonym.assembly.strict_ring_prefix import carbonic_principal, oxo_class_ok, principal_class

pytestmark = pytest.mark.unit


def _promoted(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return carbonic_principal(mol, *principal_class(mol))[0]


@pytest.mark.parametrize("smiles, cls", [
    ("CCNC(=O)NC1=CC(=O)N(C)C(=O)N1C", "urea"),
    ("CNC(=S)NC1=CC(=O)N(C)C(=O)N1C", "thiourea"),
    ("CCOC(=O)NC1=C(N(C(=O)N(C1=O)C)C)N", "carbamate"),
    ("CN1C(=C(C(=O)N(C1=O)C)SC#N)N", "thiocyanate"),
    ("OCCNC(=O)NC1=CC(=O)N(C)C(=O)N1C", "urea"),            # a hydroxy compound is junior (class 17)
    ("N#CCCNC(=O)NC1=CC(=O)N(C)C(=O)N1C", "urea"),          # a nitrile is junior (class 14)
    ("CC(C)(C)OC(=O)NCC(=O)NC1=CC(=O)N(C)C(=O)N1C", "secondary_amide"),   # an amide of a carboxylic acid outranks
    ("CCOC(=O)NCCNC(=O)NC1=CC(=O)N(C)C(=O)N1C", "carbamate"),  # esters (class 9) before amides (class 11)
    # a carbamate or thiocyanate (esters, class 9) outranks a ring carbothioamide (an amide, class 11)
    ("S=C(NC)N1CCC(CC1)OC(=O)NC1=CC(=O)N(C)C(=O)N1C", "carbamate"),
    ("CNC(=S)N1CCC(CC1)NC1=C(SC#N)C(=O)N(C)C(=O)N1C", "thiocyanate"),
])
def test_an_acyclic_carbonic_group_outranks_the_ring_ketones(smiles, cls):
    assert _promoted(smiles) == cls


@pytest.mark.parametrize("smiles", [
    "CN1C(=CC(=O)N(C1=O)C)CNC(=O)N",                 # one substituent: 'methylurea (PIN)' against
    "COC1=NC(=O)NC(=N1)NC(=O)N",                     # 'N-carbamimidoylurea (PIN)', lead L-UREALOC
    "COP(=O)(OC)OCCNC(=O)NC1=CC(=O)N(C)C(=O)N1C",    # a phosphate ester (class 9) outranks a urea
    "OS(=O)(=O)OCCNC(=O)NC1=CC(=O)N(C)C(=O)N1C",     # a sulfate monoester
    "O=[N+]([O-])OCCNC(=O)NC1=CC(=O)N(C)C(=O)N1C",   # a nitrate ester
    "NC(=O)NN=CC1=CN(C)C(=O)N(C)C1=O",               # a semicarbazone: hydrazine-1-carboxamide
    "CN(N=O)C(=O)NC1=CC(=O)N(C)C(=O)N1C",            # a nitrogen bonded to N outside the urea
    "CN(C)C(=S)N1CCN(CC1)C1=CC(=O)N(C)C(=O)N1C",     # a ring-N thiourea (a ring carbothioamide)
    "S=C1NCCN1CCC1=CC(=O)N(C)C(=O)N1C",              # a ring thiourea is a heterocycle (class 16)
    "N#COCCN1C=CC(=O)N(C)C1=O",                      # a cyanate is not promoted (named as a prefix)
    "N#COCCNC(=O)NC1=CC(=O)N(C)C(=O)N1C",            # a cyanate ester (class 9) outranks a urea
    # a carbonyl or thiocarbonyl on a ring nitrogen beside an acyclic urea: the ring carbothioamide or carboxylate
    # ranks as an acid of class 7a, before the carbonic acids (7b)
    "S=C(NC)N1CCC(CC1)NC(=O)NC1=CC(=O)N(C)C(=O)N1C",
    "CCNC(=O)NCC1CCC(=O)C(C1)N1CCN(CC1)C(=S)NC",
    "COC(=O)N1CCC(CC1)NC(=O)NC1=CC(=O)N(C)C(=O)N1C",
    # the same on an aromatic ring nitrogen (no class pattern sees it: the check reads the structure)
    "CNC(=S)n1cnc(c1)CNC(=O)NC1=CC(=O)N(C)C(=O)N1C",
    "CNC(=S)n1ccc(c1)CNC(=O)NC1=CC(=O)N(C)C(=O)N1C",
    "CNC(=S)n1ccc2cc(CNC(=S)NC3=CC(=O)N(C)C(=O)N3C)ccc12",
    "CCNC(=O)NC1=CC(=O)N(C(=S)NC)C(=O)N1C",
    # a ring O-thiocarboxylate and a ring dithiocarboxylate ('piperidine-1-carbodithioic acid (PIN)')
    "COC(=S)N1CCC(CC1)NC(=O)NC1=CC(=O)N(C)C(=O)N1C",
    "CSC(=S)N1CCC(CC1)NC(=O)NC1=CC(=O)N(C)C(=O)N1C",
])
def test_no_promotion(smiles):
    mol = Chem.MolFromSmiles(smiles)
    assert carbonic_principal(mol, *principal_class(mol)) == principal_class(mol)


def test_the_attach_atom_of_an_amide_match_is_outside_the_ring():
    mol = Chem.MolFromSmiles("CC(=O)NC1=CC(=O)N(C)C(=O)N1C")
    ring = {a for r in mol.GetRingInfo().AtomRings() for a in r}
    core = set(ring)
    frag = ring | {a.GetIdx() for i in ring for a in mol.GetAtomWithIdx(i).GetNeighbors()
                   if a.GetSymbol() in ('O', 'C') and not a.IsInRing() and a.GetDegree() == 1}
    attach = next(i for i in ring if any(n.GetSymbol() == 'N' and not n.IsInRing()
                                         for n in mol.GetAtomWithIdx(i).GetNeighbors()))
    assert oxo_class_ok(mol, frag, core, attach) is True
    assert oxo_class_ok(mol, frag, core) is False      # without the attach atom the amide reads as in the ring


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [
    ("CCNC(=O)NC1=CC(=O)N(C)C(=O)N1C",
     "N-(1,3-dimethyl-2,6-dioxo-1,2,3,6-tetrahydropyrimidin-4-yl)-N'-ethylurea"),
    ("CC1=CC=CC=C1NC(=O)NC2=CC(=O)N(C(=O)N2C)C",
     "N-(1,3-dimethyl-2,6-dioxo-1,2,3,6-tetrahydropyrimidin-4-yl)-N'-(2-methylphenyl)urea"),
    ("CC1=C(C(=O)N(C(=O)N1C)C)NC(=O)N(CCCl)CCCl",
     "N,N-bis(2-chloroethyl)-N'-(1,3,6-trimethyl-2,4-dioxo-1,2,3,4-tetrahydropyrimidin-5-yl)urea"),
    ("CNC(=S)NC1=CC(=O)N(C)C(=O)N1C",
     "N-(1,3-dimethyl-2,6-dioxo-1,2,3,6-tetrahydropyrimidin-4-yl)-N'-methylthiourea"),
    ("CCNC(=S)NC1=CN(C)C(=O)N(C)C1=O",
     "N-(1,3-dimethyl-2,4-dioxo-1,2,3,4-tetrahydropyrimidin-5-yl)-N'-ethylthiourea"),
    ("CNC(=[Se])NC1=CC(=O)N(C)C(=O)N1C",
     "N-(1,3-dimethyl-2,6-dioxo-1,2,3,6-tetrahydropyrimidin-4-yl)-N'-methylselenourea"),
    ("CN1C=C(C(=O)N(C1=O)C)NC(=O)OCC2=CC=CC=C2",
     "benzyl (1,3-dimethyl-2,4-dioxo-1,2,3,4-tetrahydropyrimidin-5-yl)carbamate"),
    ("CN1C(=C(C(=O)N(C1=O)C)SC#N)N", "6-amino-1,3-dimethyl-2,4-dioxo-1,2,3,4-tetrahydropyrimidin-5-yl thiocyanate"),
    ("CN1C(=C(C(=O)N(C1=O)C)OS(=O)(=O)C)N",
     "6-amino-1,3-dimethyl-2,4-dioxo-1,2,3,4-tetrahydropyrimidin-5-yl methanesulfonate"),
    ("B(C1=CN(C(=O)N(C1=O)C)C)(O)O", "(1,3-dimethyl-2,4-dioxo-1,2,3,4-tetrahydropyrimidin-5-yl)boronic acid"),
    ("CN1C(=C(C(=O)N(C1=O)C)NC=O)N",
     "N-(6-amino-1,3-dimethyl-2,4-dioxo-1,2,3,4-tetrahydropyrimidin-5-yl)formamide"),
    ("CC(C)(C)C1=CC(=CC(=C1O)C(C)(C)C)C(=O)NC2=C(N(C(=O)N(C2=O)C)C)N",
     "N-(6-amino-1,3-dimethyl-2,4-dioxo-1,2,3,4-tetrahydropyrimidin-5-yl)-3,5-di-tert-butyl-4-hydroxybenzamide"),
    ("S=C(NC)N1CCC(CC1)OC(=O)NC1=CC(=O)N(C)C(=O)N1C",
     "1-(methylcarbamothioyl)piperidin-4-yl (1,3-dimethyl-2,6-dioxo-1,2,3,6-tetrahydropyrimidin-4-yl)carbamate"),
    ("O=C1CCCCC1NC(=O)NC1=CC(=S)N(C)C(=S)N1C",
     "N-[1,3-dimethyl-2,6-bis(sulfanylidene)-1,2,3,6-tetrahydropyrimidin-4-yl]-N'-(2-oxocyclohexyl)urea"),
])
def test_the_pin_is_built_at_both_tiers(smiles, name):
    from orthonym.cli import _tiered_namer
    for tier in ("pin", "best-effort"):
        row = _tiered_namer("pin", tier).name_tiered(smiles)
        assert (row.get("tier"), row.get("name")) == ("pin_verified", name), tier


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles", [
    "CN1C(=CC(=O)N(C1=O)C)CNC(=O)N",
    "COC1=NC(=O)NC(=N1)NC(=O)N",
    "COP(=O)(OC)OCCNC(=O)NC1=CC(=O)N(C)C(=O)N1C",
    "NC(=O)NN=CC1=CN(C)C(=O)N(C)C1=O",
    "CN(C)C(=S)N1CCN(CC1)C1=CC(=O)N(C)C(=O)N1C",
    "N#COCCN1C=CC(=O)N(C)C1=O",
    "S=C(NC)N1CCC(CC1)NC(=O)NC1=CC(=O)N(C)C(=O)N1C",
    "CCNC(=O)NCC1CCC(=O)C(C1)N1CCN(CC1)C(=S)NC",
    "COC(=O)N1CCC(CC1)NC(=O)NC1=CC(=O)N(C)C(=O)N1C",
    "CNC(=S)n1cnc(c1)CNC(=O)NC1=CC(=O)N(C)C(=O)N1C",
    "CNC(=S)n1ccc(c1)CNC(=O)NC1=CC(=O)N(C)C(=O)N1C",
    "CNC(=S)n1ccc2cc(CNC(=S)NC3=CC(=O)N(C)C(=O)N3C)ccc12",
    "CCNC(=O)NC1=CC(=O)N(C(=S)NC)C(=O)N1C",
    # the oxo check of the other arm (a thioxo or imino ring) reads the ring carbothioamide too
    "S=C(NC)N1CCC(=O)C(C1)NC(=O)NC1=CC(=S)N(C)C(=S)N1C",
    "S=C(NC)N1CCC(=O)C(C1)NC(=O)NC1CCC(=NC)CC1",
    # a ring acyl cyanide (class 10) and a ring carboximidamide (an amidine, class 11) outrank a urea
    "N#CC(=O)N1CCC(=O)C(C1)NC(=O)NC1=CC(=S)N(C)C(=S)N1C",
    "N#CC(=O)N1CCC(=O)C(C1)NC(=O)NC1CCC(=NC)CC1",
    "CNC(=N)N1CCC(=O)C(C1)NC(=O)NC1=CC(=S)N(C)C(=S)N1C",
    "NC(=N)N1CCC(=O)C(C1)NC(=O)NC1=CC(=S)N(C)C(=S)N1C",
    "CNC(=N)N1CCC(=O)C(C1)NC(=O)NC1CCC(=NC)CC1",
])
def test_the_pin_tier_still_abstains(smiles):
    from orthonym.cli import _tiered_namer
    assert _tiered_namer("pin", "pin").name_tiered(smiles).get("tier") == "abstain"


# A second instance of the promoted class in the fragment: the producer keeps the class it read and names the fragment as
# before, so a name built on one of two ureas or carbamates is not lost. Identical ureas on a symmetric link take the
# multiplicative name ("Preferred IUPAC multiplicative names", the Blue Book; locants N,N″ by
# (2)(i)): the general multiplicative detector builds it before the substitutive producers run.
@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [
    ("CCNC(=O)NCCCN1CCN(CC1)CCCNC(=O)NCC",
     "N,N''-[piperazine-1,4-diyldi(propane-3,1-diyl)]bis(N'-ethylurea)"),
    ("CC(C)(C)OC(=O)N[C@@H]1CCC[C@H]1NC(=O)OCC2=CC=CC=C2",
     "tert-butyl [(1R,2R)-2-{[(benzyloxy)carbonyl]amino}cyclopentyl]carbamate"),
    ("CCCCC(CC)COC(=O)NCC1(CC(CC(C1)(C)C)NC(=O)OCC(CC)CCCC)C",
     "2-ethylhexyl {[5-({[(2-ethylhexyl)oxy]carbonyl}amino)-1,3,3-trimethylcyclohexyl]methyl}carbamate"),
])
def test_a_second_carbonic_group_in_the_fragment_keeps_the_name(smiles, name):
    from orthonym.cli import _tiered_namer
    for tier in ("pin", "best-effort"):
        assert _tiered_namer("pin", tier).name_tiered(smiles).get("name") == name, tier


# The wider tiers keep their own ring producers: at best-effort the strict name of the imino ring would send the
# thiocarbamoyl branch to a writer that spells its C=S 'sulfanyl' (a name of another structure, which the read-back
# refuses), and the name would fall to a benzene or pyran parent below the PIN label
@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [
    ("CCCSC1(C=CC(=N)C(=C1CC2=CC=CC=C2)NC(=S)NC(=O)OC)C",
     "methyl ({[2-benzyl-6-imino-3-methyl-3-(propylsulfanyl)cyclohexa-1,4-dien-1-yl]amino}(sulfanylidene)methyl)"
     "carbamate"),
    ("CCC/C(=C/C=C(\\C)/C(=O)C1=C(C=C(OC1=O)[C@H](C)CC/C=C/NC(=O)OC)O)/C",
     "methyl [(1E,5R)-5-{3-[(2E,4E)-2,5-dimethylocta-2,4-dienoyl]-4-hydroxy-2-oxo-2H-pyran-6-yl}hex-1-en-1-yl]"
     "carbamate"),
])
def test_best_effort_keeps_its_name(smiles, name):
    from orthonym.cli import _tiered_namer
    row = _tiered_namer("pin", "best-effort").name_tiered(smiles)
    assert (row.get("tier"), row.get("name")) == ("pin_unverified", name)


def _branch(mol, root, other):
    """The ring side of the molecule cut at the bond root-other."""
    em = Chem.RWMol(mol)
    em.RemoveBond(root, other)
    return next(f for f in Chem.GetMolFrags(em) if root in f)


def test_a_branch_with_a_carbonic_group_is_declined_after_the_promotion():
    # the ring ketones make the table read 'ketone'; promoted to urea, the uracil branch still holds a urea instance
    # (on its N3 chain), so it is no prefix here
    from orthonym.assembly.strict_ring_prefix import strict_ring_substituent_name
    mol = Chem.MolFromSmiles("CNC(=O)NC1=CC(=O)N(C)C(=O)N1CCNC(=O)NC")
    assert strict_ring_substituent_name(mol, _branch(mol, 5, 4), 5) is None


def test_a_class_the_branch_does_not_hold_is_not_promoted():
    # the table reads a primary amine outside the branch: the promotion is not asked, and the branch is named as the
    # table's reading names it (which of the two ureas is the parent is not decided here, lead L-MULTUREA)
    from orthonym.assembly.strict_ring_prefix import strict_ring_substituent_name
    mol = Chem.MolFromSmiles("NCCNC(=O)NCCc1ccc(CCNC(=O)NCC)cc1")
    assert strict_ring_substituent_name(mol, _branch(mol, 9, 8), 9) == "4-{2-[(ethylcarbamoyl)amino]ethyl}phenyl"


def test_the_wider_tiers_keep_the_class_the_table_reads():
    from orthonym.metrics.provenance import best_effort_ctx
    mol = Chem.MolFromSmiles("CCNC(=O)NC1=CC(=O)N(C)C(=O)N1C")
    pg, matches = principal_class(mol)
    token = best_effort_ctx.set(True)
    try:
        assert carbonic_principal(mol, pg, matches) == (pg, matches)
    finally:
        best_effort_ctx.reset(token)
    assert carbonic_principal(mol, pg, matches)[0] == "urea"


def test_the_wider_tiers_keep_the_attach_atom_inside_the_ring():
    from orthonym.assembly.strict_ring_prefix import strict_ring_substituent_name
    from orthonym.metrics.provenance import best_effort_ctx
    mol = Chem.MolFromSmiles("B(C1=CN(C(=O)N(C1=O)C)C)(O)O")
    frag = _branch(mol, 1, 0)
    token = best_effort_ctx.set(True)
    try:
        assert strict_ring_substituent_name(mol, frag, 1) is None
    finally:
        best_effort_ctx.reset(token)
    assert strict_ring_substituent_name(mol, frag, 1) == "1,3-dimethyl-2,4-dioxo-1,2,3,4-tetrahydropyrimidin-5-yl"
