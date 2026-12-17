"""The numbering of a decorated ring prefix when the free valence leaves the ring two ways round.

NUMBERING (the Blue Book) decides it in this order: (f) "detachable alphabetized prefixes,
all considered together in a series of increasing numerical order", then (g) "lowest locants
for the substituent cited first as a prefix in the name" (``1-methyl-4-nitronaphthalene (PIN)
(not 4-methyl-1-nitronaphthalene)``), then (j) the CIP descriptors Z, R before E, S.

``substituent_enumerator._recursive_fragment_substituent_name`` numbered the ring by (f) and left the
rest to the first of the tied numberings it met, which is the order of the atoms of the input: the
mesylate of a cyclohexane-pentol came out as '2,3-dihydroxy-4,5,6-tris[(methanesulfonyl)oxy]' for
one spelling and '5,6-dihydroxy-2,3,4-tris[...]' for another ('hydroxy' is cited before
'(methanesulfonyl)oxy', so it takes the lower locants). ``assembly.ring_prefix_numbering`` applies
(g) then (j) to the numberings that tie on everything before them.
"""
import pytest
from rdkit import Chem

from tests.support.rt_assert import name_best_effort, name_is_rt_exact

pytestmark = [pytest.mark.unit, pytest.mark.opsin_gate]

#: (what, SMILES, the name the criteria give)
CASES = [
    ("hydroxy cited before (methanesulfonyl)oxy: the pentol mesylate",
     "CS(=O)(=O)OC1C(C(C(C(C1OS(=O)(=O)C)OS(=O)(=O)C)OS(=O)(=O)C)O)O",
     "2,3-dihydroxy-4,5,6-tris[(methanesulfonyl)oxy]cyclohexyl methanesulfonate"),
    ("three hydroxy and two (methanesulfonyl)oxy, 'hydroxy' lower",
     "CS(=O)(=O)OC1C(O)C(O)C(O)C(OS(C)(=O)=O)C1OS(C)(=O)=O",
     "2,3,4-trihydroxy-5,6-bis[(methanesulfonyl)oxy]cyclohexyl methanesulfonate"),
    ("chloro cited before methyl, both next to the free valence",
     "CS(=O)(=O)OC1C(Cl)CCCC1C",
     "2-chloro-6-methylcyclohexyl methanesulfonate"),
    ("oxo cited after chloro and methyl",
     "CS(=O)(=O)OC1C(Cl)C(=O)CCC1C",
     "2-chloro-6-methyl-3-oxocyclohexyl methanesulfonate"),
    # (under ``### CRITERIA RELATED ONLY TO CONFIGURATION``): the groups tie on
    # and 'R' precedes 'S' in the citation, so the R group takes locant 1 and is cited first
    # (``1-[(1R)-1-bromoethyl]-1-[(1S)-1-bromoethyl]cyclopentane (PIN)``)
    ("R cited before S: the two N-(1-chloroethyl) groups of an imidazolidine",
     "OCC1N([C@H](C)Cl)CCN1[C@@H](C)Cl",
     "{1-[(1R)-1-chloroethyl]-3-[(1S)-1-chloroethyl]imidazolidin-2-yl}methanol"),
]


def _spellings(smiles, n=6):
    mol = Chem.MolFromSmiles(smiles)
    out = list(dict.fromkeys([smiles, Chem.MolToSmiles(mol),
                              *Chem.MolToRandomSmilesVect(mol, n, randomSeed=5)]))
    assert len(out) >= 3
    return out


@pytest.mark.parametrize("what, smiles, name", CASES, ids=[c[0] for c in CASES])
def test_the_prefix_cited_first_takes_the_lowest_locants_in_every_spelling(what, smiles, name):
    """(): one name for every spelling, and it reads back to the input."""
    got = {s: name_best_effort(s).get("name") for s in _spellings(smiles)}
    assert set(got.values()) == {name}, got
    assert name_is_rt_exact(name, smiles)


def test_j_key_prefers_the_descriptor_r_at_the_lower_locant():
    """(): "the lower locant is assigned to CIP stereodescriptors Z, R, M, and r
    (pseudoasymmetry) that are preferred to E, S, P, and s"."""
    from orthonym.assembly.ring_prefix_numbering import j_key
    from rdkit.Chem import rdCIPLabeler
    mol = Chem.MolFromSmiles("C[C@H]1CCC[C@@H](C)C1")
    rdCIPLabeler.AssignCIPLabels(mol)
    centres = {a.GetIdx(): a.GetProp("_CIPCode") for a in mol.GetAtoms() if a.HasProp("_CIPCode")}
    assert sorted(centres.values()) == ["R", "S"], centres
    r_atom = next(i for i, c in centres.items() if c == "R")
    s_atom = next(i for i, c in centres.items() if c == "S")
    core = [a.GetIdx() for a in mol.GetAtoms() if a.IsInRing()]
    low_r = {**{a: 9 for a in core}, r_atom: 1, s_atom: 3}
    low_s = {**{a: 9 for a in core}, s_atom: 1, r_atom: 3}
    assert j_key(mol, core, low_r) < j_key(mol, core, low_s)
    assert j_key(mol, core, low_r) == ((1,), (3,))


def test_a_numbering_that_the_automorphisms_do_not_tie_is_not_offered():
    """The numberings offered to (g) are ``pos`` composed with automorphisms of the core that keep
    each atom's element, hydrogen count and exocyclic double bonds: a ring that carries one chlorine
    and one methyl has two (the two ways round from C-1), and the winner is the one that numbers the
    chlorine ('chloro' is cited before 'methyl') lower."""
    from orthonym.assembly.ring_prefix_numbering import g_winners, tied_numberings
    mol = Chem.MolFromSmiles("C1C(Cl)CCCC1C")      # a0 free valence; Cl on a2, CH3 (a7) on a6
    core = [a.GetIdx() for a in mol.GetAtoms() if a.IsInRing()]
    order = [0]
    while len(order) < len(core):
        order.append(next(n.GetIdx() for n in mol.GetAtomWithIdx(order[-1]).GetNeighbors()
                          if n.IsInRing() and n.GetIdx() not in order))
    pos = {a: i + 1 for i, a in enumerate(order)}
    cl = next(a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == "Cl")
    cl_carrier = mol.GetAtomWithIdx(cl).GetNeighbors()[0].GetIdx()
    me_carrier = next(n.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == "C" and not a.IsInRing()
                      for n in a.GetNeighbors())
    named = [(cl_carrier, "chloro"), (me_carrier, "methyl")]
    assert len(tied_numberings(mol, core, 0, pos, [cl_carrier, me_carrier])) == 2
    (winner,) = g_winners(mol, core, 0, pos, named)
    assert winner[cl_carrier] < winner[me_carrier]
    # and whichever way round the numbering was found, the same one wins
    flipped = {a: (len(core) + 2 - p if p > 1 else 1) for a, p in pos.items()}
    (winner2,) = g_winners(mol, core, 0, flipped, named)
    assert winner2 == winner


@pytest.mark.parametrize("smiles, letters", [
    # indane, free valence at C-1 (next to 7a): the two fusion centres are 3a and 7a
    ("OC[C@H]1CC[C@H]2CCCC[C@@H]12", {"3a", "7a"}),
    # decalin, free valence at C-1: the fusion centres are 4a and 8a
    ("OC[C@H]1CCC[C@H]2CCCC[C@@H]12", {"4a", "8a"}),
])
def test_the_stereogenic_fusion_atoms_of_a_fused_core_take_their_lettered_locants(smiles, letters):
    """ "Numbering of peripheral skeletal atoms" (the Blue Book): "Each fusion carbon atom is given
    the same number as the immediately preceding nonfusion skeletal atom, modified by a Roman letter 'a', 'b', 'c',
    'd', etc."; cites each stereogenic unit. The numbering of a fused core holds the numbered
    atoms only, so the descriptors of the ring-fusion centres were left out of the prefix."""
    from orthonym.assembly.ring_prefix_numbering import with_fusion_locants
    from orthonym.perception.stereo import assign_stereochemistry
    from orthonym.rules.ring_substituents import polycyclic_core_numbering
    mol = Chem.MolFromSmiles(smiles)
    assign_stereochemistry(mol)
    core = tuple(a.GetIdx() for a in mol.GetAtoms() if a.IsInRing())
    attach = next(a.GetIdx() for a in mol.GetAtoms() if a.IsInRing() and a.HasProp("_CIPCode")
                  and any(not n.IsInRing() for n in a.GetNeighbors()))
    pos, _tail = polycyclic_core_numbering(mol, core, attach, [], allow_mancude=True)
    cited = with_fusion_locants(mol, core, attach, [], pos)
    assert {loc for a, loc in cited.items() if a not in pos} == letters
    assert all(cited[a] == loc for a, loc in pos.items())      # the numbered atoms keep theirs
    assert with_fusion_locants(mol, core, attach, [], cited) is cited   # nothing is missing a second time


# An 'oxo' and another prefix on the two CH2 positions of '1,3-dihydro-2H-isoindol-2-yl' tie on every criterion up
# to (f) ((e) gives the hydro prefixes 1,3 either way round), so (g) decides: '(1-methyl-1H-indol-3-yl)' is cited
# before 'oxo' and takes the locant 1. The tie search kept the hydrogen count of the ring carbon, so the carbon of the
# '=O' (no hydrogen) could not change places with the CH of the indolyl, and 'oxo' kept the locant 1 under a PIN
# label (PubChem 3630238).
_ISOINDOLONE = "CC1=C(C=C(C=C1)NC(=O)C(C)N2C(C3=CC=CC=C3C2=O)C4=CN(C5=CC=CC=C54)C)Cl"


def test_oxo_and_a_prefix_on_the_two_hydro_positions_follow_g():
    from orthonym import Orthonym
    row = Orthonym().name_tiered(_ISOINDOLONE)
    expected = ("N-(3-chloro-4-methylphenyl)-2-[1-(1-methyl-1H-indol-3-yl)-3-oxo-1,3-dihydro-2H-isoindol-2-yl]"
                "propanamide")
    assert (row["name"], row["tier"]) == (expected, "pin_verified"), row
    assert name_is_rt_exact(expected, _ISOINDOLONE)


def test_the_core_automorphism_keeps_an_aromatic_nh_apart():
    # the indicated hydrogen of the drawn tautomer: an aromatic [nH] and an aromatic n are never swapped
    from orthonym.assembly.ring_prefix_numbering import core_automorphisms
    mol = Chem.MolFromSmiles("Cc1nc2ccccc2[nH]1")
    core = [a.GetIdx() for a in mol.GetAtoms() if a.IsInRing()]
    nh = next(a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == "N" and a.GetTotalNumHs())
    n = next(a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == "N" and not a.GetTotalNumHs())
    attach = next(a.GetIdx() for a in mol.GetAtoms() if a.IsInRing() and a.GetSymbol() == "C"
                  and any(nb.GetSymbol() == "C" and not nb.IsInRing() for nb in a.GetNeighbors()))
    assert all(aut[nh] == nh and aut[n] == n for aut in core_automorphisms(mol, core, attach))


def test_a_tie_keeps_the_prefix_locants_with_their_multiplicity():
    # the gem-dimethyl carbon (two prefixes) and the CH of the aryloxy (one) are both CH2 positions of the parent ring;
    # the reflection that swaps them maps the carriers onto themselves but gives '2,3,5,6,6' against '2,2,3,5,6' for
    # the prefixes together, so it is no tie under (f) and the oxan-4-yl keeps its numbering
    from orthonym import Orthonym
    smiles = "COc1cc(C(=O)Nc2c(O)c3ccc(OC4OC(C)(C)C(OC)C(OC(=O)c5ccc(C)[nH]5)C4O)cc3oc2=O)ccc1O"
    # CHANGED ASSERTED VALUE (2026-12-17, lane sugar): a carbohydrate derivative carries no PIN label (
    # INTRODUCTION; internal notes independent check:
    # no sugar ring with a hydroxy group and no alditol/aldonic chain of four or more carbons among the book's PIN
    # examples; mutation: the old value holds without rules/carbohydrate_class in the namer)
    from tests.support.default_tier import declined_pin_row
    row = declined_pin_row(smiles)          # a noviose glycoside
    assert row["tier"] == "systematic_verified", row
    assert "-3-methoxy-2,2-dimethyloxan-4-yl 5-methyl-1H-pyrrole-2-carboxylate" in row["name"], row
