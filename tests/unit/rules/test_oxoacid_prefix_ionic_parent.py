"""A P acid group cited as a prefix on an ionic parent keeps the PIN label (rules/oxoacid_group_prefix.py).

The prefix producer records a P group that keeps an acid OH as 'not the preferred spelling' because whether the group
may be cited as a prefix depends on the parent's principal group, which it does not see ("If a B, N, P, As, or Sb
containing group is attached by an oxygen ... to a compound that also contains another substituent having priority over
[it] for citation as principal group, then [it] is named by a compound or complex prefix", the Blue Book). A
molecule whose rest holds an ionic centre outranks every acid in the seniority of classes (radicals, anions,
zwitterions and cations come before acids, the Blue Book), so the record does not apply there. Not such a
centre: the charge pair of a neutral nitro, azido, diazo or isocyano group; a counter-ion in another component; a
radical electron (a free-valence marker of the substituent builders). An anion
inside the group's own fragment is the senior centre of a zwitterion (the Blue Book): the record stays.
Before this, the same glycerophosphocholine name was pin_verified at the PIN tier and systematic_verified at
best-effort.
"""
import pytest
from rdkit import Chem

from orthonym.rules.oxoacid_group_prefix import _Ctx, _parent_outranks_acids

pytestmark = pytest.mark.unit


def _substituent_ctx(smiles):
    """The context the callers pass: the whole substituent holding the P group, cut at the bond between the parent atom
    (atom map 1) and the group's attachment atom."""
    mol = Chem.MolFromSmiles(smiles)
    parent = next(a for a in mol.GetAtoms() if a.GetAtomMapNum() == 1)
    p = next(a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == "P")
    attach = next(nb.GetIdx() for nb in parent.GetNeighbors() if nb.GetSymbol() == "O")
    frag, stack = set(), [p]
    while stack:
        x = stack.pop()
        if x in frag:
            continue
        frag.add(x)
        stack.extend(nb.GetIdx() for nb in mol.GetAtomWithIdx(x).GetNeighbors()
                     if not (x == attach and nb.GetIdx() == parent.GetIdx()))
    for a in mol.GetAtoms():
        a.SetAtomMapNum(0)
    return _Ctx(mol, frag, None)


@pytest.mark.parametrize("smiles, outranks", [
    ("C[N+](C)(C)C[CH2:1]OP(=O)(O)OCC", True),                     # a cation parent
    ("C[N+](C)([O-])C[CH2:1]OP(=O)(O)OCC", True),                  # an amine oxide (a zwitterion class)
    ("CC[CH2:1]OP(=O)(O)OCC", False),                              # neutral: the record stands
    ("CC[CH2:1]OP(=O)(O)OCC.[Na+]", False),                        # a counter-ion in another component
    ("[O-][N+](=O)CC[CH2:1]OP(=O)(O)OCC", False),                  # nitro: a neutral group
    ("[N-]=[N+]=NCC[CH2:1]OP(=O)(O)OCC", False),                   # azido: a neutral group
    ("C[N+](C)(C)C[CH2:1]OP(=O)([O-])OCC", False),                 # the anion is the group's own O-
    ("C[N+](C)(C)C[CH2:1]OP(=O)(O)OCC(=O)[O-]", False),            # the anion sits in the group's R part
    ("C[C:1]OP(=O)(O)OCC", False),                                 # a radical marks the free valence: not read
])
def test_the_rest_of_the_molecule_outranks_acids(smiles, outranks):
    assert _parent_outranks_acids(_substituent_ctx(smiles)) is outranks


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, expected", [
    ("CCCCCCCC(=O)OC[C@H](COP(=O)(O)OCC[N+](C)(C)C)O",
     "2-({hydroxy[(2R)-2-hydroxy-3-(octanoyloxy)propoxy]phosphoryl}oxy)-N,N,N-trimethylethan-1-aminium"),
    ("CCCCCCCCCCCCCCCCC(COP(=O)(O)OCC[N+](C)(C)C)O",
     "2-({hydroxy[(2-hydroxyoctadecyl)oxy]phosphoryl}oxy)-N,N,N-trimethylethan-1-aminium"),
])
def test_the_best_effort_label_agrees_with_the_pin_tier(smiles, expected):
    from orthonym.cli import _tiered_namer
    for tier in ("pin", "best-effort"):
        row = _tiered_namer("pin", tier).name_tiered(smiles)
        assert (row["name"], row["tier"]) == (expected, "pin_verified"), (tier, row)
