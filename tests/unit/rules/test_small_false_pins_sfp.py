"""Small false-PIN classes left by the stereo-locant work: one rule per block.

- A parent compound whose substitutable hydrogens all sit on one atom cites no locant ('cyanoacetyl chloride (PIN)',
  the Blue Book), and a stereodescriptor adds no locant (user decision 2026-12-07; descriptors take one "when
  such locants are present"): '(R)-amino(phenyl)acetyl chloride'.
- A symmetric parent with one substitution omits its locant; a stereo-free ylidene is one substitution
  ('[(2E)-3-(3-nitrophenyl)prop-2-en-1-ylidene]propanedinitrile'). The E/Z of the ylidene bond itself keeps its
  locant ("Chain locants are used when double bonds are 'exo' to the chain").
- A nitrile of carbonic acid is named by functional class ('carbonohydrazonoyl dicyanide (PIN) (not
  2-hydrazonopropanedinitrile)'): its 'propanedinitrile' name is no PIN.
- A ring of one kind of position cites no free-valence locant ('oxiranylmethoxy'), thiirane like oxirane
  ('thiiranyl'), and a descriptor relating to a substituent stands at the front of its own prefix:
  '[(S)-oxiranyl]methyl acetate', as '{[(3S)-1-phosphabicyclo[2.2.2]octan-3-yl]methyl}'.
"""
import pytest
from rdkit import Chem

from orthonym.cli import _tiered_namer

pytestmark = pytest.mark.unit

PINS = {
    # one centre on the only substitutable atom: bare
    "N[C@@H](C(=O)Cl)c1ccccc1": "(R)-amino(phenyl)acetyl chloride",
    "F[C@H](Cl)C(=O)C#N": "(R)-chloro(fluoro)acetyl cyanide",
    "N[C@@H](C(=O)Cl)c1ccc([C@@H](C)O)cc1": "(R)-amino{4-[(1R)-1-hydroxyethyl]phenyl}acetyl chloride",
    "N[C@@H](C(=O)S)c1ccccc1": "(R)-amino(phenyl)ethanethioic S-acid",
    "F[C@H](Cl)C(=O)S": "(R)-chloro(fluoro)ethanethioic S-acid",
    "N[C@@H](C(=O)OO)c1ccccc1": "(R)-amino(phenyl)ethaneperoxoic acid",
    "F[C@H](Cl)C(=O)OO": "(R)-chloro(fluoro)ethaneperoxoic acid",
    # an E/Z unit inside a substituent stays in its prefix and leaves the licence free
    "N[C@@H](C(=O)OO)c1ccc(/C=C/C)cc1": "(R)-amino{4-[(1E)-prop-1-en-1-yl]phenyl}ethaneperoxoic acid",
    "NC(C(=O)S)c1ccc(/C=C/C)cc1": "amino{4-[(1E)-prop-1-en-1-yl]phenyl}ethanethioic S-acid",
    # ... and where the chain has two kinds of position, or an amide N-H, every locant stays
    "N[C@@H](C(=O)Cl)C": "(2R)-2-aminopropanoyl chloride",
    "N[C@@H](C(=O)N)c1ccccc1": "(2R)-2-amino-2-phenylacetamide",
    "C[C@@H](O)C(=O)O": "(2R)-2-hydroxypropanoic acid",
    # a stereo-free ylidene on a symmetric parent: no locant
    "N#CC(C#N)=C/C=C/c1cccc([N+](=O)[O-])c1": "[(2E)-3-(3-nitrophenyl)prop-2-en-1-ylidene]propanedinitrile",
    "CCN(CC)/C=C/C=C(C#N)C#N": "[(2E)-3-(diethylamino)prop-2-en-1-ylidene]propanedinitrile",
    "COc1ccc(/C=C/C=C(C(=O)O)C(=O)O)cc1": "[(2E)-3-(4-methoxyphenyl)prop-2-en-1-ylidene]propanedioic acid",
    "OC(=O)CC(=Cc1ccccc1)C(=O)O": "benzylidenebutanedioic acid",
    # ... the ylidene's own E/Z keeps the locant, and the diamide's N-H keeps it too
    "OC(=O)C/C(=C\\c1ccccc1)C(=O)O": "(2E)-2-benzylidenebutanedioic acid",
    "NC(=O)C(=Cc1ccccc1)C(N)=O": "2-benzylidenepropanediamide",
    "N#CC(C#N)=Cc1ccccc1": "benzylidenepropanedinitrile",
    "N#CC(=O)C#N": "carbonyl dicyanide",
    # a diazo group is named by its prefix, whatever the drawing
    "N#CC(C#N)=[N+]=[N-]": "diazopropanedinitrile",
    "N#C[C-](C#N)[N+]#N": "diazopropanedinitrile",
    # a ring of one kind of position: no free-valence locant, and its descriptor inside its own prefix
    "C1[C@H](O1)COC(=O)c1ccc([N+](=O)[O-])cc1": "[(S)-oxiranyl]methyl 4-nitrobenzoate",
    "CC(=O)OC[C@@H]1CO1": "[(S)-oxiranyl]methyl acetate",
    "C1[C@H](O1)COS(C)(=O)=O": "[(S)-oxiranyl]methyl methanesulfonate",
    "OC[C@@H]1CO1": "[(R)-oxiranyl]methanol",
    "O=C(OCC[C@@H]1CO1)c1ccccc1": "2-[(R)-oxiranyl]ethyl benzoate",
    "N#CC[C@@H]1CO1": "[(R)-oxiranyl]acetonitrile",
    "C1C(S1)COC(=O)c1ccccc1": "thiiranylmethyl benzoate",
    "C1[C@H](S1)COC(=O)c1ccccc1": "[(R)-thiiranyl]methyl benzoate",
    "N#CCC1CS1": "thiiranylacetonitrile",
    "N#CC[C@@H]1CS1": "[(R)-thiiranyl]acetonitrile",
    "c1ccc(cc1)C1CS1": "phenylthiirane",
    # an isotopically modified ring cites all its locants
    "[13CH2]1SC1COC(C)=O": "[(3-13C)thiiran-2-yl]methyl acetate",
    # ... rings of two kinds of position keep the locant and its descriptor
    "CC(=O)OC[C@@H]1CCO1": "[(2S)-oxetan-2-yl]methyl acetate",
    "O=C(O)C[C@@H]1CC=CCC1": "[(1S)-cyclohex-3-en-1-yl]acetic acid",
    "N#Cc1cccc([C@@H]2CO2)c1": "3-[(R)-oxiranyl]benzonitrile",
}

NOT_PIN = {
    # the nitrile of carbonohydrazonic or carbonimidic acid, written as a propanedinitrile
    "N#CC(C#N)=NNc1cccc(Cl)c1": "[(3-chlorophenyl)hydrazinylidene]propanedinitrile",
    "N#CC(C#N)=NO": "(hydroxyimino)propanedinitrile",
}


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", PINS.items())
def test_the_pin(opsin_gate, smiles, name):
    row = _tiered_namer("pin", "pin").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (name, "pin_verified")


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", NOT_PIN.items())
def test_a_carbonic_acid_dinitrile_has_no_pin_label(opsin_gate, smiles, name):
    assert _tiered_namer("pin", "pin").name_tiered(smiles)["tier"] == "abstain"
    row = _tiered_namer("pin", "best-effort").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (name, "systematic_verified")


@pytest.mark.parametrize("smiles, name, fails", [
    ("N#CC(C#N)=NNc1ccccc1", "(phenylhydrazinylidene)propanedinitrile", True),
    ("N#CC(C#N)=N", "iminopropanedinitrile", True),
    ("N#CC(=O)C#N", "oxopropanedinitrile", True),
    ("N#CC(C#N)=Cc1ccccc1", "benzylidenepropanedinitrile", False),
    ("N#CC(=O)C#N", "carbonyl dicyanide", False),
])
def test_the_carbonic_dinitrile_check(smiles, name, fails):
    from orthonym.validation.spelling.checks_carbonic_dinitrile import carbonic_dinitrile_check
    assert (carbonic_dinitrile_check(Chem.MolFromSmiles(smiles), name) is not None) is fails


@pytest.mark.parametrize("smiles, chain, groups, ok, expected", [
    ("N[C@@H](C(=O)Cl)c1ccccc1", (1, 2), (3, 4), False, False),
    ("N[C@@H](C(=O)Cl)c1ccccc1", (1, 2), (3, 4), True, True),
    ("NC(C(=O)Cl)c1ccccc1", (1, 2), (3, 4), False, True),
    # the centre is not the atom that holds the hydrogens: two holders, no licence
    ("C[C@@H](N)C(=O)Cl", (0, 1, 3), (4, 5), True, False),
])
def test_the_lone_centre_licence(smiles, chain, groups, ok, expected):
    from orthonym.assembly.locant_omission import l6_chain_parent_one_substitutable_atom
    mol = Chem.MolFromSmiles(smiles)
    assert l6_chain_parent_one_substitutable_atom(mol, chain, groups, lone_centre_ok=ok) is expected


@pytest.mark.opsin_gate
def test_the_order_of_naming_does_not_change_a_name(opsin_gate):
    nm = _tiered_namer("pin", "pin")
    first = [nm.name_tiered(s)["name"] for s in ("N[C@@H](C(=O)Cl)c1ccccc1", "N[C@@H](C(=O)S)c1ccccc1")]
    second = [nm.name_tiered(s)["name"] for s in ("N[C@@H](C(=O)S)c1ccccc1", "N[C@@H](C(=O)Cl)c1ccccc1")]
    assert first == second[::-1]


def test_two_prefixes_never_take_the_symmetric_parent_licence():
    """'COC=C(C#N)C#N' reaches the licence with the prefix list ['2-methoxy', '2-(methoxymethylidene)'] (one
    substituent matched twice); the one-prefix guard keeps the licence off, so no group is dropped."""
    from orthonym.rules.polyfunctional import _l3_apply
    prefixes = ["2-methoxy", "2-(methoxymethylidene)"]
    unlocanted = {"2-methoxy": ("methoxy", 2), "2-(methoxymethylidene)": ("(methoxymethylidene)", 2)}
    applied, out, _ = _l3_apply(Chem.MolFromSmiles("COC=C(C#N)C#N"), {3, 4, 5, 6, 7}, True, None, prefixes, unlocanted,
                                True)
    assert (applied, out) == (False, prefixes)


@pytest.mark.parametrize("smiles, expected", [
    ("CC1CS1", "thiiranyl"),
    ("CC1C[Se]1", "seleniranyl"),
    # the alphanumerical order would read 'dioxiranyl' as 'di' + 'oxiranyl': the caller keeps its form
    ("CC1OO1", None),
    ("CC1SS1", None),
    ("CC1CN1", None),       # N-H: two kinds of position
    ("CC1CCO1", None),
])
def test_the_unlocanted_ring_yl(smiles, expected):
    from orthonym.rules.ring_position_kinds import unlocanted_ring_yl
    mol = Chem.MolFromSmiles(smiles)
    ring = [a.GetIdx() for a in mol.GetAtoms() if a.IsInRing()]
    assert unlocanted_ring_yl(mol, ring, 1) == expected
