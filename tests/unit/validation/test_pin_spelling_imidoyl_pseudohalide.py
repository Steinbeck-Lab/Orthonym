"""An imidoyl, hydrazonoyl or thioyl halide or pseudohalide named in a lower class carries no PIN label.

Acid halides and pseudohalides (class 10) are senior to amides and nitriles, and the acids they come from include the
imidic and hydrazonic acids (the Blue Book): 'cyclohexanecarboximidoyl chloride (PIN)',
'carbonimidoyl dicyanide (PIN) (not 2-iminopropanedinitrile)'. A name that writes such a group as a nitrile,
an amide or a prefix ('2-iminopropanenitrile') is valid and no PIN: it ships one tier lower.
"""
import pytest
from rdkit import Chem

from orthonym.cli import _tiered_namer
from orthonym.validation import pin_spelling
from orthonym.validation.spelling.checks_imidoyl_pseudohalide import imidoyl_pseudohalide_class_check as check

pytestmark = pytest.mark.unit

# one row per group (=X arm) and per pseudohalide (Y arm); the names are the ones the engine wrote with a PIN label
FIRES = [
    ("CC(=N)C#N", "2-iminopropanenitrile"),                                  # imidoyl cyanide
    ("N#CC(=NO)c1ccccc1", "(hydroxyimino)(phenyl)acetonitrile"),             # N-oxy imidoyl cyanide
    ("N#CC(=NO)C(N)=O", "2-cyano-2-(hydroxyimino)acetamide"),               # ... named as an amide
    ("N#CC(=NNc1ccccc1)c1ccccc1", "phenyl(phenylhydrazinylidene)acetonitrile"),  # hydrazonoyl cyanide
    ("CC(Cl)=NNc1ccccc1", "1-chloro-1-(phenylhydrazinylidene)ethane"),       # hydrazonoyl halide, no suffix
    ("CC(=S)C#N", "2-sulfanylidenepropanenitrile"),                          # thioyl cyanide
    ("CC(=[Se])Cl", "1-chloroethane-1-selone"),                              # selenoyl halide
    ("CC(=NC)Br", "1-bromo-N-methylethan-1-imine"),                          # imidoyl bromide
    ("CC(=NO)N=[N+]=[N-]", "1-azido-1-(hydroxyimino)ethane"),                # azide
    ("CC(=NO)[N+]#[C-]", "1-(hydroxyimino)-1-isocyanoethane"),               # isocyanide
    ("CC(=NO)N=C=O", "1-(hydroxyimino)-1-isocyanatoethane"),                 # isocyanate
    ("CC(=NO)N=C=S", "1-(hydroxyimino)-1-isothiocyanatoethane"),             # isothiocyanate
    ("N#CC(=NO)C=O", "2-(hydroxyimino)-3-oxopropanenitrile"),                # H on the far side is carbon too
    ("N#CC=NO", "(hydroxyimino)acetonitrile"),                               # R = H
    ("N#CC(=N)C#N", "2-iminopropanedinitrile"),                              # the book's 'not' name
    ("CC(=NO)C#N", "2-(hydroxyimino)propane(2H3)nitrile"),                   # a label mark does not hide the suffix
    ("O=[N+]([O-])c1ccc(C(=NO)C#N)cc1", "(hydroxyimino)(4-nitrophenyl)acetonitrile"),  # a nitro group is neutral
    ("N#CC(=NO)CC(=O)NN", "3-cyano-3-(hydroxyimino)propanehydrazide"),       # 'hydrazide' is no class word 'azide'
    ("C(=N)F", "1-fluoromethanimine"),                                       # R = H, a halide
    ("C(=S)F", "fluoromethanethial"),
    # contested arms go below the PIN: an ester of the oxime, an O-alkyl oxime in a skeletal replacement chain
    ("Cc1ccc(S(=O)(=O)ON=C(C#N)c2ccccc2)cc1", "{[(4-methylbenzene-1-sulfonyl)oxy]imino}(phenyl)acetonitrile"),
    ("CC(=NOC(C)=O)C#N", "2-[(acetyloxy)imino]propanenitrile"),
    ("CC(=NOC(=O)c1ccccc1)C#N", "2-[(benzoyloxy)imino]propanenitrile"),
    ("N#CC(=NOCCOCCOCCOC)C", "3-methyl-5,8,11,14-tetraoxa-4-azapentadec-3-ene-2-carbonitrile"),
]

SILENT = [
    # the class word is cited
    ("C1CCCCC1C(Cl)=N", "cyclohexanecarboximidoyl chloride"),
    ("C1CCCCC1C(Cl)=S", "cyclohexanecarbothioyl chloride"),
    ("N#CC(=N)C#N", "carbonimidoyl dicyanide"),
    ("N#CC(=NN)C#N", "carbonohydrazonoyl dicyanide"),
    ("CC(=NO)C#N", "N-hydroxyethanimidoyl cyanide"),
    ("CC(=NO)N=C=S", "N-hydroxyethanimidoyl isothiocyanate"),
    # an acyl cyanide (=O) belongs to the acid-cyanide checks, not here
    ("CC(=O)C#N", "2-oxopropanenitrile"),
    # a carbonic acid derivative: the acyl carbon carries a heteroatom R
    ("CN=C(F)N=[N+]=[N-]", "1-azido-1-fluoro-N-methylmethanimine"),
    ("NC(=N)C#N", "carbamimidoyl cyanide wrong"),
    # a senior class beside the group
    ("CCOC(=O)C(C#N)=NNc1ccccc1", "cyano(phenylhydrazinylidene)acetic ethyl ester nitrile"),
    ("OC(=O)C(C#N)=NO", "2-cyano-2-(hydroxyimino)acetonitrile wrong"),
    ("CC(=O)OC(=O)C(C#N)=NO", "x nitrile"),
    ("COS(=O)(=O)Oc1ccc(C(=NO)C#N)cc1", "x nitrile"),
    ("COP(=O)(OC)Oc1ccc(C(=NO)C#N)cc1", "x nitrile"),
    ("OB(O)c1ccc(C(=NO)C#N)cc1", "x nitrile"),
    ("N#CC(=NO)CC(=N)O", "x nitrile"),                                  # an imidic acid
    # a senior-class name ending, closing marks included
    ("CCOC(=O)C(C#N)=NNc1ccccc1", "ethyl cyano(phenylhydrazinylidene)acetate"),
    ("N#CC(=NO)C(=O)OCCOC(=O)C(C#N)=NO", "ethane-1,2-diyl bis[cyano(hydroxyimino)acetate]"),
    # esters the class table reads only with an O-carbon: thioester, silyl ester, imidate, peroxy acid, nitrite
    ("N#CC(=NO)C(=O)SC", "x nitrile"),
    ("N#CC(=NO)C(=O)O[Si](C)(C)C", "x nitrile"),
    ("N#CC(=NO)c1ccc([As](=O)(O)O)cc1", "x nitrile"),             # an acid of a noncarbon oxoacid centre
    ("N#CC(=NO)CCO[N+](=O)[O-]", "x nitrile"),                    # a nitrate ester
    ("N#CC(=NO)c1ccc(B(OC)OC)cc1", "x nitrile"),                  # a borate (boronate) ester
    ("N#CC(=NO)C(=N)OC", "x nitrile"),
    ("N#CC(=NO)C(=O)OO", "x nitrile"),
    ("N#CC(=NO)CCON=O", "x nitrile"),
    # the printed exception: an ester of the oxime named by skeletal replacement (the Blue Book)
    ("C(#N)C(=NOC(N(OC)C)=O)C(=O)N", "7-cyano-3-methyl-4-oxo-2,5-dioxa-3,6-diazaoct-6-en-8-amide"),
    # a nuclide label in front of the class word
    ("C1CCCCC1C(=S)[36Cl]", "cyclohexanecarbothioyl (36Cl)chloride"),
    ("CC(=NO)[13C]#N", "N-hydroxyethanimidoyl (13C)cyanide"),
    # a ring C=N (an imidoyl halide drawn in a ring is a heterocycle)
    ("ClC1=NCCC1", "5-chloro-3,4-dihydro-2H-pyrrole"),
    # no halide or pseudohalide on the C=X carbon
    ("CC=NO", "N-hydroxyethanimine"),
    ("CC(N)=N", "ethanimidamide"),
    ("CC(=O)Cl", "acetyl chloride"),
    # an ion, a radical, a second fragment
    ("CC(=[NH2+])C#N", "1-cyanoethaniminium"),
    ("CC(=N[O-])C#N", "x nitrile"),
    ("CC(=N)C#N.Cl", "2-iminopropanenitrile"),
    ("[CH2]C(=N)C#N", "x nitrile"),
]


@pytest.mark.parametrize("smiles,name", FIRES)
def test_check_fires_on_a_lower_class_name(smiles, name):
    assert check(Chem.MolFromSmiles(smiles), name) is not None


@pytest.mark.parametrize("smiles,name", SILENT)
def test_check_is_silent(smiles, name):
    assert check(Chem.MolFromSmiles(smiles), name) is None


def test_explicit_hydrogens_on_the_acyl_carbon():
    assert check(Chem.AddHs(Chem.MolFromSmiles("C(=N)F")), "1-fluoromethanimine") is not None
    assert check(Chem.AddHs(Chem.MolFromSmiles("CC(=N)C#N")), "2-iminopropanenitrile") is not None


def test_check_is_registered_and_runs_through_the_entry_point():
    assert "orthonym.validation.spelling.checks_imidoyl_pseudohalide" in pin_spelling.BUILTIN_CHECK_MODULES
    failures = pin_spelling.check_pin_spelling(Chem.MolFromSmiles("CC(=N)C#N"), "2-iminopropanenitrile")
    assert any("imidoyl" in f.detail for f in failures)
    assert not pin_spelling.check_pin_spelling(Chem.MolFromSmiles("CC(=O)C#N"), "acetyl cyanide")


LOWERED = {
    "CC(=N)C#N": "2-iminopropanenitrile",
    "N#CC(=NO)c1ccccc1": "(hydroxyimino)(phenyl)acetonitrile",
    "N#CC(=NO)C(N)=O": "2-cyano-2-(hydroxyimino)acetamide",
}

# Changed asserted value (lane imp phase 2, 2026-12-09): the hydrazonoyl chloride used to ship its lower-class name
# '1-chloro-1-(phenylhydrazinylidene)ethane' below the PIN. The halide arm of the class is forced (an acid halide is
# named "by citing the name of the acyl group ... followed by the name(s) of the specific class(es)",
# the Blue Book; 'ethanehydrazonoyl (preferred prefix)', the Blue Book), the substituent on the terminal
# nitrogen takes the plain locant N (the book's figures letter only the substitutable nitrogens, the Blue Book;
# decision 2026-12-09), and the class name now ships as the PIN. OPSIN reads it back to the full InChIKey; with the
# phase-2 producer switched off this row fails.
CLASS_NAME_PINS = {"CC(Cl)=NNc1ccccc1": "N-phenylethanehydrazonoyl chloride"}


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles,name", sorted(CLASS_NAME_PINS.items()))
def test_the_halide_arm_ships_its_class_name_as_the_pin(opsin_gate, smiles, name):
    for tier in ("pin", "best-effort"):
        row = _tiered_namer("pin", tier).name_tiered(smiles)
        assert (row.get("name"), row.get("tier")) == (name, "pin_verified"), row


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles,name", sorted(LOWERED.items()))
def test_lower_class_name_ships_below_the_pin(opsin_gate, smiles, name):
    assert _tiered_namer("pin", "pin").name_tiered(smiles).get("tier") == "abstain"
    row = _tiered_namer("pin", "best-effort").name_tiered(smiles)
    assert (row.get("name"), row.get("tier")) == (name, "systematic_verified")


KEPT = {
    "CC(=O)C#N": "acetyl cyanide",
    "C1CCCCC1C(Cl)=N": "cyclohexanecarboximidoyl chloride",
    "C1CCCCC1C(Cl)=S": "cyclohexanecarbothioyl chloride",
    "N#CC(=N)C#N": "carbonimidoyl dicyanide",
    "CC=NO": "N-hydroxyethanimine",
}


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles,name", sorted(KEPT.items()))
def test_class_names_and_plain_oximes_keep_the_pin(opsin_gate, smiles, name):
    row = _tiered_namer("pin", "pin").name_tiered(smiles)
    assert (row.get("name"), row.get("tier")) == (name, "pin_verified")


@pytest.mark.parametrize("name,cites", [
    ("ethane-1,2-diyl bis[cyano(hydroxyimino)acetate]", True),   # closing marks after a senior word
    ("N-hydroxyethanimidoyl cyanide", True),
    ("N-hydroxyethanimidoyl (13C)cyanide", True),
    ("carbonimidoyl dicyanide", True),
    ("oxalyl diisothiocyanate", True),
    ("3-cyano-3-(hydroxyimino)propanehydrazide", False),          # 'hydrazide' is no 'azide'
    ("2-iminopropanenitrile", False),
])
def test_the_name_side_reads_class_words(name, cites):
    from orthonym.validation.spelling.checks_imidoyl_pseudohalide import _CLASS_WORD_END
    assert bool(_CLASS_WORD_END.search(name)) is cites
