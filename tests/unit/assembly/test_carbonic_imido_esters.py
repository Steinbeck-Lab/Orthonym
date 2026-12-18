"""Imido esters of carbonic acid are not named as substituted methanimidates or imines with the PIN label.

The imidate handler named every ``R'-O-C(=NH)-X`` on a one-carbon chain, the heteroatom X as a prefix, and shipped
'methyl 1-chloromethanimidate', 'methyl 1-methoxymethanimidate' and '2-(2H-tetrazol-2-yl)ethyl 1-hydroxymethanimidate'
as PINs. The imine namer gave 'dimethoxy-N-methylmethanimine' for the N-substituted diester, and the label check that
holds an imine name below the PIN counted two ester bonds of one acid carbon as two groups and let it pass.

Book: heading "Carbonic acid" (the Blue Book): "The nomenclature of chalcogen analogues and
derivatives of carbonic acid is based on functional replacement ... Substitution of formic acid is not recommended
for generation of these names"; 'HO-C(=NH)-OH carbonimidic acid (PIN)'; the azido, chlorido, ... infixes
; esters by functional class names; an imine name of an imidic ester is
correct and is not the PIN. OPSIN 2.9.0 reads the book forms ('benzyl methyl
carbonimidate', 'dimethyl N-methylcarbonimidate', 'benzyl carbonochloridimidate') to the inputs, so the old names
were the right molecules with the wrong label. The engine does not build those ester names yet: the PIN tier declines
and best-effort keeps a substitutive name below the PIN. A heteroatom on the acid carbon that is not carbonic (Si, P)
is a carboximidate on the hetero parent hydride, which is not built either.

A hydrazine on the carbon is not an N-amino carbamimidate: "Replacement by the -NHNH2 group results in
hydrazinecarboxylic acid and related derivatives" (note; 'hydrazinecarboxylic acid (PIN)';
'hydrazinecarboximidoyl (preferred prefix)'); OPSIN reads 'methyl hydrazinecarboximidate' to the input. That
name is not built, so 'methyl N-aminocarbamimidate' leaves the PIN tier. A nitroso or nitro group on the amino N stays
a prefix ('N-methyl-N-nitrosourea (PIN)').

With the decline in ``handlers.imidate.name_imidate`` taken out the NH rows ship their methanimidate PIN again; with
the label check counting matches instead of acid carbons the N-substituted diesters ship the imine name as the PIN;
without the hydrazine decline in ``_name_carbamimidate`` the N-amino rows are PINs again, and without its nitroso and
nitro exclusion the nitroso rows lose their PIN.
"""
import pytest

from orthonym import Orthonym
from orthonym.cli import _emit_tier_flags

pytestmark = pytest.mark.opsin_gate

# old pin_verified name in the comment
NOT_PIN = [
    "N=C(OC)OC",                            # methyl 1-methoxymethanimidate
    "N=C(OCC)OC",                           # ethyl 1-methoxymethanimidate
    "N=C(O)OCCn1ncnn1",                     # 2-(2H-tetrazol-2-yl)ethyl 1-hydroxymethanimidate
    "N=C(O)O[C@@H](Cn1ncnn1)c1ccccc1Cl",    # (1R)-1-(2-chlorophenyl)-2-(2H-tetrazol-2-yl)ethyl 1-hydroxymethanimidate
    "N=C(S)OC",                             # methyl 1-sulfanylmethanimidate
    "N=C(Cl)OC",                            # methyl 1-chloromethanimidate
    "N=C(F)OCC",                            # ethyl 1-fluoromethanimidate
    "N=C(OC)SC",                            # methyl 1-(methylsulfanyl)methanimidate
    "N=C(OO)OC",                            # methyl 1-hydroperoxymethanimidate
    "N=C(O)OCCOC(=N)O",                     # 2-[(C-hydroxycarbonimidoyl)oxy]ethyl 1-hydroxymethanimidate
    "N=C(OC)N=[N+]=[N-]",                   # methyl 1-azidomethanimidate
    "N=C(OC)N=C=O",                         # methyl 1-isocyanatomethanimidate
    "N=C(OC)n1cccc1",                       # methyl 1-(1H-pyrrol-1-yl)methanimidate
    "N=C(OC)N=C(N)N",                       # methyl 1-[(diaminomethylidene)amino]methanimidate
    "N=C(OC)[Si](C)(C)C",                   # methyl 1-(trimethylsilyl)methanimidate
    "N=C(OC)P(C)C",                         # methyl 1-(dimethylphosphanyl)methanimidate
    "N=C(OC)NN",                            # methyl N-aminocarbamimidate
    "N=C(OC)NNC",                           # methyl N-(methylamino)carbamimidate
    "CN(N)C(=N)OC",                         # methyl N-amino-N-methylcarbamimidate
    "N=C(OC)NNC(=O)C",                      # methyl N-acetamidocarbamimidate
    "N=C(OCc1ccccc1)NN",                    # benzyl N-aminocarbamimidate
    "N=C(OC)N(N)N",                         # methyl N,N-diaminocarbamimidate
    "CN=C(OC)NN",                           # methyl N-amino-N'-methylcarbamimidate
]
IMINE_NAMED = [
    # USER ruling 2026-12-18 (lane lnsb, the Blue Book): the carbon locant '1' is cited on a methanamine-type name; changed asserted value (OPSIN reads the new name back)
    ("CN=C(OC)OC", "1,1-dimethoxy-N-methylmethanimine"),
    ("CCN=C(OCC)OCC", "1,1-diethoxy-N-ethylmethanimine"),
    ("c1ccccc1N=C(OC)OC", "1,1-dimethoxy-N-phenylmethanimine"),
]
# imidates on a carbon or hydrogen acid carbon, the retained carbamimidic stem and the carbonate diester: unchanged
CONTROLS = [
    ("N=C(O)O", "carbonimidic acid"),
    ("N=C(N)OC", "methyl carbamimidate"),
    ("CC(=N)OC", "methyl ethanimidate"),
    ("CN=C(OC)C", "methyl N-methylethanimidate"),
    ("N=C(OC)C(F)(F)F", "methyl 2,2,2-trifluoroethanimidate"),
    ("N=C(OC)c1ccccc1", "methyl benzenecarboximidate"),
    ("CN=C(SC)C", "methyl N-methylethanimidothioate"),
    ("COC(=O)OCc1ccccc1", "benzyl methyl carbonate"),
    ("N=C(OC)NO", "methyl N-hydroxycarbamimidate"),
    ("N=C(OC)NC", "methyl N-methylcarbamimidate"),
    ("N=C(OC)N(C)N=O", "methyl N-methyl-N-nitrosocarbamimidate"),
    ("N=C(OC)NN=O", "methyl N-nitrosocarbamimidate"),
    ("N=C(OC)N(C)[N+](=O)[O-]", "methyl N-methyl-N-nitrocarbamimidate"),
    ("N=C(SC)N(C)N=O", "methyl N-methyl-N-nitrosocarbamimidothioate"),
]


def _row(smiles, tier):
    return Orthonym(style="pin", **_emit_tier_flags(tier)).name_tiered(smiles)


@pytest.mark.unit
@pytest.mark.parametrize("smiles", NOT_PIN)
def test_an_imido_ester_of_carbonic_acid_is_no_methanimidate_pin(smiles):
    row = _row(smiles, "pin")
    assert row["tier"] != "pin_verified" and not row["is_pin"], row
    row = _row(smiles, "best-effort")
    assert row["tier"] == "systematic_verified" and "methanimid" not in row["name"], row


@pytest.mark.unit
@pytest.mark.parametrize("smiles,name", IMINE_NAMED)
def test_the_imine_name_of_an_imido_diester_is_below_the_pin(smiles, name):
    row = _row(smiles, "pin")
    assert row["tier"] != "pin_verified" and not row["is_pin"], row
    row = _row(smiles, "best-effort")
    assert (row["name"], row["tier"]) == (name, "systematic_verified"), row


@pytest.mark.unit
@pytest.mark.parametrize("smiles,name", CONTROLS)
def test_other_imidates_keep_their_pin(smiles, name):
    row = _row(smiles, "pin")
    assert (row["name"], row["tier"], row["is_pin"]) == (name, "pin_verified", True), row
