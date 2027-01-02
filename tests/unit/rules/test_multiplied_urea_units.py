"""Identical urea, thiourea or selenourea units joined through a nitrogen take the multiplicative name.

"Preferred IUPAC multiplicative names" (the Blue Book): "Multiplicative nomenclature is preferred to
substitutive nomenclature ... to express multiple occurrences of identical parent structures, other than alkanes when
(1) ... (3)". Urea is a functional parent that may be substituted, so it can be the identical unit
. The nitrogen atoms of the unprimed unit are N and N′, those of the primed unit N″ and N‴
((i), 'N′,N‴-methylenediacetohydrazide (PIN)'); the link takes the lowest locant, N
; groups on the unit are cited inside its brackets ('N,N′-[ethenyl(methyl)silanediyl]bis(N-
methylacetamide) (PIN)'); 'di' before an unsubstituted functional parent, 'bis' when it is
substituted. Four or more heterounits on a chain make a skeletal replacement ('a') name the PIN
(the nitrogen of a unit counts, '...-2,5,8,11-tetraazatridecanamide (PIN)'), and a unit
joined through a ring of its substituent is no multiplied unit.
"""
import pytest

pytestmark = pytest.mark.unit


def _name(smiles, tier):
    from orthonym.cli import _tiered_namer
    r = _tiered_namer("pin", tier).name_tiered(smiles)
    return r.get("tier"), r.get("name")


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [
    ("CNC(=O)NCCNC(=O)NC", "N,N''-(ethane-1,2-diyl)bis(N'-methylurea)"),
    ("NC(=O)NCCNC(=O)N", "N,N''-(ethane-1,2-diyl)diurea"),
    ("NC(=O)NCNC(=O)N", "N,N''-methylenediurea"),
    ("CCCNC(=O)NCCCCCCNC(=O)NCCC", "N,N''-(hexane-1,6-diyl)bis(N'-propylurea)"),
    ("C1(=NC(=NC(=N1)NC(=O)N)NC(=O)N)NC(=O)N", "N,N'',N''''-(1,3,5-triazine-2,4,6-triyl)triurea"),
    ("CCNC(=O)NCCCN1CCN(CCCNC(=O)NCC)CC1", "N,N''-[piperazine-1,4-diyldi(propane-3,1-diyl)]bis(N'-ethylurea)"),
    ("CCCCN(CCCC)C(=S)Nc1ccc(-c2ccc(NC(=S)N(CCCC)CCCC)cc2)cc1",
     "N,N''-([1,1'-biphenyl]-4,4'-diyl)bis(N',N'-dibutylthiourea)"),
    ("OCCNC(=O)Nc1ccc(Cc2ccc(NC(=O)NCCO)cc2)cc1", "N,N''-[methylenedi(4,1-phenylene)]bis[N'-(2-hydroxyethyl)urea]"),
    ("NC(=O)Nc1ccc(Cc2ccc(NC(N)=O)cc2)cc1", "N,N''-[methylenedi(4,1-phenylene)]diurea"),
    ("CNC(=O)NCCSSCCNC(=O)NC", "N,N''-[disulfanediyldi(ethane-2,1-diyl)]bis(N'-methylurea)"),
])
def test_the_multiplicative_name_is_the_pin(smiles, name):
    assert _name(smiles, "pin") == ("pin_verified", name)
    assert _name(smiles, "best-effort") == ("pin_verified", name)


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles", [
    "NC(=S)NCCNC(N)=S",                                  # 'dithiourea' or 'bis(thiourea)': the book prints neither
    "NC(=O)NCCOCCOCCNC(N)=O",                            # N, O, O, N: a skeletal replacement name is the PIN
    "COCCOCCOCCNC(=O)NCCNC(=O)NCCOCCOCCOC",              # the N′ side counts too
    "C[n+]1ccc(cc1)NC(=O)NCCNC(=O)Nc1cc[n+](C)cc1",      # a cation is senior
    "CNC(=O)NCC(OC#N)CNC(=O)NC",                         # a cyanate
    "CS(=O)(=O)Nc1ccc(Cc2ccc(NS(C)(=O)=O)cc2)cc1",       # a sulfonamide unit joined through its N-phenyl group
    "CN(C)NC(=O)Nc1ccc(Cc2ccc(NC(=O)NN(C)C)cc2)cc1",     # a hydrazinecarboxamide unit joined the same way
])
def test_the_pin_tier_has_no_multiplicative_or_substitutive_pin(smiles):
    tier, name = _name(smiles, "pin")
    assert tier != "pin_verified", name


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [
    # a senior carbonic class is the parent; the identical units are its prefixes
    ("CNC(=S)Nc1ccc(cc1)NC(=O)Nc1ccc(cc1)NC(=S)NC", "N,N'-bis{4-[(methylcarbamothioyl)amino]phenyl}urea"),
    # units that differ in configuration are not identical: the substitutive name is the PIN ('... (PIN)
    # (a substitutive name; a multiplicative name is not allowed)')
    ("CC[C@H](C)NC(=O)NCCNC(=O)N[C@H](C)CC",
     "N-[(2R)-butan-2-yl]-N'-[2-({[(2S)-butan-2-yl]carbamoyl}amino)ethyl]urea"),
    # one urea between two identical alcohols: the urea is the parent
    ("OCCNC(=O)NCCO", "N,N'-bis(2-hydroxyethyl)urea"),
    # the ring is the parent of these units
    ("CNC(=O)c1ccc(Cc2ccc(C(=O)NC)cc2)cc1", "4,4'-methylenebis(N-methylbenzamide)"),
    ("Nc1ccc(Cc2ccc(N)cc2)cc1", "4,4'-methylenedianiline"),
])
def test_names_kept(smiles, name):
    assert _name(smiles, "pin") == ("pin_verified", name)


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [
    # units unlike in an isotope are not identical (the Blue Book): no multiplicative name, and the
    # substitutive one of the labelled skeleton is recorded below the PIN as for other multiplied skeletons
    ("[2H]C([2H])([2H])NC(=O)NCCNC(=O)NC", "N-(2H3)methyl-N'-{2-[(methylcarbamoyl)amino]ethyl}urea"),
    ("CN[13C](=O)NCCNC(=O)NC", "N-methyl-N'-(2-{[methyl(13C)carbamoyl]amino}ethyl)urea"),
])
def test_unlike_labelled_units_are_named_below_the_pin(smiles, name):
    assert _name(smiles, "pin")[0] == "abstain"
    assert _name(smiles, "best-effort") == ("systematic_verified", name)
