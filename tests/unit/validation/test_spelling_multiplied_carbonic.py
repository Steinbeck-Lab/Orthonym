"""Identical urea, thiourea, selenourea or carbamate units take a multiplicative name: a substitutive name on one of them
is no PIN.

"Preferred IUPAC multiplicative names" (the Blue Book): "Multiplicative nomenclature is preferred to
substitutive nomenclature ... to express multiple occurrences of identical parent structures, other than alkanes when
(1) ... (3)"; urea is a functional parent that may be substituted and so an identical unit (
(d)); units joined through a nitrogen take N locants, N,N′ for the unprimed unit and N″,N‴ for the primed one
((i)); a diol esterified by identical carbamic acids takes the functional class multiplicative name
. With stereo kept, units that differ only in configuration are not identical (:
"a multiplicative name is not allowed"); a senior class elsewhere is the parent.
"""
import pytest
from rdkit import Chem

from orthonym.validation.spelling.carbonic_units import symmetric_carbonic_units
from orthonym.validation.spelling.checks_multiplied_carbonic import multiplied_carbonic_check

pytestmark = pytest.mark.unit


def _check(smiles, name):
    return multiplied_carbonic_check(Chem.MolFromSmiles(smiles), name)


@pytest.mark.parametrize("smiles, name, rule", [
    ("CNC(=O)NCCNC(=O)NC", "N-methyl-N'-{2-[(methylcarbamoyl)amino]ethyl}urea", "P-51.3.1"),
    ("NC(=O)NCCNC(=O)N", "N-[2-(carbamoylamino)ethyl]urea", "P-51.3.1"),
    ("NC(=O)NCNC(=O)N", "N-[(carbamoylamino)methyl]urea", "P-51.3.1"),
    ("C1(=NC(=NC(=N1)NC(=O)N)NC(=O)N)NC(=O)N", "N-[bis(carbamoylamino)-1,3,5-triazin-2-yl]urea", "P-51.3.1"),
    ("CC(C)(C)OC(=O)NCCSSCCNC(=O)OC(C)(C)C",
     "tert-butyl [2-({2-[(tert-butoxycarbonyl)amino]ethyl}disulfanyl)ethyl]carbamate", "P-51.3.1"),
    ("Cc1cccc(N(CCCOC(N)=O)CCCOC(N)=O)c1", "3-{N-[3-(carbamoyloxy)propyl]-3-methylanilino}propyl carbamate", "P-51.3.1"),
    # four heterounits between the units: the 'a' name is the PIN, not the substitutive one
    ("NC(=O)NCCOCCOCCNC(N)=O", "N-(2-{2-[2-(carbamoylamino)ethoxy]ethoxy}ethyl)urea", "P-51.3.1"),
    # the units cited as prefixes of another parent
    ("CCCCN(CCCC)C(=S)Nc1ccc(-c2ccc(NC(=S)N(CCCC)CCCC)cc2)cc1",
     "4,4'-bis[(dibutylcarbamothioyl)amino]-1,1'-biphenyl", "P-41"),
    ("C1=C(C=C(C=C1NC(=O)N)N(CCO)CCO)NC(=O)N", "2,2'-{[3,5-bis(carbamoylamino)phenyl]azanediyl}di(ethan-1-ol)", "P-41"),
    # the units joined through a phenyl group of each: no unit locant
    ("OCCNC(=O)Nc1ccc(Cc2ccc(NC(=O)NCCO)cc2)cc1", "4,4'-methylenebis[N-(2-hydroxyethyl)-N'-phenylurea]", "P-62.2.5.2"),
])
def test_a_substitutive_name_of_identical_units_is_no_pin(smiles, name, rule):
    failure = _check(smiles, name)
    assert failure is not None and failure.rule == rule


@pytest.mark.parametrize("smiles, name", [
    ("CNC(=O)NCCNC(=O)NC", "N,N''-(ethane-1,2-diyl)bis(N'-methylurea)"),
    ("NC(=O)NCCNC(=O)N", "N,N''-(ethane-1,2-diyl)diurea"),
    ("C1(=NC(=NC(=N1)NC(=O)N)NC(=O)N)NC(=O)N", "N,N'',N''''-(1,3,5-triazine-2,4,6-triyl)triurea"),
    ("OCCNC(=O)Nc1ccc(Cc2ccc(NC(=O)NCCO)cc2)cc1", "N,N''-[methylenedi(4,1-phenylene)]bis[N'-(2-hydroxyethyl)urea]"),
    ("Cc1cccc(N(CCCOC(N)=O)CCCOC(N)=O)c1", "[(3-methylphenyl)azanediyl]di(propane-3,1-diyl) dicarbamate"),
    ("NC(=O)OCC(COC(N)=O)OC(N)=O", "propane-1,2,3-triyl tricarbamate"),
    ("NC(=O)NCCOCCOCCNC(N)=O", "5,8-dioxa-2,11-diazadodecanediamide"),
    # a senior carbonic class is the parent: the identical units are its prefixes
    ("CNC(=S)Nc1ccc(cc1)NC(=O)Nc1ccc(cc1)NC(=S)NC", "N,N'-bis{4-[(methylcarbamothioyl)amino]phenyl}urea"),
    ("CNC(=O)NCC(CNC(=O)NC)NC(=O)OC", "methyl {1,3-bis[(methylcarbamoyl)amino]propan-2-yl}carbamate"),
    ("CNC(=O)NCC(CNC(=O)NC)SC#N", "1,3-bis[(methylcarbamoyl)amino]propan-2-yl thiocyanate"),
    # condensed thioureas share a nitrogen: an imidodicarbonic diamide
    ("NC(=S)NC(N)=S", "2-imido-1,3-dithiodicarbonic diamide"),
    ("CNC(=S)NC(=S)NC", "N1,N3-dimethyl-2-imido-1,3-dithiodicarbonic diamide"),
    # units that differ in configuration or in an isotope are not identical
    ("CC[C@H](C)NC(=O)NCCNC(=O)N[C@H](C)CC",
     "N-[(2R)-butan-2-yl]-N'-[2-({[(2S)-butan-2-yl]carbamoyl}amino)ethyl]urea"),
    ("CN[13C](=O)NCCNC(=O)NC", "N-methyl-N'-(2-{[(methylamino)(13C)carbonyl]amino}ethyl)urea"),
    # ring nitrogens: ring carboxylates, not carbamates of a chain
    ("CCOC(=O)N1CCN(CC1)C(=O)OCC", "diethyl piperazine-1,4-dicarboxylate"),
    # a hydrazinecarboxamide (N bonded to N) is no urea unit
    ("CN(C)NC(=O)NCCCCCCNC(=O)NN(C)C", "N,N'-(hexane-1,6-diyl)bis(2,2-dimethylhydrazine-1-carboxamide)"),
])
def test_no_failure(smiles, name):
    assert _check(smiles, name) is None


@pytest.mark.parametrize("smiles", [
    "C[n+]1ccc(cc1)NC(=O)NCCNC(=O)Nc1cc[n+](C)cc1",       # a cation is senior (class 6)
    "CNC(=O)NCC(CO[N+](=O)[O-])CNC(=O)NC",               # a nitrate ester
    "CNC(=O)NCC(OC#N)CNC(=O)NC",                         # a cyanate
    "CNC(=O)NCC(OC(=S)N)CNC(=O)NC",                      # an O-carbamothioate
    "OC(=O)CCNC(=O)NCCNC(=O)NCCC(=O)O",                  # an acid
    "NC(=O)NCCN1C(=O)N(CCNC(N)=O)CC1",                   # a ring urea in the link
    "CNC(=O)N[C@@H](C)[C@@H](C)NC(=O)NC",                # a meso link: the halves differ in configuration
])
def test_the_structure_is_not_read(smiles):
    assert symmetric_carbonic_units(Chem.MolFromSmiles(smiles)) is None
