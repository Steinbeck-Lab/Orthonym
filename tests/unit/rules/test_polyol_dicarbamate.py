"""Identical carbamates of one polyol take the functional class multiplicative name.

(the Blue Book): "When anions are identical functional class multiplicative nomenclature is used
... 'di', 'tri', etc. are used when anions are unsubstituted; when substituted, prefixes 'bis', 'tris', etc." ('ethane-1,
2-diyl diacetate (PIN)', 'propane-1,3-diyl bis(chloroacetate) (PIN)'); "All
preferred IUPAC names for esters are named by functional class nomenclature"; 'carbamic acid (PIN)',
'dimethylcarbamic acid (PIN)', no N locant. The book prints no polyol carbamate: the names rest on these rules
by analogy, as the glyceride assembler's 'propane-1,2,3-triyl tricarbamate'. An alcoholic component with unequal arms
keeps its substitutive name; a senior class elsewhere keeps its name.
"""
import pytest

pytestmark = pytest.mark.unit


def _name(smiles, tier="pin"):
    from orthonym.cli import _tiered_namer
    r = _tiered_namer("pin", tier).name_tiered(smiles)
    return r.get("tier"), r.get("name")


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [
    ("CCCC(C)(COC(N)=O)COC(N)=O", "2-methyl-2-propylpropane-1,3-diyl dicarbamate"),      # meprobamate
    ("NC(=O)OCCOC(N)=O", "ethane-1,2-diyl dicarbamate"),
    ("CNC(=O)OCCOC(=O)NC", "ethane-1,2-diyl bis(methylcarbamate)"),
    ("CC(COC(N)=O)OC(N)=O", "propane-1,2-diyl dicarbamate"),
    # a junior class beside the carbamates: an amine, a ketone (the carbamate handler wants one carbamate)
    ("Cc1cccc(N(CCCOC(N)=O)CCCOC(N)=O)c1", "[(3-methylphenyl)azanediyl]di(propane-3,1-diyl) dicarbamate"),
    ("NC(=O)OCCN(C)CCOC(N)=O", "(methylazanediyl)di(ethane-2,1-diyl) dicarbamate"),
    ("NC(=O)OCC(=O)COC(N)=O", "2-oxopropane-1,3-diyl dicarbamate"),
    # four carbamates on an ether of two glycerol-like units: main gave a substitutive name the PIN label (its acetate
    # twin is 'oxydi(ethane-1,1,2-triyl) tetraacetate' there); OPSIN reads '1,1,2' as this isomer
    ("NC(=O)OCC(OC(COC(N)=O)OC(N)=O)OC(N)=O", "oxydi(ethane-1,1,2-triyl) tetracarbamate"),
    # configuration, isotopes, a mixture of two, three ether oxygens in the alcohol component (not yet an 'a' name)
    ("C[C@@H](OC(N)=O)[C@H](C)OC(N)=O", "(2R,3S)-butane-2,3-diyl dicarbamate"),
    ("N[13C](=O)OCCO[13C](N)=O", "ethane-1,2-diyl di[(13C)carbamate]"),
    ("CC(COC(=O)N)OC(=O)N.C(CCOC(=O)N)CCOC(=O)N",
     "pentane-1,5-diyl dicarbamate\u2014propane-1,2-diyl dicarbamate (1/1)"),
    ("NC(=O)OCCOCCOCCOCCOC(N)=O", "oxybis(ethane-2,1-diyloxyethane-2,1-diyl) dicarbamate"),
])
def test_the_functional_class_name_is_the_pin(smiles, name):
    assert _name(smiles) == ("pin_verified", name)
    assert _name(smiles, "best-effort") == ("pin_verified", name)


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [
    ("NC(=O)OCC(COC(N)=O)OC(N)=O", "propane-1,2,3-triyl tricarbamate"),                    # the glyceride assembler
    # a cation is senior (class 6)
    ("C[N+](C)(C)CC(OC(N)=O)COC(N)=O", "2,3-bis(carbamoyloxy)-N,N,N-trimethylpropan-1-aminium"),
])
def test_names_kept(smiles, name):
    assert _name(smiles) == ("pin_verified", name)


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [
    # four ether oxygens: the alcohol component takes an 'a' name, which is not built
    ("NC(=O)OCCOCCOCCOCCOCCOC(N)=O", "2-[2-(2-{2-[2-(carbamoyloxy)ethoxy]ethoxy}ethoxy)ethoxy]ethyl carbamate"),
    # different acid sides (carisoprodol): the handler does not take it
    ("CC(C)NC(=O)OCC(C)(CCC)COC(N)=O", "2-methyl-2-({[(propan-2-yl)carbamoyl]oxy}methyl)pentyl carbamate"),
    # the HCl adduct of bambuterol: the component's name, below the PIN as the adduct was before
    ("CN(C)C(=O)Oc1cc(OC(=O)N(C)C)cc(C(O)CNC(C)(C)C)c1.Cl",
     "5-[2-(tert-butylamino)-1-hydroxyethyl]-1,3-phenylene bis(dimethylcarbamate)\u2014hydrogen chloride (1/1)"),
])
def test_below_the_pin(smiles, name):
    assert _name(smiles)[0] == "abstain"
    assert _name(smiles, "best-effort") == ("systematic_verified", name)


@pytest.mark.parametrize("smiles", [
    "NNC(=O)OCCOC(=O)NN",                       # hydrazinecarboxylates
    "NC(=O)NC(=O)OCCOC(=O)NC(N)=O",             # N-carbamoyl: imidodicarbonic
    "CC(C)(C)OC(=O)N(C(=O)OC(C)(C)C)CCO",       # two carbamates on one nitrogen
    "COC(=O)C(COC(N)=O)COC(N)=O",               # a carboxylic ester (7a) is senior
    "COC(=O)CNC(=O)OCCOC(=O)NCC(=O)OC",         # the same on the acid side
    "NC(=O)OCCOS(=O)(=O)C",                     # a sulfonate
    "NC(=O)OCC(CO[N+](=O)[O-])COC(N)=O",        # a nitrate ester
    "CC(C)NC(=O)OCC(C)(CCC)COC(N)=O",           # different acid sides (carisoprodol)
    "NC(=O)OCCc1ccccc1OC(N)=O",                 # unequal arms: the substitutive name
    "C1CN(CCN1C(=O)OC)C(=O)OC",                 # ring-N carboxylates
    "NC(=S)OCCOC(N)=S",                         # O-thiocarbamates
    "CCOC(=O)NCCNC(=O)OCC",                     # joined through the nitrogens (the N locants are not settled)
    "NC(=O)OCC(COC(N)=O)OP(=O)(OC)OC",          # a phosphate ester on the polyol (class 9 beside the carbamates)
    "NC(=O)OCC(COC(N)=O)OS(=O)(=O)C",           # a sulfonate ester on the polyol
    "NC(=O)OCC([Si](C)(C)C)COC(N)=O",           # silicon
    "NC(=O)NCCNC(N)=O",                         # ureas
    "COC(=O)OCCOC(=O)OC",                       # carbonates
    "NC(=O)OCCOC(=N)N",                         # a carbamimidate beside the carbamate
])
def test_no_functional_class_name(smiles):
    from rdkit import Chem

    from orthonym.rules.polyol_dicarbamate import polyol_dicarbamate_name
    assert polyol_dicarbamate_name(Chem.MolFromSmiles(smiles)) is None
