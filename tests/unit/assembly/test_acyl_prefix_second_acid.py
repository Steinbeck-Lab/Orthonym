"""An acyl group that holds a second free carboxylic acid takes no acyl prefix of the other acid.

The acid of the acyl -C(=O)C(=NOC(C)(C)C(=O)O)Ar is named on the far carboxyl, '2-({[...](carboxy)methylidene]amino}
oxy)-2-methylpropanoic acid', which cites the carboxyl at the attachment as 'carboxy'. The '...oic acid' -> '...oyl'
change (the Blue Book) then wrote '...-2-methylpropanoyl', the acyl of the other carboxyl: another
constitution, which the validity gate voided only after it had taken the route. The acid name's methyl ester now reads
back as the acyl's own methyl ester on the constitution layer (``assembly.acyl_second_acid``)."""
import pytest
from rdkit import Chem

from orthonym.assembly.substituent_naming import acyl_prefix_from_branch

pytestmark = pytest.mark.opsin_gate


def test_the_far_acid_gives_no_acyl_prefix():
    mol = Chem.MolFromSmiles("NC(=O)/C(=N\\OC(C)(C)C(=O)O)c1csc(N)n1")
    acyl = [a.GetIdx() for a in mol.GetAtoms() if a.GetIdx() != 0]
    assert acyl_prefix_from_branch(mol, 1, 0, acyl) is None


def test_an_acyl_without_a_second_acid_keeps_its_prefix():
    mol = Chem.MolFromSmiles("NC(=O)CC")
    assert acyl_prefix_from_branch(mol, 1, 0, [1, 2, 3, 4]) == "propanoyl"


def test_a_stereo_acyl_whose_second_acid_is_a_prefix_keeps_its_prefix():
    # the acid at the carbonyl is the named acid; an acyl chloride stand-in would invert the (2R) label
    mol = Chem.MolFromSmiles("NC(=O)[C@@H](N)CSCC(=O)O")
    acyl = [a.GetIdx() for a in mol.GetAtoms() if a.GetIdx() != 0]
    assert acyl_prefix_from_branch(mol, 1, 0, acyl) == "(2R)-2-amino-3-[(carboxymethyl)sulfanyl]propanoyl"


def test_an_aromatic_attachment_keeps_the_prefix():
    # the acyl on a pyrrole ring nitrogen: the carbonyl carbon is atom 10, the ring nitrogen atom 12
    mol = Chem.MolFromSmiles("OC(=O)Cc1ccc(cc1)C(=O)n1cccc1")
    assert acyl_prefix_from_branch(mol, 10, 12, list(range(12))) == "4-(carboxymethyl)benzoyl"


#: a macrocycle whose ring parent breaks the cyclic-phane rule in every spelling: the methionine nitrogen
#: is cited as the acylamino prefix, as for any other acid parent, not as a float 'N-{...-carbonyl}-2-amino' that also
#: breaks the alphanumerical order
MACROCYCLE = ("CSCC[C@H](NC(=O)[C@@H]1CSSC[C@H](NC(=O)[C@H](CO)NC(=O)CNC(=O)Sc2nc(C(=O)OC(C)C)[nH]c2O)C(=O)N[C@@H]"
              "(Cc2ccc(O)cc2)C(=O)N2CCCC2c2nc(O)c([nH]2)C(=S)N[C@@H](CO)C(=O)N1)C(=O)O")


def test_a_proven_acylamino_name_beats_a_float_that_breaks_more_rules():
    from orthonym import Orthonym
    from orthonym.cli import _emit_tier_flags
    from orthonym.jvm_budget import jvm_slots
    with jvm_slots(1, purpose="acyl-second-acid"):
        name = Orthonym(style="pin", **_emit_tier_flags("best-effort")).name_tiered(MACROCYCLE)["name"]
    assert name.startswith("(2S)-2-{(8S,11R,16R,19S)-") and name.endswith("carboxamido}-4-(methylsulfanyl)butanoic acid")
