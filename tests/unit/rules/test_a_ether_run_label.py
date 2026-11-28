"""An unbranched chain of four or more ether units between carbon ends takes a skeletal replacement ('a') name wherever
it stands: as the parent, a substituent or the alkyl word of an ester ("must be used to generate preferred IUPAC names
for acyclic structures when four or more heterounits are present in a unbranched chain", the Blue Book; "since
four heteroatoms are also present in the N-substituent group, it must also be named by skeletal replacement ('a')
nomenclature",:23417; '3,6,9,12-tetraoxatetradecanedioic acid (PIN)'). A name without an 'a' block is no PIN
(validation/spelling/checks_skeletal_chain.py).
"""
import pytest
from rdkit import Chem

from orthonym.validation.spelling.checks_skeletal_chain import a_ether_run_name_check

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("smiles,name", [
    ("c1ccccc1COCCOCCOCCOCCN", "2-(2-{2-[2-(benzyloxy)ethoxy]ethoxy}ethoxy)ethan-1-amine"),
    ("COCCOCCOCCOCCN=[N+]=[N-]", "1-azido-2-{2-[2-(2-methoxyethoxy)ethoxy]ethoxy}ethane"),
    ("CCCCCCCCCCCCOCCOCCOCCOCC[N+](C)(C)C", "2-(2-{2-[2-(dodecyloxy)ethoxy]ethoxy}ethoxy)-N,N,N-trimethylethan-1-aminium"),
    ("CC(C)CCOCCOCCOCCOCCOP(=O)(O)O", "2-(2-{2-[2-(3-methylbutoxy)ethoxy]ethoxy}ethoxy)ethyl dihydrogen phosphate"),
    ("CCC1(COCCOCCOCCOCC=C)COC1", "3-ethyl-3-{[2-(2-{2-[(prop-2-en-1-yl)oxy]ethoxy}ethoxy)ethoxy]methyl}oxetane"),
    # moved from test_skeletal_chain_spelling.py::test_no_failure, where the whole-chain reading skips a charge: the
    # 'a' name '2,5,8,11,14-pentaoxahexadecan-16-aminium' reads back to this cation (OPSIN), and an onium 'a' name is a
    # PIN in the book ('4-ethoxy-N,N,N-trimethyl-3,5,8-trioxa-4-phosphadecan-10-aminium (PIN)',:23379)
    ("[NH3+]CCOCCOCCOCCOCCOC", "2-{2-[2-(2-methoxyethoxy)ethoxy]ethoxy}ethan-1-aminium"),
    ("OCC(CO)OCCOCCOCCOCCOC", "2-(2-{2-[2-(2-methoxyethoxy)ethoxy]ethoxy}ethoxy)propane-1,3-diol"),   # 4 units remain
    ("CSCCSCCSCCSCC[NH3+]", "2-({2-[(2-{[2-(methylsulfanyl)ethyl]sulfanyl}ethyl)sulfanyl]ethyl}sulfanyl)ethan-1-aminium"),   # thioethers
    ("CC(C)(COCCOCCOCCOCCOC)P(c1ccccc1)c1ccccc1", "[1-(2-{2-[2-(2-methoxyethoxy)ethoxy]ethoxy}ethoxy)-2-methylpropan-2-yl]diphenylphosphane"),   # phosphane is no phane
])
def test_a_four_unit_ether_run_without_an_a_block_is_flagged(smiles, name):
    failure = a_ether_run_name_check(Chem.MolFromSmiles(smiles), name)
    assert failure is not None and failure.rule == "P-51.4.1.1", name


@pytest.mark.parametrize("smiles,name", [
    ("c1ccccc1COCCOCCOCCOCCN", "1-phenyl-2,5,8,11-tetraoxatridecan-13-amine"),
    ("OC(=O)COCCOCCOCCOCC(=O)O", "3,6,9,12-tetraoxatetradecanedioic acid"),
    ("OCCOCCOCCOCCO", "2,2'-{[oxybis(ethane-2,1-diyl)]bis(oxy)}di(ethan-1-ol)"),     # three ether units
    ("CC(=O)C(C)(OCCOC)OCCOC", "3,3-bis(2-methoxyethoxy)butan-2-one"),               # a branched carbon in the run
    ("c1ccccc1OCCOCCOCCO", "2-[2-(2-phenoxyethoxy)ethoxy]ethan-1-ol"),               # an aryl O is no chain unit
    ("C1COCCOCCOCCO1", "1,4,7,10-tetraoxacyclododecane"),                            # a ring
    ("CC(=O)OCCOCCOC(C)=O", "oxydi(ethane-2,1-diyl) diacetate"),                     # ester oxygens are no units
    # the run hangs from a carbon with suffixes on two other branches: the O on that carbon is outside the chain
    ("OCC(CO)OCCOCCOCCOC", "2-{2-[2-(2-methoxyethoxy)ethoxy]ethoxy}propane-1,3-diol"),
    ("OC(=O)C(OCCOCCOCCOC)C(=O)O", "{2-[2-(2-methoxyethoxy)ethoxy]ethoxy}propanedioic acid"),
    ("NCC(CN)OCCOCCOCCOC", "2-{2-[2-(2-methoxyethoxy)ethoxy]ethoxy}propane-1,3-diamine"),
])
def test_other_names_pass(smiles, name):
    assert a_ether_run_name_check(Chem.MolFromSmiles(smiles), name) is None, name
