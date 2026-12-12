"""The lambda of an atom of an acyclic 'a' chain is a book form the wider tiers drop when OPSIN cannot read the name.

The book cites every nonstandard bonding number of such an atom (the Blue Book, an acyclic 'a' chain: no ring bond),
and the default tier spells it so. OPSIN reads some of those names only without the lambda, so a wider tier that is
left without a name names the molecule again with this one spelling dropped (``assembly.book_prefixes``, the 'lambda'
drop rung): the lambda is then read against the total degree, as before this rule. A name OPSIN reads keeps the lambda.
"""
import pytest
from rdkit import Chem

from orthonym.assembly.book_prefixes import book_forms_minus, watch_book_forms
from orthonym.rules.ring_replacement import vb_lambda_for_atom

pytestmark = pytest.mark.unit


def _sulfur(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return mol, next(a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == "S")


def test_the_book_form_cites_the_lambda_and_is_noted():
    mol, s = _sulfur("C(OS(c1ccccc1)(c1ccccc1)c1ccccc1)c1ccccc1")     # S(IV), four bonds, no ring bond
    with watch_book_forms() as fired:
        assert vb_lambda_for_atom(mol, s) == 4
    assert "lambda" in fired[1]


def test_the_drop_rung_reads_the_lambda_against_the_total_degree():
    mol, s = _sulfur("C(OS(c1ccccc1)(c1ccccc1)c1ccccc1)c1ccccc1")
    with book_forms_minus({"lambda"}):
        assert vb_lambda_for_atom(mol, s) is None


def test_a_lambda_the_total_degree_does_not_force_is_no_book_form():
    mol, s = _sulfur("CS(=O)(=O)OC")                                  # S(VI) with four bonds: both spellings cite it
    with watch_book_forms() as fired:
        assert vb_lambda_for_atom(mol, s) == 6
    assert "lambda" not in fired[1]


@pytest.mark.opsin_gate
def test_a_mixture_the_lambda_left_without_a_name_is_named_at_best_effort():
    # 25 thiosulfinates (PubChem lost row of the 1.2.0 run): the book spelling of one part is unread, the 'lambda' drop
    # rung names the whole mixture
    from tests.support.rt_assert import name_best_effort
    row = name_best_effort(_THIOSULFINATES)
    assert row["tier"] == "systematic_verified", row


_THIOSULFINATES = ('CCCSS(=O)C.CCCSS(=O)CC.CCCSS(=O)CCC.CCCSS(=O)CC=C.CCCSS(=O)/C=C/C.CCCS(=O)SC.CCCS(=O)SCC.CCCS(=O)SCC=C.CCCS(=O)S/C=C/C.CCSS(=O)C.CCSS(=O)CC.CCSS(=O)CC=C.CCSS(=O)/C=C/C.CCS(=O)SC.CCS(=O)SCC=C.CCS(=O)S/C=C/C.C/C=C/SS(=O)C.C/C=C/SS(=O)CC=C.C/C=C/SS(=O)/C=C/C.C/C=C/S(=O)SC.C/C=C/S(=O)SCC=C.CSS(=O)C.CSS(=O)CC=C.CS(=O)SCC=C.C=CCSS(=O)CC=C')


def test_a_ring_atom_lambda_the_total_degree_forces_is_a_book_form():
    # a ring S with an exocyclic '=O': two ring bonds leave the bonding number 4 unforced (the book cites 'lambda4'),
    # the total degree of three forces it (the spelling before the ring-bond rule)
    mol, s = _sulfur("O=S1CCCC1")
    with watch_book_forms() as fired:
        assert vb_lambda_for_atom(mol, s) == 4
    assert "lambda" in fired[1]
    with book_forms_minus({"lambda"}):
        assert vb_lambda_for_atom(mol, s) is None
