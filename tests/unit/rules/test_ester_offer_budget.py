"""The ester probe of the principal-group choice never unwinds the naming that asked it.

``rules.seniority._acyclic_ester_offered`` names the acyclic ester (``esters.name_ester``) to decide whether a lactam or
lactone steps aside for it (Table 4.1 class 9 "Esters", the Blue Book). On large glycopeptides (PubChem 16143247,
135898675; 70 rows of the 12-10 run) that nested naming ran out of the molecule's hang budget and its
``PerfBudgetExceeded`` (a BaseException) unwound the routes that named the molecule in 1.1.0. The probe now names with
budgets of its own, and one that cannot finish takes the step-aside the ring took before the probe existed.
"""
import pytest
from rdkit import Chem

pytestmark = pytest.mark.unit


def test_a_probe_that_runs_out_of_budget_steps_aside(monkeypatch):
    from orthonym.assembly.fragment_naming import PerfBudgetExceeded
    from orthonym.rules import esters, seniority

    def _trip(mol, match):
        raise PerfBudgetExceeded()
    monkeypatch.setattr(esters, "name_ester", _trip)
    mol = Chem.MolFromSmiles("CC(=O)OCCN1CCCC1=O")
    assert seniority._acyclic_ester_offered(mol, [(1, 2, 3, 4)]) is True


def test_a_probe_that_cannot_build_the_name_makes_no_offer(monkeypatch):
    from orthonym.rules import esters, seniority
    monkeypatch.setattr(esters, "name_ester", lambda mol, match: None)
    mol = Chem.MolFromSmiles("CC(=O)OCCCN1CCCC1=O")
    assert seniority._acyclic_ester_offered(mol, [(1, 2, 3, 4)]) is False
