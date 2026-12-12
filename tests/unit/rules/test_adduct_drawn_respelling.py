"""A mixture whose component name describes another drawing of the component is re-spelled, not declined.

A component of an adduct is verified alone to its full standard InChIKey, which does not see where a charge or a
mobile hydrogen sits: 'methylcarbamothioate' is read as the O-anion of an S-anion drawing, 'propylcarbamothioic acid'
as the O-acid of an S-acid. A mixture with an ion or a metal atom must reproduce the drawing (OPSIN balances the
charges of such parts itself), so these PubChem mixtures were declined since 1.2.0, although another spelling of the
same component reads back as drawn: the names below are the ones 1.1.0 shipped. A mixture of an organic part with an
inorganic one has no preferred IUPAC name (the Blue Book), so the label is systematic_verified.
"""
import pytest

pytestmark = pytest.mark.opsin_gate


@pytest.fixture(scope="module")
def namer():
    from orthonym import Orthonym
    return Orthonym(general_fallback=True, general_fallback_unverified=True, allow_aromatic_general=True)


@pytest.mark.parametrize("smiles,expected", [
    # PubChem 20346669: the parts read back by their keys, the whole name puts the charge on O
    ("CNC(=O)[S-].CNC(=O)[S-].CNC(=O)[S-].[Sb+3]", "(methylamino)(oxo)(sulfido)methane—antimony(3+) (3/1)"),
    # PubChem 88073913: the thio acid word is read as the O-acid
    ("CCCNC(=O)S.[Sn]", "1-{[oxo(sulfanyl)methyl]amino}propane—tin (1/1)"),
    # PubChem 101978336
    ("O.[O-][P+]([O-])([O-])[O-].[Sb+3]", "1,1,1,1-tetraoxido-1-phosphamethan-1-ium—antimony(3+)—water (1/1/1)"),
])
def test_the_drawn_form_is_named(namer, smiles, expected):
    from rdkit import Chem

    from orthonym.rules.adducts import _parse_reproduces_depiction
    row = namer.name_tiered(smiles)
    assert row["name"] == expected and row["tier"] == "systematic_verified", row
    assert _parse_reproduces_depiction(expected, Chem.MolFromSmiles(smiles))


def test_a_mixture_that_reads_back_as_drawn_keeps_its_name(namer):
    # the step runs only after every other spelling failed: a name that ships is not re-spelled
    row = namer.name_tiered("CC(=O)[O-].[Na+]")
    assert row["name"] == "sodium acetate", row


def test_tried_spellings_leave_no_label_when_nothing_reads_back(monkeypatch):
    from rdkit import Chem

    from orthonym.metrics import provenance as pv
    from orthonym.rules import adduct_drawn_respelling as dr
    from orthonym.rules import adducts
    monkeypatch.setattr(adducts, "_component_spellings", lambda smi, primary, style, flags: [(1, "methane")])
    monkeypatch.setattr(adducts, "_parse_reproduces_depiction", lambda name, mol: False)
    before = pv.get_provenance()
    ordered = [("CNC(=O)[S-]", 3), ("[Sb+3]", 1)]
    named = [("methylcarbamothioate", 3), ("antimony(3+)", 1)]
    mol = Chem.MolFromSmiles("CNC(=O)[S-].CNC(=O)[S-].CNC(=O)[S-].[Sb+3]")
    assert dr._drawn_respelling_once(ordered, named, mol, "pin", {}) is None
    assert pv.get_provenance() == before


# PubChem 160633150: three copies of one molecule; OPSIN reads one or two copies of its fused name and nothing for three
THREE_COPIES = ("CC1(C(=N[C@]2(COC([C@H]2S1(=O)=O)CF)C3=C(C=CC(=C3)[N+](=O)[O-])F)N)C.CC1(C(=N[C@]2(COC([C@H]2S1(=O)=O)CF)C3=C(C=CC(=C3)[N+](=O)[O-])F)N)C.CC1(C(=N[C@]2(COC([C@H]2S1(=O)=O)CF)C3=C(C=CC(=C3)[N+](=O)[O-])F)N)C")  # noqa: E501


def test_repeated_copies_take_a_spelling_opsin_reads_together(namer):
    from rdkit import Chem

    from orthonym.rules.adducts import _reads_back_as
    row = namer.name_tiered(THREE_COPIES)
    assert row["tier"] == "systematic_verified" and "azabicyclo" in row["name"], row
    assert _reads_back_as(row["name"], Chem.MolToSmiles(Chem.MolFromSmiles(THREE_COPIES)))


def test_repeated_copies_respelling_only_in_a_best_effort_request():
    from orthonym.rules.adduct_drawn_respelling import repeated_copies_respelling
    assert repeated_copies_respelling("CCO", "ethanol", 3, "CCO.CCO.CCO", "pin", {}) is None
