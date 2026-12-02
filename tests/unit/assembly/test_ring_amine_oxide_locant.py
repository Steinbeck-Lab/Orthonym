"""A ring amine oxide (a saturated ring N+-O-) cites the ring number of its nitrogen, as the aromatic and imine ring
N-oxides do: assembly/composer.py `_name_aliphatic_n_oxide` with assembly/n_oxide_locant.py.

Where the book writes the oxide of a ring heteroatom by functional class it cites the ring number ('1,2-thiazinane
1-oxide', the Blue Book); the italic 'N' names a chain amine nitrogen ('N,N-dimethylmethanamine N-oxide (PIN)',
the Blue Book). The base amine is numbered first and the oxide takes its nitrogen's number, as the azoxy names
add 'oxide' to the azo name 'preceded by a locant 1 or 2' ('1-(1-chloronaphthalen-2-yl)-2-phenyldiazene 2-oxide (PIN)',
the Blue Book). A ring N is no amine suffix: the ring N-oxide spelling checks judge the name (its parent carries
no suffix), so a molecule those checks cannot read keeps the italic name below the PIN.
"""
import pytest

pytestmark = [pytest.mark.unit, pytest.mark.opsin_gate]


def _named(smiles, tier="pin"):
    from orthonym.cli import _tiered_namer
    return _tiered_namer("pin", tier).name_tiered(smiles)


@pytest.mark.parametrize("smiles, name", [
    ("C[N+]1([O-])CCCCC1", "1-methylpiperidine 1-oxide"),
    ("C[N+]1([O-])CCOCC1", "4-methylmorpholine 4-oxide"),
    ("[O-][N+]1(CCN(CC1)c1ccc(cc1)[N+](=O)[O-])C", "1-methyl-4-(4-nitrophenyl)piperazine 1-oxide"),
    ("C[N+](C)(C)[O-]", "N,N-dimethylmethanamine N-oxide"),                      # a chain amine is unchanged
])
def test_the_pin_tier_names_the_ring_amine_oxide_by_its_number(smiles, name):
    row = _named(smiles)
    assert (row["name"], row["tier"]) == (name, "pin_verified"), row


@pytest.mark.parametrize("smiles, name", [
    # another suffix on the parent: the oxide is the senior group, so the name is no PIN
    ("C[N+]1([O-])CCC(CC1)C(=O)OC", "methyl 1-methylpiperidine-4-carboxylate 1-oxide"),
    # an azide or an isocyanide elsewhere is read too (it used to hide the suffix from the checks)
    ("[O-][N+]1(CCC(CC1)C(O)=O)c1ccc(cc1)N=[N+]=[N-]", "1-(4-azidophenyl)piperidine-4-carboxylic acid 1-oxide"),
    ("[O-][N+]1(CCC(=O)CC1)c1ccc(cc1)[N+]#[C-]", "1-(4-isocyanophenyl)piperidin-4-one 1-oxide"),
    ("OC(=O)c1cc[n+]([O-])c(c1)-c1ccc(cc1)N=[N+]=[N-]", "2-(4-azidophenyl)pyridine-4-carboxylic acid 1-oxide"),
    ("[O-][N+]1=CCCC1(C(O)=O)c1ccc(cc1)N=[N+]=[N-]",
     "2-(4-azidophenyl)-3,4-dihydro-2H-pyrrole-2-carboxylic acid 1-oxide"),
])
def test_a_ring_n_oxide_with_another_suffix_stays_below_the_pin(smiles, name):
    assert _named(smiles)["tier"] != "pin_verified"
    row = _named(smiles, "best-effort")
    assert (row["name"], row["tier"]) == (name, "systematic_verified"), row


def test_an_oxide_on_a_ring_nitrogen_of_a_substituent_takes_no_number():
    """No ring number of the parent belongs to that nitrogen: the name keeps another spelling, below the PIN."""
    import re
    smiles = "C1CC[N+](C1)(C2=CC=C(C=C2)N)[O-]"
    assert _named(smiles)["tier"] != "pin_verified"
    assert not re.search(r"\d+'*-oxide", _named(smiles, "best-effort")["name"])


@pytest.mark.parametrize("smiles, name", [
    # the N-oxide component is cited first: amine and imine oxides rank with the zwitterions, before the acids and
    # every other class (adduct components 'in the order of seniority of classes')
    ("C[N+]1([O-])CCCCC1.CS(=O)(=O)O", "1-methylpiperidine 1-oxide\u2014methanesulfonic acid (1/1)"),
    ("C[N+]1([O-])CCOCC1.OCC", "4-methylmorpholine 4-oxide\u2014ethanol (1/1)"),
    ("[O-][n+]1ccccc1.OC(=O)c1ccccc1", "pyridine 1-oxide\u2014benzoic acid (1/1)"),
    ("C[N+](C)(C)[O-].OC(=O)c1ccccc1", "N,N-dimethylmethanamine N-oxide\u2014benzoic acid (1/1)"),
])
def test_an_n_oxide_component_is_cited_first(smiles, name):
    row = _named(smiles)
    assert (row["name"], row["tier"]) == (name, "pin_verified"), row


@pytest.mark.parametrize("smiles", [
    "C[N+]1([O-])CCC(CC1)C#[N+][O-]",            # a nitrile oxide beside the ring oxide: no PIN is shown for it
    "[O-][N+]#Cc1cc[n+]([O-])cc1",
    # a second N-oxide (an imine oxide) in the component: the ring number is not used
    "C[C@@H]1C[C@@H](CC2=[N+]([O-])CCCC2)[C@H]2CCC[N+](C)([O-])[C@@H]2C1",
])
def test_two_oxides_in_one_component_stay_below_the_pin(smiles):
    assert _named(smiles)["tier"] != "pin_verified"
    assert _named(smiles, "best-effort")["tier"] != "pin_unverified"
