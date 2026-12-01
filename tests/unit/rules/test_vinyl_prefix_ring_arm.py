"""An unsaturated chain prefix that carries a ring ('1-(4-hydroxycyclohexyl)prop-1-en-2-yl') is built by the aryl-vinyl
producer (assembly/substituent_naming._name_aryl_vinyl_substituent). Its ring arm is named like the ring of every other
ring-bearing prefix: the ring chokepoint first, then the strict ring-yl producer (strict_ring_prefix), so a decorated
ring arm (the book's substituent prefix '4-hydroxycyclohexyl', (the Blue Book)) gets its preferred
prefix and the name its PIN.

The lone E/Z descriptor of the prefix carries its locant. (the Blue Book): descriptors "are preceded by a
numerical or letter locant to describe the position of the stereogenic unit when such locants are present". The
book's preferred names cite '[(1E)-1-chloroprop-1-en-1-yl]', and on a two-carbon chain '(1Z)-1,2-dibromo-1-chloro-2-
iodoethene' and '(1E)-1-[...]methanimine' (beside the bare '(E)-1-[...]' form it does not prefer); two bare
'ethen-1-yl' examples among its ring-and-chain compounds are outweighed by the rule and these."""
import pytest

pytestmark = pytest.mark.opsin_gate


def _pin_row(smiles):
    from orthonym.cli import _tiered_namer
    return _tiered_namer("pin", "pin").name_tiered(smiles)


@pytest.mark.parametrize("smiles,name", [
    ("OC(=O)c1ccc(cc1)C(C)=CC1CCC(O)CC1", "4-[1-(4-hydroxycyclohexyl)prop-1-en-2-yl]benzoic acid"),
    ("OC(=O)c1ccc(cc1)C=CC1CCC(O)CC1", "4-[2-(4-hydroxycyclohexyl)ethen-1-yl]benzoic acid"),
    ("OC(=O)c1ccc(cc1)C(C)=CC1CCC(O)C(OC)C1",
     "4-[1-(4-hydroxy-3-methoxycyclohexyl)prop-1-en-2-yl]benzoic acid"),
    ("OC(=O)c1ccc(cc1)C=CC1CCC(=O)CC1", "4-[2-(4-oxocyclohexyl)ethen-1-yl]benzoic acid"),
    ("OC(=O)c1ccc(cc1)C=CC1CCC(N)CC1", "4-[2-(4-aminocyclohexyl)ethen-1-yl]benzoic acid"),
    ("OC(=O)c1ccc(cc1)C=CC12CC3CC(CC(C3)C1)C2", "4-[2-(adamantan-1-yl)ethen-1-yl]benzoic acid"),
    ("OC(=O)c1ccc(cc1)C=CC=CC1CCC(O)CC1", "4-[4-(4-hydroxycyclohexyl)buta-1,3-dien-1-yl]benzoic acid"),
    ("OC(=O)c1ccc(cc1)C#CC1CCC(O)CC1", "4-[(4-hydroxycyclohexyl)ethynyl]benzoic acid"),
    ("OC(=O)c1ccc(cc1)C(=CC1CCC(O)CC1)C1CCC(O)CC1", "4-[1,2-bis(4-hydroxycyclohexyl)ethen-1-yl]benzoic acid"),
    # a fused heteroarene arm the chokepoint declines
    ("CC1=CC=C(C=C1)N2C(=NC3=C(C2=O)C=C(C=C3)I)C=CC4=C(N(C5=CC=CC=C54)C)C",
     "2-[2-(1,2-dimethyl-1H-indol-3-yl)ethen-1-yl]-6-iodo-3-(4-methylphenyl)quinazolin-4(3H)-one"),
])
def test_a_ring_arm_the_chokepoint_declines_gets_the_strict_prefix(smiles, name):
    row = _pin_row(smiles)
    assert (row["name"], row["tier"]) == (name, "pin_verified"), row


@pytest.mark.parametrize("smiles,name", [
    # a prefix name that cites the double-bond locant: the descriptor cites it too
    ("OC(=O)c1ccc(cc1)/C(C)=C/C1CCC(O)CC1", "4-[(1E)-1-(4-hydroxycyclohexyl)prop-1-en-2-yl]benzoic acid"),
    ("OC(=O)c1ccc(cc1)/C(C)=C/c1ccccc1", "4-[(1E)-1-phenylprop-1-en-2-yl]benzoic acid"),
    ("OC(=O)c1ccc(cc1)/C(C)=C/c1c(C)n(C)c2ccccc12",
     "4-[(1E)-1-(1,2-dimethyl-1H-indol-3-yl)prop-1-en-2-yl]benzoic acid"),
    # a two-carbon chain too: its locants are present in the name
    ("OC(=O)c1ccc(cc1)/C=C/c1ccccc1", "4-[(1E)-2-phenylethen-1-yl]benzoic acid"),
    ("OC(=O)c1ccc(cc1)/C=C/C1CCC(O)CC1", "4-[(1E)-2-(4-hydroxycyclohexyl)ethen-1-yl]benzoic acid"),
])
def test_the_lone_descriptor_cites_the_locant_the_prefix_name_cites(smiles, name):
    row = _pin_row(smiles)
    assert (row["name"], row["tier"]) == (name, "pin_verified"), row


@pytest.mark.parametrize("smiles,name", [
    ("OC(=O)c1ccc(cc1)C(C)=CC1CCCCC1", "4-(1-cyclohexylprop-1-en-2-yl)benzoic acid"),
    ("OC(=O)c1ccc(cc1)C(C)=Cc1ccc(O)cc1", "4-[1-(4-hydroxyphenyl)prop-1-en-2-yl]benzoic acid"),
    ("OC(=O)c1ccc(cc1)C=CC1CCOCC1", "4-[2-(oxan-4-yl)ethen-1-yl]benzoic acid"),
    ("OC(=O)c1ccc(cc1)C=CN1CCCCC1", "4-[2-(piperidin-1-yl)ethen-1-yl]benzoic acid"),
])
def test_an_arm_the_chokepoint_names_keeps_its_name(smiles, name):
    row = _pin_row(smiles)
    assert (row["name"], row["tier"]) == (name, "pin_verified"), row


@pytest.mark.parametrize("tier", ["valid", "best-effort"])
def test_a_wider_tier_gives_the_same_pin(tier):
    """The wider tiers ask the same producer: the fused-arm row was a von Baeyer name there before
    ('2,4-diazabicyclo[4.4.0]deca-...'), and now carries the PIN of the default tier."""
    from orthonym.cli import _tiered_namer
    smiles = "CC1=CC=C(C=C1)N2C(=NC3=C(C2=O)C=C(C=C3)I)C=CC4=C(N(C5=CC=CC=C54)C)C"
    row = _tiered_namer("pin", tier).name_tiered(smiles)
    assert (row["name"], row["tier"]) == (
        "2-[2-(1,2-dimethyl-1H-indol-3-yl)ethen-1-yl]-6-iodo-3-(4-methylphenyl)quinazolin-4(3H)-one",
        "pin_verified"), row


def test_without_the_strict_producer_the_arm_gives_no_pin(monkeypatch):
    """The arm reaches the PIN label only through the strict ring-yl producer: with that producer silenced, the name
    the PIN tier can still build (if any) is not labelled a PIN."""
    import orthonym.assembly.strict_ring_prefix as srp
    monkeypatch.setattr(srp, "strict_ring_substituent_name", lambda *a, **k: None)
    monkeypatch.setattr(srp, "_cached_strict_name", lambda *a, **k: None)
    row = _pin_row("OC(=O)c1ccc(cc1)C(C)=CC1CCC(O)CC1")
    assert row["tier"] != "pin_verified", row
