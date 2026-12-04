"""A fused ring ketone or pseudoketone written in the hydro-prefix form is never the PIN.

The catalogued hydro cores of the older fused route ('1,3-dihydro-2-benzofuran', '1,2,3,4-tetrahydroquinoline') used
to carry a ring C=O as '1,3-dihydro-2-benzofuran-3-one' or '6-acetyl-1,2,3,4-tetrahydroquinolin-2-one' with the PIN
label, beside twins of the same rings named with added hydrogen ('3,4-dihydroquinolin-2(1H)-one'). The PIN
accommodates the suffix by added hydrogen: 'Added indicated hydrogen' (the Blue Book), "This method is preferred
over the use of nondetachable hydro prefixes for preferred IUPAC names"; pseudoketones
'quinolin-2(1H)-one (PIN) (not 1,2-dihydroquinolin-2-one)'; '2-phenyl-1H-isoindole-1,3(2H)-dione (PIN)'.
The hydro-prefix name stays a valid name below the PIN.
"""
import pytest

from orthonym.cli import _tiered_namer


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [
    # the bare symmetric parent: the suffix takes locant 1 and added hydrogen
    ("O=C1OCc2ccccc21", "2-benzofuran-1(3H)-one"),
    # a second ketone C=O in a substituent used to send these rows to the hydro-prefix form
    ("O=C1OCc2ccc(C(C)=O)cc21", "6-acetyl-2-benzofuran-1(3H)-one"),
    ("O=C1OC(CC(=O)c3ccccc3)c2ccccc21", "3-(2-oxo-2-phenylethyl)-2-benzofuran-1(3H)-one"),
    ("O=C1CCc2cc(C(C)=O)ccc2N1", "6-acetyl-3,4-dihydroquinolin-2(1H)-one"),
    ("O=C1Cc2cc(C(C)=O)ccc2O1", "5-acetyl-1-benzofuran-2(3H)-one"),
    ("CC(=O)CN1C(=O)c2ccccc2C1=O", "2-(2-oxopropyl)-1H-isoindole-1,3(2H)-dione"),
    ("O=C1Nc2ccc(C(C)=O)cc2C1=O", "5-acetyl-1H-indole-2,3-dione"),
    ("O=C1COc2ccccc2O1", "1,4-benzodioxin-2(3H)-one"),
    # unchanged: the parent's indicated hydrogen already sits at the carbonyl carbon, or added hydrogen as before
    ("O=C1CCc2ccccc21", "2,3-dihydro-1H-inden-1-one"),
    ("CC(=O)c1ccc2c(c1)CCC2=O", "5-acetyl-2,3-dihydro-1H-inden-1-one"),
    ("O=C1CCc2ccccc2N1", "3,4-dihydroquinolin-2(1H)-one"),
    ("CN1C(=O)c2ccccc2C1=O", "2-methyl-1H-isoindole-1,3(2H)-dione"),
    # the indicated hydrogen moved to the ketone carbon: a PIN form whose hydro locants are not the catalogued core's
    # ('1,2-dihydro-3H-indol-3-one (PIN)', the Blue Book), with a second C=O in a substituent
    ("CC(=O)c1ccc2NC(=O)Cc2c1", "5-acetyl-1,3-dihydro-2H-indol-2-one"),
    ("CC(=O)c1ccc2NCC(=O)c2c1", "5-acetyl-1,2-dihydro-3H-indol-3-one"),
    ("CC(=O)c1ccc2CC(=O)Cc2c1", "5-acetyl-1,3-dihydro-2H-inden-2-one"),
    ("CC(=O)c1ccc2OCCC(=O)c2c1", "6-acetyl-2,3-dihydro-4H-1-benzopyran-4-one"),
    ("CC(=O)c1ccc2SCCC(=O)c2c1", "6-acetyl-2,3-dihydro-4H-1-benzothiopyran-4-one"),
    ("CC(=O)c1ccc2COC(=O)Cc2c1", "6-acetyl-1,4-dihydro-3H-2-benzopyran-3-one"),
    ("CC(=O)c1cnc2NC(=O)Cc2c1", "5-acetyl-1,3-dihydro-2H-pyrrolo[2,3-b]pyridin-2-one"),
    ("CC(=O)CN1C(=O)Cc2ccccc21", "1-(2-oxopropyl)-1,3-dihydro-2H-indol-2-one"),
    ("O=C1C[C@@H](c2ccc(O)cc2)Oc2cc(O)cc(O)c21",
     "(2S)-5,7-dihydroxy-2-(4-hydroxyphenyl)-2,3-dihydro-4H-1-benzopyran-4-one"),
    # a ring ketone and a chain ketone: the ring is the parent, the suffix takes added hydrogen
    ("O=C(c1ccccc1)C1Oc2ccccc2C1=O", "2-benzoyl-1-benzofuran-3(2H)-one"),
])
def test_the_ring_ketone_takes_added_hydrogen_as_the_pin(opsin_gate, smiles, name):
    for tier in ("pin", "best-effort"):
        row = _tiered_namer("pin", tier).name_tiered(smiles)
        assert (row["name"], row["tier"], row["is_pin"]) == (name, "pin_verified", True), tier


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [
    # no producer builds the added-hydrogen name of these yet: the hydro-prefix name ships below the PIN
    ("O=C1CCCCC1N1C(=O)c2ccccc2C1=O", "2-(2-oxocyclohexyl)-2,3-dihydro-1H-isoindole-1,3-dione"),
    # an isotope label inside a prefix, and one on the parent itself, keep the record of the parent and suffix
    ("COC[C@@H]1CCCN1S(=O)(=O)C2=CC3=C(C=C2)N(C(=O)C3=O)CC4=CC=C(C=C4)OCC[18F]",
     "1-({4-[2-(18F)fluoroethoxy]phenyl}methyl)-5-[(2S)-2-(methoxymethyl)pyrrolidine-1-sulfonyl]-2,3-dihydro-1H-"
     "indole-2,3-dione"),
    # the core drops its final 'e' before '-one' ('...tetrahydroquinolin-2-one'), with a label in a substituent
    ("O=C1CCCCC1N1C(=O)CCc2cc(OCC[18F])ccc21",
     "6-[2-(18F)fluoroethoxy]-1-(2-oxocyclohexyl)-1,2,3,4-tetrahydroquinolin-2-one"),
    ("O=C1CCCCC1([2H])N1C(=O)CCc2ccccc21", "1-[2-oxo(1-2H)cyclohexyl]-1,2,3,4-tetrahydroquinolin-2-one"),
    ("O=C1CCCCC1C1Oc2cc(OCC[18F])ccc2OC1=O", None),
    ("[2H]C([2H])([2H])C(=O)c1ccc2NC(=O)CCc2c1", "6-(2H3)acetyl-1,2,3,4-tetrahydroquinolin-2-one"),
    # labels on the parent itself (the name below the PIN is not asserted: its suffix locant is not the lowest)
    ("[2H]C1([2H])OC(=O)c2ccccc21", None),
    ("[2H]C1([2H])Oc2ccccc2OC1=O", None),
])
def test_the_hydro_prefix_form_is_never_the_pin(opsin_gate, smiles, name):
    assert _tiered_namer("pin", "pin").name_tiered(smiles)["tier"] == "abstain"
    row = _tiered_namer("pin", "best-effort").name_tiered(smiles)
    assert row["is_pin"] is False and row["tier"] != "pin_verified"
    assert name is None or row["name"] == name
