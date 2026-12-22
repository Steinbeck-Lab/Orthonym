"""Substituted 'methyl' and 'methoxy' units in the reader of the PIN re-run certificate
(``assembly.pin_rerun.rerun_name_certified``, ``validation.spelling.coverage._substituted_methyl_unit``). Such a unit
has one position, so it is read when its single prefix is one whose preferred spelling the reader can tell; any other
spelling stays unread and its name keeps the label below the PIN."""
import pytest

from orthonym.cli import _tiered_namer
from orthonym.validation.spelling.coverage import name_coverage


@pytest.mark.unit
@pytest.mark.parametrize("name", [
    "4-(trifluoromethyl)benzoic acid",
    "4-(dichloromethyl)benzoic acid",
    "4-(fluoromethoxy)benzoic acid",
    "4-(hydroxymethyl)benzoic acid",
    "4-(carboxymethyl)benzoic acid",      # '3-[2,3-bis(carboxymethyl)naphthalen-1-yl]propanoic acid (PIN)'
    "4-(cyanomethyl)benzoic acid",        # '4-(cyanomethyl)heptanedinitrile (PIN)'
    "4-(cyclopropylmethyl)benzoic acid",
    "4-[(cyclohex-1-en-1-yl)methyl]benzoic acid",
    "4-[(naphthalen-2-yl)methyl]benzoic acid",
    "4-[(2,4-dichlorophenyl)methoxy]benzoic acid",
    "4-[bis(4-chlorophenyl)methyl]benzoic acid",
    "4-[(morpholin-4-yl)methyl]benzoic acid",
    "4-{[(5-nitropyridin-2-yl)amino]methyl}benzoic acid",
    "4-[(acetyloxy)methyl]benzoic acid",
])
def test_a_substituted_methyl_unit_is_read(name):
    assert name_coverage(name).full, name_coverage(name)


@pytest.mark.unit
@pytest.mark.parametrize("name", [
    # 'benzyl (preferred prefix) phenylmethyl', 'benzyloxy (preferred prefix)': they "cannot be substituted"
    "4-(phenylmethyl)benzoic acid",
    "4-(phenylmethoxy)benzoic acid",
    "4-[(phenyl)methyl]benzoic acid",
    "4-[(cyclohexyl)methyl]benzoic acid",          # the book writes 'cyclohexylmethyl'
    # a flat compound prefix read as two sibling prefixes
    "4-(phenylmethoxymethyl)benzoic acid",
    "4-(chloromethoxymethyl)benzoic acid",
    "4-(chlorophenylmethyl)benzoic acid",
    # two prefixes on one unit: their order and marks are not read here (the PIN form stays unread, the safe side)
    "4-[chloro(fluoro)methyl]benzoic acid",
    "4-[hydroxy(methyl)methyl]benzoic acid",
    # a chain or an acyl group on the carbon: a longer chain ('2-amino-2-oxoethyl')
    "4-[(propan-2-yl)methyl]benzoic acid",
    "4-[(prop-2-en-1-yl)methyl]benzoic acid",
    "4-(benzylmethyl)benzoic acid",
    "4-[(benzoyl)methyl]benzoic acid",
    "4-[(cyclohexanecarbonyl)methyl]benzoic acid",
    "4-(carbamoylmethyl)benzoic acid",
    "4-(formylmethyl)benzoic acid",
    "4-[(cyclohexylidene)methyl]benzoic acid",
    "4-(hydroxymethoxy)benzoic acid",
])
def test_these_methyl_units_stay_unread(name):
    assert not name_coverage(name).full


@pytest.mark.unit
@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles,expected", [
    ("CO[C@H](CCCC(C)C)c1ccc(CO)cc1O", "5-(hydroxymethyl)-2-[(1R)-1-methoxy-5-methylhexyl]phenol"),
    ("CC(C)(C)c1ccc(C(CBr)OC(F)(F)F)cc1", "1-[2-bromo-1-(trifluoromethoxy)ethyl]-4-tert-butylbenzene"),
    ("Clc1ccc(COC(Cn2ccnc2)c2ccc(Cl)cc2Cl)cc1",
     "1-{2-[(4-chlorophenyl)methoxy]-2-(2,4-dichlorophenyl)ethyl}-1H-imidazole"),
])
def test_a_kept_rerun_name_with_a_substituted_methyl_is_the_pin(smiles, expected):
    row = _tiered_namer("pin", "pin").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (expected, "pin_verified"), row


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles", [
    "[O-][N+](=O)c1ccc(Nc2ccc([C@H](OC(F)(F)F)CCCC(C)C)cc2)cc1",
    "CCCc1ccc(Nc2ccc([C@H](OC(F)(F)F)CCCC(C)C)cc2)cc1",
    "[O-][N+](=O)c1ccc(Nc2ccc([C@H](OCF)CCCC(C)C)cc2)cc1",
    "[O-][N+](=O)c1ccc(Nc2ccc([C@H](OC)CCCC(C)C)c(CCl)c2)cc1C",
])
def test_a_diarylamine_is_not_certified_through_a_methyl_unit(smiles):
    """Where an amine nitrogen joins two aromatic rings the parent between them is the choice made before the book's
    tie-break (lead L-AMINETIE): '4-[(1R)-5-methyl-1-(trifluoromethoxy)hexyl]-N-(4-nitrophenyl)aniline' cites '4,N', the
    PIN 'N-{4-[...]phenyl}-4-nitroaniline' 'N,4' (the Blue Book "the locant set 'N,3' in the PIN is
    lower than '3,N'"). A methyl/methoxy unit read here must not certify that choice."""
    from orthonym import Orthonym
    row = Orthonym().name_tiered(smiles)
    assert row["tier"] != "pin_verified" and not row["is_pin"], row


@pytest.mark.opsin_gate
def test_the_diarylamine_guard_still_stands():
    """'N-(4-chlorophenyl)-4-[(1R)-5-methyl-1-(trifluoromethoxy)hexyl]aniline' is the PIN (the order of citation puts
    'N' first), but the guard above keeps it below the PIN while the parent choice between two amine-joined rings is
    the one made before the book's tie-break. The guard is lifted only where the certificate can see that the keys of
    the parent choice decided (lead L-AMINETIE); then this row moves to the PINs."""
    from orthonym import Orthonym
    row = Orthonym().name_tiered("Clc1ccc(Nc2ccc([C@H](OC(F)(F)F)CCCC(C)C)cc2)cc1")
    assert row["tier"] != "pin_verified", row

