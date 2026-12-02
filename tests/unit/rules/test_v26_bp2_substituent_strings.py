""" (L3): malformed substituent-string bugs.

(accuracy, whole-class): parent_to_prefix must FAIL CLOSED (return None) on a
functional-parent residue it cannot express as a '+yl' prefix, instead of
fabricating 'isothiocyanic acidyl' / 'ethyl formatyl' / 'prop-2-enalyl'. BB
(acid-as-substituent is 'carboxy', never '«acid»yl') + note (p).

(coverage): the terminal pseudohalides -N=C=O / -N=C=S / -N#C / -S-C#N are
always cited as prefixes (isocyanato / isothiocyanato / isocyano / thiocyanato) in
PINs — BB (the Blue Book). name_substituent_fragment now detects
them structurally and returns the authoritative prefix.
"""
import pytest

from orthonym.namer import Orthonym
from orthonym.assembly.substituent_naming import (
    ATTACH_LOCANT_UNKNOWN, parent_to_prefix)


@pytest.fixture(scope="module")
def namer_pin():
    return Orthonym(style="pin")


@pytest.mark.parametrize("smiles,expected", [
    # pseudohalide-on-ring coverage wins (were garbage -> now correct PIN)
    ("O=C(O)c1ccccc1N=C=S", "2-isothiocyanatobenzoic acid"),
    ("O=C(O)c1ccccc1N=C=O", "2-isocyanatobenzoic acid"),
    # bonus: declining the bad ester-substituent promotes the ester to
    # principal group -> correct carboxylate PIN.
    ("CCOC(=O)C1(c2ccccc2)CCN(C)CC1", "ethyl 1-methyl-4-phenylpiperidine-4-carboxylate"),
])
def test_bp2_coverage_wins(namer_pin, smiles, expected):
    assert namer_pin.name(smiles) == expected


@pytest.mark.parametrize("smiles,expected", [
    # target (the Blue Book verbatim, PIN): the CHAIN-borne
    # thiocyanate -S-C#N is the 'thiocyanato' prefix, PARENTHESIZED (BB
    # '3-(thiocyanato)propanethioate'). The chain substituent path went
    # through substituent_enumerator, which named -S-C#N 'cyanosulfanyl'
    # (valid, non-PIN); only the sibling substituent_naming detector had the
    # pseudohalide rule.
    ("N#CSCCC(=O)SCC", "S-ethyl 3-(thiocyanato)propanethioate"),
])
def test_thiocyanato_chain_prefix_is_pin(namer_pin, smiles, expected):
    assert namer_pin.name(smiles) == expected


def test_thiocyanato_takes_parens_isothiocyanato_does_not():
    """ 'thiocyanato' is enclosed in PINs (the Blue Book) but its
    N-anchored sibling 'isothiocyanato' is not (isothiocyanatobenzene)."""
    from orthonym.assembly.naming_utils import needs_brackets
    assert needs_brackets("thiocyanato") is True
    assert needs_brackets("isothiocyanato") is False


@pytest.mark.parametrize("smiles", [
    "C=C(C=O)C1CCC(C)C1C=O",         # was 'prop-2-enalyl...' garbage
    "CCCC(C)(COC(N)=O)COC(=O)NC(C)C",  # was '...carbamatyl carbamate' garbage
])
def test_bp2_no_fabricated_garbage(namer_pin, smiles):
    """ contract: the fabricated OPSIN-unparseable '+yl' string never appears.

    (The molecule then either fails closed to 'unknown' or the OPSIN gate
    suppresses a wrong candidate; that final outcome is OPSIN-availability
    dependent and verified via diagnose.py, so it is not asserted here — the
    robust, environment-independent invariant is the absence of the garbage.)
    """
    result = namer_pin.name(smiles)
    for garbage in ("acidyl", "formatyl", "enalyl", "carbamatyl", " acidyl"):
        assert garbage not in result, (smiles, result)


def test_rc1_parent_to_prefix_fail_closed():
    """parent_to_prefix declines functional-parent residues (returns None)."""
    assert parent_to_prefix("isothiocyanic acid", chain_length=1, attach_locant=ATTACH_LOCANT_UNKNOWN) is None
    assert parent_to_prefix("ethyl formate", chain_length=1, attach_locant=ATTACH_LOCANT_UNKNOWN) is None
    assert parent_to_prefix("prop-2-enal", chain_length=3, attach_locant=ATTACH_LOCANT_UNKNOWN) is None
    # ...but never touches legitimate hydrocarbon / ring substituent parents:
    assert parent_to_prefix("propane", chain_length=3, attach_locant=ATTACH_LOCANT_UNKNOWN) == "propyl"
    assert parent_to_prefix("pyridine", chain_length=0, attach_locant=ATTACH_LOCANT_UNKNOWN) == "pyridinyl"
    assert parent_to_prefix("ethene", chain_length=2, attach_locant=ATTACH_LOCANT_UNKNOWN) == "ethenyl"
    # Substituent groups derived from parent hydrides with 'ene' or 'yne' endings,
    # (the Blue Book): "for acyclic parent structures, all locants for the free
    # valences, including '1', must be cited." 'prop-1-ene' is the capped molecule of
    # prop-1-en-1-yl, prop-2-en-1-yl and prop-1-en-2-yl alike, so the name cannot give the free
    # valence: the converter declines.
    assert parent_to_prefix("prop-1-ene", chain_length=3, attach_locant=ATTACH_LOCANT_UNKNOWN) is None
