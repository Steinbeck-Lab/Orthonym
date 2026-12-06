"""A ring name cites every saturated position of its mancude parent: by a hydro prefix, indicated hydrogen, added
hydrogen or a suffix.

'Hydro' prefixes "are used to indicate addition and subtraction, respectively, of hydrogen atoms to or from mancude
compounds" (the Blue Book). OPSIN reads a name that leaves a saturated position out back to the right molecule
(it adds the hydrogen), so these names used to ship with the PIN label:
- a saturated monocycle drawn aromatic by RDKit took the mancude retained name: '1,3,5-trimethyl-1,3,5-triazine-
  2,4,6-trione' for the parent '1,3,5-triazinane-2,4,6-trione (PIN)';
- the older fused route left the ring N of an N-substituted ring dione without hydro prefixes:
  '1-(2-oxopropyl)quinoxaline-2,3-dione'; a pair of suffixes needs no hydro prefix only when it "simply removes a
  double bond", '2,3-dihydronaphthalene-1,4-dione (PIN)';
- a free valence at a fusion atom took a hydro prefix: '(decahydronaphthalen-4a-yl)acetic acid'; "When one free
  valence of the 'yl' type is present at a fusion atom, added hydrogen must also be cited in names",
  'naphthalen-4a(2H)-yl (preferred prefix)'.
"""
import pytest

from orthonym.cli import _tiered_namer


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [
    # monocycles: every ring atom carries a suffix or a substituent, no ring double bond
    ("CN1C(=O)N(C)C(=O)N(C)C1=O", "1,3,5-trimethyl-1,3,5-triazinane-2,4,6-trione"),
    ("CN1C(=O)N(SC1=O)C", "2,4-dimethyl-1,2,4-thiadiazolidine-3,5-dione"),
    # fused: the ring N of the dione takes a hydro prefix, as its N-alkyl twin always did
    ("CC(=O)CN1C(=O)C(=O)Nc2ccccc12", "1-(2-oxopropyl)-1,4-dihydroquinoxaline-2,3-dione"),
    ("CC(=O)N1C(=O)c2ccccc2C(=O)N1", "2-acetyl-2,3-dihydrophthalazine-1,4-dione"),
    # the same with a nested enclosing mark in front of the parent, and a parent led by locants: the record keeps
    # only the character in front of the parent, so the name with the hydro prefixes does not contain it
    ("CC(=O)C(Cc1cnc2ccccn12)N1C(=O)C(=O)Nc2ccccc21",
     "1-[1-(imidazo[1,2-a]pyridin-3-yl)-3-oxobutan-2-yl]-1,4-dihydroquinoxaline-2,3-dione"),
    ("CC(=O)C(Cc1cc2ncccc2s1)N1NC(=O)c2ccccc2C1=O",
     "2-[3-oxo-1-(thieno[3,2-b]pyridin-2-yl)butan-2-yl]-2,3-dihydrophthalazine-1,4-dione"),
    ("CC(=O)Cn1ccc2ccc(=O)[nH]c2c1=O", "7-(2-oxopropyl)-1,7-dihydro-1,7-naphthyridine-2,8-dione"),
    # the same route now hands a mono-one to the builder that spells the added hydrogen
    ("CC(=O)CN1C(=O)C=Cc2ccccc21", "1-(2-oxopropyl)quinolin-2(1H)-one"),
    # fusion-atom free valence: added hydrogen
    ("OC(=O)CC12CCCCC1CCCC2", "(octahydronaphthalen-4a(2H)-yl)acetic acid"),
    ("OC(=O)CC12CCCCC1C=CC=C2", "(1,3,4,8a-tetrahydronaphthalen-4a(2H)-yl)acetic acid"),
    # unchanged twins and controls
    ("CN1C(=O)NC(=O)N(C)C1=O", "1,3-dimethyl-1,3,5-triazinane-2,4,6-trione"),
    ("CN1C=CC(=O)N(C)C1=O", "1,3-dimethylpyrimidine-2,4(1H,3H)-dione"),
    ("CN1C=CC=CC1=O", "1-methylpyridin-2(1H)-one"),
    ("CCCN1C(=O)C(=O)Nc2ccccc12", "1-propyl-1,4-dihydroquinoxaline-2,3-dione"),
    ("O=c1[nH]c2ccccc2[nH]c1=O", "1,4-dihydroquinoxaline-2,3-dione"),
    ("O=C1C=CC(=O)c2ccccc12", "naphthalene-1,4-dione"),
    ("CC(=O)CN1C(=O)c2ccccc2C1=O", "2-(2-oxopropyl)-1H-isoindole-1,3(2H)-dione"),
    ("O=C1Nc2ccc(C(C)=O)cc2C1=O", "5-acetyl-1H-indole-2,3-dione"),
    ("OC12CCCCC1CCCC2", "octahydronaphthalen-4a(2H)-ol"),
    # a hydro prefix with no locants modifies every position: 'hexahydro-1H-isoindole-1,3(2H)-dione (PIN)'
    ("O=C1NC(=O)C2CCCCC12", "hexahydro-1H-isoindole-1,3(2H)-dione"),
    ("CN1C(=O)C2CCCCC2C1=O", "2-methylhexahydro-1H-isoindole-1,3(2H)-dione"),
    ("OC(=O)CC12CCCC1CCC2", "(hexahydropentalen-3a(1H)-yl)acetic acid"),
])
def test_every_saturated_ring_position_is_cited(opsin_gate, smiles, name):
    for tier in ("pin", "best-effort"):
        row = _tiered_namer("pin", tier).name_tiered(smiles)
        assert (row["name"], row["tier"], row["is_pin"]) == (name, "pin_verified", True), (tier, row["name"])
