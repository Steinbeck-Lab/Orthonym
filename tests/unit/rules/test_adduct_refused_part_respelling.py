"""A mixture whose joined name the exit gate refused is offered, last, its parts re-spelled to the drawing.

Best-effort names the zwitterion part NCCN(CC[NH3+])C(=S)[S-] alone as the neutral 'bis(2-aminoethyl)carbamodithioic
acid': the same full InChIKey, another drawing. Joined into the mixture name, the exit gate refuses it (OPSIN reads
another drawing; the whole-name round trip fails on the protonation sites), and the drawn-respelling step
(``rules.adduct_drawn_respelling``) was only offered to mixtures that must reproduce their drawing for another reason.
The last offer of ``assembly.drawn_adduct_offer`` names such a molecule once more with that step admitted, so the
zwitterion part takes the spelling of its drawn charges (the complete tier's spelling of that part)."""
import pytest

from orthonym import Orthonym
from orthonym.cli import _emit_tier_flags
from orthonym.jvm_budget import jvm_slots

pytestmark = pytest.mark.opsin_gate

MIXTURE = "C(CN(CCN)C(=S)S)[NH3+].C(CN(CCN)C(=S)[S-])[NH3+].C(CNCCN)N"


def test_the_zwitterion_part_takes_its_drawn_spelling():
    with jvm_slots(1, purpose="adduct-refused-part"):
        row = Orthonym(style="pin", **_emit_tier_flags("best-effort")).name_tiered(MIXTURE)
    assert row["tier"] == "systematic_verified", row
    assert row["name"].endswith(
        "—1-amino-2-{(2-azaniumylethyl)[sulfanylidene(sulfido)methyl]amino}ethane (1/1/1)"), row["name"]
