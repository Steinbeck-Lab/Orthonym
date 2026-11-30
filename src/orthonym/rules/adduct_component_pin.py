"""An adduct name is a PIN only when each of its organic components is named by its PIN.

 "Organic adducts" (the Blue Book): "Names are formed by citing the names of individual compounds in the
order of the formula connected by long (em) dashes"; 'ethanol—pyridine (1/1) (PIN)' (:4661); (:4667)
"Although organic components are preferred IUPAC names,...". The adduct producer names a component with the wider
tiers' fallback when the default tier declines it ('2,3,4,5,6-pentafluorophenol', '1-carbamimidoyl-3,5-dimethyl-1H-
pyrazole'), and inside the adduct naming the component's own final label checks do not run; a component whose name
the PIN spelling checks reject is no PIN, so the adduct that cites it keeps its name below the PIN label. So is a
component whose name the PIN vocabulary check rejects (``rules.pin_vocabulary.non_pin_vocabulary``: a characteristic
group cited as a prefix that the component alone expresses as its suffix, '1-aminopiperazine' for the PIN
'piperazin-1-amine',:26213, 'piperidin-1-amine (PIN)':26217). That check reads a name as a whole, so on the
adduct name it sees the acid beside the part ('acetic acid—1-aminopiperazine (1/1)') and passes; it is asked of the
component name alone.
"""
from __future__ import annotations

from typing import Optional


def note_non_pin_component(frag_smi: str, style: str, name: Optional[str], fallback: bool) -> Optional[str]:
    """``name`` unchanged; it is recorded as a non-PIN fragment of the adduct being named when the PIN spelling checks
    or the PIN vocabulary check reject it as the name of the component alone. (Inside a larger naming the component's
    own final label checks do not run, so the adduct would otherwise cite a non-PIN component under a PIN label.)
    Only a PIN-style naming is
    judged: the isotope route names the unlabelled parent at ``style='systematic'`` ('ethan-1-ol' for '(2-13C)ethan-1-ol',
    which keeps its locant, the Blue Book), and that name is no PIN spelling to check. No second naming is made:
    ``fallback`` is kept for the caller's signature only."""
    if not name or style != "pin":
        return name
    try:
        from rdkit import Chem
        from orthonym.rules.pin_vocabulary import non_pin_vocabulary
        from orthonym.validation.pin_spelling import check_pin_spelling
        frag = Chem.MolFromSmiles(frag_smi)
        if frag is None or frag.GetNumHeavyAtoms() <= 1:
            return name
        from orthonym.metrics.provenance import record_non_pin_fragment, record_non_pin_label
        if non_pin_vocabulary(name, label_forms=False) is not None or check_pin_spelling(frag, name):
            record_non_pin_fragment(name)
        elif non_pin_vocabulary(name) is not None:
            # a vocabulary form that lowers the label only (``label_forms``): recorded as a label, as for the name of
            # a lone molecule (``metrics.provenance.name_carries_non_pin_part``)
            record_non_pin_label(name)
    except Exception:  # noqa: BLE001 -- no answer: no label change from the checks
        pass
    return name
