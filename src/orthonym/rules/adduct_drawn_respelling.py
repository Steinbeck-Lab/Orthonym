"""An adduct name with one or two components re-spelled, when no other spelling reproduces the drawn structure.

A component of an adduct is named alone and verified to its full standard InChIKey (``adducts._name_component``).
That key does not see where a mobile hydrogen or a charge sits, so a component name may describe another drawing of
the same compound ('dimethylcarbamothioic acid' is read as the O-acid of an S-acid drawing; 'methylcarbamothioate' as
the O-anion of an S-anion). A mixture with an ion, a metal atom or dihydrogen must reproduce the drawing exactly
(``adducts._parse_reproduces_depiction``: OPSIN balances the charges of such parts itself), so the whole mixture was
declined, although another spelling of the same component -- the engine's recovery name or the universal floor's
(``adducts._component_spellings``), built from the drawn atoms -- keeps the drawn form
('(methylamino)(oxo)(sulfido)methane—antimony(3+) (3/1)', the name 1.1.0 shipped for PubChem 20346669).

This step runs after every other rescue of the adduct body, so no name that ships today changes: one re-spelled
component before two, the largest first, at most ``_MAX_READS`` OPSIN reads. A re-spelled component is a general-engine
name, recorded below the PIN as in ``adducts._readable_spellings_once``; a mixture of an organic part with an inorganic
one has no PIN anyway ("Mixed organic - inorganic adducts", the Blue Book). The spellings it tries and
drops leave no provenance record.
"""
from __future__ import annotations

from itertools import combinations, product
from typing import Dict, List, Optional, Tuple

from rdkit import Chem

#: the most OPSIN reads of trial adduct names for one adduct (the PubChem 12-10 lost rows needed at most 12)
_MAX_READS = 24
#: the most components re-spelled together
_MAX_RESPELLED = 2


def drawn_respelling(ordered: List[Tuple[str, int]], named: List[Tuple[str, int]], mol, style: str,
                     flags: dict) -> Optional[str]:
    """:func:`_drawn_respelling_once`, once per top-level naming for the same components, names, flags and ambient
    state (``adducts._naming_context``); a hit replays the provenance the first run recorded."""
    from orthonym.assembly.nested_memo import cached_nested_call, renaming_state

    from .adducts import _naming_context
    key = (tuple(ordered), tuple(named), style, tuple(sorted(flags.items())), _naming_context(), renaming_state())
    return cached_nested_call("adduct_drawn_respelling", key,
                              lambda: _drawn_respelling_once(ordered, named, mol, style, flags), replay_budgets=False)


def _spelling_pools(ordered: List[Tuple[str, int]], named: List[Tuple[str, int]], style: str,
                    flags: dict) -> Dict[int, List[str]]:
    """{component index: its other spellings, best first} for every component of two or more heavy atoms that has
    one. Each is built with the hang budgets of one compound; one whose analysis runs them out is no spelling."""
    from orthonym.assembly.fragment_naming import PerfBudgetExceeded, own_hang_budgets

    from .adducts import _component_spellings
    pools: Dict[int, List[str]] = {}
    for i, (smi, _count) in enumerate(ordered):
        frag = Chem.MolFromSmiles(smi)
        if frag is None or frag.GetNumHeavyAtoms() < 2:
            continue
        try:
            with own_hang_budgets():
                alts = [sp for _rank, sp in _component_spellings(smi, named[i][0], style, flags)]
        except (Exception, PerfBudgetExceeded):
            alts = []
        if alts:
            pools[i] = alts
    return pools


def _drawn_respelling_once(ordered: List[Tuple[str, int]], named: List[Tuple[str, int]], mol, style: str,
                           flags: dict) -> Optional[str]:
    """The adduct name of ``named`` with one or two components re-spelled that OPSIN reads back as exactly the drawn
    structure; None when no such name is found within ``_MAX_READS`` reads."""
    from orthonym.metrics import provenance as _pv

    from .adducts import _assemble_adduct_name, _parse_reproduces_depiction
    snap = _pv.get_provenance()
    try:
        pools = _spelling_pools(ordered, named, style, flags)
        heavy = {i: Chem.MolFromSmiles(ordered[i][0]).GetNumHeavyAtoms() for i in pools}
        order = sorted(pools, key=lambda i: (-heavy[i], i))
        reads = 0
        for n in range(1, min(_MAX_RESPELLED, len(order)) + 1):
            for positions in combinations(order, n):
                for picks in product(*(pools[i] for i in positions)):
                    if reads >= _MAX_READS:
                        return None
                    reads += 1
                    trial = list(named)
                    for i, spelling in zip(positions, picks):
                        trial[i] = (spelling, named[i][1])
                    name = _assemble_adduct_name(trial)
                    if _parse_reproduces_depiction(name, mol):
                        _pv.restore_provenance(snap)
                        _pv.record_source("general_engine")
                        for spelling in picks:
                            _pv.record_non_pin_fragment(spelling)
                        snap = None
                        return name
        return None
    finally:
        if snap is not None:
            _pv.restore_provenance(snap)


def repeated_copies_respelling(frag_smi: str, frag_name: str, copies: int, smiles: str, style: str,
                               flags: dict) -> Optional[str]:
    """The name of ``copies`` identical molecules (``frag_name`` repeated, separated by spaces, the dispatch handler's
    form) with another spelling of the molecule, when OPSIN does not read the repeated name back as drawn and reads the
    repeated other spelling; None otherwise. OPSIN reads one or two copies of '...-1λ6-furo[3,4-b][1,4]thiazine-1,1(2H)-
    dione' and nothing for three (the word interpretations multiply), so PubChem 160633150 was declined since 1.2.0,
    whose von Baeyer spelling reads in three copies. Only where the exit gate would refuse the repeated name
    (``adducts._whole_name_ships``), so no name that ships changes. In a best-effort request only; the name is no PIN (the Blue Book has
    no name for repeated identical molecules, ``dispatch_table._handle_multi_component_neutral``)."""
    from .adducts import _best_effort_request, _reads_back_as, _whole_name_ships
    if copies < 2 or not _best_effort_request():
        return None
    from orthonym.assembly.nested_memo import cached_nested_call, renaming_state

    from .adducts import _naming_context
    key = (frag_smi, frag_name, copies, smiles, style, tuple(sorted(flags.items())), _naming_context(),
           renaming_state())

    def once() -> Optional[str]:
        drawn = Chem.MolFromSmiles(smiles)
        if drawn is None or _whole_name_ships(" ".join([frag_name] * copies), drawn):
            return None     # the repeated name ships today: kept
        from orthonym.assembly.fragment_naming import PerfBudgetExceeded, own_hang_budgets
        from orthonym.metrics import provenance as _pv

        from .adducts import _component_spellings
        snap = _pv.get_provenance()
        try:
            with own_hang_budgets():
                spellings = [sp for _rank, sp in _component_spellings(frag_smi, frag_name, style, flags)]
        except (Exception, PerfBudgetExceeded):
            spellings = []
        _pv.restore_provenance(snap)
        for spelling in spellings[:_MAX_READS]:
            joined = " ".join([spelling] * copies)
            if _reads_back_as(joined, smiles):
                _pv.record_source("general_engine")
                _pv.record_non_pin_fragment(spelling)
                return joined
        return None
    return cached_nested_call("adduct_repeated_copies_respelling", key, once, replay_budgets=False)
