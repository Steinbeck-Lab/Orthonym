"""A wider tier gives the PIN tier's name for a molecule its own naming names in a lower class.

The default of the PIN style is a cascade (user decision 2026-10-25): the PIN, then a valid, a complete and a
best-effort name. The wider tiers name the molecule in one pass of their own, with the breadth producers in it, so
a producer of a wider tier can name the molecule in a lower class where the PIN tier builds the PIN. A ring parent
of the ring cascade cites a principal characteristic group that sits on no ring as a prefix:
'4-[(1Z)-2-formamidoethen-1-yl]phenol' for 'N-[(Z)-2-(4-hydroxyphenyl)ethenyl]formamide' (the parent has
the maximum number of principal characteristic groups; the amide is senior to the alcohol).

Asking the PIN tier for every molecule is no option: it costs 39 % to 78 % more time on the evaluation sets, most
of it on the molecules the PIN tier declines. The producer that names a molecule in such a lower class notes it
(:func:`note_pin_tier_asked`), and only such a molecule is named by the PIN tier (``default_tier_engine``, the
engine of the strict twin) after the wider naming. The PIN tier's row is taken when it is ``pin_verified`` and its
own string read back (``opsin`` ``verified``). A PIN that only a twin spelling verifies (``verified_twin``:
'propane-1,2-diyl ... diester' names, 'methanaminiumyl') is not taken: the wider tiers ship the name OPSIN reads
(user decision 2026-10-22, "Best-effort ships readable"). Every other molecule keeps the wider tier's name.

:func:`pin_tier_checked` is the step at the three entry points (``name``, ``name_tiered``,
``name_with_confidence``). The outermost one watches the naming; the entry points it calls on the way run as before.
The PIN tier's naming runs in a copy of the context, so nothing it records reaches the wider naming's state.
"""
import contextvars
import functools
from typing import Callable, Optional

#: The watch of the outermost entry point: a one-item list (True once a producer asked for the PIN tier), else None
_WATCH: contextvars.ContextVar = contextvars.ContextVar("orthonym_pin_tier_watch", default=None)


def note_pin_tier_asked() -> None:
    """A producer of a wider tier named the whole molecule in a lower class than the PIN tier may (see the module
    docstring): the outermost entry point asks the PIN tier for its name. Only an ask from a naming of the molecule
    itself or of one of its parts counts (:func:`_names_the_molecule`)."""
    watch = _WATCH.get()
    if watch is not None and _names_the_molecule():
        watch[0] = True


def _names_the_molecule() -> bool:
    """Whether the innermost running ``name()`` names the molecule the outermost one was given or one of its parts, as
    drawn or without its isotope labels (the isotope path names the unlabelled skeleton and labels its name): a name
    the wider tier can ship. The ask of a nested naming of any other structure does not count: a substituent, a
    structure a producer derives to probe a choice (an ester's acid, a ring without one of its groups), and also the
    neutral parent of an ion, whose name the ion's name is built from ('potassium 4-[(1Z)-2-formamidoethen-1-yl]-
    phenoxide' from its phenol).

    Measured (census of simp_ab, the reach set and the lost-name panel at best-effort, valid and complete, and a
    two-arm run of every row whose asks were all of such namings): every molecule whose PIN the PIN tier gave asked
    from a naming of the molecule or of a part ('CCO.O=CN/C=C\\c1ccc(O)cc1' from its part); of 21 molecules whose
    wider name the PIN tier's naming ran out of time on, 12 had asked only from other namings (among them the neutral
    parents of sulfonate salts), and with 300 s the PIN tier gives none of the 12 a PIN. The phenoxide and
    the thiolate salt of the formamide above ship the same row with the PIN tier asked or not. True outside any
    ``name()`` and when an input cannot be read."""
    from .fragment_naming import innermost_name_input, outermost_name_input
    inner, outer = innermost_name_input(), outermost_name_input()
    if inner is None or outer is None or inner is outer or inner == outer:
        return True
    for unlabelled in (False, True):
        whole, part = _canonical(outer, unlabelled), _canonical(inner, unlabelled)
        if whole is None or part is None:
            return True
        # each part re-read: RDKit writes some SMILES differently on a second read ('C1=NN=C...' as 'c1nnc...'), and
        # a nested input is a string RDKit wrote already
        if part == whole or part in {_canonical(p, unlabelled) for p in whole.split(".")}:
            return True
    return False


def _canonical(smiles, unlabelled: bool) -> Optional[str]:
    """The canonical SMILES of ``smiles`` (a SMILES string or an RDKit molecule), without isotope labels when
    ``unlabelled``, written until a further read writes it the same (at most three reads); None when RDKit cannot
    read it."""
    if isinstance(smiles, str):
        text = _canonical_text(smiles, unlabelled)
        for _ in range(2):
            again = _canonical_text(text, unlabelled) if text is not None else None
            if again is None or again == text:
                break
            text = again
        return text
    try:
        return _canonical_mol(smiles, unlabelled)
    except Exception:  # noqa: BLE001 - an input RDKit cannot write is no evidence: the ask stands
        return None


@functools.lru_cache(maxsize=4096)
def _canonical_text(smiles: str, unlabelled: bool) -> Optional[str]:
    from rdkit import Chem
    try:
        mol = Chem.MolFromSmiles(smiles)
        return None if mol is None else _canonical_mol(mol, unlabelled)
    except Exception:  # noqa: BLE001 - see _canonical
        return None


def _canonical_mol(mol, unlabelled: bool) -> str:
    from rdkit import Chem
    if unlabelled:
        mol = Chem.Mol(mol)
        for atom in mol.GetAtoms():
            atom.SetIsotope(0)
        mol = Chem.RemoveHs(mol)
    return Chem.MolToSmiles(mol)


def note_final_floor_name(final_floor: bool, smiles: str) -> None:
    """The late recovery of a wider tier names the whole molecule with the last-resort floor of the best-effort
    engine (``t4_coverage._final_floor_candidate``, every rung of the engine having declined): ``final_floor`` is True.
    The floor spells an azanium cation on the ring that carries the least ('1-{[...azaniumyl...]amino}-2,3-dimethyl-
    cyclohexane'), where the PIN tier names the cation (SENIORITY ORDER FOR CLASSES, Table 4.1: cations, class 6,
    are senior to amides, class 11; Cationic centers on characteristic groups: "the largest neutral parent
    possible is used"). Asks the PIN tier, as :func:`note_pin_tier_asked`, in the naming of the whole molecule, when
    the molecule carries a nitrogen cation (:func:`has_nitrogen_cation`, the class this was built for; any other
    final-floor name keeps the wider tier's name) and the tier is valid or complete: at best-effort the ask has no
    target (the main path's PIN promotion gives the PIN there) and doubled the time of the rows it fired on."""
    from rdkit import Chem
    from ..metrics.provenance import best_effort_ctx, best_effort_request_ctx, wider_tier_ctx
    from .fragment_naming import is_top_level_naming
    if not (final_floor and wider_tier_ctx.get() and not best_effort_ctx.get() and not best_effort_request_ctx.get()
            and is_top_level_naming()):
        return
    if has_nitrogen_cation(Chem.MolFromSmiles(smiles)):
        note_pin_tier_asked()


def has_nitrogen_cation(mol) -> bool:
    """True when ``mol`` has a nitrogen atom with a formal positive charge that no atom of opposite charge is bonded to:
    an azanium, ammonium or pyridinium centre. A nitro group, an N-oxide, an azide or a diazo group draws its
    nitrogen charge-separated, and the molecule is no cation."""
    return mol is not None and any(
        a.GetAtomicNum() == 7 and a.GetFormalCharge() > 0 and not any(nb.GetFormalCharge() < 0 for nb in a.GetNeighbors())
        for a in mol.GetAtoms())


def _applies(namer) -> bool:
    from ..namer import _BOOK_RETRY_OWNED
    from ..tiers import verification_active
    from .fragment_naming import name_scope_depth
    return (getattr(namer, "style", None) == "pin"
            and any(getattr(namer, flag, False) for flag in (
                "_general_fallback", "_general_fallback_unverified", "_allow_aromatic_general", "_full_coverage"))
            and getattr(namer, "_principal_group_override", None) is None and not getattr(namer, "_forced_parent_rank", 0)
            and _WATCH.get() is None and not _BOOK_RETRY_OWNED.get()
            and name_scope_depth() == 0 and verification_active())


def _pin_tier_row(namer, smiles) -> Optional[dict]:
    """The PIN tier's row of ``smiles`` when it is a PIN read back directly; else None.

    A carbohydrate's name has no PIN label (``rules.carbohydrate_class``, decision 2026-12-17), a step that changes
    the label only: the PIN tier names the molecule without that step, and a PIN it builds is taken with the label of
    the step (``systematic_verified``), so the step changes no name the wider tier gives."""
    from ..rules.carbohydrate_class import label_step_off, no_pin_carbohydrate
    from .default_tier_offer import default_tier_engine
    tw = getattr(namer, "_pin_twin", None)
    if tw is None:
        tw = namer._pin_twin = default_tier_engine(namer)

    def _run():
        with label_step_off():
            return tw.name_tiered(smiles)
    try:
        row = contextvars.copy_context().run(_run)
    except Exception:  # noqa: BLE001 - the PIN tier's failure is no row: the wider tier's name stands
        return None
    if row.get("tier") == "pin_verified" and row.get("opsin") == "verified":
        if no_pin_carbohydrate(smiles):
            return dict(row, tier="systematic_verified", is_pin=False)
        return row
    return None


def pin_tier_checked(namer, smiles, run: Callable, pick: Callable):
    """``run()``, the wider tier's naming of ``smiles``; when a producer asked for the PIN tier in it
    (:func:`note_pin_tier_asked`) and the PIN tier names the molecule with a PIN read back directly,
    ``pick(row)`` of that row instead (unless ``pick`` gives None). Inside an outer entry point, and for every naming the module does not
    apply to, ``run()`` alone."""
    if not _applies(namer):
        return run()
    watch = [False]
    token = _WATCH.set(watch)
    try:
        result = run()
    finally:
        _WATCH.reset(token)
    if not watch[0]:
        return result
    from .label_check_line import label_checks_skipped
    if label_checks_skipped():
        return result       # a heavy naming: the PIN tier's re-naming is skipped, the wider row stands (label_check_line)
    from ..input_mol import handles, smiles_for
    if not isinstance(smiles, str) and handles(smiles):
        smiles = smiles_for(smiles)
    row = _pin_tier_row(namer, smiles)
    picked = None if row is None else pick(row)
    return result if picked is None else picked


def pin_tier_confidence(namer, smiles: str, row: dict) -> dict:
    """The record of ``name_with_confidence`` for the PIN tier's row ``row``: the PIN tier's own record, with the row's
    label (None, the wider tier's record stands, when the record names the molecule otherwise). Without the carbohydrate
    label step, as :func:`_pin_tier_row` named it."""
    from ..rules.carbohydrate_class import label_step_off
    with label_step_off():
        metadata = namer._pin_twin.name_with_confidence(smiles)
    if not isinstance(metadata, dict) or metadata.get('name') != row.get("name"):
        return None
    metadata['tier'] = row.get("tier")
    return metadata
