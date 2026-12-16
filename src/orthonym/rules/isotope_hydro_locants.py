"""The skeleton of a labelled molecule named again with its hydro locants cited.

A fully saturated fused ring system is named by the count form of the hydro prefix with no locants
(the Blue Book, "Total hydrogenation is indicated by the appropriate multiplicative prefixes
indicating the total number of hydrogen atoms attached, but locants are omitted"): ``decahydronaphthalene``,
``hexadecahydro-1H-cyclopenta[a]phenanthrene``. OPSIN reads no descriptor on that form when two nuclides sit on one
atom (``decahydro(1,1-2H2)naphthalene`` is refused), so the decorator found no name for a labelled steroid or
decalin.: "if isotopic modification requires a locant to specify its position, then all
locants must be specified and none are omitted": the decorator runs once more, after every other try has declined,
with the hydro prefixes of the skeleton citing their locants
(``1,2,3,4,4a,5,6,7,8,8a-decahydro(5,5-2H2)naphthalene``, which OPSIN reads). The name is not the book's form of the
hydro prefix, so it is recorded below the PIN.
"""
import contextvars

from rdkit import Chem

from ..assembly.locant_omission import ISOTOPIC_HYDRO_LOCANTS, ISOTOPIC_STEREO_HYDRO_LOCANTS, ISOTOPIC_STEREO_LOCANTS

_ACTIVE: "contextvars.ContextVar[bool]" = contextvars.ContextVar("orthonym_isotope_hydro_locants", default=False)


def scope_reason() -> str:
    """The reason of the isotopic naming scope the decorator opens: the hydro-locants one inside the second try."""
    return ISOTOPIC_HYDRO_LOCANTS if _ACTIVE.get() else "isotope"


def stereo_scope_reason() -> str:
    """The reason of the stereo retry of the decorator (``assembly.locant_omission.scope_cites_stereo_locants``):
    inside the hydro-locants try the retry keeps the hydro locants that try cites."""
    return ISOTOPIC_STEREO_HYDRO_LOCANTS if _ACTIVE.get() else ISOTOPIC_STEREO_LOCANTS


def _labelled_hydro_fused_position(original, label_map) -> bool:
    """True when a labelled position of ``original`` (a labelled atom, or the atom a labelled hydrogen sits on;
    ``label_map`` from ``isotopes.strip_isotopes`` indexes ``original``) lies in a fully saturated fused ring system:
    two or more rings fused by a shared bond, every ring bond of the system single. That system alone takes the count
    form of the hydro prefix with no locants, where OPSIN reads no descriptor; a spiro union, a partly hydrogenated
    system (its hydro prefixes cite locants) and a label anywhere else leave the name to the other tries."""
    ri = original.GetRingInfo()
    systems = []                                    # [bond set, atom set, number of rings]
    for bonds in map(set, ri.BondRings()):
        atoms = {a for b in bonds for a in (original.GetBondWithIdx(b).GetBeginAtomIdx(),
                                            original.GetBondWithIdx(b).GetEndAtomIdx())}
        joined = [s for s in systems if s[0] & bonds]
        merged = [set(bonds), atoms, 1 + sum(s[2] for s in joined)]
        for s in joined:
            systems.remove(s)
            merged[0].update(s[0])
            merged[1].update(s[1])
        systems.append(merged)
    saturated = [atoms for bonds, atoms, n in systems if n >= 2 and all(
        original.GetBondWithIdx(b).GetBondType() == Chem.BondType.SINGLE for b in bonds)]
    for idx in label_map:
        atom = original.GetAtomWithIdx(idx)
        sites = [nb.GetIdx() for nb in atom.GetNeighbors()] if atom.GetAtomicNum() == 1 else [idx]
        if any(site in atoms for atoms in saturated for site in sites):
            return True
    return False


def decorate_with_hydro_locants(stripped, passes, original, label_map):
    """``passes()`` (the decorator's passes on the skeleton) run with the hydro locants cited, or None; only when a label
    sits in a fully saturated fused ring system (:func:`_labelled_hydro_fused_position`)."""
    from ..assembly.memo import fresh_scope, pop_sandbox
    from ..metrics.provenance import record_non_pin_label
    from ..opsin_capabilities import phane_names_withheld
    # The try runs wherever it is reached. It used to stand back while a book-spelling retry was to come, for the
    # mechanical rung's name; but that rung spells the ring system von Baeyer (the fused name is a book form there),
    # and a fully saturated fused system takes the fused name with hydro prefixes (the Blue Book).
    from ..validation.twin_spellings import pin_spellings_on
    if pin_spellings_on() or not _labelled_hydro_fused_position(original, label_map):
        return None     # the PIN tier: the name of this try is recorded below the PIN, so it never ships there
    token = _ACTIVE.set(True)
    _fresh = fresh_scope()      # the caches of the first tries hold names made without the locants
    try:
        with phane_names_withheld():
            name = passes()
    finally:
        pop_sandbox(_fresh)
        _ACTIVE.reset(token)
    if name:
        record_non_pin_label(
            name, rule="P-31.2.3.3.2",
            detail="the hydro prefix of a fully saturated ring system cites its locants, which the book omits; "
                   "P-82.6.1.1 asks for the locants of the labelled positions")
    return name
