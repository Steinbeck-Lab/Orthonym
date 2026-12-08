"""a phase Plan-02: Group-splitting polyfunctional rescue (/02).

When a non-principal **composite** functional group (today only the
empirically-firing ``ester`` / ``thioester`` — see ``data/group_split_rules``)
has no clean strict-IUPAC prefix and would otherwise be **dropped** at the
``polyfunctional.py:get_fg_prefix_form()`` / ``substituent_no_prefix_form`` site (internal notes /F2),
``split_composite_fg`` decomposes it into its ordered sub-group prefix
**components** instead of dropping it:

* ``ester``  ``-C(=O)-O-R``  →  ``oxo`` (the ``=O`` chalcogen) + ``R-oxy`` (the
  ``-O-R`` linker, e.g. ``ethoxy``)
* ``thioester`` ``-C(=O)-S-R`` → ``oxo`` + ``R-sulfanyl`` (e.g. ``ethylsulfanyl``)

The carbonyl carbon stays in the chain and carries the locant; both components
share it (internal notes worked example ``4-(ethylsulfanyl)-4-oxobutanoic acid``). The
caller appends each component to ``all_prefixes`` so they re-enter the EXISTING
``format_fg_prefix`` + ``alpha_sort_key`` pipeline (native).

**Single source of truth (internal notes):** every component's prefix STRING is
resolved through the EXISTING authority — ``oxo`` via ``seniority.get_prefix``,
the alkoxy/sulfanyl forms via ``assembly.substituent_prefix_forms`` — NEVER
hardcoded and NEVER a string-rewrite (no regex substitution, no string-replace
call, no postprocessor pass; `internal notes`). The
decomposition acts at the FG-prefix-resolution layer and returns structured
components.

**RT safety (internal notes, FAIL-CLOSED):** when an ``OpsinOracle`` is supplied
(flag-ON only), the FULL assembled split name is OPSIN-round-trip-checked; a
split that does not round-trip (incl. the FAIL-CLOSED ``oracle._jar is None``
case) is rejected and the caller behaves exactly as today's ``substituent_no_prefix_form``
``continue`` — never emits a worse name (favorable asymmetry: the status-quo
dropped-FG name already fails RT, so a rejected split only preserves it).

Source: 169-internal notes.., F2; internal notes "Architecture Patterns" +
"Code Examples"; internal notes "group_splitting.py".
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from typing import Any, List, Optional

from rdkit import Chem
from ..perception.molcache import canon_smiles

logger = logging.getLogger(__name__)

# Recursion guard: the FAIL-CLOSED RT gate re-names the whole molecule (flag ON)
# to obtain the actual assembled split name. That inner naming re-enters
# split_composite_fg; the guard makes the inner call skip the gate (base case) so
# there is no infinite recursion.
_IN_SPLIT_PROBE = threading.local()

# The probe (the full split name) is not cached here: it is a nested ``name_compound`` call, whose scope-bound memo
# (``name_compound_nested``) keys the name by the SMILES and the ambient naming state (tier flags, the split probe
# itself), so a repeated molecule does not pay a second re-naming in one naming call and no name of one tier or state
# is served to another. A process-wide cache keyed by the SMILES alone did that (two calls of one molecule named a
# different number of substituent fragments, ``tests/integration/test_producer_identity.py``). The OpsinOracle
# separately caches the (candidate, target) -> RT-result.


# W2F-P2: lazy module-level oracle for the narrow DEFAULT-ON split branch
# (polyfunctional.py). The per-instance features._split_oracle exists only when
# the legacy flag is ON; the default-ON class must still be RT-gated. Jar
# resolution mirrors namer.py; a missing jar leaves OpsinOracle(_jar=None)
# whose rt_safe is False -> every split is rejected (FAIL-CLOSED).
_DEFAULT_ORACLE = None
_DEFAULT_ORACLE_BUILT = None  # the oracle _get_default_oracle() built last
_DEFAULT_ORACLE_LOCK = threading.Lock()


def _get_default_oracle():
    """Singleton OpsinOracle for default-ON per-split RT gating (fail-closed), for the
    jar ``_find_opsin_jar()`` names now: built again when the jar resolution has
    changed since it was built (as ``namer._validity_oracle``), so an oracle built
    without a jar does not reject every split for the rest of the process. An oracle
    put in ``_DEFAULT_ORACLE`` from outside is used as it is."""
    global _DEFAULT_ORACLE, _DEFAULT_ORACLE_BUILT
    from ..validation.opsin_roundtrip import _find_opsin_jar  # absolute, cwd-independent (R1)
    jar = _find_opsin_jar()
    oracle = _DEFAULT_ORACLE
    if oracle is None or (oracle is _DEFAULT_ORACLE_BUILT and oracle._jar != jar):
        with _DEFAULT_ORACLE_LOCK:
            oracle = _DEFAULT_ORACLE
            if oracle is None or (oracle is _DEFAULT_ORACLE_BUILT and oracle._jar != jar):
                from .retained_substitution import OpsinOracle  # Pattern-S3
                oracle = OpsinOracle(opsin_jar=jar)
                _DEFAULT_ORACLE = _DEFAULT_ORACLE_BUILT = oracle
    return oracle


@dataclass(frozen=True)
class SplitComponent:
    """One resolved sub-group prefix of a split composite (TOPOLOGY → STRING).

    ``prefix_form`` is the RESOLVED string from the existing authority
    (``seniority.get_prefix`` / ``substituent_prefix_forms``), never from the
    JSON table. ``locants=None`` means "use the caller's central-carbon locants"
    so both components share the carbonyl-carbon locant.
    """

    role: str            # "chalcogen" | "linker"
    prefix_form: str     # resolved string, e.g. "oxo" / "ethoxy" / "ethylsulfanyl"
    locants: Optional[List[int]] = None
    count: int = 1


@dataclass(frozen=True)
class SplitEvent:
    """a phase diagnostic event (the reach-report data source)."""

    kind: str            # "split_emit" | "split_reject_rt_unsafe" | "passthrough_not_in_table"
    fg_name: str
    encoding: Optional[str] = None
    rt_oracle_result: Optional[bool] = None
    p_section_cite: Optional[str] = None


def _resolve_oxo() -> Optional[str]:
    """The ``=O`` chalcogen prefix, resolved through the existing PREFIX_FORMS authority."""
    from ..rules.seniority import get_prefix  # Pattern-S3 lazy import
    return get_prefix("ketone")  # == "oxo" — single source of truth, NOT a literal


def _decompose_carbonyl_ester(
    mol: Any, match: tuple, principal_chain: Optional[List[int]], *, sulfur: bool
) -> Optional[List[SplitComponent]]:
    """Decompose ``-C(=O)-X-R`` (X=O ester / X=S thioester) into oxo + linker.

    SMARTS match order (confirmed): (carbonyl_C, =O, linker_X, alkyl_C).
    The carbonyl carbon stays in the chain (carries the locant); the chalcogen
    ``=O`` resolves to ``oxo`` and the ``-X-R`` linker resolves to the
    alkoxy/sulfanyl prefix via the existing substituent_prefix_forms dispatcher.
    """
    if mol is None or match is None or len(match) < 4:
        return None
    carbonyl_c, _double_o, linker_x, alkyl_c = match[0], match[1], match[2], match[3]

    # W2F-P2 hardening: the oxo locant of this decomposition is
    # only meaningful for a CHAIN-MEMBER carbonyl. When the caller provides a
    # chain, decline off-chain carbonyls; principal_chain=None (unit-level
    # pure-decomposition mode, TestEsterSplit contract) keeps prior behavior.
    if principal_chain is not None and carbonyl_c not in set(principal_chain):
        return None

    oxo = _resolve_oxo()
    if not oxo:
        return None

    from ..assembly.substituent_prefix_forms import (  # Pattern-S3 lazy import
        get_alkoxy_prefix,
        get_sulfanyl_prefix,
    )
    # The linker hetero-atom + the two carbons it bridges, in the (X, C, C) order the
    # dispatcher expects; it names the substituent (alkyl) side.
    linker_atoms = (linker_x, carbonyl_c, alkyl_c)
    if sulfur:
        linker_prefix = get_sulfanyl_prefix(mol, linker_atoms, principal_chain)
    else:
        linker_prefix = get_alkoxy_prefix(mol, linker_atoms, principal_chain)
    if not linker_prefix:
        return None

    # W2F-P2 v1 conservatism (/): a linker prefix that carries
    # INNER enclosing marks without being fully wrapped (a substituted-aryl-
    # methoxy such as '(4-hydroxyphenyl)methoxy') needs NESTED brackets '[...]'
    # that the split emit path (format_fg_prefix, single-level parens) cannot
    # render as a PIN. Decline -> fail-closed (the molecule then stays 'unknown'
    # via the downstream validity gate) rather than emit a non-PIN double-paren
    # name. Substituted benzyl is out of v1. A FULLY-wrapped
    # compound prefix '(3-hydroxypropoxy)' (single level) and the bare
    # benzyloxy/methoxy/acyl-sulfanyl prefixes are unaffected.
    # Any matched outer pair counts (escalates by nesting depth, so a
    # compound linker can arrive as '{2-[(prop-2-enoyl)oxy]ethoxy}').
    from ..assembly.naming_utils import _is_fully_enclosed
    _fully_wrapped = _is_fully_enclosed(linker_prefix)
    if ("(" in linker_prefix or "[" in linker_prefix) and not _fully_wrapped:
        return None

    # Both components share the caller's central-carbon (carbonyl) locant (locants=None).
    return [
        SplitComponent(role="chalcogen", prefix_form=oxo, locants=None, count=1),
        SplitComponent(role="linker", prefix_form=linker_prefix, locants=None, count=1),
    ]


def _resolve_imino() -> Optional[str]:
    """The ``=NH`` ylidene prefix, resolved through the existing PREFIX_FORMS authority."""
    from ..rules.seniority import get_prefix  # Pattern-S3 lazy import
    return get_prefix("imine")  # == "imino" — single source of truth, NOT a literal


def _decompose_iminoester(
    mol: Any, match: tuple, principal_chain: Optional[List[int]]
) -> Optional[List[SplitComponent]]:
    """Decompose a chain-end imidate ``-C(=NH)-O-R`` into imino + alkoxy.

    at the end of a carbon chain the SIMPLE prefixes ``imino``
    (=NH) + the alkoxy are preferred over the compound ``C-...carbonimidoyl``
    prefix (that compound form is the RING-parent PIN, built separately by
    ``get_alkoxycarbonimidoyl_prefix``). The BB (PIN) hydroxy template is
    ``4-hydroxy-4-iminobutanoic acid`` (the Blue Book).

    SMARTS match order (iminoester ``[CX3](=[NX2H1])[OX2][#6]``):
    ``(carbonyl_C, imino_N, ester_O, alkyl_C)`` — the same positional shape the
    ester decomposer uses, with ``=NH`` occupying the ``=O`` slot. Mirror of
    :func:`_decompose_carbonyl_ester` with ``oxo``->``imino``.
    """
    if mol is None or match is None or len(match) < 4:
        return None
    carbonyl_c, _imino_n, ester_o, alkyl_c = match[0], match[1], match[2], match[3]

    # The imino locant is only meaningful for a CHAIN-MEMBER imidoyl carbon; an
    # off-chain imidoyl carbon is the compound-prefix (carbonimidoyl) case.
    if principal_chain is not None and carbonyl_c not in set(principal_chain):
        return None

    imino = _resolve_imino()
    if not imino:
        return None

    from ..assembly.substituent_prefix_forms import get_alkoxy_prefix  # Pattern-S3
    # The linker O + the two carbons it bridges, in the (O, C, C) order the
    # dispatcher expects; it names the alkyl (OR) side -> the alkoxy prefix.
    linker_prefix = get_alkoxy_prefix(mol, (ester_o, carbonyl_c, alkyl_c), principal_chain)
    if not linker_prefix:
        return None
    # Same v1 conservatism as the ester split: a not-fully-wrapped compound
    # alkoxy needs nested brackets the single-level emit path cannot render ->
    # fail closed (the molecule then stays 'unknown' via the validity gate).
    # Any matched outer pair counts (escalates by nesting depth, so a
    # compound linker can arrive as '{2-[(prop-2-enoyl)oxy]ethoxy}').
    from ..assembly.naming_utils import _is_fully_enclosed
    _fully_wrapped = _is_fully_enclosed(linker_prefix)
    if ("(" in linker_prefix or "[" in linker_prefix) and not _fully_wrapped:
        return None

    return [
        SplitComponent(role="chalcogen", prefix_form=imino, locants=None, count=1),
        SplitComponent(role="linker", prefix_form=linker_prefix, locants=None, count=1),
    ]


_DECOMPOSERS = {
    "ester": lambda mol, m, pc: _decompose_carbonyl_ester(mol, m, pc, sulfur=False),
    "thioester": lambda mol, m, pc: _decompose_carbonyl_ester(mol, m, pc, sulfur=True),
    "iminoester": _decompose_iminoester,
}


def _probe_full_split_name(mol: Any) -> Optional[str]:
    """Re-name the whole molecule with group-splitting ON to obtain the actual
    assembled split name (the RT-gate candidate). Recursion-guarded; the nested naming is memoised per naming call."""
    try:
        smi = Chem.MolToSmiles(mol)
    except Exception:
        return None
    _IN_SPLIT_PROBE.active = True
    name = None
    try:
        from ..namer import name_compound  # Pattern-S3 lazy import (avoids import cycle)
        name = name_compound(smi, enable_group_splitting=True)
    except Exception as exc:  # naming failure -> no candidate -> FAIL-CLOSED at caller
        logger.debug("group-split RT probe naming failed for %r: %s", smi, exc)
        name = None
    finally:
        _IN_SPLIT_PROBE.active = False
    return name


def split_composite_fg(
    fg_name: str,
    mol: Any,
    atoms: tuple,
    principal_chain: Optional[List[int]],
    oracle: Any = None,
) -> Optional[List[SplitComponent]]:
    """Decompose a table-listed composite loser into ordered sub-group prefix components.

    Returns ``None`` (the caller then behaves exactly as today's ``substituent_no_prefix_form``
    ``continue``) when:
      * ``fg_name`` is not in the split table (deny-path — functional-class FGs
        stay dropped, internal notes), OR
      * the structural decomposition cannot resolve a clean component string, OR
      * the per-split OPSIN-RT gate rejects the assembled split name
        (FAIL-CLOSED, internal notes — never a worse name).

    Otherwise returns the ordered ``[SplitComponent, ...]`` list (e.g.
    ``[oxo, ethoxy]``) the caller appends to ``all_prefixes`` (native).
    """
    # Deny-path first (short-circuits before touching mol — so a functional-class
    # FG returns None even with null args; internal notes bound).
    from ..data.group_split_rules import SPLIT_RULES  # Pattern-S3 lazy import
    if fg_name not in SPLIT_RULES:
        return None

    decompose = _DECOMPOSERS.get(fg_name)
    if decompose is None:  # in the table but no decomposer wired -> stay dropped
        return None

    components = decompose(mol, atoms, principal_chain)
    if not components:
        return None

    rule = SPLIT_RULES[fg_name]

    # FAIL-CLOSED per-split RT gate (internal notes). Skipped inside the probe re-naming
    # (base case) and when no oracle is supplied (flag-OFF never reaches here; unit
    # tests may pass oracle=None to exercise the pure decomposition).
    if oracle is not None and not getattr(_IN_SPLIT_PROBE, "active", False):
        try:
            target_canon = canon_smiles(Chem.MolToSmiles(mol))
        except Exception:
            target_canon = None
        candidate = _probe_full_split_name(mol)
        rt_ok = bool(
            target_canon and candidate and oracle.rt_safe(target_canon, candidate)
        )
        if not rt_ok:
            logger.debug(
                "group-split RT-reject fg=%s encoding=%s (candidate=%r)",
                fg_name, rule.encoding, candidate,
            )
            return None

    logger.debug("group-split emit fg=%s encoding=%s components=%d",
                 fg_name, rule.encoding, len(components))
    return components


__all__ = ["split_composite_fg", "SplitComponent", "SplitEvent", "_get_default_oracle"]
