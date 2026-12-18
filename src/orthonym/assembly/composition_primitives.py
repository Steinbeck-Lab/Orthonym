"""a phase (-03 / internal notes) — shared name-composition primitives.

Single source of truth for the IUPAC / / string-composition
grammar, called by BOTH the legacy fragment assembler
(``handlers/_handler_shared.py:_assemble_fragments``) and the Name-Tree
serializer (``name_tree_to_string._assemble_explicit_fields``). There is ONE
implementation of each rule — not two — so the legacy path and the production
flip path cannot drift (the no-band-aid mandate in
`internal notes`).

The five core helpers (``_estimate_parent_size_from_name``,
``_build_unsaturation_infix``, ``_build_hydrocarbon_name``, ``_join_prefixes``,
``_join_prefix_to_name``) were LIFTED VERBATIM from ``composer.py`` (a phase)
— their bodies are unchanged so the legacy carrier stays byte-identical.
``composer.py`` re-exports them under their original names for back-compat.

Leaf-module invariant (Pitfall 4): this module imports ONLY from
``naming_utils`` and ``rules.locant_validation`` (both confirmed leaves) plus the
``data.chain_names`` table — it MUST NOT import ``composer`` or ``NameFragment``,
so the serializer can import it at module load without an
``assembly -> composer -> assembly`` cycle.
"""
from __future__ import annotations

import re
from typing import List, Optional, Tuple

from ..data.chain_names import multiplying_prefix
from ..data.locant_text import render_locants
from ..data.multipliers import multiplier_table
from .naming_utils import (
    italicized_prefix_is_bare,
    should_omit_locant_one,
)

# ---------------------------------------------------------------------------
# Core helpers — LIFTED VERBATIM from composer.py (a phase, byte-identical).
# ---------------------------------------------------------------------------


def _estimate_parent_size_from_name(parent_name: str) -> int:
    """Estimate the number of atoms in the parent from its name.

    Used by collision detection to determine if a locant exceeds the parent
    structure capacity.  Returns a conservative estimate; unknown parents
    default to 100 (effectively disabling capacity validation).

    Args:
        parent_name: The parent fragment text (e.g., 'cyclohex', 'benz', 'prop').

    Returns:
        Estimated atom count in the parent structure.
    """
    lower = parent_name.lower()

    # Common ring systems with fixed sizes
    _RING_SIZES = {
        'benzene': 6, 'phenyl': 6, 'benz': 6,
        'cycloprop': 3, 'cyclobut': 4, 'cyclopent': 5,
        'cyclohex': 6, 'cyclohept': 7, 'cycloocta': 8,
        'cyclonon': 9, 'cyclodec': 10,
        'naphthal': 10, 'naphthyl': 10,
        'indol': 9, 'indene': 9,
        'quinol': 10, 'isoquinol': 10,
        'pyrid': 6, 'pyrimid': 6, 'pyrazin': 6,
        'pyrrol': 5, 'furan': 5, 'thiophen': 5,
        'imidazol': 5, 'pyrazol': 5, 'oxazol': 5,
        'thiazol': 5, 'triazin': 6,
    }
    for key, size in _RING_SIZES.items():
        if key in lower:
            return size

    # Try chain prefix matching using FIRST_20 from chain_names
    from ..data.chain_names import FIRST_20
    # Check longest prefixes first to avoid partial matches (e.g., "eth" in "meth")
    for length in sorted(FIRST_20.keys(), reverse=True):
        prefix = FIRST_20[length]
        if lower.startswith(prefix) or lower == prefix:
            return length

    # Safe fallback: return large value to disable capacity validation
    # for unknown parent structures.
    import logging
    logging.getLogger(__name__).debug(
        "Unknown parent '%s' -- skipping locant capacity validation (fallback=100)",
        parent_name,
    )
    return 100


#: The carbon stem of a two-atom homogeneous chain (ethane, ethene, ethyne). A stem that
#: carries a replacement prefix ('2-oxaeth') is a different parent and never equals it.
_DINUCLEAR_CARBON_STEM = "eth"


def dinuclear_chain_length(stem: str) -> int:
    """2 when ``stem`` is the bare two-carbon stem, else 0 (no claim about any other chain).

    The one place that says which stem is a dinuclear homogeneous chain, so the hydrocarbon
    writer (:func:`_build_hydrocarbon_name`), the suffix-name writer
    (:func:`_build_unsaturation_infix`) and the general engine's stem writer
    (``general_engine._stem_block``) agree on it."""
    return 2 if stem == _DINUCLEAR_CARBON_STEM else 0


def bond_locant_omitted_on_dinuclear_chain(
    stem: str, double_locants: List[int], triple_locants: List[int],
) -> bool:
    """(the Blue Book, heading "The locant '1' is omitted:"):
    "in unsubstituted dinuclear and trinuclear alkenes and alkynes" -- 'CH2=CH2 ethene (PIN)'
    . The one multiple bond of a two-carbon chain is between C1 and C2, whatever else
    the chain carries, so the book writes it without a locant on a substituted chain too:
    '2-chloroethen-1-yl (preferred prefix)', '(1Z)-1,2-dibromo-1-chloro-2-
    iodoethene (PIN)', '2-bromoethen-1-ylidene', 'ethene-1,2-diyl'
    , 'ethenone (PIN)'. The book prints no 'eth-1-en'. True for a stem 'eth'
    with exactly one multiple bond; the decision itself stays in
    :func:`naming_utils.should_omit_locant_one` (its 'bond' rule for two-atom chains)."""
    return (
        dinuclear_chain_length(stem) == 2
        and len(double_locants) + len(triple_locants) == 1
        and should_omit_locant_one(context="bond", chain_length=2)
    )


def _build_unsaturation_infix(
    double_locants: List[int],
    triple_locants: List[int],
    stem: str = "",
) -> str:
    """
    Build the unsaturation infix (e.g., 'an', '-1-en', '-1-en-4-yn').

    This is used when there's a functional group suffix. The unsaturation
    part is inserted between the stem and the suffix locants.

    ``stem`` is the chain stem the infix will follow. Given, it lets the infix of a
    two-carbon chain drop the locant of its one multiple bond (
    :func:`bond_locant_omitted_on_dinuclear_chain`): 'en', 'yn' for 'eth'. Left out, the
    infix is written for a chain of unknown length and always cites its locants.

    The infix is assembled structurally so that hyphens are inserted only
    where needed -- no post-hoc band-aid cleanup required.

    IUPAC when total unsaturation locant count >= 2, prefix
    with 'a' for euphony (e.g., 'a-1,3-dien' not '-1,3-dien').

    Args:
        double_locants: Sorted list of locants for double bonds.
        triple_locants: Sorted list of locants for triple bonds.

    Returns:
        Unsaturation infix string (may be empty for saturated).

    Examples:
        >>> _build_unsaturation_infix([], [])
        'an'
        >>> _build_unsaturation_infix([1], [])
        '-1-en'
        >>> _build_unsaturation_infix([1], [4])
        '-1-en-4-yn'
        >>> _build_unsaturation_infix([1, 3], [])
        'a-1,3-dien'
        >>> _build_unsaturation_infix([], [1, 3])
        'a-1,3-diyn'
        >>> _build_unsaturation_infix([1, 3], [5])
        'a-1,3-dien-5-yn'
        >>> _build_unsaturation_infix([1], [], "eth")
        'en'
        >>> _build_unsaturation_infix([], [1], "eth")
        'yn'
        >>> _build_unsaturation_infix([1], [], "prop")
        '-1-en'
    """
    num_double = len(double_locants)
    num_triple = len(triple_locants)

    if num_double == 0 and num_triple == 0:
        return "an"  # Saturated

    if bond_locant_omitted_on_dinuclear_chain(stem, double_locants, triple_locants):
        return "en" if num_double else "yn"

    # Determine if the 'a' euphonic connector is needed (IUPAC):
    # used when total unsaturation locants >= 2 (diene, diyne, enyne etc.)
    total_locants = num_double + num_triple
    needs_a = (total_locants >= 2) and (num_double > 1 or num_triple > 1)

    # Build segments: each is a tuple (locant_str, multiplier, bond_type)
    segments = []

    if num_double > 0:
        loc_str = render_locants(double_locants)
        multiplier = multiplying_prefix(num_double) if num_double > 1 else ""
        segments.append((loc_str, multiplier, "en"))

    if num_triple > 0:
        loc_str = render_locants(triple_locants)
        multiplier = multiplying_prefix(num_triple) if num_triple > 1 else ""
        segments.append((loc_str, multiplier, "yn"))

    # Assemble: "a" (if needed) then each segment as "-locants-[mult]bond"
    # joined with hyphens between them.
    result_parts = []
    if needs_a:
        result_parts.append("a")

    for loc_str, mult, bond in segments:
        result_parts.append(loc_str)
        result_parts.append(f"{mult}{bond}")

    # Join all parts with hyphens; prepend leading hyphen if no 'a' connector
    result = "-".join(result_parts)
    if not needs_a:
        result = "-" + result

    return result


def multiple_bond_endings_spellable(n_double: int, n_triple: int) -> bool:
    """Do the 'ene'/'yne' endings for these bond counts have a settled spelling?

    No for one or more double bonds together with two or more triple bonds.
    (the Blue Book) elides the 'e' of 'ene' only before an ending
    beginning with a vowel, and a multiplied 'yne' begins with its multiplier
    ('-1-ene-3,5-diyne'); "when the endings 'ene' and 'yne' are
    preceded by a multiplying prefix and a locant the letter 'a' is inserted" does
    not say where that 'a' goes before a multiplied 'yne' that follows an 'ene', and
    the Blue Book has no such example. A producer of a PIN declines those."""
    return not (n_double >= 1 and n_triple >= 2)


def _build_hydrocarbon_name(
    stem: str,
    double_locants: List[int],
    triple_locants: List[int],
    ring_bond_locant_omittable: Optional[bool] = None,
    chain_bond_locant_omittable: Optional[bool] = None,
) -> str:
    """
    Build a complete hydrocarbon name (no functional group suffix).

    This handles:
    - Saturated: stem + 'ane' (butane, cyclohexane)
    - Alkenes: stem + '-locant-ene' (but-1-ene) or stem + 'ene' (ethene, cyclohexene)
    - Alkynes: stem + '-locant-yne' (but-1-yne) or stem + 'yne' (ethyne)
    - Enynes: stem + '-double-en-triple-yne' (pent-1-en-4-yne)
    - Cycloalkenes: stem + 'ene' for mono (cyclohexene), stem + 'a-locants-diene' for di

    For 2-carbon compounds (ethene, ethyne), locants are omitted since
    there's only one possible position for the multiple bond.

    For mono-cycloalkenes (single double bond in ring), locants are omitted
    per IUPAC convention (cyclohexene, not cyclohex-1-ene).

    The name is assembled structurally so that hyphens are inserted only
    where needed -- no post-hoc band-aid cleanup required.

    Args:
        stem: Chain prefix (e.g., 'but', 'pent', 'cyclohex').
        double_locants: Sorted list of locants for double bonds.
        triple_locants: Sorted list of locants for triple bonds.

    Returns:
        Complete hydrocarbon name.

    Examples:
        >>> _build_hydrocarbon_name("but", [], [])
        'butane'
        >>> _build_hydrocarbon_name("eth", [1], [])
        'ethene'
        >>> _build_hydrocarbon_name("but", [1], [])
        'but-1-ene'
        >>> _build_hydrocarbon_name("but", [2], [])
        'but-2-ene'
        >>> _build_hydrocarbon_name("pent", [1], [4])
        'pent-1-en-4-yne'
        >>> _build_hydrocarbon_name("cyclohex", [], [])
        'cyclohexane'
        >>> _build_hydrocarbon_name("cyclohex", [1], [])
        'cyclohexene'
        >>> _build_hydrocarbon_name("cyclohex", [1, 3], [])
        'cyclohexa-1,3-diene'
    """
    num_double = len(double_locants)
    num_triple = len(triple_locants)

    # Check if this is a cyclic compound
    is_cyclic = stem.startswith("cyclo")

    if num_double == 0 and num_triple == 0:
        # Saturated hydrocarbon
        return f"{stem}ane"

    # Centralized bond locant elision: ethene/ethyne (2-carbon) and mono-cycloalkenes.
    # -06: the ring ene-locant is omitted only for an UNSUBSTITUTED
    # cycloalkene; a substituent makes the double-bond position
    # distinctive, so it must be cited (`3-bromocyclohex-1-ene`, not
    # `bromocyclohexene`). The caller passes ``ring_bond_locant_omittable`` (False
    # when the ring carries a substituent); the old ``num_double==1`` count proxy is
    # the fallback for callers that don't supply it.
    # dinuclear ethene/ethyne always omit the bond locant.
    # TRInuclear propene/propyne (Wave2 T6a) omit it ONLY when the caller
    # certifies the parent is unsubstituted via chain_bond_locant_omittable —
    # a substituent makes the position distinctive (3-chloroprop-1-ene). A
    # single terminal multiple bond is implied (a 3-chain 2-ene cannot exist).
    if dinuclear_chain_length(stem) == 2:
        _chain_len = 2
    elif (
        stem == "prop"
        and chain_bond_locant_omittable
        and (len(double_locants) + len(triple_locants)) == 1
    ):
        _chain_len = 3
    else:
        _chain_len = 0
    # (the Blue Book): "one double or triple bond is always
    # allocated the locant '1'. When alone, the locant '1' is omitted in names" --
    # alone: the ring's only multiple bond ('cycloicosyne (PIN)'; with a
    # second one it stays, 'cyclopentadec-1-en-4-yne (PIN)').
    _ring_mono = (
        (ring_bond_locant_omittable and num_double + num_triple == 1)
        if (is_cyclic and ring_bond_locant_omittable is not None)
        else (num_double == 1 and num_triple == 0)
    )
    omit_bond_locant = should_omit_locant_one(
        context="bond",
        chain_length=_chain_len,
        is_ring=is_cyclic,
        is_monosubstituted=_ring_mono,
    )

    # (the Blue Book) "Cyclic cumulenes are composed entirely of
    # atoms ... linked by double bonds. For homocyclic cumulenes omission of all
    # locants is recommended for preferred IUPAC names ":
    # 'cycloundecaundecaene (PIN)'. A monocycle of n atoms has n bonds and
    # its stem is 'cyclo' + the n-carbon chain stem, so n double bonds on that stem
    # means every ring bond is double. Unsubstituted rings only (the callers' own
    # ``ring_bond_locant_omittable``; a cumulated ring carbon has no hydrogen anyway).
    from ..data.chain_names import get_chain_prefix
    _cumulated_ring = (
        is_cyclic and num_triple == 0 and num_double >= 3
        and ring_bond_locant_omittable is True
        and stem == f"cyclo{get_chain_prefix(num_double)}"
    )

    # Determine if the 'a' euphonic connector is needed (IUPAC):
    # used when multiple bonds have multiplied locants (diene, diyne, etc.)
    needs_a = (num_double > 1) or (num_triple > 1 and num_double == 0)

    # Build segments as structured data, then join cleanly
    # Each segment: (locant_str_or_None, multiplier, bond_suffix)
    segments = []

    if num_double > 0:
        if num_double == 1:
            if omit_bond_locant:
                segments.append((None, "", "en"))
            else:
                loc_str = render_locants(double_locants)
                segments.append((loc_str, "", "en"))
        else:
            loc_str = render_locants(double_locants)
            mult = multiplying_prefix(num_double)
            segments.append((None if _cumulated_ring else loc_str, mult, "en"))

    if num_triple > 0:
        if num_triple == 1:
            if omit_bond_locant and num_double == 0:
                segments.append((None, "", "yn"))
            else:
                loc_str = render_locants(triple_locants)
                segments.append((loc_str, "", "yn"))
        else:
            loc_str = render_locants(triple_locants)
            mult = multiplying_prefix(num_triple)
            segments.append((loc_str, mult, "yn"))

    # Assemble: stem [+ "a" if needed] [+ segments joined with hyphens] + "e"
    result = stem
    if needs_a:
        result += "a"

    for loc_str, mult, bond in segments:
        if loc_str is not None:
            result += f"-{loc_str}-{mult}{bond}"
        else:
            # No locant: directly append bond suffix (ethene, cyclohexene)
            result += f"{mult}{bond}"

    # Final terminal 'e' for the hydrocarbon ending
    result += "e"

    return result


def _join_prefixes(prefix_texts: List[str]) -> str:
    """
    Join multiple prefix strings with proper IUPAC hyphenation.

    When concatenating prefixes like "3-ethyl" and "4-methyl", the result
    should be "3-ethyl-4-methyl" (with hyphen between letter and digit).

    Args:
        prefix_texts: List of prefix strings (e.g., ["3-ethyl", "4-methyl"])

    Returns:
        Concatenated string with proper hyphenation

    Examples:
        >>> _join_prefixes(["3-ethyl", "4-methyl"])
        '3-ethyl-4-methyl'
        >>> _join_prefixes(["2,2-dimethyl"])
        '2,2-dimethyl'
        >>> _join_prefixes([])
        ''
    """
    if not prefix_texts:
        return ""

    if len(prefix_texts) == 1:
        return prefix_texts[0]

    # Join with hyphens where needed
    result = prefix_texts[0]
    for i in range(1, len(prefix_texts)):
        current = prefix_texts[i]
        # If result ends with letter and current starts with digit, add hyphen
        if result and current:
            last_char = result[-1]
            first_char = current[0]
            # -CLEANUP Item 4 (MINOR 8): `}` was missing from both tuples,
            # so this copy dropped the separator after a brace-enclosed prefix
            # ('2-{[(methylcarbamoyl)amino]methyl}4-methyl') while the
            # `polyfunctional._join_prefixes` copy already hyphenated it. A closing
            # brace ends an enclosure exactly as `)` and `]` do — the rule's nesting
            # cycle `{[({[( )]})]}` makes all three the same kind of boundary — and
            # 24 `}`-bearing gold rows route through THIS copy, so the two must
            # agree. (No current gold pairs a `}` with a following locant, which is
            # why the asymmetry survived; see the tests added alongside.)
            closes_enclosure = last_char in (')', ']', '}')
            if (last_char.isalpha() or closes_enclosure) and first_char.isdigit():
                result += "-"
            elif (last_char.isalpha() or closes_enclosure) and first_char == 'N':
                result += "-"
        result += current

    return result


def _join_prefix_to_name(prefix_str: str, name: str) -> str:
    """
    Join a prefix string to a parent/suffix name with proper IUPAC hyphenation.

    Ensures a hyphen is inserted when:
    - The prefix ends with a letter and the name starts with a digit

    This prevents broken names like 'pentabutyl1,4,7,10,13-pentaaza'
    by inserting a hyphen: 'pentabutyl-1,4,7,10,13-pentaaza'.

    Args:
        prefix_str: The assembled prefix string (e.g., '3-ethyl-4-methyl')
        name: The parent+suffix name (e.g., 'propan-1-ol')

    Returns:
        Properly hyphenated combined name
    """
    if not prefix_str or not name:
        return prefix_str + name

    # /(b) (the Blue Book): a hyphen before a locant,
    # after a letter or after any closing enclosing mark (makes ')', ']'
    # and '}' one device).
    if (prefix_str[-1].isalpha() or prefix_str[-1] in (')', ']', '}')) and name[0].isdigit():
        return f"{prefix_str}-{name}"

    # (the Blue Book): italic letters of the parent
    # ('s-indacene') are separated from Roman letters by a hyphen.
    from .naming_utils import begins_with_italic_designator
    if prefix_str[-1].isalpha() and begins_with_italic_designator(name):
        return f"{prefix_str}-{name}"

    return f"{prefix_str}{name}"


def prefixes_after_front_stereo(prefix_str: str, name: str) -> str:
    """``prefix_str + name`` with the stereodescriptor block that opens ``name`` kept at the front.

    "NAMING OF STEREOISOMERS" (the Blue Book): the descriptors of the parent "are placed
    at the front of the complete name when related to the parent structure";.
    '(2S,3R)-' + '4-(3,5-difluorophenyl)-2,3-dimethyl-N-propyl' + 'butan-1-amine', not
    '4-(3,5-difluorophenyl)-2,3-dimethyl-N-propyl(2S,3R)-butan-1-amine'. The prefixes and the name are
    concatenated as they were; only the block moves in front of them."""
    from ..decomposition.fragment_assembly import split_front_stereo
    front, rest = split_front_stereo(name or "")
    if not prefix_str or not front:
        return prefix_str + (name or "")
    return f"{front}{prefix_str}{rest}"


# Leading top-level (alpha-carbon) locant run on a formatted prefix, e.g. the
# "2-" of "2-chloro" or the "2,2-" of "2,2-difluoro". Anchored at the string
# start so INTERNAL locants of a complex substituent — the "4-" inside
# "(4-chlorophenoxy)" — are preserved.
_ALPHA_LOCANT_RE = re.compile(r'^\d+(?:,\d+)*-')


# TRIAGE j12 findings 2/4/7: the locant-free retained 'acetic acid' name
# ('(S)-hydroxy(phenyl)acetic acid') cannot be turned into its amido prefix by a
# string edit: 'acetamide' requires its locants (the Blue Book
# "Locants are required for related compounds where additional substitutable
# positions are available, for example acetamide"), so the prefix is built from
# the SYSTEMATIC spelling the same producer computed ('(2S)-2-hydroxy-2-phenyl-
# ethanoic acid' -> '(2S)-2-hydroxy-2-phenylacetamido'). The fold sites record
# that pair here. A name denotes one structure, so the map is a pure function of
# the name; a name absent from it (never produced by a fold in this process)
# makes the amido converter fail closed rather than guess.
_RETAINED_ACETIC_SYSTEMATIC: dict = {}
_RETAINED_ACETIC_SYSTEMATIC_MAX = 50000


def record_retained_acetic_systematic(retained: str, systematic: str) -> None:
    """Record the systematic '...ethanoic acid' spelling of a retained substituted
    'acetic acid' name built by a fold site (see the comment above)."""
    if not retained or not systematic or retained == systematic:
        return
    if not (retained.endswith("acetic acid") and systematic.endswith("ethanoic acid")):
        return
    # only a LOCATED spelling is of use ('2-hydroxy-2-phenylethanoic acid', after
    # an optional descriptor block); a locant-free one ('chloroethanoic acid',
    # after a omission) is not recorded
    if not re.match(r"^(?:\([^()]*\)-)?\d", systematic):
        return
    old = _RETAINED_ACETIC_SYSTEMATIC.get(retained)
    if old is not None and old <= systematic:
        return  # two producers' spellings: keep one, independent of call order
    if len(_RETAINED_ACETIC_SYSTEMATIC) >= _RETAINED_ACETIC_SYSTEMATIC_MAX:
        _RETAINED_ACETIC_SYSTEMATIC.clear()
    _RETAINED_ACETIC_SYSTEMATIC[retained] = systematic


def retained_acetic_systematic(retained: str) -> Optional[str]:
    """The recorded systematic spelling of ``retained``, or None."""
    return _RETAINED_ACETIC_SYSTEMATIC.get(retained)


# (the Blue Book 'CH3-COOH acetic acid (PIN) ethanoic acid') and
# ('CH3-CN acetonitrile (PIN) ethanenitrile', "with unlimited substitution"): the two-
# carbon chain parents whose PIN is a retained name, keyed by the suffix the systematic chain
# name would carry. Each has ONE substitutable position (the alpha carbon: the acid O-H sits on
# a chalcogen and the nitrile carbon has no hydrogen), so omits
# every substituent locant. The producers gate their retained arm on this table and pass the
# value as ``parent=`` below: one home for which suffixes are retained. (Acetamide keeps its
# locants -- N and C-2 are both substitutable -- and acetaldehyde has its own, narrower arm.)
RETAINED_C2_PARENT_BY_SUFFIX = {"oic acid": "acetic acid", "nitrile": "acetonitrile"}

# (the Blue Book) 'acetamide (PIN)' and 'acetohydrazide
# (PIN)', "can be substituted in the same way as corresponding amides": the two-carbon amide and hydrazide are
# named on the retained word, never 'ethanamide' / 'ethanehydrazide'. Unlike acetic acid they KEEP their locants
# (N and C-2 are both substitutable), so only the parent word changes. One home, read by the general assembler
# (_handler_shared) and by the polyfunctional producer.
RETAINED_C2_ACYL_BY_SUFFIX = {"amide": "acetamide", "hydrazide": "acetohydrazide"}

# (the Blue Book) "The traditional name 'formamide' is retained for HCO-NH2 and is the
# preferred IUPAC name. Substitution is permitted on the -NH2 group" ("Amide names formed by
# modifying retained names of acids"; 'N-phenylformamide (PIN)'): the one-carbon amide is named on the
# retained word, never 'methanamide'. Its carbon holds only hydrogen, so a prefix on it takes another parent
# ('carbonochloridic amide (PIN) (not 1-chloroformamide)'): only the italic-N prefixes keep the word.
RETAINED_C1_ACYL_BY_SUFFIX = {"amide": "formamide"}


def retained_amide_word(stem: str, suffix_text: str, count: int, unsaturated: bool, prefix_texts) -> Optional[str]:
    """'acetamide' / 'acetohydrazide' for the two-carbon chain, 'formamide' for the one-carbon chain with only italic-N
    prefixes (``RETAINED_C2_ACYL_BY_SUFFIX``, ``RETAINED_C1_ACYL_BY_SUFFIX``), or None: one suffix group, no unsaturation."""
    if count != 1 or unsaturated:
        return None
    if stem == "eth":
        return RETAINED_C2_ACYL_BY_SUFFIX.get(suffix_text)
    if stem == "meth" and all(re.match(r"N(?:[,'\d]|-)", t) for t in prefix_texts):
        return RETAINED_C1_ACYL_BY_SUFFIX.get(suffix_text)
    return None


def retained_acetic_from_prefixes(
    prefix_texts: List[str],
    stereo: str = "",
    parent: str = "acetic acid",
    enclose_subsequent: bool = False,
) -> str:
    """Assemble a SUBSTITUTED retained-functional-parent PIN from already-formatted
    substituent prefix strings (/ / retained
    functional parent + locant omission).

    The retained parent (``acetic acid``; ``acetonitrile`` or ``acetaldehyde`` via
    ``parent=``, per and) has a single substitutable position
    (the alpha carbon), so ALL substituent locants are omitted while multipliers and any
    INTERNAL locants of a complex substituent are preserved::

        ['2-chloro']              -> 'chloroacetic acid'
        ['2,2-difluoro'] -> 'difluoroacetic acid' (the Blue Book)
        ['2-phenyl'] -> 'phenylacetic acid' (the Blue Book)
        ['2-(4-chlorophenoxy)']   -> '(4-chlorophenoxy)acetic acid'
        ['2-phenoxy'], parent='acetaldehyde'
                                  -> 'phenoxyacetaldehyde' (the Blue Book)
        ['2-(3-bromophenyl)'], parent='acetonitrile'
                                  -> '(3-bromophenyl)acetonitrile' (the Blue Book)

    ``enclose_subsequent`` (worked examples ``cyclopropyl(hydroxy)-
    acetaldehyde`` the Blue Book, ``cyclobutyl(cyclopropyl)methanol`` the Blue Book):
    when 2+ substituent prefixes are cited with their locants omitted, the FIRST
    prefix is bare and each SUBSEQUENT prefix is set off by enclosing marks::

        ['2-cyclopropyl','2-hydroxy'], parent='acetaldehyde', enclose_subsequent=True
                                  -> 'cyclopropyl(hydroxy)acetaldehyde'

    The caller must gate ``enclose_subsequent`` to a context where every prefix is a
    simple, single-alpha-locant token (the multiplied ``di(phenyl)`` shape of BB
    29852 is a DIFFERENT rule and must not be routed here) -- see the
    aldehyde arm in ``rules/polyfunctional.py``. The caller is likewise responsible
    for gating the whole assembly to the substituted-2-carbon-mono-FG context; this
    function only performs the retained-name assembly.

    While an isotope label that needs a locant sits on the parent (``locant_omission.
    isotope_retained_c2_unit_scope``) the omission is withdrawn and the locants are
    cited: ['2-hydroxy'] -> '2-hydroxyacetic acid', so that '2-hydroxy(2,2-2H2)acetic
    acid' is built on it (the Blue Book).
    """
    # (the Blue Book) is a licence, and as an ambient scope withdraws it
    # while an essential locant is in the scope.: "if isotopic modification requires a
    # locant to specify its position, then all locants must be specified and none are omitted"
    # scopes that to the unit that needs the locant, here the parent, whose label the isotope path
    # declares (``locant_omission.isotope_retained_c2_unit_scope``): '2-hydroxy(2,2-2H2)acetic acid'. The
    # parent word stays the retained one and its substituent locants are cited, as 'acetamide' cites them.
    from .locant_omission import (  # local: avoid import cycle
        locants_are_forced, retained_c2_unit_has_isotope_label)
    # A bare '(S)-' is the descriptor of the locant-free spelling ('preceded by a numerical or
    # letter locant ... when such locants are present'): with the locants cited the descriptor is '(2S)-' and
    # the spelling the caller built does not fit, so a name with a descriptor of the parent keeps the omitted
    # form it had.
    if (locants_are_forced() and retained_c2_unit_has_isotope_label() and prefix_texts and not stereo
            and all(_ALPHA_LOCANT_RE.match(t) for t in prefix_texts)):
        block = _join_prefixes(prefix_texts)
    else:
        block = unlocanted_prefix_block(prefix_texts, enclose_subsequent=enclose_subsequent)
    name = _join_prefix_to_name(block, parent)
    return f"{stereo}{name}" if stereo else name


def unlocanted_prefix_block(prefix_texts: List[str],
                            enclose_subsequent: bool = False) -> str:
    """The prefix block of a parent whose substitutable hydrogens all sit at one
    locant (the Blue Book: "All locants are omitted for parent
    compounds when all substitutable hydrogen atoms have the same locant"): each
    formatted prefix loses its leading locant set, a complex prefix is enclosed,
    and with ``enclose_subsequent`` every prefix after the first is set off by
    enclosing marks ('bromo(chloro)acetic acid'). The
    body of ``retained_acetic_from_prefixes``, shared with the chain prefixes of
    ``composer._integrate_universal_prefixes``."""
    unlocanted = [_ALPHA_LOCANT_RE.sub('', t) for t in prefix_texts]
    # stripping the alpha locant can leave a COMPLEX substituent
    # whose own enclosure no longer wraps the whole prefix -- e.g.
    # '[(methylsulfanyl)carbonyl]amino' (the [...] wraps only the acyl, 'amino'
    # trails outside). Joined bare it welds into '...aminoacetic acid'
    # requires the whole prefix enclosed -> '{[(methylsulfanyl)carbonyl]amino}'.
    # Wrap each unlocanted prefix that carries marks but is not already fully
    # enclosed; a fully-enclosed prefix ('(4-chlorophenoxy)') and a mark-free one
    # ('chloro') are left untouched (docstring examples preserved). Mirrors the
    # substituent_naming.py:2487 pattern.
    from .naming_utils import _is_fully_enclosed, apply_enclosing_marks

    def _mult_self_enclosed(tok: str) -> bool:
        # A 'bis(...)'/'tris(...)'/'tetrakis(...)'-shaped token is ALREADY fully
        # enclosed by its own multiplicative parentheses (parentheses
        # are used after 'bis','tris', etc.) -- the closing ')' is the last char
        # with nothing trailing -- so it must NOT be re-escalated to '[bis(...)]'.
        # _is_fully_enclosed only inspects the FIRST char, so it misses this (the
        # token starts with 'b'/'t', not a bracket) -> 'bis(2-hydroxyethoxy)acetic
        # acid', not '[bis(2-hydroxyethoxy)]acetic acid' (the Blue Book PIN).
        # 'di(propan-2-yl)' too: the multiplier stays outside the marks ('di(propan-2-yl)stibinous')
        for _m in ('bis', 'tris', 'tetrakis', 'pentakis', 'hexakis', 'di', 'tri', 'tetra'):
            if tok.startswith(_m) and _is_fully_enclosed(tok[len(_m):]):
                return True
        return False

    unlocanted = [
        apply_enclosing_marks(t, -1)
        if (('(' in t or '[' in t) and not _is_fully_enclosed(t)
            and not _mult_self_enclosed(t)) else t
        for t in unlocanted
    ]
    # (locant-omitted multi-prefix on a single-substitutable
    # retained parent): the FIRST cited substituent is bare, each SUBSEQUENT one is
    # set off by enclosing marks -- 'anilino(oxo)acetic acid' (the Blue Book),
    # 'bromo(chloro)acetic acid' (the Blue Book). A multiplicative prefix stays OUTSIDE the
    # marks (rule's last sentence): 'diphenyl' -> 'di(phenyl)', giving
    # 'hydroxydi(phenyl)acetic acid' (the Blue Book) -- NOT the halomethane bare-all
    # carve-out (which the BB's own di(phenyl) example contradicts here).
    #
    # The multiplier is read off the prefix's LOCANTS ('2,2-diphenyl': two locants,
    # 'di'), never off its spelling: a name that merely starts with those letters
    # is one substituent -- 'octanamido' was split into 'octa(namido)' ('(S)-
    # hydroxyocta(namido)acetic acid', gate-rejected, TRIAGE j12), likewise
    # 'decanoyl', 'heptanoyl', 'triazolyl', 'tetrazolyl', 'diazenyl'. A
    # 'bis(...)'-type prefix is enclosed by its own marks already.
    if enclose_subsequent and len(unlocanted) > 1:
        _count_mult = multiplier_table(3)

        def _locant_count(t: str) -> int:
            m = re.match(r'^(\d+[a-z]?(?:,\d+[a-z]?)*)-', t)
            return len(m.group(1).split(',')) if m else 1

        def _enclose_after_first(t: str, n: int, located: bool) -> str:
            if _is_fully_enclosed(t) or _mult_self_enclosed(t):
                return t
            # a text that came without its locants ('difluoro' on the nitrile path) reads its multiplier only before
            # a stem of the closed list (``_simple_multiplied``): 'chlorodi(fluoro)acetonitrile'
            split = None if located else _simple_multiplied(t)
            if split:
                return f"{split[0]}({split[1]})"
            _mp = _count_mult.get(n)
            if _mp and t.startswith(_mp) and len(t) > len(_mp):
                return f"{_mp}{apply_enclosing_marks(t[len(_mp):], -1)}"
            return apply_enclosing_marks(t, -1)
        unlocanted = [unlocanted[0]] + [
            _enclose_after_first(t, _locant_count(orig), bool(re.match(r'^\d', orig)))
            for t, orig in zip(unlocanted[1:], prefix_texts[1:])]
    return _join_prefixes(unlocanted)


# ---------------------------------------------------------------------------
# Lifted mononuclear enclosing-marks block (from
# _handler_shared.py:1037-1078) as a named function; the serializer calls this
# and the legacy assembler keeps its byte-identical inline copy (to be thinned
# to a call in a later phase).
# ---------------------------------------------------------------------------

# Mononuclear parent stems (one heavy atom of any element), keyed by the bare
# parent-hydride stem. Drives the serializer's structural `is_mononuclear`
# derivation (internal notes — DERIVE, no NameTreeNode field add). For
# `general_acyclic` only "meth" is reachable; the rest keep parity with the
# legacy structural flag for non-carbon mononuclear parents.
_MONONUCLEAR_STEMS = frozenset(
    {"meth", "silan", "phosphan", "boran", "german", "stannan", "plumban", "alan"}
)

_MULTIPLIER_PREFIXES = (
    'di', 'tri', 'tetra', 'penta', 'hexa', 'hepta', 'octa', 'nona', 'deca',
)


#: simple stems whose multiplied form ('dichloro', 'trimethyl') is read as multiplier + stem on a one-atom parent; a
#: closed list, because 'hexadecyl', 'tetradecyl', 'diazenyl' and 'disulfanyl' are single groups (USER ruling 2026-12-18)
_SAFE_MULTIPLIED_STEMS = frozenset({"fluoro", "chloro", "bromo", "iodo", "methyl", "ethyl", "propyl", "phenyl",
                                    "methoxy", "ethoxy", "cyano", "nitro", "hydroxy"})


def _simple_multiplied(t: str):
    """('di', 'chloro') for 'dichloro', or None when ``t`` is not a multiplier before a stem of the closed list."""
    for mp in ("tetra", "tri", "di"):
        if t.startswith(mp) and t[len(mp):] in _SAFE_MULTIPLIED_STEMS:
            return mp, t[len(mp):]
    return None


def apply_mononuclear_enclosing(prefix_texts: List[str], is_mononuclear: bool) -> List[str]:
    """Apply the mononuclear enclosing rule (the Blue Book).

    For a mononuclear parent hydride with >= 2 substituents: the FIRST cited
    substituent is bare; the SECOND AND FURTHER are EACH enclosed in
    parentheses (``bromo(chloro)(fluoro)methane``). A multiplied simple prefix keeps its
    multiplier outside the marks: "the multiplicative prefixes are not included in the
    parentheses" -- 'bromodi(chloro)(fluoro)methane', 'trichloro(fluoro)methane'
    (USER ruling 2026-12-18; 'ethyldi(methyl)phosphane (PIN)', 'chlorodi(methyl)borane
    (PIN)'; a multiplied first prefix stays bare, 'trichloro(iodomethyl)silane (PIN)'
    ). The multiplier is split off only before a stem of ``_SAFE_MULTIPLIED_STEMS``
    ('hexadecyl' and 'diazenyl' are one group each); any other multiplied text keeps the old
    all-bare form.

    THE single implementation of this rule: ``_handler_shared._assemble_fragments``
    used to carry a second, near-identical inline copy (differing only in two
    comment words) and therefore a second copy of the compound-hyphen test; it now
    calls this function.

    A first prefix that carries a locant or marks of its own ('(oxetan-2-yl)', '(4-chlorophenyl)')
    stays as it is and every simple prefix after it is enclosed ('(oxetan-2-yl)(phenyl)methanone',
    the book's '(4-chlorophenyl)(phenyl)methanone oxime', the Blue Book).
    """
    if not (is_mononuclear and len(prefix_texts) >= 2):
        return prefix_texts

    def _is_simple_prefix(t: str) -> bool:
        # simple = no locant prefix, no existing enclosing marks, no compound
        # hyphen, no multiplicative prefix; bromo/chloro/fluoro/iodo/nitro etc.
        # A locant-bearing first substituent already routes through the
        # `re.match(r'^\d', ...)` path in the caller and is excluded here (the
        # Blue Book exempts only the locant-bearing first prefix from this rule).
        #
        # The italicized-prefix carve-out is the SHARED primitive, never a raw
        # `'-' in t`: // make the hyphen of a leading italicized
        # structural prefix part of a SIMPLE retained name (the Blue Book cites
        # '*tert*-butyldi(methyl)phosphane' (PIN) with the group BARE). A raw test
        # classed 'tert-butyl' as compound, which flipped `all(...)` below to False
        # and so silently switched OFF the first-bare/rest-enclosed transform for
        # EVERY prefix in the name, not merely the tert- one.
        _ital_bare = italicized_prefix_is_bare(t)     # GUARD: /carve-out
        if (re.match(r'^\d', t) or '(' in t or '[' in t
                or ('-' in t and not _ital_bare)):
            return False
        return not any(t.startswith(mp) for mp in _MULTIPLIER_PREFIXES)

    if all(_is_simple_prefix(t) for t in prefix_texts):
        # FIRST cited bare; SECOND AND FURTHER each enclosed.
        return [prefix_texts[0]] + [f"({t})" for t in prefix_texts[1:]]
    # "the first cited substituent never has enclosing marks unless it includes a
    # locant"; the second and further are enclosed all the same, a multiplier outside the marks
    # ('bromodi(chloro)(fluoro)methane'). A multiplied text that is not a known simple stem keeps the
    # all-bare form (no new spelling where the split is not certain).
    multiplied = [t for t in prefix_texts if any(t.startswith(mp) for mp in _MULTIPLIER_PREFIXES)]
    if multiplied:
        if not all(_simple_multiplied(t) for t in multiplied) or not all(
                _simple_multiplied(t) or _is_simple_prefix(t) for t in prefix_texts):
            return prefix_texts
        out = [prefix_texts[0]]
        for t in prefix_texts[1:]:
            split = _simple_multiplied(t)
            out.append(f"{split[0]}({split[1]})" if split else f"({t})")
        return out
    return [prefix_texts[0]] + [f"({t})" if _is_simple_prefix(t) else t
                                for t in prefix_texts[1:]]


# ---------------------------------------------------------------------------
# Lifted suffix<->prefix locant-collision resolver (from
# _handler_shared.py:963-1015), refactored to operate on neutral
# (text, locants) tuples instead of NameFragment. Chains return the input
# unchanged early (no-op for general_acyclic); it exists so the serializer
# reaches byte-identity on ring parents too.
# ---------------------------------------------------------------------------


def resolve_suffix_prefix_collision(
    suffix_locants: List[int],
    prefix_pairs: List[Tuple[str, tuple]],
    is_ring: bool,
    parent_size: int,
) -> List[Tuple[str, tuple]]:
    """Remove prefix locants that collide with a suffix locant (suffix wins).

    Mirrors ``_assemble_fragments:963-1015``. Returns ``prefix_pairs`` unchanged
    when the parent is not a ring, there is no suffix locant, or no collision is
    detected (the general_acyclic-chain no-op path).
    """
    if not (is_ring and suffix_locants and prefix_pairs):
        return prefix_pairs

    from ..rules.locant_validation import detect_locant_collisions

    suffix_locants_list = list(suffix_locants)
    prefix_locant_groups = [list(loc) for (_, loc) in prefix_pairs if loc]
    if not (suffix_locants_list and prefix_locant_groups):
        return prefix_pairs

    collisions = detect_locant_collisions(
        suffix_locants_list,
        prefix_locant_groups,
        parent_type="ring",
        parent_size=parent_size,
    )
    if not collisions:
        return prefix_pairs

    collision_set = set(loc for _, loc in collisions)
    adjusted: List[Tuple[str, tuple]] = []
    for text, locants in prefix_pairs:
        if locants:
            new_locants = tuple(l for l in locants if l not in collision_set)
            adjusted.append((text, new_locants))
        else:
            adjusted.append((text, locants))
    return adjusted


def is_ring_parent_name(parent_text: str) -> bool:
    """True when the parent stem names a ring system (the collision gate).

    Same keyword scan the legacy ``_assemble_fragments`` uses inline at
    ``_handler_shared.py:966-974`` — extracted so the serializer applies the
    identical ring test.
    """
    return any(
        kw in parent_text.lower()
        for kw in ('cyclo', 'benz', 'pyrid', 'pyrrol', 'furan',
                   'thiophen', 'imidazol', 'naphthal', 'indol',
                   'quinol', 'pyrimid', 'pyrazin', 'oxazol',
                   'thiazol', 'triazol', 'morpholin', 'piperidin',
                   'pyrrolidin', 'aziridin', 'oxiran', 'thiiran',
                   'oxetan', 'azetidin', 'thietan')
    )


# ---------------------------------------------------------------------------
# / -- one multiplied group per identical prefix, whatever atom
# kind (a ring or chain carbon, an amide or amine N, an ester O) carries it.
# ---------------------------------------------------------------------------

_LOCANT_HEAD_RE = re.compile(r"^(\d+)([a-z]*)(.*)$")


def prefix_locant_order_key(locant) -> tuple:
    """Order one locant within a multiplied prefix's locant set.

    (the Blue Book): "Italic capital and lower-case letter locants
    are lower than Greek letter locants, which, in turn, are lower than numerals";
    : "Primed locants are placed immediately after the corresponding unprimed
    locants in a set arranged in ascending order; locants consisting of a number
    and a lower-case letter ... are placed immediately after the corresponding
    numeric locant". So the italic element locants ``N``, ``N'``, ``N2``, ``O``,
    ``S`` lead (in their own order: letter, then prime or superscript), then the
    numerals by value, a letter-suffixed numeral (``3a``) and a primed one (``4'``)
    right after their numeral. The Blue Book's mixed sets:
    '*N*,*N*,2-trimethyl...propanamide (PIN)', '*N*,1,4-triphenyl-1*H*-
    1,2,4-triazol-4-ium-3-aminide (PIN)'.
    """
    if isinstance(locant, bool):
        raise TypeError(f"bad locant {locant!r}")
    if isinstance(locant, int):
        return (1, locant, "", 0, "")
    text = str(locant)
    m = _LOCANT_HEAD_RE.match(text)
    if m:
        return (1, int(m.group(1)), m.group(2), m.group(3).count("'")
                + m.group(3).count("\u2032"), m.group(3))
    head = text.rstrip("0123456789'\u2032")
    tail = text[len(head):]
    digits = "".join(ch for ch in tail if ch.isdigit())
    return (0, 0, head, int(digits) if digits else 0,
            tail.count("'") + tail.count("\u2032"))


def identical_prefixes_grouped() -> bool:
    """False while :func:`identical_prefixes_cited_apart` is active: the producers
    then cite each source's prefix groups on their own ('N,N-diphenyl-6-phenyl')
    instead of one group per identical prefix ('N,N,6-triphenyl')."""
    from .memo import prefixes_apart_var
    return not prefixes_apart_var.get()


class identical_prefixes_cited_apart:
    """Context: name with identical prefixes of different atoms cited apart.

    'Different isotopic modifications on otherwise identical
    substituents' (the Blue Book): "When two substituent groups are
    isotopically modified in different ways so that they cannot be combined
    together using multiplicative terms such as 'di-', 'bis-', etc., they are cited
    separately". The isotope decorator names the isotope-STRIPPED skeleton,
    where the groups look identical and are multiplied ('N,N,6-triphenyl'); when a
    label sits on one member only, no descriptor can be placed on that name, and the
    skeleton is named again inside this context so the members stand apart."""

    def __enter__(self):
        from .memo import prefixes_apart_var
        self._token = prefixes_apart_var.set(True)
        return self

    def __exit__(self, *exc):
        from .memo import prefixes_apart_var
        prefixes_apart_var.reset(self._token)
        return False


def combine_identical_prefix_groups(entries):
    """Merge the prefix groups of one substitutive name that carry the SAME prefix.

    ``entries`` is an iterable of ``(name, locants)`` in citation order, where a
    ``name`` may occur more than once because different producers collected it --
    the ring or chain carbons in one list, the nitrogens of an amide or amine suffix
    in another. Returns ``[(name, locants), ...]`` with every identical ``name``
    combined into ONE group at its first position, the locants ordered by
    :func:`prefix_locant_order_key`.

    (the Blue Book) (b): the basic multiplying prefixes
    "indicate a multiplicity of: ... simple substituent prefixes", and
    'bis', etc., of substituted ones -- a multiplicity of the PREFIX, not
    of the atom kind it sits on. The Blue Book's PINs cite one group across italic
    and numeric locants: '*N*,2-dimethylpropanamide' and '*N*,*N*,2-trimethyl-3-
    {...}propanamide (PIN)', '*N*,4-dimethyl-*N*-(3-methylphenyl)benzamide
    (PIN)', '*N*,1-bis(4-chlorophenyl)methanimine (PIN)',
    '*N*,1,4-triphenyl-1*H*-1,2,4-triazol-4-ium-3-aminide (PIN)', and
    across differently numbered nitrogens '*N*1,*N*3-dimethylpropanediamide (PIN)'
    . This is the grouping only; each producer
    keeps its own formatter (marks, multiplier) and its own citation order.
    """
    order: List[str] = []
    merged = {}
    for name, locants in entries:
        if name not in merged:
            merged[name] = []
            order.append(name)
        merged[name].extend(locants)
    return [(name, sorted(merged[name], key=prefix_locant_order_key))
            for name in order]


__all__ = [
    "prefix_locant_order_key",
    "combine_identical_prefix_groups",
    "identical_prefixes_grouped",
    "identical_prefixes_cited_apart",
    "_estimate_parent_size_from_name",
    "_build_unsaturation_infix",
    "dinuclear_chain_length",
    "bond_locant_omitted_on_dinuclear_chain",
    "_build_hydrocarbon_name",
    "multiple_bond_endings_spellable",
    "_join_prefixes",
    "_join_prefix_to_name",
    "apply_mononuclear_enclosing",
    "resolve_suffix_prefix_collision",
    "is_ring_parent_name",
    "_MONONUCLEAR_STEMS",
]


def merged_n_and_c_entries(sub_tags, n_entries, c_prefixes, c_entries, features=None) -> list:
    """The prefix entries of a polyamine with one entry per simple prefix name: the N-locants of an identical simple
    prefix on the nitrogens come first in the one multiplied prefix, then the numerical locants of its carbon ones
    ('N1,N4,2-trimethylbutane-1,4-diamine'). identical prefixes are one multiplied prefix with all their
    locants; the book cites the N-locant first ('N,4-dimethyl-N-(3-methylphenyl)benzamide', the Blue Book;
    'N,2-dimethylpropanamide'). ``n_entries`` follow the order of ``sub_tags````c_entries`` that of
    ``c_prefixes`` (``NameFragment``). A compound or enclosed name is not merged. The merge needs N-locants that the
    other orientation of the principal chain of ``features`` gives again ('N1,N4'): where reversing it moves an N-locant
    ('N2' <-> 'N4' on pentane-2,4-diamine) the book's choice between the two numberings, 'N4,2-dimethylpentane-2,4-
    diamine (PIN)' (the Blue Book), is not built here, and the entries stay as they were (below the PIN)."""
    from .naming_utils import alpha_sort_key_with_locants, multiplied_component
    from ..data.chain_names import multiplying_prefix
    from ..data.locant_text import render_locants
    chain_length = len(getattr(features, "principal_chain", None) or ())
    n_names = list(sub_tags)
    merged_n, out_c = set(), []
    for frag, entry in zip(c_prefixes, c_entries):
        base, count = getattr(frag, "text_without_locants", None), len(getattr(frag, "locants", None) or ())
        if base and count > 1:
            mult = multiplying_prefix(count)
            base = base[len(mult):] if mult and base.startswith(mult) else None
        if (not base or not count or base not in sub_tags or base in merged_n or not base.isalpha()
                or not _n_locants_survive_reversal(sub_tags[base], chain_length)):
            out_c.append(entry)
            continue
        tags = sorted(sub_tags[base], key=lambda t: (int(t.replace("'", "")[1:] or 0), t.count("'"), t))
        locants = list(tags) + [str(loc) for loc in sorted(frag.locants)]
        rendered = f"{render_locants(locants)}-{multiplied_component(len(locants), base, base)}"
        merged_n.add(base)
        out_c.append((alpha_sort_key_with_locants(base, (0, ())), rendered))
    kept_n = [entry for name, entry in zip(n_names, n_entries) if name not in merged_n]
    return kept_n + out_c


def _n_locants_survive_reversal(tags, chain_length: int) -> bool:
    """True when the N-locants ``tags`` ('N1', 'N4') are the same set on the reversed chain of ``chain_length``."""
    try:
        nums = sorted(int(t.replace("'", "")[1:]) for t in tags)
    except ValueError:
        return False
    return bool(chain_length) and nums == sorted(chain_length + 1 - n for n in nums)
