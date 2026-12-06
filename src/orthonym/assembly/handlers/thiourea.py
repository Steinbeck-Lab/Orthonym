"""Chalcogen-urea handler — retained parent thiourea/selenourea/tellurourea.

Residue R3. Mirrors ``handlers/urea.py`` exactly; the body lives in
``composer._try_name_thiourea`` for the same reason urea's does.

IUPAC cite: "Chalcogen analogues of urea and isourea"
(the Blue Book), subsection:
*"Chalcogen analogues of urea are named by functional replacement nomenclature
using the prefixes 'thio', 'seleno', and 'telluro'. Preferred IUPAC names use
the letter locants N, and N'."*  Worked ``(PIN)`` examples: ``thiourea (PIN)``
and ``N-(butan-2-yl)selenourea (PIN)``.

Why the parent is the thiourea and not the ring the molecule also carries:
ranks urea *"as an amide of carbonic acid"*
Table 4.1 puts amides at class 11 against carbon rings at class 40
; selects on that order; and the
"ring outranks chain" licence is gated on *"Within the same heteroatom class"*
, which a class-40 ring does not share with an amide.
"""
from __future__ import annotations

from typing import Any, Optional

from ..name_tree import NameTreeNode, NamingResult


def thiourea_parent_expected(features: Any) -> bool:
    """True when the PIN of this molecule is a thiourea name while another group was perceived as principal
    (``urea.plain_diamide_rank``); the inner dispatch labels any other handler's name below the PIN, as for urea
    ('1-[4-(carbamothioylamino)phenyl]-2-diazoethan-1-one', which the principal-class check does not read)."""
    from .urea import plain_diamide_rank
    try:
        return plain_diamide_rank(features, 'thiourea') == 'senior'
    except Exception:  # noqa: BLE001 -- no answer: no label change
        return False


def _is_thiourea(features: Any) -> bool:
    """Chalcogen-urea FG present AND no principal group senior to it.

    Mirrors ``_is_urea``. A senior group keeps this handler off the molecule: ``CNC(=S)NCCC(=O)O`` has the
    carboxylic acid (class 7 against the amide class 11), so the thiourea is the ``(methylcarbamothioyl)amino``
    PREFIX built by ``substituent_prefix_forms.get_n_substituted_carbamothioylamino_prefix``. A junior principal group
    (a nitrile, aldehyde, ketone, hydroxy group, amine, ...) does not: thiourea, carbonothioic diamide
    (the Blue Book), is an amide of class 11 (heading "SENIORITY ORDER FOR CLASSES"), so
    'N-(2-hydroxyethyl)thiourea', not '2-(carbamothioylamino)ethan-1-ol' (``thiourea_parent_expected``; hydrazide and
    imide principals keep their handler, as for urea).
    """
    from .urea import _PRINCIPALS_JUNIOR_TO_UREA_ABOVE_NITRILE
    fg = getattr(features, 'functional_groups', None) or {}
    if not fg.get('thiourea'):
        return False
    principal = getattr(features, 'principal_group', None)
    if principal is None:
        return True
    if fg.get('nitrooxy') or fg.get('nitrite') or principal in _PRINCIPALS_JUNIOR_TO_UREA_ABOVE_NITRILE:
        return False
    return thiourea_parent_expected(features)


def name_thiourea(
    features: Any, mol: Any = None, style: str = "pin",
) -> Optional[NamingResult]:
    """Tier-B chalcogen-urea retained-name handler."""
    from ..candidate_pool import get_current_pool
    from ..composer import (
        _inject_stereo_if_missing,
        _try_name_thiourea,
    )

    name = _try_name_thiourea(features)
    if not name:
        return None

    # `_try_name_thiourea` builds a COMPLETE name (retained parent + every
    # N-substituent; it REFUSES rather than skipping an un-nameable one), so
    # enrichment can only spell an atom twice -- it re-discovered the handler's
    # own core and produced `1-(carbamothioylamino)N-cyclohexylthiourea`, the
    # single thiourea unit spelled TWICE. Not enriched.

    pool = get_current_pool()
    cand = pool.add(name, "thiourea", features)
    if cand is None:
        return None

    # The retained chalcogen-urea parent has NO numbered skeleton -- its only
    # locants are the italic letters N / N' (the Blue Book
    # "Numerical locants are no longer used for thiourea in the IUPAC preferred
    # name"). Declaring that scope stops a numeric front-of-name stereo block
    # being prepended: `(1S,3R,5S)-N-[1-(bicyclo[2.2.1]heptan-2-yl)ethyl]-N'-
    # (prop-2-en-1-yl)thiourea` cites 1/3/5 against a parent that has no atom
    # 1, 3 or 5, and is OPSIN-unparseable. Stereo inside an N-substituent is
    # still cited there by the substituent namer
    # (`N-[(S)-1-cyclohexylethyl]-N'-(prop-2-en-1-yl)thiourea`).
    final_name = _inject_stereo_if_missing(features, cand.name,
                                           atom_to_locant=None,
                                           parent_scope='retained_no_locants')
    return NamingResult(
        name=final_name,
        tree=NameTreeNode(
            parent_stem=final_name,
            class_id="thiourea",
            iupac_section_cite="P-66.1.6.1.3",
            fragment_legacy=final_name,
        ),
        atom_to_locant_hint=None,
    )


__all__ = ["name_thiourea", "_is_thiourea"]
