"""Spelling check a name built on urea, thiourea, a carbamate or a thiocyanate while an acyl group on a ring
nitrogen outranks that class (registered with :func:`orthonym.validation.pin_spelling.register`).

"Seniority order for classes", Table 4.1 (the Blue Book): the acids of 7a (carboxylic, carbothioic,
carboximidic ... acids) come before the carbonic acids of 7b; esters (9) before acid halides and pseudohalides (10) before
amides (11) before hydrazides (12). Amides rank as their acids: "amides from carboxylic acids, including formamide, are
senior to urea" ("Seniority order of urea among amides"). An acyl group on a ring nitrogen is a
function of the ring: 'piperidine-1-carboxamide (PIN)', 'piperidine-1-carbodithioic acid (PIN)'; an acyl
cyanide is named by functional class, "acyl cyanides are senior to nitriles" ('butanoyl cyanide
(PIN)'). So 'N-(1-carbonocyanidoylpiperidin-4-yl)-N'-(4-oxocyclohexyl)urea' or
'N-ethyl-N'-[1-(methylcarbamothioyl)piperidin-4-yl]urea' name the right molecule on a junior parent: correct, but no PIN.

The structure is read by :func:`ring_n_acyl.ring_n_acyl_outranks`; the name only for the parent word its last word ends
on. A name on any other parent is not judged.
"""
from __future__ import annotations

from ..pin_spelling import SpellingFailure, register
from .ring_n_acyl import carbamate_anion_present, ring_n_acyl_outranks

#: the parent word at the end of the name and the class it names
_PARENTS = (("selenourea", "thiourea"), ("thiourea", "thiourea"), ("urea", "urea"), ("carbamate", "carbamate"),
            ("thiocyanate", "thiocyanate"))


def _parent_class(name: str):
    word = name.strip().split()[-1].rstrip(")]}")
    for parent, cls in _PARENTS:
        if word.endswith(parent):
            return cls
    return None


@register('P-41')
def ring_n_acyl_parent_check(mol, name):
    """A urea, thiourea, carbamate or thiocyanate parent below an acyl group on a ring nitrogen."""
    if not name or mol is None:
        return None
    cls = _parent_class(name)
    if cls == "carbamate" and carbamate_anion_present(mol):
        cls = "carbamate_anion"     # a carbamate salt names the anion (class 4), not an ester
    if cls is None or not ring_n_acyl_outranks(mol, cls):
        return None
    return SpellingFailure('P-41', f"an acyl group on a ring nitrogen (a function of the ring: an acid, ester, acid "
                                   f"halide or cyanide, or amide) outranks the {cls} named as the parent")
