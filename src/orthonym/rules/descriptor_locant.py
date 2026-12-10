"""The locant of a lone stereodescriptor: cited only when the name unit it relates to cites numeric locants.

A name unit is the parent (the name at the front of which the descriptor stands) or one enclosed prefix. The
book cites the locant of a stereogenic unit "when such locants are present" and leaves it out when the name needs
none:

- the Blue Book (heading "NAMING OF STEREOISOMERS"): stereodescriptors "are preceded by a numerical or letter
  locant to describe the position of the stereogenic unit when such locants are present".
- the Blue Book (heading "Descriptors 'E' and 'Z' to denote double bonds linked to heteroatoms"): "No locant
  is required before the stereodescriptor when none is present in a name, but the stereodescriptor is placed in
  parentheses"; '(Z)-diphenyldiazene (PIN)' and '(Z)-N-hydroxy(4-chlorophenyl)(phenyl)methanimine (PIN)'
  : the 4 inside an enclosed substituent is not a locant of the unit.
- the Blue Book: "When no locant is required in the name of the chiral compound, no locant is necessary before
  the stereodescriptor"; '[(R)-germyl(methoxy)(methylsulfanyl)methyl]silane (PIN) (the locant '1' is related to the
  digraph; it is not required in the name)'; '3-[(S)-(cyclopenta-1,4-dien-1-yl)(hydroxy)methyl]
  cyclopenta-2,4-dien-1-ide (PIN)'.

A unit that cites numeric locants keeps the locanted form: '[(1R)-1-chloropropyl]benzene (PIN)',
'(1E)-1-[...]-N-[...]methanimine (PIN)', '[(1E)-2-phenylethen-1-yl]'. Project decision of 2026-12-09
("bare if no numbers"): a lone E/Z or R/S descriptor on a unit without numeric locants is written bare. Only a descriptor at
locant 1 (the free valence of a prefix, the first atom of a chain parent) is written bare here; a descriptor with
another locant on a number-free unit ('ethyl (2E)-(piperidin-3-ylidene)acetate': "Chain locants are used when double
bonds are 'exo' to the chain"), a ring parent ('(8aR)-octahydroindolizine') and a block of several
descriptors keep their form. Each writer of a descriptor asks this module, with the stereo-free name of its unit.
(``rules.bare_descriptor`` writes the bare form where a locant licence withdraws the locants of a ring or a parent
compound; this module decides from the name of the unit.)
"""
import re
from typing import Any, Callable, Iterable, List, Optional, Sequence, Tuple

from ..assembly.naming_utils import enclosing_closer, top_level_text, top_level_tokens
from .lambda_convention import LAMBDA

#: a bonding number ('1λ5'): the number after the lambda is not a locant
_BONDING_NUMBER = re.compile(rf"{LAMBDA}\d+")

#: an isotopic descriptor ('(2-13C)', '(2,2,2-2H3)', '(1-15N)', '(13C)'): its locants, before each '-', are locants of
#: the unit it stands in; its mass numbers are not
_NUCLIDE = r"\d+[A-Z][a-z]?\d*"
_ISOTOPE_PART = rf"(?:(\d+[a-z]?'*(?:,\d+[a-z]?'*)*)-)?{_NUCLIDE}"
_ISOTOPE_DESCRIPTOR = re.compile(rf"\({_ISOTOPE_PART}(?:,{_ISOTOPE_PART})*\)")
_ISOTOPE_LOCANTS = re.compile(rf"(\d+[a-z]?'*(?:,\d+[a-z]?'*)*)-{_NUCLIDE}")


def own_level(unit: str) -> str:
    """``unit`` without its enclosed parts: every character inside parentheses, square brackets or braces, at any
    depth, is dropped ('hydroxy[(2S)-piperidin-2-yl]methyl' -> 'hydroxymethyl'), except the locants of an isotopic
    descriptor of the unit itself, which are locants of the unit ('phenyl(1-15N)diazenyl' -> 'phenyl1diazenyl')."""
    with_locants = _ISOTOPE_DESCRIPTOR.sub(lambda m: "".join(_ISOTOPE_LOCANTS.findall(m.group(0))), unit or "")
    return top_level_text(with_locants, clamp=True)


def unit_cites_numeric_locant(unit: str) -> bool:
    """Does the stereo-free name ``unit`` cite a numeric locant at its own level? 'prop-1-en-1-yl', '1-chloropropyl'
    and 'propan-1-imine' do; 'phenyldiazenyl', '(4-nitrophenyl)diazenyl', 'hydroxy[(2S)-piperidin-2-yl]methyl' and
    "N'-methylethanimidamide" do not (a number of an enclosed substituent belongs to that substituent)."""
    if not any(ch.isdigit() for ch in unit or ""):
        return False
    return any(ch.isdigit() for ch in _BONDING_NUMBER.sub("", own_level(unit)))


def _isotopic_scope() -> bool:
    """True while a skeleton is named for an isotopically modified compound. Its labels are stripped before naming
    and its descriptors are spliced into the name afterwards ('phenyl(1-15N)diazenyl', 'N-methyl(2-13C)ethanimidic
    acid'), so the unit's text here does not show the locants they bring. Kept as before this rule, a conservative
    choice: "When locants are needed for defining the structure of the parent structure or of a unit of structure as
    defined by its appropriate enclosing marks, then all locants must be cited for the parent structure or that
    structural unit" (heading "Letter and/or numeral locants", the Blue Book), which asks for the locant only
    in the unit whose label needs one ('phenyl(1-15N)diazenyl'); a label in another unit, or one that needs no
    locant, would leave this unit bare (not built: such names keep the locanted form)."""
    from ..assembly.locant_omission import isotopic_scope_reason
    return isotopic_scope_reason() is not None


def lone_descriptor(locant: Any, code: str, unit: str) -> str:
    """The block of the one stereodescriptor ``code`` at ``locant`` written in front of ``unit``: '(E)-' when the
    locant is 1 and ``unit`` cites no numeric locant (outside an isotopic naming scope), else the locanted block
    '(1E)-'."""
    if locant == 1 and not unit_cites_numeric_locant(unit) and not _isotopic_scope():
        return f"({code})-"
    from .stereochemistry import format_stereodescriptor_string
    return format_stereodescriptor_string([(locant, code)])


#: an R/S block that cites no locant: '(S)', '(R,S)'
_BARE_RS_BLOCK = re.compile(r"\((?:[RS])(?:,[RS])*\)")


def _unit_after(name: str, end: int) -> str:
    """The name unit that the block ending at ``end`` stands in front of: the rest of its enclosing level."""
    close = enclosing_closer(name, end)
    return top_level_tokens(name[end:close], " ")[0]


def misplaced_bare_descriptor(name: str) -> bool:
    """Does ``name`` hold an R/S block without locants that this rule does not allow: several descriptors
    ('(R,S)-'), or one in front of a unit that cites numeric locants ('(S)-6-hydroxy-...-8-yl', whose locant is
    required)? A lone descriptor on a number-free unit ('{(S)-hydroxy[(2S)-piperidin-2-yl]methyl}')
    is not misplaced."""
    for m in _BARE_RS_BLOCK.finditer(name or ""):
        if "," in m.group(0) or unit_cites_numeric_locant(_unit_after(name, m.end())):
            return True
    return False


def descriptor_block(descriptors: Sequence[Tuple[Any, str]], unit: str) -> str:
    """The block of ``descriptors`` ((locant, code) pairs in locant order) in front of ``unit``: one descriptor as
    :func:`lone_descriptor`, several with their locants ('(1S,2R)-'), none as ''."""
    if not descriptors:
        return ""
    if len(descriptors) == 1:
        return lone_descriptor(descriptors[0][0], descriptors[0][1], unit)
    from .stereochemistry import format_stereodescriptor_string
    return format_stereodescriptor_string(list(descriptors))


# ---------------------------------------------------------------------------------------------------------------
# The parent: the C=N of the principal characteristic group on a chain ('(E)-N-butylethanimine')
# ---------------------------------------------------------------------------------------------------------------

def bare_parent_descriptor(features: Any, atom_to_locant: dict, descriptors: List[Tuple[Any, str]]) -> Optional[str]:
    """'(E)-' or '(Z)-' when the one descriptor of a chain parent, at locant 1, is the configuration of the C=N (or
    N=N) double bond of the principal characteristic group itself: the C=N of 'ethanimine', 'N-methylethanimidic
    acid', 'ethanehydrazonic acid'. None for anything else: an R/S centre, a C=C of the chain, a double bond to an
    atom of a prefix ('(methoxyimino)', an '-ylidene'). Whether the bare form is written depends on the complete name
    of the parent, which the caller has not built yet: the stereo fragment carries it as its ``text_without_locants``
    and the writer of the complete name chooses (:func:`with_unit_descriptor`)."""
    if len(descriptors) != 1 or descriptors[0][0] != 1 or descriptors[0][1] not in ("E", "Z") or _isotopic_scope():
        return None
    chain = set(getattr(features, "principal_chain", None) or ())
    if not chain or not set(atom_to_locant) <= chain:
        return None
    group = {a for match in (getattr(features, "principal_group_atoms", None) or ()) for a in match}
    mol = features.mol
    cited = [b for b in mol.GetBonds()
             if b.HasProp("_CIPCode") and b.GetProp("_CIPCode") in ("E", "Z")
             and (b.GetBeginAtomIdx() in atom_to_locant or b.GetEndAtomIdx() in atom_to_locant)]
    if len(cited) != 1 or cited[0].GetProp("_CIPCode") != descriptors[0][1]:
        return None
    off_chain = {cited[0].GetBeginAtomIdx(), cited[0].GetEndAtomIdx()} - chain
    if len(off_chain) != 1:
        return None
    n = off_chain.pop()
    if n not in group or mol.GetAtomWithIdx(n).GetSymbol() != "N":
        return None
    return f"({descriptors[0][1]})-"


def _offered(fragments: Iterable[Any]) -> Tuple[Optional[Any], Optional[str]]:
    """The one stereo fragment of ``fragments`` and the bare form it offers (None when it offers none)."""
    stereo = [f for f in fragments if getattr(f, "fragment_type", None) == "stereo"]
    if len(stereo) != 1:
        return None, None
    return stereo[0], getattr(stereo[0], "text_without_locants", None)


def with_unit_descriptor(fragments: List[Any], render: Callable[[List[Any]], Optional[str]]) -> List[Any]:
    """``fragments`` (the complete fragments of a parent unit) with the stereo fragment written in the bare form it
    offers when the unit, rendered by ``render`` without the stereo fragment, cites no numeric locant; unchanged
    otherwise. The fragment is replaced, so every renderer of the list (the name, the name tree) writes one form."""
    stereo, bare = _offered(fragments)
    if not bare:
        return fragments
    unit = render([f for f in fragments if f is not stereo])
    if not unit or unit_cites_numeric_locant(unit):
        return fragments
    import dataclasses
    return [dataclasses.replace(f, text=bare) if f is stereo else f for f in fragments]


def bond_descriptor_block(mol: Any, bond: Any, unit: str) -> Optional[str]:
    """The lone E/Z block of the double bond ``bond`` in front of ``unit`` (:func:`lone_descriptor` at locant 1): ''
    when the bond carries no configuration, None when it carries one the labeller gives no E/Z ('(E)-' in
    '(E)-phenyldiazenyl', '(E)-' in '(E)-(...)methylidene')."""
    from rdkit import Chem
    if bond.GetStereo() == Chem.BondStereo.STEREONONE:
        return ""
    from ..perception.stereo import assign_stereochemistry
    assign_stereochemistry(mol)
    ez = bond.GetProp("_CIPCode") if bond.HasProp("_CIPCode") else None
    return lone_descriptor(1, ez, unit) if ez in ("E", "Z") else None
