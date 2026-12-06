"""The order of citation of different cations, and of different anions, in the name of a salt.

Heading "" (the Blue Book): "Different cations are cited in alphabetical order"
('ammonium potassium hexanedioate (PIN)'). The book writes different anions the same way: 'magnesium
iodide methanide', 'butanedioyl bromide chloride (PIN)', and for the anion words of esters
"names of anions are cited in alphanumerical order". Heading "ALPHANUMERICAL ORDER"
,: "Nonitalic Roman letters are considered first, unless used as locants"; "": a name is
"considered to begin with the first letter of its complete name" ('7-(1,2-difluorobutyl)-5-ethyltridecane (PIN)').

So an ion word is ordered by the letters of its complete name ('2,6-dimethylphenoxide' under 'd'), without its
locants (the letter of a compound locant too: '4a', '3a', "8a'"), its italic letter locants ('N,N,N-'), its italic
prefixes (``tert-``, ``endo-``, the configurational prefixes of carbohydrates: ``D-glycero-D-gulo-``), its fusion
letters ('[b,d]', '[de]'), its isotopic and stereochemical descriptors: 'calcium chloride 4-chlorophenoxide', not
'calcium 4-chlorophenoxide chloride'. The
stoichiometric prefix of the salt ('di' of 'dichloride', 'bis' of 'bis(...)') is not part of the word: the callers
sort the bare ion names and multiply them afterwards. Names whose letters are the same are ordered by
``alpha_sort_key_total`` (configuration, then locants, then the name as given), so the order is total.
"""
from __future__ import annotations

import contextvars
import re

from rdkit import Chem

from ..assembly.naming_utils import alpha_sort_key_total, strip_alphanumerical_noise

#: Set while ``rules.salts.name_salt`` builds the name again with the ion words in the order of their plain strings
#: (:func:`in_citation_order`).
PLAIN_ORDER = contextvars.ContextVar("orthonym_salt_plain_order", default=False)

#: italic letter locants: 'N-', 'N,N,N-', 'O2-', "N'-", 'Se-'
_LETTER_LOCANTS = re.compile(r"(?<![A-Za-z])[A-Z][a-z]?\d*'*(?:,[A-Z][a-z]?\d*'*)*-")
#: italic prefixes that are not part of alphanumerical order, the configurational prefixes of carbohydrates among them
#: ('D-glycero-D-gulo-heptonate' under 'h'; the 'D-' goes with the letter locants)
_ITALIC_PREFIXES = re.compile(r"(?<![A-Za-z])(?:tert|sec|cis|trans|endo|exo|syn|anti|meso|erythro|threo|all|rel|rac"
                              r"|glycero|ribo|arabino|xylo|lyxo|allo|altro|gluco|manno|gulo|ido|galacto|talo)-")
#: the letter of a compound locant: '4a', '3a,7a', "8a'", '4a(2H)'
_COMPOUND_LOCANT_LETTER = re.compile(r"(?<=\d)[a-z](?![a-z])")
#: a bracket with no word in it: a fusion descriptor ('[b,d]', '[de]', "[1,2-b:4,5-b']", "[2',3':4,5]") or the
#: numbers of a von Baeyer or spiro name ('[2.2.1]')
_BRACKET = re.compile(r"\[[^\[\]]*\]")
_WORD = re.compile(r"[a-z]{3,}")
#: an isotopic descriptor in parentheses: '(2H3)', '(36Cl)', '(4-2H)', '(1,2-13C2)'
_ISOTOPE = re.compile(r"\((?:[\d',]+-)?\d+[A-Z][a-z]?\d*(?:,(?:[\d',]+-)?\d+[A-Z][a-z]?\d*)*\)")


def ion_letters(name: str) -> str:
    """The letters that order the ion word ``name`` (see the module docstring)."""
    text = _ISOTOPE.sub("", name)
    text = _LETTER_LOCANTS.sub("", text)
    text = _ITALIC_PREFIXES.sub("", text)
    text = _BRACKET.sub(lambda m: m.group() if _WORD.search(m.group()) else "", text)
    text = _COMPOUND_LOCANT_LETTER.sub("", text)
    text = strip_alphanumerical_noise(text)
    return "".join(ch for ch in text if "a" <= ch <= "z")


def ion_citation_key(name: str) -> tuple:
    """Sort key of a bare cation or anion name in a salt name: its letters, then ``alpha_sort_key_total`` (the plain
    string while :data:`PLAIN_ORDER` is set)."""
    if PLAIN_ORDER.get():
        return (name,)
    return ion_letters(name), alpha_sort_key_total(name)


def in_citation_order(mol, name: str, ion_groups, plain_name) -> str:
    """``name``, its ions cited in alphanumerical order, when no group of ``ion_groups`` (the cation names, the anion
    names) sorts otherwise as plain strings or when OPSIN 2.9.0 reads ``name`` back to the input's full InChIKey.

    Else the name ``plain_name()`` builds with the ion words in the order of their plain strings, when that one reads
    back: OPSIN reads some names in citation order as another compound ('gold chloride (triethylphosphanylidene)
    methanebis(thiolate)' as gold chloride beside a dianion, 'platinum tetrachloride bis(3-methylbutan-1-aminide)').
    That name is out of the book's order, so it is recorded as not the PIN. Else ``name``."""
    if PLAIN_ORDER.get() or not name or all(sorted(g) == sorted(g, key=ion_citation_key) for g in ion_groups):
        return name
    from ..validation.opsin_roundtrip import opsin_roundtrip_check
    smiles = Chem.MolToSmiles(mol)
    try:
        if opsin_roundtrip_check(smiles, name).get("passed") is True:
            return name
        token = PLAIN_ORDER.set(True)
        try:
            plain = plain_name()
        finally:
            PLAIN_ORDER.reset(token)
        if not plain or plain == name or opsin_roundtrip_check(smiles, plain).get("passed") is not True:
            return name
    except Exception:  # noqa: BLE001 - keep the name in citation order
        return name
    from ..metrics.provenance import record_non_pin_label
    record_non_pin_label(plain, rule="P-65.6.2.1", detail="different cations or anions are cited in alphanumerical "
                                                        "order; the name in that order does not read back")
    return plain
