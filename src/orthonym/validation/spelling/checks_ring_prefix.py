"""Spelling checks of a prefix the PIN tier's promotion re-run assembles (PB lane R), and of a ring atom with a
nonstandard bonding number: its lambda, and its heterone as the suffix (registered with
:func:`orthonym.validation.pin_spelling.register`).

Read from the name (:mod:`.lexer`) and the RDKit structure; no naming code, no OPSIN.
"""
from __future__ import annotations

import re

from rdkit import Chem

from ..pin_spelling import SpellingFailure, register
from .checks_suffix_class_prefix import _CHARGE_PAIRS, _SENIOR_OR_OTHER
from .lexer import UnbalancedMarksError, enclosures, normalise

_WORD_END = re.compile(r"[^a-z]|$")


@register('P-14.3.4')
def methyl_prefix_has_no_locant(mol, name):
    """(the Blue Book) "The locant '1' is omitted in substituted mononuclear parent
    hydrides" ('chloromethane (PIN)'): a substituent group of the parent hydride methane never cites a
    locant. A prefix that reads ``1-[X]methyl`` -- the name of ``1-[X]methanamine`` cut down to a prefix --
    carries a locant the rule omits ('N-{[1-(...)azetidin-3-yl]methyl}', not 'N-{1-[1-(...)azetidin-3-yl]methyl}').
    ``1-[X]methanamine`` itself keeps the locant (it tells the carbon from the nitrogen)
    and is not read here."""
    s = normalise(name)
    try:
        encs = enclosures(s)
    except UnbalancedMarksError:
        return None
    for e in encs:
        # a locant '1' directly before an enclosed substituent that ends the word as 'methyl'
        # (not an isotope descriptor: '1-(13C)methyl(2-13C)benzene', the Blue Book style)
        if e.kind != 'subst' or s[max(0, e.start - 2):e.start] != '1-':
            continue
        before = s[max(0, e.start - 3):e.start - 2]
        if before and before.isalnum():
            continue                       # '11-', '21-': another locant
        after = s[e.end + 1:]
        if after.startswith('methyl') and _WORD_END.match(after[len('methyl'):]):
            return SpellingFailure(
                'P-14.3.4', f"the prefix '1-{s[e.start:e.end + 1]}methyl' cites the locant 1 of methyl")
    return None


#: the standard bonding number of the ring elements the lambda checks read (the elements measured on the named corpus);
#: a ring atom of another element is not read
_STANDARD_BONDING_NUMBER = {'S': 2, 'Se': 2, 'Te': 2, 'P': 3, 'As': 3, 'Sb': 3, 'Bi': 3, 'I': 1, 'Cl': 1, 'Br': 1}


def lambda_ring_atoms(mol) -> list:
    """The indices of the neutral ring atoms of :data:`_STANDARD_BONDING_NUMBER`, with no unpaired electron, whose total
    valence is not the standard bonding number."""
    return [a.GetIdx() for a in mol.GetAtoms()
            if a.IsInRing() and a.GetFormalCharge() == 0 and a.GetNumRadicalElectrons() == 0
            and a.GetSymbol() in _STANDARD_BONDING_NUMBER
            and a.GetTotalValence() != _STANDARD_BONDING_NUMBER[a.GetSymbol()]]


@register('P-14.1.3')
def ring_atom_lambda_is_cited(mol, name):
    """The rule "Nonstandard bonding numbers" (the Blue Book): "A nonstandard bonding number of a neutral skeletal
    atom of a parent hydride is indicated by the symbol 'λn', cited in conjunction with an appropriate locant". The
    symbol stands also where the ring bonds of the atom already force that number: '4λ4-thiaspiro[3.5]nonane (PIN)'
    (the Blue Book), '1,1-dimethyl-3-{[(1λ4-thian-3-yl)sulfanyl]methyl}-1λ4-thiane (PIN)' (the Blue Book);
    a ring S with =O: '1λ6,2-thiazinane-1,1-dione (PIN)' (the Blue Book), '1λ4,2-thiazinan-1-one (PIN)' against
    the functional class name '1,2-thiazinane 1-oxide' (the Blue Book). So a name with no lambda at all for a molecule with such a
    ring atom does not spell the PIN: '1,1-dimethylthiane', 'thiane-1,4-dione', '1,1-dioxothiolan-3-ol',
    '4-methyl-1-sulfanylidene-2,6,7-trioxa-1-phosphabicyclo[2.2.2]octane'. A name with a lambda is not judged (the
    check does not tie a lambda to its atom)."""
    if mol is None or not name or 'λ' in name or 'lambda' in name:
        return None
    atoms = lambda_ring_atoms(mol)
    if not atoms:
        return None
    atom = mol.GetAtomWithIdx(atoms[0])
    return SpellingFailure('P-14.1.3', f"the ring {atom.GetSymbol()} has the bonding number {atom.GetTotalValence()}, "
                                       "and the name cites no 'λ'")


_CHALCOGENS = ('O', 'S', 'Se', 'Te')
#: a locant set and an exocyclic chalcogen cited as a prefix ('1,1-dioxo-1λ6-...', '1-sulfanylidene-1λ5-...',
#: '...-octaoxo-...'); 'bis(oxo)' forms are rewritten to the plain multiplier first
_HETERONE_PREFIX = re.compile(r"(?<![\d,'])((?:\d+'*,)*\d+'*)-(?:di|tri|tetra|penta|hexa|hepta|octa|nona|deca)?"
                              r"(oxo|sulfanylidene|selanylidene)(?=[-(\[{]|$)")
_BIS_HETERONE = re.compile(r"\b(?:bis|tris|tetrakis)\((oxo|sulfanylidene|selanylidene)\)")
#: the ring atoms whose exocyclic chalcogen is a heterone read here: S (λ4, λ6) and P, As, Sb (λ5); a Se or Te ring
#: oxide is not read (its heterone carries no PIN label, review 2026-11-20)
_HETERONE_ELEMENTS = ('S', 'P', 'As', 'Sb')
#: the suffix takes =O before =S and =S before =Se: the prefix of the junior chalcogen is right beside a senior one
_CHALCOGEN_RANK = {'oxo': 0, 'sulfanylidene': 1, 'selanylidene': 2}
#: a ketone-class suffix at the end of a word of the parent ('-2,5-dione', '-1-thione', 'pyrimidin-2-one')
_KETONE_SUFFIX = re.compile(r"(?:one|thione|selone|tellone)(?=$|[\s\u2014])")
#: the locant of every lambda symbol ('1λ4,3λ6-dithiane' -> 1, 3)
_LAMBDA_LOCANT = re.compile(r"(\d+'*)λ\d")
_ENCLOSED = re.compile(r'[(\[{][^()\[\]{}]*[)\]}]')
#: classes senior to the ketones that :data:`.checks_suffix_class_prefix._SENIOR_OR_OTHER` does not list (the table of
#: compound classes, the Blue Book): halides and esters of acids of a noncarbon centre (class 9 and 10: '-sulfonyl chloride',
#: '-sulfonate', a nitrate, a phosphate), and amine and imine oxides, "placed with zwitterions in the order of compound
#: classes" (the Blue Book; class 5)
_SENIOR_NONCARBON = tuple(Chem.MolFromSmarts(s) for s in (
    '[S,Se,P,As](=O)[F,Cl,Br,I]',
    '[S,Se,P,As,B](=O)[OX2][#6]',
    '[N+](=O)([O-])[OX2][#6]',
    '[#7+;!$([#7+]=O)]-[O-]',
    # acid derivatives of a P, As, Sb, S or Se centre (esters, thioesters, amides, halides, thio forms), an aldehyde
    # on a heteroatom ('...-3-carbaldehyde' on a ring N) and a thioaldehyde: all senior to the ketones
    '[P,As,Sb](=[O,S,Se])[OX2,SX2,NX3,F,Cl,Br,I]',
    '[S,Se](=O)(=O)[OX2,SX2,NX3,F,Cl,Br,I]',
    '[S,Se](=O)[OX2,NX3,F,Cl,Br,I]',
    '[CX3H1](=[O,S,Se,Te])[!#6]',
    '[CX3H1](=[S,Se,Te])[#6]',
))


@register('P-41')
def ring_heterone_takes_the_suffix(mol, name):
    """The rule "Thioketone and thioaldehyde oxides" (the Blue Book): "When a group -SO- or -SO2- is part of a ring
    system, oxygen atom(s) are expressed substitutively by the suffix '-one' added to the name of the heterocycle in
    which the sulfur atoms are designated as lambda4 or lambda6 atoms". The heterone is of the class of the ketones
    (the Blue Book, "16 Ketones"), senior to hydroxy compounds and amines, so with no senior class in the
    molecule its oxygen takes the suffix: '3-hydroxy-1λ6-thiolane-1,1-dione', not '1,1-dioxo-1λ6-thiolan-3-ol'. Under a
    senior class the prefix 'oxo' is right (the Blue Book: "the prefix 'oxo' when the doubly bonded oxygen
    atom (ketone, pseudoketone or heterone group) is not in position 1 of a side chain"; '3,5,7-trioxo-2,4,6,8-tetraoxa-
    3λ4,5λ4,7λ4-trithiadecan-10-oic acid (PIN)', the Blue Book).

    The same holds for a ring phosphorus, arsenic or antimony atom with an exocyclic chalcogen: "Substitutive
    nomenclature, suffix mode" (the Blue Book) gives 'triphenyl-λ5-phosphanone (PIN) ... (not oxotriphenyl-λ5-
    phosphane)' and 'phenylarsanethione (PIN) [not phenyl(sulfanylidene)arsane]', and a ring names its heterone by the
    suffix: '1,3,2λ5-dioxaphosphepan-2-one (PIN)' (the Blue Book), '2,4,6-triethoxy-1,3,5,2λ5,4λ5,6λ5-
    triazatriphosphinane-2,4,6-trione (PIN)' (the Blue Book). So '1-methyl-1-sulfanylidene-1λ5-phosphinane' and
    '1-sulfanylidene-2,6,7-trioxa-1λ5-phosphabicyclo[2.2.2]octane' are not the PIN. A selenium or tellurium ring oxide
    is not read (its heterone carries no PIN label, by a review of 2026-11-20, so '(1R,3S)-1-oxo-1λ4-selenolan-3-amine'
    keeps the label another producer gives it).

    A FAIL when a level of the name (the parent, or a substituent inside enclosing marks) cites 'oxo', 'sulfanylidene'
    or 'selanylidene' (with any multiplier, or as 'bis(...)') at the locant of a lambda atom of that level, for the
    chalcogen that takes the suffix ('=O' before '=S' before '=Se'), and the molecule has a ring S, P, As or Sb with an
    exocyclic chalcogen, no class senior to the ketones
    (:data:`.checks_suffix_class_prefix._SENIOR_OR_OTHER` and :data:`_SENIOR_NONCARBON`; an OH on the lambda atom itself
    is no acid of it), one fragment, no radical and no charge but that of a nitro group, a nitrate or an N-oxide. Not
    judged: a senior class ('1,1-dioxo-1λ6-thiolane-3-carboxylic acid', '...-3-sulfonyl chloride', 'N-(1,1-dioxo-
    1λ6-thiolan-3-yl)acetamide'), and an =S on the lambda atom beside an =O that takes the suffix
    ('1-sulfanylidene-1λ4-thian-4-one': '4-sulfanylidenepentan-2-one (PIN)', the Blue Book)."""
    if mol is None or not name or 'λ' not in name:
        return None
    lam = set(lambda_ring_atoms(mol))
    if not any(mol.GetAtomWithIdx(i).GetSymbol() in _HETERONE_ELEMENTS and _exocyclic_chalcogens(mol, i) for i in lam):
        return None
    if any(mol.GetAtomWithIdx(i).GetSymbol() in ('Se', 'Te') and _exocyclic_chalcogens(mol, i) for i in lam):
        return None                 # a Se or Te ring heterone: its locant cannot be told apart from an S or P one here
    paired = {i for p in _CHARGE_PAIRS + _SENIOR_NONCARBON[2:] for m in mol.GetSubstructMatches(p) for i in m}
    if len(Chem.GetMolFrags(mol)) != 1 or any(a.GetNumRadicalElectrons() or (a.GetFormalCharge() and a.GetIdx() not in paired)
                                              for a in mol.GetAtoms()):
        return None
    if any(m[0] not in lam for p in _SENIOR_OR_OTHER + _SENIOR_NONCARBON for m in mol.GetSubstructMatches(p)):
        return None                 # a senior class (an OH on the lambda ring atom itself is no acid of it)
    senior = min((_CHALCOGEN_RANK[_double_bond_word(a)] for a in _ketone_chalcogens(mol)), default=0)
    scopes = _scopes(_BIS_HETERONE.sub(r"di\1", normalise(name)))
    if _KETONE_SUFFIX.search(scopes[0]):
        # the parent already carries a ketone-class suffix: ketones and heterones compete for the parent by their
        # number, then by ring seniority ("There is no seniority order difference between ketones and pseudoketones",
        # the Blue Book), so a heterone ring cited as a substituent may rightly keep its prefix
        scopes = scopes[:1]
    for segment in scopes:
        lambda_locants = set(_LAMBDA_LOCANT.findall(segment))
        for m in _HETERONE_PREFIX.finditer(segment):
            if set(m.group(1).split(',')) & lambda_locants and _CHALCOGEN_RANK[m.group(2)] == senior:
                return SpellingFailure('P-41', "the ring heterone is of the class of the ketones and the senior class "
                                               f"here; it is cited as the prefix '{m.group(2)}' instead of a suffix "
                                               "('-one', '-thione')")
    return None


def _exocyclic_chalcogens(mol, idx):
    """The chalcogen atoms double-bonded to ring atom ``idx`` outside the ring."""
    atom = mol.GetAtomWithIdx(idx)
    return [b.GetOtherAtom(atom) for b in atom.GetBonds() if b.GetBondTypeAsDouble() == 2.0
            and not b.GetOtherAtom(atom).IsInRing() and b.GetOtherAtom(atom).GetSymbol() in _CHALCOGENS]


def _double_bond_word(atom) -> str:
    return {'O': 'oxo', 'S': 'sulfanylidene', 'Se': 'selanylidene'}.get(atom.GetSymbol(), 'telluro')


def _ketone_chalcogens(mol):
    """Every chalcogen that could take the ketone suffix: on a carbon (a ketone; not an acid, ester or amide, which are
    senior classes and already returned) or on a ring heterone atom."""
    out = []
    for atom in mol.GetAtoms():
        if atom.IsInRing() and atom.GetSymbol() in ('C',) + _HETERONE_ELEMENTS:
            out += _exocyclic_chalcogens(mol, atom.GetIdx())
        elif atom.GetSymbol() in ('C', 'P', 'As', 'Sb'):      # a chain ketone or a phosphanone ('triphenyl-λ5-phosphanone')
            out += [b.GetOtherAtom(atom) for b in atom.GetBonds() if b.GetBondTypeAsDouble() == 2.0
                    and b.GetOtherAtom(atom).GetSymbol() in _CHALCOGENS]
    return [a for a in out if a.GetSymbol() in ('O', 'S', 'Se')]


def _scopes(name: str):
    """The text of the name at each level of its enclosing marks, inner marks removed: the parent, then each
    substituent (a heterone ring cited as a substituent is read too)."""
    text, out = name, []
    while _ENCLOSED.search(text):
        out += [m.group(0)[1:-1] for m in _ENCLOSED.finditer(text)]
        text = _ENCLOSED.sub('', text)
    return [text] + out
