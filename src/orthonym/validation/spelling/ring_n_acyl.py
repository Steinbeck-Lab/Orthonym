"""An acyl group on a ring nitrogen that outranks an acyclic urea, thiourea, carbamate or thiocyanate, read from the
structure alone (RDKit only, as every module of the spelling package).

Read by the strict ring-prefix producer (``assembly.strict_ring_prefix``: no carbonic promotion beside such a group) and
by the spelling check ``checks_ring_n_acyl_parent`` (a name built on such a class while the group outranks it is no
PIN): one reading for both.
"""
from __future__ import annotations


def ring_n_acyl_outranks(mol, cls) -> bool:
    """True when an acyl group on a ring nitrogen (aromatic or not) outranks the acyclic carbonic class ``cls``. Read on
    the structure, not on the detected classes (the class patterns miss an aromatic ring nitrogen, the O-thio and dithio
    forms and an acyl cyanide). The group is an acyclic carbon with one double bond to O, S, Se or N, a single bond to
    the ring nitrogen and one more neighbour; it names a function of the ring ('piperidine-1-carboxamide (PIN)',
    'piperidine-1-carbodithioic acid (PIN)'), and its class follows the third neighbour (
    ; amides and esters rank as their acids; amidines as amides,
    ):
    - O, S, Se or Te: an acid or ester of class 7a, before the carbonic acids of 7b: over every class;
    - a halogen, a cyanide carbon or a pseudohalide nitrogen (class 10; 'butanoyl cyanide (PIN)'): over
      a urea or thiourea (class 11), not over a carbamate or thiocyanate (esters, class 9);
    - another nitrogen (an amide or amidine of 7a, class 11): over a urea or thiourea, not over the esters; a hydrazide
      (that nitrogen bonded to N by a single bond) is class 12 and outranks none;
    - a carbon or nothing: a ketone or aldehyde of class 15 or 16 ('1-(piperidin-1-yl)ethan-1-one'), and a carbonyl
      between two ring nitrogens is a ketone too ('di(1H-imidazol-1-yl)methanethione (PIN)'): none.
    For ``cls`` 'carbamate_anion' (a carbamate salt, the anion of class 4 named, "Neutral salts of acids are named by
    citing the name of the cation(s) followed by the name of the anion ... This rule applies equally to ... carbonic
    ... acids") only the anion of a ring acid outranks it."""
    amides_only = cls in ('urea', 'thiourea')
    anion = cls == 'carbamate_anion'
    for atom in mol.GetAtoms():
        if atom.GetSymbol() != 'C' or atom.IsInRing():
            continue
        dbl = [b.GetIdx() for b in atom.GetBonds() if b.GetBondTypeAsDouble() == 2.0
               and b.GetOtherAtom(atom).GetSymbol() in ('O', 'S', 'Se', 'N')]
        if len(dbl) != 1:
            continue
        singles = [b.GetOtherAtom(atom) for b in atom.GetBonds() if b.GetIdx() not in dbl]
        ring_n = [n for n in singles if n.GetSymbol() == 'N' and n.IsInRing()]
        if not ring_n:
            continue
        third = [n for n in singles if n.GetIdx() != ring_n[0].GetIdx()]
        if len(third) != 1:
            continue
        x = third[0]
        sym = x.GetSymbol()
        if anion:
            # a carbamate anion (class 4) ranks before acids and esters: only the anion of a ring acid, which
            # ranks as its acid (7a before 7b), outranks it
            if sym in ('O', 'S', 'Se', 'Te') and _anionic(x):
                return True
            continue
        if sym in ('O', 'S', 'Se', 'Te'):
            return True
        if not amides_only:
            continue
        if sym in ('F', 'Cl', 'Br', 'I'):
            return True
        if sym == 'C' and any(b.GetBondTypeAsDouble() == 3.0 and b.GetOtherAtom(x).GetSymbol() == 'N'
                              for b in x.GetBonds()):
            return True                 # an acyl cyanide (an alkynoyl group is a ketone, class 16)
        if sym == 'N' and not x.IsInRing():
            if any(b.GetBondTypeAsDouble() >= 2.0 for b in x.GetBonds()):
                return True             # an azide, isocyanate or other pseudohalide
            if not any(n.GetSymbol() == 'N' and n.GetIdx() != atom.GetIdx() for n in x.GetNeighbors()):
                return True             # an amide or amidine, not a hydrazide
    return False


def _anionic(atom) -> bool:
    """A negatively charged chalcogen or one bonded to a metal (the anion of an acid drawn as a salt)."""
    if atom.GetFormalCharge() < 0:
        return True
    return any(n.GetAtomicNum() in _METALS for n in atom.GetNeighbors())


#: the metals of a salt drawn with a bond to the anion (Groups 1 and 2, and the common others)
_METALS = frozenset({3, 11, 19, 37, 55, 4, 12, 20, 38, 56, 13, 26, 29, 30, 47, 25, 27, 28})


def carbamate_anion_present(mol) -> bool:
    """True when ``mol`` holds the anion of a carbamic acid (N-C(=O)-O drawn charged or bonded to a metal)."""
    for atom in mol.GetAtoms():
        if atom.GetSymbol() != 'C':
            continue
        dbl_o = [b for b in atom.GetBonds() if b.GetBondTypeAsDouble() == 2.0 and b.GetOtherAtom(atom).GetSymbol() == 'O']
        others = [b.GetOtherAtom(atom) for b in atom.GetBonds() if b.GetBondTypeAsDouble() == 1.0]
        if len(dbl_o) == 1 and any(n.GetSymbol() == 'N' for n in others) and any(
                n.GetSymbol() == 'O' and _anionic(n) for n in others):
            return True
    return False
