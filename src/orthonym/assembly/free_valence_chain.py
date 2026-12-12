"""Whether the free valence of a substituent lies inside its principal chain.

Two writers count the chain of a substituent from the free-valence atom: ``rules.terminal_fragment`` and the decorated
chain composer of ``assembly.substituent_enumerator``. That chain is the principal chain only when the free valence ends
it. "THE PRINCIPAL SUBSTITUENT CHAIN" (b), "the greater number of skeletal atoms, i.e., the longest chain"
(the Blue Book): '(1E)-3-(2-chlorophenyl)-1-(ethylamino)-3-oxo-1-phenylprop-1-en-2-yl', where a chain counted
from the free valence gives '(1E)-1-(2-chlorobenzoyl)-2-(ethylamino)-2-phenylethen-1-yl'.
"""
from __future__ import annotations


def chain_carbon(atom) -> bool:
    """True when the acyclic carbon ``atom`` can be a carbon of the principal chain of a substituent: not a nitrile carbon
    ('cyano') and not the carbon of a carboxylic acid ('carboxy'). An amide, ester or acid halide carbon at the end of a
    chain is a chain carbon with 'amino', alkoxy or halo and 'oxo' prefixes (the Blue Book, "Substituents of
    the types -CO-NH2 and -CO-CO-NH2": "method (1) is preferred for chains"; '2-methoxy-2-oxoethyl ... (PIN)'), and so is
    the carbon of a ketone, an aldehyde or an imine ('oxo', 'imino')."""
    if atom.GetAtomicNum() != 6 or atom.IsInRing():
        return False
    bonds = list(atom.GetBonds())
    if any(b.GetBondTypeAsDouble() == 3.0 and b.GetOtherAtom(atom).GetAtomicNum() == 7 for b in bonds):
        return False
    oxo = any(b.GetBondTypeAsDouble() == 2.0 and b.GetOtherAtom(atom).GetAtomicNum() == 8 for b in bonds)
    hydroxy = any(b.GetBondTypeAsDouble() == 1.0 and b.GetOtherAtom(atom).GetAtomicNum() == 8
                  and b.GetOtherAtom(atom).GetTotalNumHs() == 1 for b in bonds)
    return not (oxo and hydroxy)


def _arm(mol, frag, start: int, came_from: int) -> int:
    """The number of chain carbons on the longest acyclic carbon path that starts at ``start`` and leaves ``came_from``."""
    best, stack = 0, [(start, came_from, 1)]
    while stack:
        cur, prev, depth = stack.pop()
        best = max(best, depth)
        for nb in mol.GetAtomWithIdx(cur).GetNeighbors():
            if nb.GetIdx() != prev and nb.GetIdx() in frag and chain_carbon(nb):
                stack.append((nb.GetIdx(), cur, depth + 1))
    return best


def _functional_end(mol, frag, atom, attach_idx: int) -> bool:
    """True when the chain carbon ``atom`` carries a double bond to O, N or S and no chain carbon besides the free-valence
    atom: a one-carbon branch the two writers cite as an acyl-type prefix ('benzoyl', 'carbamoyl', 'iminomethyl')."""
    hetero_double = any(b.GetBondTypeAsDouble() == 2.0 and b.GetOtherAtom(atom).GetAtomicNum() in (7, 8, 16)
                        for b in atom.GetBonds())
    other_chain = any(nb.GetIdx() != attach_idx and nb.GetIdx() in frag and chain_carbon(nb) for nb in atom.GetNeighbors())
    return hetero_double and not other_chain


def free_valence_inside_chain(mol, frag_atoms, attach_idx: int) -> bool:
    """True when the principal chain runs through the free-valence atom AND a one-carbon functional branch on it
    (:func:`_functional_end`): the chain through that carbon is at least as long as the best chain without it. Both
    writers cite such a carbon as an acyl-type prefix and count the chain from the free valence, so their chain is then
    not the longest one. A branch on a nonterminal atom of the longer chain keeps its prefix ('carbamoyl', the
    Blue Book "method (2) ... on nonterminal atoms of carbon chains"); a plain carbon branch ('propan-2-yl', 'tert-butyl')
    is no case here."""
    frag = set(frag_atoms)
    atom = mol.GetAtomWithIdx(attach_idx)
    arms = [(nb, _arm(mol, frag, nb.GetIdx(), attach_idx)) for nb in atom.GetNeighbors()
            if nb.GetIdx() in frag and chain_carbon(nb)]
    if len(arms) < 2:
        return False
    for nb, _length in arms:
        if not _functional_end(mol, frag, nb, attach_idx):
            continue
        others = sorted((length for other, length in arms if other.GetIdx() != nb.GetIdx()), reverse=True)
        with_it = 2 + others[0]
        without_it = 1 + others[0] + (others[1] if len(others) > 1 else 0)
        if with_it >= without_it:
            return True
    return False


def pin_tier_inside_chain(mol, frag_atoms, attach_idx: int) -> bool:
    """:func:`free_valence_inside_chain` at the default tier (its promotion re-run included): the case the two writers
    decline there. False at a wider tier, where their name is a valid systematic name."""
    from ..rules.pin_vocabulary import at_pin_tier
    return at_pin_tier() and free_valence_inside_chain(mol, frag_atoms, attach_idx)
