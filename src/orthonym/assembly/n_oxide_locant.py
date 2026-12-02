"""The ring locant of an oxidised ring nitrogen in a functional-class N-oxide name.

A ring N-oxide is named '<ring name> <locant>-oxide', the locant being the oxidised nitrogen's own ring number
('pyridine 1-oxide', '3,4-dihydroisoquinoline 2-oxide', '2H-pyrrole 1-oxide'): where the book writes the oxide of a ring
heteroatom by functional class it cites the ring number ('1,2-thiazinane 1-oxide', the Blue Book;
'[1-15N]pyrazine 1-oxide', the Blue Book), while the italic 'N-oxide' names an amine or imine nitrogen of a chain,
which has no number of its own ('N-methylpropan-2-imine N-oxide (PIN)', the Blue Book).

The base name is built for the molecule without its oxide, so its numbering does not know which nitrogen was oxidised.
:func:`verified_oxide_locant_name` therefore tries the candidate locants and keeps the first one that an OPSIN
round-trip maps back to the input structure.
"""
from __future__ import annotations

from typing import Optional


def n_oxide_count(mol) -> int:
    """The N-oxides of ``mol``: every N+-O- (amine, imine, ring or nitrile oxide), a nitro group aside."""
    from rdkit import Chem

    nitro = {m[0] for m in mol.GetSubstructMatches(Chem.MolFromSmarts('[N+](=O)[O-]'))}
    return sum(1 for m in mol.GetSubstructMatches(Chem.MolFromSmarts('[#7+]-[OX1-]')) if m[0] not in nitro)


def verified_oxide_locant_name(mol, n_idx: int, base_name: str, mapped_locant=None) -> Optional[str]:
    """'<base_name> <locant>-oxide' for the oxidised ring nitrogen ``n_idx`` of ``mol``, or None.

    ``mapped_locant`` (the ring numbering's own value for that nitrogen, when the caller has one) is tried first, then
    every locant from 1 up to the ring size or the heavy-atom count (at most 20), then the primed ones when the base name
    has primes. The first candidate whose OPSIN round-trip reproduces ``mol`` wins; None when none does or when OPSIN is
    not available."""
    from rdkit import Chem

    from ..validation.opsin_roundtrip import _find_opsin_jar, opsin_roundtrip_check

    if _find_opsin_jar() is None:
        return None
    n_ring = next((r for r in mol.GetRingInfo().AtomRings() if n_idx in r), None)
    max_locant = max(len(n_ring) if n_ring else 0, min(mol.GetNumHeavyAtoms(), 20))
    candidates = [mapped_locant] if isinstance(mapped_locant, int) else []
    candidates += [loc for loc in range(1, max_locant + 1) if loc not in candidates]
    if "'" in base_name:        # a ring of a spiro or assembly name numbered with primes ('spiro[...-2'-pyrrole] 1'-oxide')
        candidates += [f"{loc}{p}" for p in ("'", "''") for loc in range(1, max_locant + 1)]
    try:
        mol_smiles = Chem.MolToSmiles(mol)
    except Exception:
        return None
    for locant in candidates:
        name = f"{base_name} {locant}-oxide"
        try:
            if opsin_roundtrip_check(mol_smiles, name).get('passed'):
                return name
        except Exception:
            continue
    return None
