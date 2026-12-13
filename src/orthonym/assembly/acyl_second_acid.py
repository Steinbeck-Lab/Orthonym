"""Whether the acid name of an acyl group names the acid at the acyl's own carbonyl carbon.

``substituent_naming.acyl_prefix_from_branch`` names an acyl group R-CO- as its acid (OH at the carbonyl carbon) and
turns '...oic acid' into '...oyl' (the Blue Book). When the acyl holds a second free carboxylic
acid, the acid's name may be built on that other carboxyl: for -C(=O)C(=NOC(C)(C)C(=O)O)Ar the acid is
'2-({[...](carboxy)methylidene]amino}oxy)-2-methylpropanoic acid', which cites the carboxyl at the carbonyl carbon as
'carboxy', and '...-2-methylpropanoyl' is then the acyl of the far carboxyl: another constitution.

The check reads back the methyl ester of the acid name ('methyl ...-2-methylpropanoate') against the acyl with a
methyl ester at its own carbonyl carbon, on the constitution layer of the InChIKey. The acid name itself was already
read back with its stereodescriptors (``fragment_acid_name_verified``), and an ester changes no CIP rank at the first
point of difference; a stand-in that replaces the attachment atom (an acyl chloride) inverts R/S where the halogen
outranks a branch, and it cannot replace an aromatic or charged attachment atom.
"""
from rdkit import Chem

_FREE_ACID = Chem.MolFromSmarts('[CX3](=O)[OX2H1,OX1-]')


def acid_name_is_at_the_carbonyl(mol, carbonyl_c: int, acyl_atoms, acid_name: str) -> bool:
    """False when the acyl ``acyl_atoms`` (carbonyl carbon ``carbonyl_c``) holds a second free carboxylic acid and
    ``acid_name`` names its acid on that other carboxyl. True for an acyl with no second acid, and for an acid name
    with no single '-oate' ester (a poly-acid name, a functional replacement acid: the validity gate judges a name built
    on it)."""
    acyl = set(acyl_atoms)
    if not any(m[0] != carbonyl_c and m[0] in acyl for m in mol.GetSubstructMatches(_FREE_ACID)):
        return True
    from .substituent_naming import acid_name_to_amido_prefix
    from ..decomposition.fragment_assembly import _acid_to_ate
    ate = _acid_to_ate(acid_name) if acid_name_to_amido_prefix(acid_name) else None
    if not ate:
        return True
    try:
        ester = Chem.RWMol(mol)
        o = ester.AddAtom(Chem.Atom(8))
        ester.AddBond(carbonyl_c, o, Chem.BondType.SINGLE)
        c = ester.AddAtom(Chem.Atom(6))
        ester.AddBond(o, c, Chem.BondType.SINGLE)
        ester_smiles = Chem.MolFragmentToSmiles(ester, sorted(acyl | {o, c}), canonical=True)
        from ..namer import _self_consistency_full_key, _validity_gate_name_to_smiles
        parsed = _validity_gate_name_to_smiles(f"methyl {ate}")
        want, got = _self_consistency_full_key(ester_smiles), _self_consistency_full_key(parsed) if parsed else None
    except Exception:  # noqa: BLE001 - an unreadable stand-in or name is a decline
        return False
    return bool(want and got) and want.split('-')[0] == got.split('-')[0]
