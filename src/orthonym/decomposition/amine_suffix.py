"""Whether the name of an amine fragment cites its nitrogen as the suffix 'amine' or as the prefix 'amino'.

The acyl-prefix branch of ``fragment_assembly._assemble_amide`` writes ``N-<acyl>-<amine name>``: the locant N
names the nitrogen of the amine, which is the suffix of the name ('N-acetyl-N-methylcyclohexanamine'). When a ring
heterone stands in the amine fragment, the heterone is the suffix (the Blue Book; the ketone class is
senior to the amines) and the amine is cited as the prefix 'amino': 'N-(acetylcarbamoyl)-3-amino-1λ6-
thiolane-1,1-dione' cites an N that belongs to no parent. The caller leaves such an amine to the producers that cite
the acylated amine as a prefix of the heterone's name ('3-[(acetylcarbamoyl)amino]-1λ6-thiolane-1,1-dione').

Only the ring heterone is refused. The same float on the amine of an acid, an ester, a sulfonate or a ring ketone is the
demotion of decision A (``engine.gate_nonsuffix_nacyl_float``), and the names the producers after it give those
molecules are no better: with the float refused for every 'amino' amine, 12 tests that pass on main name a
2-aminoethanesulfonate amide '1-oxo-1-[(2-sulfonatoethyl)amino]icosa-...' for '2-(...amido)ethane-1-sulfonate', or
shorten a name to 'heptanamide'.
"""

#: the endings of a name whose suffix is the amine ('cyclohexanamine', 'ethane-1,2-diamine', 'aniline')
_AMINE_ENDINGS = ("amine", "aniline")


def amine_is_on_ring_heterone(amine_name: str, amine_smiles: str) -> bool:
    """True when the amine fragment holds a ring heterone and its name cites an 'amino' prefix, no amine suffix."""
    if not amine_name or not amine_smiles or "amino" not in amine_name or amine_name.endswith(_AMINE_ENDINGS):
        return False
    from rdkit import Chem
    from ..rules.ring_chalcogen_oxide import has_ring_heterone
    return has_ring_heterone(Chem.MolFromSmiles(amine_smiles))


class AmineFragmentName(str):
    """The name of an amine fragment whose ring heterone holds the suffix ('4-amino-1-methyl-1λ5-phosphinan-1-one'),
    carrying the group word of the fragment built from its STRUCTURE ('1-methyl-1-oxo-1λ5-phosphinan-4-yl'). In an
    amide or sulfonamide the fragment's amino N is the N of the amide, and the amide class is senior to the heterone
    (the Blue Book above): the fragment is the N-substituent, its heterone the prefix 'oxo'
    ("CARBONYL GROUPS AS PREFIXES"): 'N-(1-methyl-1-oxo-1λ5-phosphinan-4-yl)benzamide'. The name
    itself states no amine suffix, so ``fragment_assembly._amine_to_prefix`` reads the carried word."""
    group_word: "str | None" = None


def with_ring_heterone_group(amine_name: str, amine_smiles: str) -> str:
    """``amine_name`` as an :class:`AmineFragmentName` with its group word when the fragment is a primary amine on a
    ring heterone (:func:`amine_is_on_ring_heterone`) whose group the substituent namer builds; else unchanged. A
    fragment with a stereocentre is left unchanged: its descriptors would have to be read in the whole molecule."""
    if not amine_is_on_ring_heterone(amine_name, amine_smiles):
        return amine_name
    from rdkit import Chem
    mol = Chem.MolFromSmiles(amine_smiles)
    mol = Chem.MolFromSmiles(Chem.MolToSmiles(mol)) if mol is not None else None
    if mol is None or any(a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED for a in mol.GetAtoms()):
        return amine_name
    amino = [a for a in mol.GetAtoms() if a.GetSymbol() == "N" and a.GetFormalCharge() == 0 and a.GetDegree() == 1
             and a.GetTotalNumHs() == 2 and a.GetNeighbors()[0].GetSymbol() == "C"]
    if len(amino) != 1:
        return amine_name
    n = amino[0]
    carbon = n.GetNeighbors()[0].GetIdx()
    from ..assembly.substituent_enumerator import name_substituent
    from ..errors import is_refusal_sentinel
    from .fragment_assembly import _is_monovalent_group_word
    try:
        word = name_substituent(mol, [a.GetIdx() for a in mol.GetAtoms() if a.GetIdx() != n.GetIdx()], carbon,
                                allow_mancude=True)
    except Exception:  # noqa: BLE001 -- no group word, the fragment keeps its plain name
        return amine_name
    if not word or is_refusal_sentinel(word) or not _is_monovalent_group_word(word):
        return amine_name
    out = AmineFragmentName(amine_name)
    out.group_word = word
    return out

