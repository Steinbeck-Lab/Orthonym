"""Tests for branched acid ester acyloxy prefix naming (IUPAC).

Ensures that esters with branched acid fragments use the principal chain
length (not total carbon count) for the acid stem, and include branch
substituent prefixes in the acyloxy name.
"""
from rdkit import Chem

from orthonym.rules.esters import name_ester_as_prefix
from orthonym.perception.functional_groups import detect_functional_groups


def _get_acyloxy_prefix(smiles: str) -> str:
    """Helper: get acyloxy prefix from first ester in molecule."""
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None, f"Invalid SMILES: {smiles}"
    fgs = detect_functional_groups(mol)
    esters = fgs.get("ester", [])
    assert esters, f"No ester found in {smiles}"
    return name_ester_as_prefix(mol, esters[0])


class TestBranchedAcidAcyloxy:
    """IUPAC branched acid -> branched acyloxy prefix."""

    def test_isobutyrate_uses_principal_chain(self):
        """Isobutyric acid: 3C principal chain + 1 methyl branch.

        CC(C)C(=O)O... has 4 total carbons but principal chain = 3C,
        so the acid stem should be "propanoic" (not "butanoic").
        """
        # Phenyl isobutyrate: CC(C)C(=O)Oc1ccccc1
        result = _get_acyloxy_prefix("CC(C)C(=O)Oc1ccccc1")
        assert result is not None
        # Should contain "propanoyl" (3C chain), not "butanoyl" (4C total)
        assert "propanoyl" in result, f"Expected propanoyl in {result}"
        assert "methyl" in result, f"Expected methyl branch in {result}"

    def test_simple_acetate_unchanged(self):
        """Acetic acid: 2C, no branch -> 'acetyloxy' (trivial)."""
        result = _get_acyloxy_prefix("CC(=O)Oc1ccccc1")
        assert result == "acetyloxy"

    def test_simple_propanoate_unchanged(self):
        """Propanoic acid: 3C, no branch -> 'propanoyloxy'."""
        result = _get_acyloxy_prefix("CCC(=O)Oc1ccccc1")
        assert result == "propanoyloxy"

    def test_linear_butanoate_unchanged(self):
        """Butanoic acid: 4C linear, no branch -> 'butanoyloxy'."""
        result = _get_acyloxy_prefix("CCCC(=O)Oc1ccccc1")
        assert result == "butanoyloxy"

    def test_straight_chain_fatty_acid_stem_preserved(self):
        """C16:0 linear ester -> 'hexadecanoyloxy'.

        Purpose of this test (unchanged): the branched naming path must NOT
        override the straight-chain stem -- a branch-decomposition bug would
        show up as a methyl/shorter-chain stem here.

        Asserted word changed from 'palmitoyloxy' to the PIN in Task J3.
        "Esters cited as prefixes" (the Blue Book) prints the
        trivial-derived acyloxy prefix as the NON-preferred alternative when the
        acid is retained for general nomenclature only -- '
        3-[(pyridine-3-carbonyl)oxy]propanoic acid (PIN)   3-(nicotinoyloxy)-
        propanoic acid'.  Palmitic acid is in that same general-only list
        (heading; row 'palmitic acid hexadecanoic
        acid (PIN)'). Appendix 2, whose legend at reads "The symbol *
        designates the preferred prefix", prints 'hexadecanoyl* = palmitoyl'
        . 'palmitoyloxy' occurs 0 times in the Blue Book;
        'hexadecanoyloxy' occurs at.
        """
        result = _get_acyloxy_prefix("CCCCCCCCCCCCCCCC(=O)OC")
        assert result is not None
        assert "hexadecanoyloxy" in result, f"Expected hexadecanoyloxy in {result}"
        assert "palmitoyloxy" not in result, (
            f"'palmitoyloxy' is non-PIN (Appendix 2 :56482 'hexadecanoyl* = "
            f"palmitoyl'); got {result}"
        )

    def test_isovalerate_branched(self):
        """Isovaleric acid: 3-methylbutanoic acid (4C chain + 1 branch).

        CC(C)CC(=O)O... has 5 total C but principal chain = 4C.
        """
        result = _get_acyloxy_prefix("CC(C)CC(=O)OC")
        assert result is not None
        assert "butanoyl" in result, f"Expected butanoyl (4C chain) in {result}"


class TestUnsaturatedAcidAcyloxyAtomOrderInvariance:
    """0-wrong regression: name_ester_as_prefix must be atom-order-invariant for
    an UNSATURATED acid. The branched carbon-COUNT path was blind to a C=C
    connecting a branch and named methacrylate's =CH2 as a saturated 2-methyl
    (isobutyryloxy, a DIFFERENT molecule) for one SMILES ordering."""

    def _prefix(self, smiles: str) -> str:
        mol = Chem.MolFromSmiles(smiles)
        patt = Chem.MolFromSmarts("[CX3](=O)[OX2][#6]")
        matches = mol.GetSubstructMatches(patt)
        assert matches
        return name_ester_as_prefix(mol, matches[0])

    def test_methacrylate_atom_order_invariant(self):
        # Same molecule, two SMILES atom orderings -> one correct name, never
        # the C=C-dropped '(2-methylpropanoyl)oxy'.
        a = self._prefix("CC(=C)C(=O)OC")
        b = self._prefix("COC(=O)C(=C)C")
        # change-asserted-value (2026-12-15, lane lro): was '2-methylprop-2-enoyloxy'. An acyl group with locants is
        # enclosed before 'oxy': '[(4-methoxy-4-oxobutanoyl)oxy]' (the Blue Book) and "Parentheses are
        # used around simple substituent prefixes ... to separate locants of the same type referring to different
        # structural elements"; independent check: OPSIN reads both spellings to the same structure, so only the
        # book decides the marks; mutation: get_acyloxy_prefix without the enclosure gives the old string and fails here.
        assert a == b == "(2-methylprop-2-enoyl)oxy", (a, b)

    def test_acrylate_keeps_double_bond(self):
        assert self._prefix("C=CC(=O)OC") == "(prop-2-enoyl)oxy"     # enclosed: see the test above

    def test_saturated_isobutyrate_unchanged(self):
        # The saturated sibling must still take the branched-count path.
        assert self._prefix("CC(C)C(=O)OC") == "(2-methylpropanoyl)oxy"
