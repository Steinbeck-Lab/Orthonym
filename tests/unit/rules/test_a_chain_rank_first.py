"""Speed lane pep (2026-12-10): the 'a' chain of an acid or ester and the fused-core numbering tie-break do their costly
reads only where they decide.

* ``rules.skeletal_chain._name_acyl_a_chain`` ranks every chain by its atoms (then) and reads the
  prefixes (``_acyl_pendant``) for the top-rank chains alone, from the acid carbons. Before, it read them for every
  pair of chain ends: 1,069 reads for the pentapeptide below, about 120,000 (50 s) for a 45-residue peptide.
* ``data.fused_heterocycles._select_lowest_locant_match`` reads (i), (j) (``fused_match_ties.match_tiers``,
  which names every complete prefix) only for two numberings that tie on the tiers before them.

The names are those the code gave before the change (no name moves).
"""
import pytest
from rdkit import Chem

from orthonym.rules import skeletal_chain as sc

A_CHAIN_ROWS = [
    ("NCC(=O)NCC(=O)NCC(=O)NCC(=O)NCC(=O)O",
     "14-amino-4,7,10,13-tetraoxo-3,6,9,12-tetraazatetradecan-1-oic acid"),
    ("C[C@H](N)C(=O)N[C@@H](C(C)C)C(=O)N[C@@H](CC(C)C)C(=O)N[C@@H](CO)C(=O)N[C@@H]([C@@H](C)O)C(=O)NCC(=O)O",
     "(5S,8S,11S,14S,17S)-17-amino-5-[(1R)-1-hydroxyethyl]-8-(hydroxymethyl)-11-(2-methylpropyl)-4,7,10,13,16-"
     "pentaoxo-14-(propan-2-yl)-3,6,9,12,15-pentaazaoctadecan-1-oic acid"),
    ("CC(=O)NCC(=O)NCC(=O)NCC(=O)NCC(=O)NCC(=O)OC",
     "methyl 4,7,10,13,16-pentaoxo-3,6,9,12,15-pentaazaheptadecan-1-oate"),
]


@pytest.mark.parametrize("smiles,expected", A_CHAIN_ROWS)
def test_a_chain_reads_prefixes_of_the_top_chain_only(monkeypatch, smiles, expected):
    calls = []
    real = sc._acyl_pendant
    monkeypatch.setattr(sc, "_acyl_pendant", lambda *a, **k: calls.append(a) or real(*a, **k))
    assert sc.name_acyl_a_chain(Chem.MolFromSmiles(smiles)) == expected
    # one read per part on the winning chain (at most 10 here), not one per part per pair of chain ends (128-1,069)
    assert 0 < len(calls) <= 12


def _spied_name(monkeypatch, smiles):
    import orthonym.rules.fused_match_ties as fmt
    from orthonym import name_compound
    calls = []
    real = fmt.match_tiers
    monkeypatch.setattr(fmt, "match_tiers", lambda *a, **k: calls.append(1) or real(*a, **k))
    return name_compound(smiles), len(calls)


def test_fused_tie_tiers_skipped_when_the_prefix_locants_decide(monkeypatch):
    # 2-methyl vs its mirror 8-methyl: criterion (f) decides, so no prefix is named for (g)
    name, calls = _spied_name(monkeypatch, "Cc1ccc2oc3ccccc3c2c1")
    assert name == "2-methyldibenzo[b,d]furan"
    assert calls == 0


def test_fused_tie_tiers_read_when_the_prefix_locants_tie(monkeypatch):
    # {4,6} both ways: (g) decides, 'bromo' takes the lower locant
    name, calls = _spied_name(monkeypatch, "Cc1cccc2c1oc1c(Br)cccc12")
    assert name == "4-bromo-6-methyldibenzo[b,d]furan"
    assert calls >= 2


# the output of the base code for peptides with two acid groups, an Arg side chain, a branch, a Glu/Asp
# chain that declines, and esters: the lane returns the same value (a name or None) for each
SAME_AS_BASE = [
    ("OC(=O)CNC(=O)CNC(=O)CNC(=O)CNC(=O)CC(=O)O", "4,7,10,13-tetraoxo-3,6,9,12-tetraazapentadecane-1,15-dioic acid"),
    ("OC(=O)CCC(NC(=O)CNC(=O)CNC(=O)CNC(=O)C)C(=O)O", None),
    ("OC(=O)CC(NC(=O)CNC(=O)CNC(=O)CNC(=O)CN)C(=O)O", None),
    ("COC(=O)CNC(=O)CNC(=O)CNC(=O)CNC(=O)CC(=O)OC",
     "dimethyl 4,7,10,13-tetraoxo-3,6,9,12-tetraazapentadecane-1,15-dioate"),
    ("NCC(=O)NC(CCCNC(N)=N)C(=O)NCC(=O)NCC(=O)NCC(=O)O",
     "1-amino-6-(2-aminoacetamido)-1-imino-7,10,13-trioxo-2,8,11,14-tetraazahexadecan-16-oic acid"),
    ("NCC(=O)NC(CNC(=O)CNC(=O)CN)C(=O)NCC(=O)NCC(=O)O",
     "15-amino-8-(2-aminoacetamido)-4,7,11,14-tetraoxo-3,6,10,13-tetraazapentadecan-1-oic acid"),
    ("NC(CCC(=O)NCC(=O)NCC(=O)O)C(=O)NCC(=O)NCC(=O)O",
     "8-amino-4,7,11,14-tetraoxo-3,6,12,15-tetraazaheptadecane-1,17-dioic acid"),
    ("NCC(=O)NC(CC(=O)NCC(=O)NCC(=O)NC)C(=O)NCC(=O)NCC(=O)NCC(=O)O",
     "11-(2-aminoacetamido)-3,6,9,12,15,18-hexaoxo-2,5,8,13,16,19-hexaazahenicosan-21-oic acid"),
]


@pytest.mark.parametrize("smiles,expected", SAME_AS_BASE)
def test_a_chain_output_same_as_base(smiles, expected):
    assert sc.name_acyl_a_chain(Chem.MolFromSmiles(smiles)) == expected


@pytest.mark.parametrize("smiles,expected", [
    # four numberings of the core: two tie on the prefix locants with the first, and (g) decides among them
    ("Brc1ccc(Br)c2nc3c(Cl)ccc(Cl)c3nc12", "1,4-dibromo-6,9-dichlorophenazine"),
    ("Brc1ccc(Br)c2Sc3c(Cl)ccc(Cl)c3Sc12", "1,4-dibromo-6,9-dichlorothianthrene"),
    ("Brc1ccc(Br)c2Oc3c(Cl)ccc(Cl)c3Oc12", "1,4-dibromo-6,9-dichlorooxanthrene"),
])
def test_fused_tie_among_more_than_two_numberings(smiles, expected):
    from orthonym import name_compound
    assert name_compound(smiles) == expected
