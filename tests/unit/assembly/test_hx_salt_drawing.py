"""An amine beside one hydrogen halide is named as its salt when its protonation site is definite.

The salt of an organic base takes a binary name, cation then anion, and the 'ium' name of the amine is the preferred
one: 'methanaminium chloride (PIN)' (amine and imine salts, the Blue Book), '2-aminoethan-1-aminium
chloride (PIN)' for the monosalt of a diamine, with 'ethane-1,2-diamine monohydrochloride' as a name of general
nomenclature (salts of organic bases). A salt "of indefinite structure" keeps the adduct name,
'2-ethylbenzene-1,4-diamine—hydrogen chloride (1/1)', and an adduct name that cites an inorganic acid
is no preferred name (same paragraph).
"""
import pytest
from rdkit import Chem

from orthonym.assembly import hx_salt_drawing as hx


def _canon(smiles):
    return Chem.MolToSmiles(Chem.MolFromSmiles(smiles))


@pytest.mark.parametrize("smiles, salt", [
    ("CN.Cl", "C[NH3+].[Cl-]"),
    ("Cl.CN", "C[NH3+].[Cl-]"),
    ("CC(C)NCCO.Cl", "CC(C)[NH2+]CCO.[Cl-]"),
    ("NCCN.Cl", "[NH3+]CCN.[Cl-]"),                         # two N related by symmetry: one salt
    ("c1ccncc1.Br", "c1cc[nH+]cc1.[Br-]"),
    ("CN.[H+].[Cl-]", "C[NH3+].[Cl-]"),                     # a bare hydron beside a halide ion
    ("CCN(CC)CC.I", "CC[NH+](CC)CC.[I-]"),
    ("CC=NC.Cl", "CC=[NH+]C.[Cl-]"),                       # an imine: 'N-methylethaniminium chloride (PIN)'
    ("CC(C)=NO.Cl", "CC(C)=[NH+]O.[Cl-]"),                   # an oxime takes the hydron on N
    ("NCc1ccc([N+](=O)[O-])cc1.Cl", "[NH3+]Cc1ccc([N+](=O)[O-])cc1.[Cl-]"),   # a nitro group is no site
])
def test_a_definite_site_gives_the_salt_drawing(smiles, salt):
    assert _canon(hx.hx_salt_drawing(smiles)) == _canon(salt)


@pytest.mark.parametrize("smiles", [
    "CCc1cc(N)ccc1N.Cl",              # the book's indefinite salt: two unlike N
    "CN1CCC[C@H]1c1cccnc1.Cl",        # nicotine, written as an adduct in the book
    "NCCN(C)C.Br",                    # a primary and a tertiary amine
    "CC(=O)NCCN(C)C.Cl",              # an amide N is a site like any other
    "N#CCCN.Cl",                      # so is a nitrile N
    "c1cc[nH]c1CN.Cl",                # and a pyrrole-type N
    # a lone site where the compound does not take the hydron: an amide, a lactam, a thioamide, a sulfonamide, a
    # hydroxamic acid, a pyridone (on the chalcogen), a pyrrole and an indole (on carbon), a nitrile
    "CC(N)=O.Cl", "CC(N)=O.[H+].[Cl-]", "O=C1CCCCCN1.Cl", "CN1CCCC1=O.Cl", "O=C1CCC(=O)N1.Cl", "CC(=S)N(C)C.Cl",
    "CS(N)(=O)=O.Cl", "CC(=O)NO.Cl", "Cn1ccccc1=O.Cl", "Cn1ccc(=O)cc1.Cl", "c1cc[nH]c1.Cl", "Cn1cccc1.Cl",
    "C1=CNC=C1.Cl", "c1ccc2[nH]ccc2c1.Cl", "CC#N.Cl",
    "CS(C)=NC.Cl",                    # N double-bonded to an atom other than carbon
    "CN=C=O.Cl", "CN=C=S.Cl", "C(=NC1CCCCC1)=NC1CCCCC1.Cl",   # a cumulated group
    "CC1CCC(O)=N1.Cl", "ClC1=NCCO1.Cl", "CC1=NC(C)(O)CS1.Br",   # a lactim drawing, an oxazoline, a thiazoline
    # read as the engine reads them, not as RDKit reads the raw string: a stereo group, a lone-pair stereocentre
    "C[C@H](N)Cc1ccccc1.Cl |&1:1|", "C[C@H](N)Cc1ccccc1.Cl |o1:1|", "[S@](=O)(C)CCN.Cl", "C[S@](=O)CCN.Cl",
    "CN",                             # one fragment
    "CN(C)C=CC(C)=O.Cl",              # an enaminone: the hydron may sit on O
    "C1CCC(=CC1)N1CCCC1.Cl",          # an enamine: the hydron may sit on C
    "CC#CN(C)C.Cl",                   # an ynamine
    "CC(=O)OC.Cl",                    # no site
    "CN.Cl.Cl",                       # 1:2
    "CN.CN.Cl",                       # 2:1
    "C[N+](C)(C)CCN.Cl",              # a charged organic part
    "CN.[2H]Cl",                      # a labelled hydrogen halide
    "CN.[36ClH]",                     # a labelled halogen
    "CN.O",                           # no hydrogen halide
    "CN.[Na+].[Cl-]",                 # a metal ion, no hydron
    "Cl",                             # no organic part
])
def test_an_indefinite_or_other_input_gives_none(smiles):
    assert hx.hx_salt_drawing(smiles) is None


def test_a_molecule_input_is_read_like_its_smiles():
    assert _canon(hx.hx_salt_drawing(Chem.MolFromSmiles("CN.Cl"))) == _canon("C[NH3+].[Cl-]")


def test_a_molecule_the_engine_refuses_is_refused_as_before():
    """A tetrahedral tag RDKit cannot write ('CHI_OTHER') makes the engine raise InvalidInputError; the salt drawing
    gives no name in its place."""
    from orthonym import Orthonym
    from orthonym.input_mol import InvalidInputError
    mol = Chem.MolFromSmiles("CC(N)CC.Cl")
    mol.GetAtomWithIdx(1).SetChiralTag(Chem.ChiralType.CHI_OTHER)
    assert hx.hx_salt_drawing(mol) is None
    with pytest.raises(InvalidInputError):
        Orthonym(style="pin").name_tiered(mol)


@pytest.mark.opsin_gate
def test_only_the_pin_style_names_through_the_salt_drawing(opsin_gate):
    from orthonym import Orthonym
    row = Orthonym(style="general").name_tiered("CN.Cl")
    assert row.get("source") != "hx_salt_drawing"


def test_a_salt_rdkit_cannot_draw_makes_the_site_indefinite(monkeypatch):
    def _fail(mol, *args, **kwargs):
        raise ValueError("cannot sanitize")
    monkeypatch.setattr(hx.Chem, "SanitizeMol", _fail)
    assert hx.hx_salt_drawing("CN.Cl") is None


def test_unlike_salts_on_two_sites_are_indefinite(monkeypatch):
    """The fixed-hydrogen InChI tells the salts apart: one InChI for every site is the whole test of a definite site."""
    keys = iter(["InChI=1/a", "InChI=1/b"])
    monkeypatch.setattr(hx, "_fixed_h_inchi", lambda mol: next(keys))
    assert hx.hx_salt_drawing("NCCN.Cl") is None


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [
    ("CN.Cl", "methanaminium chloride"),
    ("NCCN.Cl", "2-aminoethan-1-aminium chloride"),
    ("CC(C)NCCO.Cl", "N-(2-hydroxyethyl)propan-2-aminium chloride"),
    ("CN.[H+].[Cl-]", "methanaminium chloride"),
])
def test_the_salt_name_is_the_pin(opsin_gate, smiles, name):
    from orthonym import Orthonym
    row = Orthonym(style="pin").name_tiered(smiles)
    assert (row["name"], row["tier"], row["source"]) == (name, "pin_verified", "hx_salt_drawing")


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [
    ("CCc1cc(N)ccc1N.Cl", "2-ethylbenzene-1,4-diamine—hydrogen chloride (1/1)"),
    ("NCCN(C)C.[H+].[Br-]", "N1,N1-dimethylethane-1,2-diamine hydrobromide"),
])
def test_an_indefinite_salt_keeps_its_name_below_the_pin(opsin_gate, smiles, name):
    from orthonym import Orthonym
    from orthonym.tiers import emit_tier_flags
    assert Orthonym(style="pin").name_tiered(smiles)["tier"] == "abstain"
    row = Orthonym(style="pin", **emit_tier_flags("best-effort")).name_tiered(smiles)
    assert row["name"] == name and row["tier"] != "pin_verified"


@pytest.mark.opsin_gate
def test_the_salt_drawing_is_named_once_per_call(opsin_gate, monkeypatch):
    """A naming inside the caller's call (the salt drawing, the drawing as written, a respelling) does not ask again."""
    from orthonym import Orthonym
    calls = []
    real = hx.hx_salt_drawing
    monkeypatch.setattr(hx, "hx_salt_drawing", lambda smiles: calls.append(smiles) or real(smiles))
    Orthonym(style="pin").name_tiered("NCCN(C)C.Br")
    Orthonym(style="pin").name_tiered("CN.Cl")
    assert calls == ["NCCN(C)C.Br", "CN.Cl"]
