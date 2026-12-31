"""A six-membered carbocycle whose exocyclic double bonds go to carbon is a cyclohexadiene, never benzene.

RDKit perceives the ring of 'C=C1C=CC=CC1=C' as aromatic, so the writers named it on 'benzene'
('1,2-dimethylidenebenzene'), and the read-back cannot see that spelling. The ring has two ring double bonds:
(the Blue Book) gives the hydro derivatives of benzene the traditional names, 'cyclohexa-1,4-diene (PIN) (not
1,4-dihydrobenzene)', and an exocyclic C=C is an ylidene prefix ('5-methylidenecyclopenta-1,3-diene (PIN)',
). A ring completely substituted by one kind of ylidene group cites no locants.

Each expected name was derived by hand from the ring atoms: the ring double bonds lowest (the 'ene' endings with the
suffix, before the detachable prefixes), then the prefixes, then the first cited prefix. The radialene names are derived
from the complete-substitution rule; the book prints no ylidene example.
"""
import os
import subprocess
import sys

import pytest
from rdkit import Chem

from orthonym import Orthonym
from orthonym.assembly.locant_omission import uniformly_substituted_ring
from orthonym.perception import molcache
from orthonym.perception.quinoid_view import has_quinoid_ring, quinoid_kekule_view
from orthonym.validation import pin_spelling
from orthonym.validation.spelling.checks_quinoid_ring import RULE, quinoid_ring_check, ring_words
from orthonym.validation.spelling.uniform_halogen_class import uniform_substituent_class
from tests.support.pin_tiers import assert_pin_at_both_tiers, name_breadth, name_default

pytestmark = pytest.mark.opsin_gate

PIN_ROWS = [
    ("C=C1C=CC=CC1=C", "5,6-dimethylidenecyclohexa-1,3-diene"),
    ("C=C1C=CC(=C)C=C1", "3,6-dimethylidenecyclohexa-1,4-diene"),
    ("C=C1C=CC(=CC1=C)Br", "2-bromo-5,6-dimethylidenecyclohexa-1,3-diene"),                 # prefixes {2,5,6}
    ("C=c1ccccc1=CC", "5-ethylidene-6-methylidenecyclohexa-1,3-diene"),                      # first cited lower
    ("C/C=c1/ccccc1=C", "(5Z)-5-ethylidene-6-methylidenecyclohexa-1,3-diene"),
    ("CC1=CC(=C)C(=CC1=C)C", "1,4-dimethyl-3,6-dimethylidenecyclohexa-1,4-diene"),
    ("CC1=CC(=C)C(=C)C=C1C", "2,3-dimethyl-5,6-dimethylidenecyclohexa-1,3-diene"),
    ("CC1=C(C(=C)C(=C)C(=C1C)C)C", "1,2,3,4-tetramethyl-5,6-dimethylidenecyclohexa-1,3-diene"),
    ("CC(=C1C=CC=CC1=C(C)C)C", "5,6-di(propan-2-ylidene)cyclohexa-1,3-diene"),
    ("COC1=CC(=C)C(=C)C=C1", "2-methoxy-5,6-dimethylidenecyclohexa-1,3-diene"),
    ("BrC=c1ccccc1=CBr", "5,6-bis(bromomethylidene)cyclohexa-1,3-diene"),
    ("C1(=C(C(=C(Cl)Cl)C(=C(C1=C(Cl)Cl)Cl)Cl)Cl)Cl",
     "1,2,4,5-tetrachloro-3,6-bis(dichloromethylidene)cyclohexa-1,4-diene"),
    ("C=c1ccc(=C(O)C(=O)O)cc1", "hydroxy(4-methylidenecyclohexa-2,5-dien-1-ylidene)acetic acid"),
    ("OC(=O)C1=CC(=C)C=CC1=C", "3,6-dimethylidenecyclohexa-1,4-diene-1-carboxylic acid"),     # suffix 1, enes 1,4
    ("C=C1C=CC(=C)C=C1.C=C1C=CC(=C)C=C1.c1ccccc1", "benzene—3,6-dimethylidenecyclohexa-1,4-diene (1/2)"),
    # every ring carbon carries one ylidene group: no locants (derived from the complete-substitution sentence;
    # the book prints no ylidene, heterocycle-ylidene or ring-ketone example of it). RDKit drops the E/Z of an
    # ethylidene on these rings at parse, so a stereo drawing gets the same name (listed in the plan).
    ("C=C1C(=C)C(=C)C(=C)C(=C)C1=C", "hexamethylidenecyclohexane"),
    ("CC(=C1C(=C(C)C)C(=C(C)C)C(=C(C)C)C(=C(C)C)C1=C(C)C)C", "hexa(propan-2-ylidene)cyclohexane"),
    ("C=C1C(=C)C1=C", "trimethylidenecyclopropane"),
    ("C=C1C(=C)C(=C)C1=C", "tetramethylidenecyclobutane"),
    ("CC(=C1C(=C(C)C)C1=C(C)C)C", "tri(propan-2-ylidene)cyclopropane"),
    ("CC(=C1C(=C(C)C)C(=C(C)C)C1=C(C)C)C", "tetra(propan-2-ylidene)cyclobutane"),
    ("CC(C)(C)C(=C1C(=C(C(C)(C)C)C(C)(C)C)C1=C(C(C)(C)C)C(C)(C)C)C(C)(C)C",
     "tris(2,2,4,4-tetramethylpentan-3-ylidene)cyclopropane"),
    ("C=C1C(=C)C(=C)C(=C)C1=C", "pentamethylidenecyclopentane"),
    ("CC=C1C(=CC)C1=CC", "triethylidenecyclopropane"),
    ("ClC(Cl)=C1C(=C(Cl)Cl)C1=C(Cl)Cl", "tris(dichloromethylidene)cyclopropane"),
    ("C=C1OC(=C)C1=C", "trimethylideneoxetane"),
    ("C=C1SC(=C)C(=C)C1=C", "tetramethylidenethiolane"),
    ("C=C1C(=C)C(=C)C(=O)C(=C)C1=C", "pentamethylidenecyclohexanone"),
    ("C=C1C(=C)C(=O)C1=C", "trimethylidenecyclobutanone"),
]


@pytest.mark.parametrize("smiles,pin", PIN_ROWS)
def test_quinoid_ring_pin(smiles, pin):
    assert_pin_at_both_tiers(smiles, pin)


# not completely substituted by one kind of group, or no quinoid ring: the names stay
KEPT_PINS = [
    ("C=C1C(=C)C1=C(C)C", "1,2-dimethylidene-3-(propan-2-ylidene)cyclopropane"),
    ("C=C1CC(=C)C1=C", "1,2,3-trimethylidenecyclobutane"),
    ("C=C1CC(=C)C1", "1,3-dimethylidenecyclobutane"),
    ("CC1(C)C(=C)C(=C)C1=C", "1,1-dimethyl-2,3,4-trimethylidenecyclobutane"),
    ("CC1(C)C(C)(C)C1(C)C", "hexamethylcyclopropane"),
    ("Cc1nc(C)c(C)nc1C", "tetramethylpyrazine"),
    ("O=C1C=CC(=O)C=C1", "cyclohexa-2,5-diene-1,4-dione"),
    ("C=C1C=CC(=O)C=C1", "4-methylidenecyclohexa-2,5-dien-1-one"),
    ("c1ccccc1", "benzene"),
]


@pytest.mark.parametrize("smiles,pin", KEPT_PINS)
def test_other_rings_unchanged(smiles, pin):
    assert_pin_at_both_tiers(smiles, pin)


# right names below the PIN label: the PIN tier does not build them, and a quinoid row gets no pin_unverified label
# from a producer other than the strict path
BELOW_PIN = [
    ("CC(=O)NC1=CC(=C)C(=C)C=C1", "N-(3,4-dimethylidenecyclohexa-1,5-dien-1-yl)acetamide"),
    ("C=C1C=CC(=C)C(C#N)=C1", "3,6-dimethylidenecyclohexa-1,4-diene-1-carbonitrile"),
    # the PIN is the multiplicative name, which is not built
    ("N#CC(C#N)=C1C=CC(=C(C#N)C#N)C=C1", "[4-(dicyanomethylidene)cyclohexa-2,5-dien-1-ylidene]propanedinitrile"),
]


@pytest.mark.parametrize("smiles,name", BELOW_PIN)
def test_quinoid_name_below_the_pin(smiles, name):
    assert name_default(smiles).get("tier") != "pin_verified"
    b = name_breadth(smiles)
    assert (b.get("name"), b.get("tier")) == (name, "systematic_verified"), b


def test_label_cap_never_makes_an_unverified_name_verified(monkeypatch):
    """The cap of a quinoid row sits before the step that lowers a name without a full read-back: with no read-back
    counted as verified, the row ships at best_effort, not systematic_verified."""
    from orthonym.metrics import provenance

    def breadth(smiles):
        return Orthonym(general_fallback=True, general_fallback_unverified=True,
                        allow_aromatic_general=True).name_tiered(smiles)
    smiles = "N#CC(C#N)=C1C=CC(=C(C#N)C#N)C=C1"
    assert breadth(smiles)["tier"] == "systematic_verified"
    monkeypatch.setattr(provenance, "VERIFIED_FIELD_FOR_TIER", ())
    assert breadth(smiles)["tier"] == "best_effort"


# the guard reads the structure: it fires on every spelling of a quinoid ring as benzene ...
GUARD_FIRES = [
    ("C=C1C=CC=CC1=C", "1,2-dimethylidenebenzene"),
    ("OC(=O)C1=CC(=C)C=CC1=C", "2,5-dimethylidenebenzoic acid"),
    ("C=C1C=CC(=C)C(=C1)c1ccccc1", "2,5-dimethylidene-1,1'-biphenyl"),
    ("C=C1C(=C)C(=C)C(=C)C(=C)C1=C", "hexamethylidenebenzene"),
    ("C=C1C=CC(=C)C=C1.C=C1C=CC(=C)C=C1.c1ccccc1", "benzene—1,4-dimethylidenebenzene (1/2)"),
    ("C=C1C=CC(=C)C(=C1)C1CCCCCCCCCCCCCCC1", "(2,5-dimethylidenephenyl)cyclohexadecane"),
    ("C1CCCCC12C(C3=CC(=C)C=CC3=C)Cc3ccccc32",
     "2'-(2,5-dimethylidenephenyl)-2',3'-dihydrospiro[cyclohexane-1,1'-indene]"),
    ("C=C1C=CC(=C)C(=C1)C1CCCCC1", "2-cyclohexyl-1,4-dimethylidenebenzene"),
]

# ... and on no right name, nor on a molecule without a quinoid ring
GUARD_SILENT = [
    ("C=C1C=CC=CC1=C", "5,6-dimethylidenecyclohexa-1,3-diene"),
    ("C=C1C=CC(=C)C=C1.C=C1C=CC(=C)C=C1.c1ccccc1", "benzene—3,6-dimethylidenecyclohexa-1,4-diene (1/2)"),
    ("C=C1C=CC(=C)C=C1.C=C1C=CC(=C)C=C1.Cl", "3,6-dimethylidenecyclohexa-1,4-diene—hydrogen chloride (2/1)"),
    ("C=C1C=CC(=C)C=C1OC1=CC(=C)C=CC1=C", "1,1'-oxybis(3,6-dimethylidenecyclohexa-1,4-diene)"),
    ("C=C1C=CC(=C)C=C1CC1=CC(=C)C=CC1=C", "1,1'-methylenebis(3,6-dimethylidenecyclohexa-1,4-diene)"),
    ("C=C1C=CC(=C)C(=C1)C1CCCCC1", "1-cyclohexyl-3,6-dimethylidenecyclohexa-1,4-diene"),
    ("CC(C)=NNC(=O)c1ccccc1", "N'-(propan-2-ylidene)benzohydrazide"),
    ("O=C(O)c1ccc(N=C(C)C)cc1", "4-[(propan-2-ylidene)amino]benzoic acid"),
    ("C(=C1CCCCC1)c1ccccc1", "(cyclohexylidenemethyl)benzene"),
    ("NN=Cc1ccccc1", "benzylidenehydrazine"),
    ("C=C1CCC(CC1)c1ccccc1", "(4-methylidenecyclohexyl)benzene"),
]


@pytest.mark.parametrize("smiles,name", GUARD_FIRES)
def test_guard_fires_on_a_benzene_spelling(smiles, name):
    assert quinoid_ring_check(Chem.MolFromSmiles(smiles), name) is not None


@pytest.mark.parametrize("smiles,name", GUARD_SILENT)
def test_guard_silent_on_right_names(smiles, name):
    assert quinoid_ring_check(Chem.MolFromSmiles(smiles), name) is None


def test_guard_reads_the_structure_whatever_the_view():
    mol = Chem.MolFromSmiles("C=C1C=CC=CC1=C")
    assert quinoid_ring_check(quinoid_kekule_view(mol), "1,2-dimethylidenebenzene") is not None


@pytest.mark.parametrize("name,words", [
    ("1,1'-oxybis(3,6-dimethylidenecyclohexa-1,4-diene)", 2),
    ("bis(4-methylidenecyclohexa-2,5-dien-1-ylidene)methane", 2),
    ("1,1'-oxydicyclohexane", 2),
    ("1,1':4',1''-tercyclohexane", 3),
    ("1,1':4',1'':4'',1'''-quatercyclohexane", 4),
    ("quater(cyclohexyl)", 4),
    ("1,1'-bi(cyclohexyl)", 2),
    ("cyclohexadecane", 0),
    ("spiro[cyclohexane-1,1'-indene]", 0),
    ("cyclohex-2-en-1-ylidene", 1),
])
def test_ring_words_count_multipliers(name, words):
    assert ring_words(name) == words


def test_view_keeps_other_rings_and_unchanged_molecules():
    benzene = Chem.MolFromSmiles("Cc1ccccc1")
    assert quinoid_kekule_view(benzene) is benzene
    drawn = Chem.MolFromSmiles("C=C1C=CC(=C)C(=C1)c1ccccc1")
    phenyl = next(set(r) for r in drawn.GetRingInfo().AtomRings() if not any(
        b.GetBondType() == Chem.BondType.DOUBLE for i in r for b in drawn.GetAtomWithIdx(i).GetBonds()
        if b.GetOtherAtomIdx(i) not in r))
    mol = quinoid_kekule_view(drawn)
    # the phenyl ring keeps its aromatic atoms and bonds; the quinoid ring has none left
    assert {a.GetIdx() for a in mol.GetAtoms() if a.GetIsAromatic()} == phenyl
    assert {frozenset((b.GetBeginAtomIdx(), b.GetEndAtomIdx())) for b in mol.GetBonds() if b.GetIsAromatic()} == {
        frozenset((b.GetBeginAtomIdx(), b.GetEndAtomIdx())) for b in drawn.GetBonds()
        if b.GetBeginAtomIdx() in phenyl and b.GetEndAtomIdx() in phenyl}
    assert all(b.GetBondType() == Chem.BondType.AROMATIC for b in mol.GetBonds() if b.GetIsAromatic())
    assert mol.GetRingInfo().NumRings() == 2           # the ring information of a parse
    assert not mol.HasProp("numArom")                  # no stale computed property in the cached molecule
    assert has_quinoid_ring("C=C1C=CC=CC1=C") and not has_quinoid_ring("c1ccccc1")
    assert not has_quinoid_ring("O=C1C=CC(=O)C=C1")


@pytest.mark.parametrize("smiles", [
    "O=c1cccccc1",                  # tropone: an exocyclic double bond to oxygen (another lane)
    "O=c1ccc1=O",                   # cyclobutenedione
    "C=C1C=CC(=[SiH2])C=C1",        # six-membered and read as aromatic, but one exocyclic partner is silicon
    "C=c1ccc2ccccc2c1=C",           # a fused ring (named by fusion with added hydrogen)
    "C=C1C=CC=CC(=C)C=CC=C1",       # ten-membered: RDKit reads it as aromatic too, the view is for six-membered rings
    "C=C1C=CC=CC=CC(=C)C=CC=CC=C1",  # fourteen-membered
])
def test_view_leaves_rings_outside_the_class(smiles):
    mol = Chem.MolFromSmiles(smiles)
    assert quinoid_kekule_view(mol) is mol and not has_quinoid_ring(smiles)


@pytest.mark.parametrize("mode", ["on", "off", "verify"])
def test_parse_smiles_gives_the_view_in_every_mode(monkeypatch, mode):
    monkeypatch.setattr(molcache, "_MODE", mode)
    molcache._parsed_binary.cache_clear()
    mol = molcache.parse_smiles("C=C1C=CC(=C)C=C1")
    assert not any(a.GetIsAromatic() for a in mol.GetAtoms())
    assert Chem.MolToSmiles(mol) == Chem.MolToSmiles(quinoid_kekule_view(Chem.MolFromSmiles("C=C1C=CC(=C)C=C1")))


@pytest.mark.parametrize("smiles,in_class", [
    ("C=C1C(=C)C1=C", True),
    ("C=C1C(=C)C(=O)C1=C", True),                  # the ring ketone is the one suffix group beside the groups
    ("C=C1C(=C)C1=C(C)C", False),                  # two kinds of group
    ("CC1(C)C(=C)C1=C", False),                    # single and double links together
])
def test_complete_substitution_pair_agrees(smiles, in_class):
    mol = Chem.MolFromSmiles(smiles)
    assert (uniformly_substituted_ring(mol) is not None) is in_class
    assert (uniform_substituent_class(mol) is not None) is in_class


def test_guard_is_registered():
    # the module is one of the built-in check modules (importing it here would register it in any case)
    assert "orthonym.validation.spelling.checks_quinoid_ring" in pin_spelling.BUILTIN_CHECK_MODULES
    assert RULE in pin_spelling.registered_rules()


def test_guard_reads_six_membered_rings_only():
    """RDKit reads a ten-membered carbocycle with two exocyclic C=C as aromatic too; it is no benzene look-alike."""
    assert quinoid_ring_check(Chem.MolFromSmiles("C=C1C=CC=CC(=C)C=CC=C1"), "a name with no ring word") is None


def test_onium_salt_spelled_on_benzene_gets_no_pin_label():
    """The onium-salt writer re-reads its fragments, so it never sees the view and still spells the ring on benzene; the
    guard keeps the PIN label off that name at both tiers and records why."""
    smiles = "C=C1C=CC(=C)C(C[N+](C)(C)C)=C1.[Br-]"
    assert name_default(smiles).get("tier") != "pin_verified"
    b = name_breadth(smiles)
    assert b.get("tier") != "pin_verified" and RULE in {f["rule"] for f in b.get("spelling_failures") or ()}, b


_REDUCED = """
import logging; logging.disable(logging.CRITICAL)
from orthonym.cli import _tiered_namer
r = _tiered_namer("pin", "pin").name_tiered("C=C1C=CC=CC1=C")
print(repr((r["tier"], r["name"])))
"""


def test_strict_name_without_opsin_keeps_its_pin_form_label(tmp_path):
    """Without a jar (the opt-in reduced mode) the strict path's name is lowered to pin_unverified for lack of OPSIN, and
    the cap of a quinoid row leaves that label: it is the strict path's PIN form."""
    env = dict(os.environ, ORTHONYM_ALLOW_REDUCED="1", ORTHONYM_NO_DOWNLOAD="1", ORTHONYM_JAR_DIR=str(tmp_path))
    env.pop("ORTHONYM_OPSIN_JAR", None)
    env.pop("ORTHONYM_CENTRES_JAR", None)
    src = os.path.dirname(os.path.dirname(os.path.abspath(sys.modules["orthonym"].__file__)))   # the tree under test
    env["PYTHONPATH"] = os.pathsep.join(p for p in (src, os.environ.get("PYTHONPATH")) if p)
    r = subprocess.run([sys.executable, "-c", _REDUCED], cwd=tmp_path, env=env, capture_output=True, text=True,
                       timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    assert r.stdout.strip().splitlines()[-1] == repr(("pin_unverified", "5,6-dimethylidenecyclohexa-1,3-diene"))


@pytest.mark.xfail(strict=True, reason="lead L-ASSEMBLYPARENT: the general acyclic writer does not take the PIN label "
                   "from a single ring when a ring assembly of the molecule is senior ('the greater number of rings', "
                   ":19408); the same false PIN exists for the plain analog 'C1=CC(=CCC1)C1CCC(CC1)C1CCCCC1'")
def test_known_false_pin_ring_assembly_parent():
    assert name_default("C=C1C=CC(=C)C(=C1)C1CCC(CC1)C1CCCCC1").get("tier") != "pin_verified"
