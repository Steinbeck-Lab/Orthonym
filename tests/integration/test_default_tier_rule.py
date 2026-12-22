"""The default tier's emission rule (user decision 2026-09-30, "Ship it in 1.0.2").

The submitted paper, Methods, "Tiers" (L73): "The default configuration emits a name
only when the pipeline can build the preferred IUPAC name (PIN); otherwise, it
declines." "The label pin_verified means the strict PIN path built the name and
verified it." "A decline carries a reason". Exceptions (L75): "names derived from the
natural-product and metal-complex lists ... are emitted based solely on their exact
structural match. At the default tier, ten further name formats absent from OPSIN's
grammar (e.g., phanes after a structure check; inositols at best-effort only) are emitted without parse-back
validation"; checks (L74): "At the default tier, it compares only the constitutional
part of the key".

User decision 2026-11-02 ("decide what the Blue Book says", R1-NP) removes the list-name
exception: INTRODUCTION (the Blue Book) "Preferred IUPAC names (PINs) are not
identified for the compounds in this Chapter", so a natural-product or metal-complex list
name is declined at ``--emit-tier pin`` like every name that is not a PIN, and so is every
name of a compound without carbon (a preselected name at most).

So at ``--emit-tier pin`` a name is emitted only when it is pin_verified or one of
the remaining exceptions; every other name is declined with the reason code NO_VERIFIED_PIN,
on every public entry point, and the wider tiers keep it. Every emitted or kept name
here is read back by a fresh OPSIN call that does not go through the engine
(``tests.support.rt_assert``), by full InChIKey, except the list and grammar-gap
names OPSIN cannot read. Dev-set rows, Blue Book rows and minimal analogues only.
"""
import os
import subprocess
import sys

import pytest

from orthonym import Orthonym, OrthonymLimitError, classify_limit, name_compound
from orthonym.errors import is_failure_name
from tests.support.default_tier import (
    assert_best_effort_gives,
    assert_default_tier_declines,
    strict_path_row,
)
from tests.support.opsin_marks import release_aminiumyl_only, release_opsin_only
from tests.support.rt_assert import assert_full_rt, name_best_effort
from tests.unit.rules.test_d1_coordination_v36 import HEME_B

pytestmark = [pytest.mark.integration, pytest.mark.opsin_gate]

# '[ethyldi(methyl)azaniumyl]acetate': the code records a carbon-substituted N+ cited as 'azaniumyl' as not the PIN
# (the Blue Book, '(N,N-dimethylmethanaminiumyl)acetate (PIN) (trimethylammoniumyl)acetate'). The
# nitrogen with THREE methyl groups is the one group of that example that has the '-aminiumyl' spelling (twin rule
# ``aminiumyl_azaniumyl``, ruling of 2026-11-01), so this canonical decline is the ethyl-dimethyl analogue; the
# trimethyl betaine is pin_verified through its twin (``test_the_trimethyl_betaine_is_the_aminiumyl_pin``).
BETAINE = "CC[N+](C)(C)CC(=O)[O-]"
BETAINE_NAME = "[ethyldi(methyl)azaniumyl]acetate"
TRIMETHYL_BETAINE = "C[N+](C)(C)CC(=O)[O-]"
CAFFEINE = "Cn1cnc2c1c(=O)n(C)c(=O)n2C"


def test_a_pin_verified_name_is_emitted():
    row = Orthonym().name_tiered(CAFFEINE)
    assert row["name"] == "1,3,7-trimethyl-3,7-dihydro-1H-purine-2,6-dione", row
    assert row["tier"] == "pin_verified" and row["is_pin"] and row["limit_code"] is None
    assert_full_rt(row["name"], CAFFEINE)
    assert name_compound(CAFFEINE) == row["name"]


@release_aminiumyl_only
def test_the_trimethyl_betaine_is_the_aminiumyl_pin():
    """(the Blue Book) '(N,N-dimethylmethanaminiumyl)acetate (PIN)': OPSIN reads no '-aminiumyl' prefix, the
    twin '(trimethylazaniumyl)acetate' proves the structure (``validation.twin_spellings``, ``aminiumyl_azaniumyl``)."""
    row = Orthonym().name_tiered(TRIMETHYL_BETAINE)
    assert (row["name"], row["tier"], row["is_pin"], row["opsin"]) == (
        "(N,N-dimethylmethanaminiumyl)acetate", "pin_verified", True, "verified_twin"), row
    assert_full_rt(row["name"], TRIMETHYL_BETAINE)   # the independent read reads the twin spelling of the same group


def test_a_name_the_code_records_as_not_the_pin_is_declined_everywhere():
    row = assert_default_tier_declines(BETAINE)
    assert row["source"] == "abstain" and row["gate_outcome"] == "suppressed", row
    assert row["formula"] == "C6H13NO2", row
    # the plain call, name_compound, raise_on_limit, classify_limit, confidence
    assert is_failure_name(Orthonym().name(BETAINE, on_failure="label"))
    assert name_compound(BETAINE, emit_tier="pin", on_failure="label") == row["name"]
    with pytest.raises(OrthonymLimitError) as err:
        Orthonym().name(BETAINE, raise_on_limit=True)
    assert err.value.code == "NO_VERIFIED_PIN"
    with pytest.raises(OrthonymLimitError) as err:
        name_compound(BETAINE, emit_tier="pin", raise_on_limit=True)
    assert err.value.code == "NO_VERIFIED_PIN"
    # the default is the best-effort tier, which names what the PIN-only tier declines
    assert classify_limit(BETAINE) is None and name_compound(BETAINE) == BETAINE_NAME
    conf = Orthonym().name_with_confidence(BETAINE)
    assert is_failure_name(conf["name"]) and conf["limit"]["code"] == "NO_VERIFIED_PIN"
    # the strict path still builds it, labelled below the PIN, and best-effort keeps it
    strict = strict_path_row(BETAINE)
    assert strict["name"] == BETAINE_NAME and strict["tier"] == "systematic_verified"
    be = assert_best_effort_gives(BETAINE, BETAINE_NAME)
    assert be["tier"] == "systematic_verified" and not be["is_pin"], be


def test_a_name_only_a_breadth_producer_built_is_declined(monkeypatch):
    # the PIN tier's promotion re-run (pin_unverified: "a name in PIN form that only a
    # breadth producer built"). PB lane R: 'NCc1csc(-c2cccs2)n1' (the Blue Book)
    # left this test: its ring-yl is built by the strict producer now (assembly.strict_ring_prefix,
    # tests/integration/test_pb_r_strict_ring_prefix.py) and it is pin_verified; the sulfinyl
    # prefix of this benzimidazole is still a breadth piece
    # (PB merge) the sulfinylbenzimidazole used before is named by the strict first run since lane P ('methanesulfinyl');
    # (lane rdc) 'CN(CCO)C1=CNNC=C1' left this test: an 'amino' unit counts as covered now and its re-run name
    # '2-[(1,2-dihydropyridazin-4-yl)(methyl)amino]ethan-1-ol' is certified, a PIN (the Blue Book:
    # hydro after the free valence for lowest locants); (lane lsox) the dihydropyridazinylmethyl prefix below is built by
    # the strict linked writer now (pin_verified, tests/unit/assembly/test_strict_linked_branch.py): with that writer off
    # it is a breadth piece by construction (tests/support/linked_writer.py); (lane lacet) the re-run certificate reads
    # the '[(ring-yl)methyl]' unit and keeps the same PIN without the writer
    # (tests/unit/assembly/test_strict_linked_branch.py), so it is off here too
    from orthonym.assembly import pin_rerun
    from tests.support.linked_writer import linked_writer_off
    smi = "CN(CCO)CC1=CNNC=C1"
    monkeypatch.setattr(pin_rerun, "rerun_name_certified", lambda mol, name: False)
    with linked_writer_off():
        assert_default_tier_declines(smi)
        assert strict_path_row(smi)["tier"] == "pin_unverified"
        assert_best_effort_gives(smi, "2-{[(1,2-dihydropyridazin-4-yl)methyl](methyl)amino}ethan-1-ol")


def test_an_inositol_is_declined_at_the_default_tier_and_ships_at_best_effort():
    # relabel 2026-10-31 (internal notes): gives no PIN in Chapter
    # so the inositol carve-out no longer ships at the default tier (it did: changed asserted value); the
    # best-effort tier ships the recogniser's name of the very structure (exact InChIKey; OPSIN has no
    # inositol grammar), below the PIN. Mutation: rules.inositols.is_inositol_name_of returning False
    # leaves the best-effort tier without a name.
    smiles = "O[C@H]1[C@H](O)[C@@H](O)[C@H](O)[C@@H](O)[C@@H]1O"
    assert_default_tier_declines(smiles)
    row = name_best_effort(smiles)
    assert (row["name"], row["is_pin"], row["gate_outcome"]) == ("scyllo-inositol", False, "carveout:inositol"), row


@pytest.mark.parametrize("smiles,expected", [
    # a carve-out only while the active OPSIN reads no phane name; an OPSIN that does ships it through its read-back
    pytest.param("C1Cc2ccc(cc2)CCc2ccc1cc2", "1,4(1,4)-dibenzenacyclohexaphane", marks=release_opsin_only),
    # '(4E)-sphing-4-enine' (NP list) left this list on 2026-11-02: see the list-name test below
])
@pytest.mark.usefixtures("np_producer_only")   # NPL 2026-11-01: the list name is the fallback behind the systematic offer
def test_the_exact_construction_exceptions_are_emitted(smiles, expected):
    row = Orthonym().name_tiered(smiles)
    assert row["name"] == expected, row
    assert row["gate_outcome"].startswith("carveout:"), row
    assert row["limit_code"] is None, row
    # a grammar-gap name is labelled below the PIN; a natural-product list name is no PIN either:
    # INTRODUCTION (the Blue Book) "Preferred IUPAC names (PINs) are not identified
    # for the compounds in this Chapter." (lead decision 2026-10-17): systematic_verified (verified
    # 'identity'); it is emitted at the default tier as a list name all the same
    if row["gate_outcome"] == "carveout:np_stereoparent":
        assert row["tier"] == "systematic_verified" and row["verified"] == "identity", row
    else:
        assert row["tier"] != "pin_verified", row


@pytest.mark.usefixtures("np_producer_only")
def test_a_natural_product_list_name_built_on_its_exact_construction_is_declined():
    # changed asserted value (2026-11-02, user decision R1-NP; it was emitted here as an exception): a list name is
    # no PIN, INTRODUCTION (the Blue Book) "Preferred IUPAC names (PINs) are not identified for the compounds
    # in this Chapter"; "Preferred IUPAC names (PINs) for the natural products in Chapter are not
    # identified". The strict path still builds it, labelled below the PIN.
    smi = "CCCCCCCCCCCCC/C=C/[C@@H](O)[C@@H](N)CO"
    assert_default_tier_declines(smi)
    row = strict_path_row(smi)
    assert (row["name"], row["gate_outcome"]) == ("(4E)-sphing-4-enine", "carveout:np_stereoparent"), row
    assert row["tier"] == "systematic_verified" and row["verified"] == "identity", row


def test_the_metal_complex_list_name_is_declined_and_shipped_below_the_pin():
    # changed asserted label (2026-11-02, user decision R1-NP, which replaces the paper-run label pin_verified of
    # 2026-09-30): heme is named on a parent (porphyrin) and is no PIN, INTRODUCTION (the Blue Book) "Preferred IUPAC names (PINs) are not identified for the compounds
    # in this Chapter"; "Preferred IUPAC names (PINs) for the natural products in Chapter are not
    # identified". The PIN tier declines it; the wider tiers give it, systematic_verified, by its
    # exact-structure identity.
    assert_default_tier_declines(HEME_B["smiles"])
    from orthonym.cli import _emit_tier_flags
    row = Orthonym(**_emit_tier_flags("valid")).name_tiered(HEME_B["smiles"])
    assert row["name"] == HEME_B["name"] and row["verified"] == "identity", row
    assert row["tier"] == "systematic_verified" and row["is_pin"] is False, row


def test_a_strict_path_pin_verified_by_its_constitution_is_emitted():
    # lowercase pseudoasymmetry descriptors, which OPSIN cannot read
    smi = "O[C@H]1CC[C@@H](O)CC1"
    row = Orthonym().name_tiered(smi)
    assert row["name"] == "(1s,4s)-cyclohexane-1,4-diol", row
    assert row["gate_outcome"] == "self_consistency_constitution_only", row
    assert row["verified"] == "opsin_constitution" and row["limit_code"] is None, row


def test_a_retained_trivial_name_is_emitted_only_with_trivial_fallback():
    # 'isofulminic acid': no Blue Book hit, and the strict path builds no name for it. This was
    # 'bisphenol a' until PIN class program batch 2 (Task 10) named that one '4,4'-(propane-2,2-diyl)
    # diphenol' at the default tier (the Blue Book), 'diethylstilbestrol' until its
    # multiplicative name with the (3E) hex-3-ene-3,4-diyl group was built,
    # 'rhapontigenin' until the ring with the most principal groups became the parent (
    #), and 'dichlorodiphenyltrichloroethane' until lane lbt named its
    # '[2,2,2-trichloro-1-(4-chlorophenyl)ethyl]' group: the pipeline now builds '1-chloro-4-[2,2,2-
    # trichloro-1-(4-chlorophenyl)ethyl]benzene', below the PIN (two identical rings on one linker
    # take the multiplicative name), so the fallback for a failed naming no longer fires for it.
    # Of the 198 PIN-denied retained names, this is the one the pipeline still cannot name.
    smi = "[C-]#[N+]O"
    plain = Orthonym().name_tiered(smi)                 # no systematic name: 'UNNAMEABLE', not NO_VERIFIED_PIN
    assert plain["tier"] == "abstain" and not plain["is_pin"], plain
    row = Orthonym(trivial_fallback=True).name_tiered(smi)
    assert row["name"] == "isofulminic acid" and row["source"] == "trivial_retained", row
    assert_full_rt(row["name"], smi)


def test_the_wider_tiers_keep_every_name_and_label():
    be = name_best_effort(CAFFEINE)
    assert be["tier"] == "pin_verified", be          # the strict twin still agrees
    be = name_best_effort(BETAINE)
    assert be["name"] == BETAINE_NAME, be


def test_the_rule_is_off_when_the_gate_is_disabled(monkeypatch):
    import orthonym.namer as namer
    monkeypatch.setattr(namer, "_DISABLE_VALIDITY_GATE", True)
    assert Orthonym().name(BETAINE) == BETAINE_NAME


def test_the_cli_default_tier_prints_the_decline():
    env = dict(os.environ)
    out = subprocess.run([sys.executable, "-m", "orthonym", BETAINE, "--emit-tier", "pin", "--provenance"],
                         capture_output=True, text=True, env=env, timeout=300)
    assert out.returncode == 0, out.stderr[-500:]
    assert '"limit_code": "NO_VERIFIED_PIN"' in out.stdout, out.stdout


# The --help text of --emit-tier and --trivial, pinned word for word: the guide and the
# README quote it (the paper's words, with the clause on the PIN spellings that OPSIN
# reads back through a twin spelling; guide_sentences Part B). Changed asserted value (user decision
# 2026-10-20, ``assembly/default_tier_offer.py``): the best-effort clause and the exception to the round
# trip; a documentation string, so there is no source to quote: it states what the code does, which
# tests/unit/assembly/test_default_tier_offer.py pins; reverting ``cli.py`` fails this test.
# Changed asserted value (THIO lane fix a performance pass, 2026-10-22): the exception to the round trip at the wider tiers now
# names the twin-checked names (a halogen -uide anion, the anion of a thioperoxol, an organometallic name with halido
# ligands): they ship there through their twin, which ``tests/integration/test_readme_claims.py`` pins for each;
# a documentation string, so there is no source to quote. A neutral thioperoxol is not among them: a wider tier gives
# the name OPSIN reads (user decision 2026-10-22, "Best-effort ships readable").
# Changed asserted value (lane UN-B1, 2026-10-21): "11 rings" -> "15 rings", the best-effort ring ceiling
# ``vonbaeyer_universal.BEST_EFFORT_MAX_CAGE_RINGS``. Again a documentation string (the Blue Book sets no
# upper size on von Baeyer systems, so there is no source to quote); the value is the measured ceiling
# (the sweep table above that constant) and tests/unit/rules/test_cage_caps_best_effort.py pins the constant
# and what it admits, so a ceiling and a help text that disagree fail one of the two.
# Changed asserted value (lane DF, user decision 2026-10-25: the default is the best-effort tier): both constants
# now state the default tier and call the old default the PIN-only tier (``--emit-tier pin``); documentation
# strings, so there is no source to quote, and reverting ``cli.py`` fails this test.
EMIT_TIER_HELP = (
    'Which names to return. Without this option: the best-effort tier (the preferred IUPAC name (PIN) '
    'when the strict PIN path builds one, otherwise a systematic name that is not the PIN; the run says '
    'so once on the error stream, and --provenance shows the tier of each name), and the pin tier for '
    '--style general and cas and when no OPSIN reads the names back. pin: a name only when the pipeline '
    'can build the preferred IUPAC name (PIN), that is when the strict PIN path built the name and '
    'verified it (tier pin_verified); this was the default up to release 1.0.x. The exceptions are the '
    "name formats absent from OPSIN's grammar "
    '(phanes, checked by building their structure), PIN spellings that OPSIN reads back '
    'through a twin spelling of the same structure (ethan(2H)ol, diphenyliodanuide, '
    'methane-SO-thioperoxol) or through their acids (dianhydrides), PINs whose stereodescriptors OPSIN '
    'cannot read, for which the PIN-only tier compares the constitution, and, with --trivial, a retained '
    'trivial name. Otherwise it declines, with the reason code NO_VERIFIED_PIN when it built a name that '
    'is not a verified PIN, such as the name of a compound without carbon (a preselected name at most) or '
    'a name from the natural-product and metal-complex lists. '
    'The rule applies to --style pin. valid: also names from the general engine. '
    'complete: also general names for aromatic and heterocyclic ring systems. best-effort: also the '
    'last-resort producers, von Baeyer and spiro names for ring systems of up to 100 skeletal atoms and '
    '15 rings (the other tiers build them up to 40 atoms and 8 rings), and adducts with a one-atom ion, '
    'and, for a molecule that has no other name, the name the PIN-only tier ships although OPSIN cannot '
    'read its stereodescriptors, with the label of the PIN-only tier (pin_unverified), or, failing that, '
    'such a name of another producer whose descriptors two CIP labellers confirm (best_effort). full-coverage: '
    'also the coordination-name builder for metal tetrapyrrole and corrin complexes, which builds a name '
    'or declines. The tiers above pin also return the names the PIN-only tier declines, each labelled '
    'with its tier; there every name must pass a full-InChIKey OPSIN round trip, except a name from the '
    'natural-product and metal-complex lists, a twin-checked name for which the engine has no other '
    'spelling (a halogen -uide anion, the anion of a thioperoxol, an organometallic name with halido '
    "ligands) and the best-effort name described above, so the other name formats absent from OPSIN's "
    "grammar are declined there. --provenance shows each name's tier."
)
TRIVIAL_HELP = (
    'When no preferred name can be built, also allow a retained trivial name that is not a preferred '
    'name. A preferred name that can be built is never replaced (glycerol stays propane-1,2,3-triol). '
    'Without this option, two kinds of retained trivial name are still used at the wider tiers, and the '
    'PIN-only tier declines them: names from a small last-resort table, and the trivial natural-product '
    'names of molecules whose preferred bridged fused name the engine does not build yet (diamorphine). '
    '--provenance labels both systematic_verified, source trivial_retained. A natural-product name built '
    "on a parent, such as '(9R,13S,14S)-3-methoxy-17-methylmorphinan', is not a trivial name, and "
    '--trivial does not return it at the PIN-only tier.'
)


def test_the_help_text_says_what_the_default_tier_does(capsys, monkeypatch):
    from orthonym.cli import main
    monkeypatch.setenv("COLUMNS", "100000")   # argparse wraps at the terminal width
    with pytest.raises(SystemExit):
        main(["--help"])
    text = capsys.readouterr().out
    assert EMIT_TIER_HELP in text
    assert TRIVIAL_HELP in text


# The decline text of NO_VERIFIED_PIN (the paper, L73: "A decline carries a reason"):
# the engine built a name for the structure, so its elements are supported; the label
# is the NO_VERIFIED_PIN text 'unknown organic compound' at every entry point, never
# the UNSUPPORTED_ELEMENT text '<metal> compound (not supported)'. 'ethenylsodium' is a
# Group 1 organometallic name (the Blue Book: no PIN noted), declined.
ETHENYLSODIUM = "C=C[Na]"


def test_a_declined_metal_compound_does_not_say_its_element_is_unsupported(capsys):
    from orthonym.cli import main
    label = "unknown organic compound"
    row = assert_default_tier_declines(ETHENYLSODIUM)
    assert row["name"] == label, row
    assert Orthonym().name(ETHENYLSODIUM, on_failure="label") == label
    assert name_compound(ETHENYLSODIUM, emit_tier="pin", on_failure="label") == label
    assert name_compound(ETHENYLSODIUM, emit_tier="pin", include_confidence=True,
                         on_failure="label")["name"] == label
    assert Orthonym().name_with_tree(ETHENYLSODIUM).name == label
    with pytest.raises(OrthonymLimitError) as err:
        Orthonym().name(ETHENYLSODIUM, raise_on_limit=True)
    assert (err.value.code, err.value.message) == ("NO_VERIFIED_PIN", label)
    assert classify_limit(ETHENYLSODIUM) is None            # the default names it, as the wider tiers do
    assert main([ETHENYLSODIUM, "--emit-tier", "pin", "--on-failure", "label"]) == 0
    assert capsys.readouterr().out.strip() == label
    # the wider tiers keep the name
    assert_best_effort_gives(ETHENYLSODIUM, "ethenylsodium")


def test_a_true_unsupported_element_decline_keeps_its_own_text():
    # the covalent drawing Cl[Fr] (francium is the one metal of Groups 1 and 2 not admitted to DISCONNECT; calcium and
    # radium are since the ChEBI lanes C5 and C1, 2026-11-20): no name is built, the reason is UNSUPPORTED_ELEMENT
    row = Orthonym().name_tiered("Cl[Fr]")
    assert row["limit_code"] == "UNSUPPORTED_ELEMENT", row
    assert row["name"] == "francium compound (not supported)", row
    assert name_compound("Cl[Fr]", on_failure="label") == "francium compound (not supported)"


def test_a_bonded_group1_drawing_is_named_on_its_ionic_drawing():
    # program 22 (2026-11-09): sodium is admitted to DISCONNECT, so [Na]Cl is named through [Na+].[Cl-]; a
    # carbon-free name is no PIN (the contributor guide, scope), so the PIN tier declines and the default cascade names it
    assert Orthonym().name_tiered("[Na]Cl")["limit_code"] == "NO_VERIFIED_PIN"
    assert name_compound("[Na]Cl", on_failure="label") == "sodium chloride"


# --- review fixes (delta review of the default-tier rule) -------------------------

def test_the_rule_applies_to_the_pin_style_only():
    # the paper's default configuration is the PIN style; '--style general' keeps its
    # general forms
    assert Orthonym(style="general").name(ETHENYLSODIUM) == "ethenylsodium"
    assert is_failure_name(Orthonym(style="pin").name(ETHENYLSODIUM))


_REDUCED = r"""
import os, sys, json
os.environ["ORTHONYM_ALLOW_REDUCED"] = "1"
os.environ["ORTHONYM_NO_DOWNLOAD"] = "1"
os.environ["ORTHONYM_JAR_DIR"] = sys.argv[1]
for k in ("ORTHONYM_OPSIN_JAR", "ORTHONYM_CENTRES_JAR"):
    os.environ.pop(k, None)
from orthonym import Orthonym
from orthonym.validation.opsin_roundtrip import _find_opsin_jar
out = {"jar": _find_opsin_jar()}
for s in sys.argv[2:]:
    r = Orthonym().name_tiered(s)
    out[s] = [r["name"], r["tier"], r["gate_outcome"], r["limit_code"]]
print(json.dumps(out))
"""


def test_the_rule_applies_in_the_reduced_mode_without_a_jar(tmp_path):
    # the user's answer (a) does not depend on the jar: a name the code records as
    # not the PIN is declined; a strict-path name in PIN form ships unverified
    import json
    env = {k: v for k, v in os.environ.items()
           if k not in ("ORTHONYM_REQUIRE_JARS", "ORTHONYM_DISABLE_OPSIN_VALIDITY_GATE")}
    r = subprocess.run([sys.executable, "-c", _REDUCED, str(tmp_path), ETHENYLSODIUM,
                        BETAINE, "CCO"], capture_output=True, text=True, env=env,
                       timeout=300)
    assert r.returncode == 0, r.stderr[-800:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out["jar"] is None, out
    for smi in (ETHENYLSODIUM, BETAINE):
        name, tier, _gate, code = out[smi]
        assert tier == "abstain" and code == "NO_VERIFIED_PIN", (smi, out[smi])
        assert name == "unknown organic compound", (smi, out[smi])
    assert out["CCO"] == ["ethanol", "pin_unverified", "unavailable", None], out


GERMACRANE = "CC(C)[C@@H]1CC[C@H](C)CCC[C@H](C)CC1"
GRAYANOTOXANE_ROW = "C[C@H]1C[C@@]23CC[C@H]4[C@@H](CCC4(C)C)[C@H]([C@@H]2CC[C@@H]1C3)C"


@pytest.mark.usefixtures("np_producer_only")   # NPL 2026-11-01: INTRODUCTION (the Blue Book); the list name is the fallback
def test_a_natural_product_list_name_is_emitted_and_labelled_below_the_pin():
    from orthonym.cli import _emit_tier_flags
    from tests.support.rt_assert import _independent_parse
    # the paper run (ChEBI, germacrane) labelled it pin_verified; L74: the exact-match
    # list names are the exceptions of the best-effort tier, emitted as before. Their label
    # is systematic_verified: INTRODUCTION (the Blue Book) "Preferred IUPAC names
    # (PINs) are not identified for the compounds in this Chapter." (lead decision 2026-10-17, the
    # user delegating it to the Blue Book: it supersedes the decision of 2026-09-30 (c) for this class).
    # The name and its emission are unchanged (independent check: OPSIN reads no germacrane below;
    # mutation: the label assertion fails on the commit before).
    # Since 2026-11-02 (user decision R1-NP) the PIN tier declines it (the exception is gone, same sentence);
    # the strict path still builds it, and the wider tiers emit it as before.
    assert_default_tier_declines(GERMACRANE)
    for tier in ("pin", "valid", "best-effort"):
        n = Orthonym(**_emit_tier_flags(tier)) if tier != "pin" else None
        row = strict_path_row(GERMACRANE) if tier == "pin" else n.name_tiered(GERMACRANE)
        assert row["name"] == "germacrane", (tier, row)
        assert row["tier"] == "systematic_verified" and row["verified"] == "identity", (tier, row)
        assert row["is_pin"] is False, (tier, row)
        assert row["gate_outcome"] == "carveout:np_stereoparent", (tier, row)
    assert _independent_parse("germacrane") is None      # OPSIN cannot read it
    # at the wider tiers the list name is the last resort only: a verified name wins
    be = name_best_effort(GRAYANOTOXANE_ROW)
    assert be["name"] != "grayanotoxane" and be["verified"] == "opsin", be
    assert_full_rt(be["name"], GRAYANOTOXANE_ROW)
    assert Orthonym().name_tiered(GRAYANOTOXANE_ROW)["tier"] == "pin_verified"


def test_a_polyacid_carve_out_does_not_pre_empt_a_verifying_round_trip():
    # changed asserted label (2026-11-02, user decision "decide what the Blue Book says"; was pin_verified at the PIN
    # tier): a carbon-free name is a preselected name, never a PIN (PREFERRED IUPAC NAMES, the Blue Book,
    # "... and that also contain at least one carbon atom in their structure"), so the PIN tier declines it;
    # the round trip still decides the gate outcome of the name the strict path builds
    smi = "OS(=O)(=O)SS(=O)(=O)O"
    assert_default_tier_declines(smi)
    row = strict_path_row(smi)
    assert row["name"] == "2-thiodisulfuric acid", row
    assert row["gate_outcome"] == "self_consistency_verified", row
    assert row["tier"] == "systematic_verified" and row["verified"] == "opsin", row
    assert_full_rt(row["name"], smi)
