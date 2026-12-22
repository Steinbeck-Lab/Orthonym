"""The decomposition probe at the PIN tier, and the polyester label of the ester assembler.

``decomposition.engine.try_decompose`` keeps the pipeline's own name of an ester molecule when a quality heuristic takes
it. A wrong pipeline name with a locant or a stereodescriptor ('(2S)-octyl benzoate' for (2S,5E)-2-hydroxy-7-methoxy-
4,7-dioxohept-5-en-1-yl benzoate, its alcohol part counted as eight carbons) passed the heuristic, the split never ran
and the read-back declined the molecule. ``assembly.ester_prefix_probe.names_another_molecule`` now answers at the PIN
tier too; there a name OPSIN does not read stands when its twin spelling reads as the molecule (the book spelling
'[1,1'-biphenyl]-4,4'-diylbis(methylene) diacetate', which OPSIN 2.9.0 does not read).

The split it opens names some polyesters with an ester of the same alcoholic component as a prefix ('4-(acetyloxy)-...
oxolan-3-yl acetate'). "Polyesters formed from a single 'alcoholic' component" (the Blue Book):
"When anions are identical functional class multiplicative nomenclature is used" ('propane-1,2,3-triyl triacetate
(PIN)'), and with different anions method (1) gives the PIN. Such a name is labelled below the PIN
(``decomposition.ester_in_alcohol.same_acid_ester_on_its_parent``); a second ester on another parent is no claim.
"""
from __future__ import annotations

import pytest
from rdkit import Chem

from orthonym import Orthonym
from orthonym.decomposition.ester_in_alcohol import same_acid_ester_on_its_parent

OXOLANE_TRIACETATE = "CC(=O)OCC1OC(C)C(OC(C)=O)C1OC(C)=O"


@pytest.mark.unit
@pytest.mark.parametrize("alcohol,fires", [
    ("OC1C(OC(C)=O)C(C)OC1COC(C)=O", True),          # built on the ring ester: a second acetate on the same ring
    ("OCC1OC(C)C(OC(C)=O)C1OC(C)=O", False),          # built on the CH2 ester: its parent is the one-carbon chain
])
def test_a_same_acid_ester_on_the_same_parent_is_found(alcohol, fires):
    assert same_acid_ester_on_its_parent(OXOLANE_TRIACETATE, "CC(=O)O", alcohol) is fires


@pytest.mark.unit
@pytest.mark.parametrize("parent,alcohol", [
    ("CC(=O)OCCc1ccccc1COC(C)=O", "OCCc1ccccc1COC(C)=O"),       # a chain and a ring: two parents
    ("CC(=O)OCC1CCCC1OC(C)=O", "OC1CCCC1COC(C)=O"),             # a ring and a CH2: two parents
    ("CC(=O)OCC1CCCC1OC(C)=O", "OCC1CCCC1OC(C)=O"),
    ("CCC(=O)OCC(C)OC(C)=O", "OCC(C)OC(C)=O"),                  # another acid: the label needs the same acid
])
def test_an_ester_on_another_parent_or_of_another_acid_is_no_claim(parent, alcohol):
    acid = "CCC(=O)O" if parent.startswith("CCC(=O)") else "CC(=O)O"
    assert same_acid_ester_on_its_parent(parent, acid, alcohol) is False


@pytest.mark.opsin_gate
def test_the_probe_reads_another_molecule_at_the_pin_tier_unless_the_twin_reads():
    from orthonym.assembly.ester_prefix_probe import names_another_molecule
    from orthonym.metrics.provenance import wider_tier_ctx
    assert not wider_tier_ctx.get()
    row_mol = Chem.MolFromSmiles("COC(=O)/C=C/C(=O)C[C@@H](COC(=O)C1=CC=CC=C1)O")
    assert names_another_molecule("(2S)-octyl benzoate", row_mol)
    biphenyl = Chem.MolFromSmiles("CC(=O)OCc1ccc(-c2ccc(COC(C)=O)cc2)cc1")
    assert not names_another_molecule("[1,1'-biphenyl]-4,4'-diylbis(methylene) diacetate", biphenyl)


@pytest.mark.opsin_gate
@pytest.mark.roundtrip
@pytest.mark.parametrize("smiles,name", [
    ("COC(=O)C=CC(=O)C[C@@H](COC(=O)C1=CC=CC=C1)O", "(2S)-2-hydroxy-7-methoxy-4,7-dioxohept-5-en-1-yl benzoate"),
    ("COC(=O)/C=C/C(=O)C[C@@H](COC(=O)C1=CC=CC=C1)O",
     "(2S,5E)-2-hydroxy-7-methoxy-4,7-dioxohept-5-en-1-yl benzoate"),
    ("O=C(OCC(O)CC(=O)C=CC(=O)OC)c1ccc(C)cc1", "2-hydroxy-7-methoxy-4,7-dioxohept-5-en-1-yl 4-methylbenzoate"),
    # the ring acid is the senior acid component; unchanged rows of the same family
    ("COC(=O)C=CC(=O)CC(COC(=O)C1=CC=CC=C1)O", "2-hydroxy-7-methoxy-4,7-dioxohept-5-en-1-yl benzoate"),
    ("COC(=O)/C=C/C(=O)CC(COC(=O)C1=CC=CC=C1)O", "(5E)-2-hydroxy-7-methoxy-4,7-dioxohept-5-en-1-yl benzoate"),
    # PINs that must stay: the book spelling read through its twin, and esters of one acid on two parents
    ("CC(=O)OCc1ccc(-c2ccc(COC(C)=O)cc2)cc1", "[1,1'-biphenyl]-4,4'-diylbis(methylene) diacetate"),
    ("CC(=O)OCCc1ccccc1COC(C)=O", "2-{2-[(acetyloxy)methyl]phenyl}ethyl acetate"),
    ("CC(=O)OCC1CCCC1OC(C)=O", "2-[(acetyloxy)methyl]cyclopentyl acetate"),
    ("CC(=O)OC1CCCC1OC(C)=O", "cyclopentane-1,2-diyl diacetate"),
    ("CCCCOCC(CN(CCOC(=O)CCC)C(=O)CCC)OC(=O)CCC", "1-{butanoyl[2-(butanoyloxy)ethyl]amino}-3-butoxypropan-2-yl butanoate"),
])
def test_the_pin_tier_names_the_ester(smiles, name):
    row = Orthonym().name_tiered(smiles)
    assert (row["name"], row["tier"]) == (name, "pin_verified"), row


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles", [
    OXOLANE_TRIACETATE,
    "CC(=O)OC[C@@H]1[C@H]([C@H]([C@@H](O1)N2C=NC(=C2N)C(=O)N)OC(=O)C)OC(=O)C",
    # change-asserted-value (lane lqg): these were pin_verified '(1S,2R)-2-(acetyloxy)-1-[1-(acetyloxy)tridecyl]-5-
    # oxocyclopent-3-en-1-yl acetate' and its pentadecyl homologue: two acetates on one ring, so the multiplicative
    # name is the PIN; book form 'propane-1,2,3-triyl triacetate (PIN)'
    "CCCCCCCCCCCCC(OC(C)=O)[C@@]1(OC(C)=O)C(=O)C=C[C@H]1OC(C)=O",
    "CCCCCCCCCCCCCCC(OC(C)=O)[C@@]1(OC(C)=O)C(=O)C=C[C@@H]1OC(C)=O",
])
def test_an_ester_of_the_same_alcoholic_component_as_a_prefix_is_no_pin(smiles):
    row = Orthonym().name_tiered(smiles)
    assert row["tier"] != "pin_verified" and not row["is_pin"], row


# The ester split's polyester assembler names the polyol with its anion names ('2,3-dimethylbutane-2,3-diol diacetate').
# "Polyesters formed from a single 'alcoholic' component" (the Blue Book) names the 'polyhydroxylic'
# component "denoted by a multivalent organyl group" ('ethane-1,2-diyl diacetate (PIN)'); the polyol form stands
# beside the PIN unmarked ('5α-cholestane-3β,6α-diol diacetate'). It is labelled below the PIN
# (``decomposition.fragment_assembly._polyol_anion_name``): the PIN tier declines, best-effort keeps a name.
@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles", [
    "CC(=O)OC(C)(C)C(C)(C)OC(C)=O",
    "CC(=O)OC(C)CC(C)(C)OC(C)=O",
    "CC(=O)OC(C)(C)C(C)(C)OC(=O)CC",
    "CC(=O)O[C@@](C)(CC)[C@](C)(CC)OC(C)=O",
    "CC[P@]1C[C@H]([C@@H]([C@H]([C@@H]1OC(=O)C)OC(=O)C)OC)OC(=O)C",
])
def test_a_polyol_named_with_its_anions_is_no_pin(smiles):
    row = Orthonym().name_tiered(smiles)
    assert row["tier"] != "pin_verified" and not row["is_pin"], row
    from tests.support.pin_tiers import tier_row
    wide = tier_row(smiles, "best-effort")
    assert wide["name"] and wide["tier"] != "pin_verified", wide


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles,name", [
    ("CC(=O)OC(C)C(C)OC(C)=O", "butane-2,3-diyl diacetate"),
    ("CC(=O)OCC(C)(C)COC(C)=O", "2,2-dimethylpropane-1,3-diyl diacetate"),
])
def test_the_multivalent_group_name_keeps_its_pin(smiles, name):
    row = Orthonym().name_tiered(smiles)
    assert (row["tier"], row["name"]) == ("pin_verified", name), row


@pytest.mark.unit
def test_the_polyester_assembler_records_its_name_below_the_pin():
    from orthonym.decomposition.fragment_assembly import _polyol_anion_name
    from orthonym.metrics.provenance import _NON_PIN_LABELS, isolated_provenance
    with isolated_provenance():
        assert _polyol_anion_name("butane-2,3-diol diacetate") == "butane-2,3-diol diacetate"
        assert "butane-2,3-diol diacetate" in _NON_PIN_LABELS.get()
