# Accuracy

Orthonym is judged by what it gets **exactly right** and by what it gets **wrong**.

## The three measures

**Round-trip exact match.** Name the structure, have OPSIN read the name back, and compare the full InChIKey of what OPSIN read with the input's. Every molecule counts. A declined molecule counts as a miss, and so does a name OPSIN cannot read.

**Wrong structures.** An emitted name that OPSIN reads back to a different constitution. The design target is zero. Names that OPSIN cannot read are reported separately, in the column "Unreadable name"; they are never counted as right.

**Preferred-name conformance.** Names compared, character for character apart from spacing and superscript digits, with the worked examples that the IUPAC 2013 recommendations mark as the preferred name (PIN) or the preselected name and that OPSIN can turn into a structure, measured with the `best-effort` tier switched on.

## The two tiers

Orthonym answers at two tiers, and they name different numbers of molecules.

The **default** is the `best-effort` tier. It returns the verified Preferred IUPAC Name (PIN) when the strict PIN path builds it, and otherwise a systematic name that is not the PIN, checked by the same round trip and labelled with its tier. The **PIN-only tier** (`--emit-tier pin`, the default of releases up to 1.0.x) returns a verified PIN, or no name and the reason. It declines a molecule when it cannot verify a PIN, even when a correct name that is not the PIN exists. Ask for it with `--emit-tier pin`, with `--batch FILE --emit-tier pin` for a file of SMILES, or in Python with `name_compound(smiles, emit_tier="pin")` ([Output tiers](tiers.md)). The PIN-only tier is a rule about which names to return. It is not a limit of what the engine can name.

The table gives both for the same molecules. It is Orthonym 1.2.1. The engine checked its names with OPSIN built from its main branch at commit 4f3553a318a1 (`--opsin main@4f3553a318a1`, [Install](start/install.md#choosing-the-opsin-version)), and the same OPSIN read each name back; a name counts as named only when it read back to the input's molecule. OPSIN 2.9.0, the default, reads fewer name forms (phane names, for example), so with it some molecules get another name or none.

| Set | Molecules | Named, default | Named, PIN-only tier | Declined, default | Declined, PIN-only tier | Unreadable, default | Unreadable, PIN-only tier |
|:--|--:|--:|--:|--:|--:|--:|--:|
| Held-out ChEBI 2,000 | 2,000 | 1,994 (99.70 %) | 1,247 (62.35 %) | 1 | 743 | 5 | 10 |
| ChEBI development 2,000 | 2,000 | 1,993 (99.65 %) | 1,259 (62.95 %) | 3 | 732 | 4 | 9 |
| Drug-like PubChem 2,000 | 2,000 | 1,990 (99.50 %) | 1,116 (55.80 %) | 8 | 874 (+2 timeout) | 2 | 8 |

Each tier's columns add up to Molecules. Named: the name read back to the input's full InChIKey; the percentage is of Molecules. Declined: no name, with a reason. A timeout (naming one molecule did not finish within the 60 seconds the harness allows) is also no name and counts as a miss. Unreadable: the engine emitted a name that OPSIN cannot read, so it does not count as named. These are the documented exceptions of [Output tiers](tiers.md): at the PIN-only tier, for example, a PIN spelling that OPSIN's grammar lacks or a PIN with stereodescriptors OPSIN cannot read; at the default, OPSIN reads 9 of the 11 once their stereodescriptors are removed, and the other 2 are names of mixtures with a metal (drug-like set). Wrong structures, a name that reads back to a different molecule: none in any cell.

The two ChEBI sets are samples of ChEBI structures that have at most 50 heavy atoms, one fragment, carbon, no radicals, no isotopes and no element other than C, H, N, O, P, S, F, Cl, Br and I. The held-out set is a split that no development run had read. The development set is a sample that development runs did read, so it is not an independent test. The drug-like set is 2,000 drug-like PubChem structures.

On the held-out set the default names 1,994 of 2,000 molecules (99.70 %) and declines 1, and the PIN-only tier names 1,247 (62.35 %) and declines 743. The PIN-only tier declines the names built on a semisystematic name of the recommendations' chapter on natural products and related compounds (`D-glucose`), for which no PIN is identified; the default returns them.

## Measured results

Orthonym 1.2.1 at the default (`best-effort`) tier, on the sets of the run records deposited with the paper. The engine checked its names with OPSIN built from its main branch at commit 4f3553a318a1 (`--opsin main@4f3553a318a1`), and the same OPSIN read each name back; the structure it read was compared with the input by full InChIKey. Each molecule had 45 seconds. The paper's table, Orthonym 1.0.0 with OPSIN 2.9.0, is in those run records.

| Set | Molecules | Named (round-trip exact) | Declined | Unreadable name | Not comparable | Other layers |
|:--|--:|--:|--:|--:|--:|--:|
| Held-out ChEBI 2,000 | 2,000 | 1,994 (99.70 %) | 1 | 5 | 0 | 0 |
| QM9 | 133,885 | 133,875 (99.99 %) | 10 | 0 | 0 | 0 |
| ChEBI | 111,843 | 109,418 (97.83 %) | 2,047 | 316 | 62 | 0 |
| PubChem 500,000 | 500,000 | 499,965 (99.99 %) | 23 | 0 | 0 | 12 |
| ZINC22 500,000 | 500,000 | 488,439 (97.69 %) | 6,441 | 5,117 | 0 | 3 |
| PubChem 1,000,000 | 1,000,000 | 996,589 (99.66 %) | 3,038 | 309 | 0 | 64 |

The columns other than Molecules add up to Molecules. Named (round-trip exact): the name read back to the input's full InChIKey; the percentage is of Molecules. Declined: no name, either a decline with a reason or no name within the time limit (170 of the 2,047 on ChEBI, 1,403 of the 3,038 on PubChem 1,000,000). Unreadable name: an emitted name OPSIN could not read, so it does not count as named. On ZINC22 all 5,117 carry a label below the verified PIN, and OPSIN reads each of them once its stereodescriptors are removed: it does not read those descriptors, such as a lowercase `r` or `s` (`(1s,3S)-3-fluorocyclobutyl`). On PubChem 1,000,000 most are mixture names (273 of 309). Not comparable: OPSIN read the name, but no InChI could be made from the structure it read. Other layers: the same constitution with another stereo or isotope layer. Wrong structures, a name that reads back to a different constitution: none on any set.

With OPSIN 2.9.0, the default, the engine checks its names with 2.9.0 and builds only the spellings 2.9.0 reads; these counts were not measured that way. The paper has the comparison with other generators and the full analysis.

## Where the numbers come from

The sets are those of the run records deposited with the paper's data (`run_records/`), and the paper's counts are its Orthonym rows (`run_records/RESCORE_SUMMARY.md`). The held-out ChEBI set is a split of ChEBI structures that no development run had read. The counts of the two-tier table come from a run of the project's evaluation harness at both tiers, on the sets named in the table. The site build recomputes every percentage in both tables from the counts in `guide/_data/accuracy.json`, checks that each row adds up, and stops if a table disagrees.
