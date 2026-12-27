"""
Functional group detection using SMARTS patterns.

Groups are ordered by IUPAC seniority (highest priority first).
The principal group (highest seniority) becomes the suffix;
all others become prefixes.
"""

import weakref
from collections import defaultdict
from typing import Dict, List, Set, Tuple

from rdkit import Chem
from .molcache import atoms_of, bonds_of
from .hidden_amides import as_pseudoketones

# SMARTS patterns ordered by IUPAC seniority (to)
# First match = highest priority = principal group
FUNCTIONAL_GROUP_SMARTS = {
    # === CHARGED CHARACTERISTIC GROUPS (functional-group perception fix/, 169.7: classes 4/6) ===
    # Added so the NEUTRAL FG layer can PERCEIVE ionic groups too — a charged molecule
    # that reaches this detector with a residual charge (the mis-route exposure) no
    # longer silently loses its group. The normal charged path neutralizes BEFORE this
    # detector runs (charged_router re-enters Orthonym().name on the neutral form), so
    # these fire only on the mis-route case. Every pattern requires a formal charge, so
    # NEUTRAL molecules never match. Suffixes: (anions) / (cations).
    "carboxylate": "[#6][CX3](=O)[O-]",            # (-oate)
    "sulfonate": "[#6][SX4](=O)(=O)[O-]",          # (-sulfonate)
    "phosphonate": "[#6][PX4](=O)([O-,OX2H1])[O-]",# (-phosphonate; mono/di-deprotonated)
    "thiolate": "[#6][S-]",                        # (-thiolate)
    "phenolate": "[c][O-]",                        # (aromatic-O anion)
    "ammonium": "[NX4+]",                          # (protonated/quaternary N+)
    # === ACIDS (highest priority) ===
    "carboxylic_acid": "[CX3](=O)[OX2H1]",
    # Peroxy acid R-C(=O)-OOH (/ Table 4.3 'peroxoic acid'); the [#6]
    # guard keeps OOC(=O)O routing to the exact-SMILES carbonoperoxoic entry.
    "peroxy_acid": "[CX3;$([CX3]([#6])(=[OX1])[OX2][OX2H1])](=[OX1])[OX2][OX2H1]",
    # Thiocarboxylic acids (IUPAC) -- rank just below carboxylic acid
    "thioic_S_acid": "[CX3](=O)[SX2H1]",    # R-C(=O)-SH -> thioic S-acid
    "thioic_O_acid": "[CX3](=S)[OX2H1]",    # R-C(=S)-OH -> thioic O-acid
    "dithioic_acid": "[CX3](=S)[SX2H1]",    # R-C(=S)-SH -> dithioic acid
    # a phase Tier FRN-A: chalcogen-on-acid -- additive per internal notes
    "selenoic_Se_acid": "[CX3](=O)[SeX2H1]",     # R-C(=O)-SeH (AUDIT-FRN)
    "selenoic_O_acid": "[CX3](=[SeX1])[OX2H1]",  # R-C(=Se)-OH (AUDIT-FRN)
    "diselenoic_acid": "[CX3](=[SeX1])[SeX2H1]", # R-C(=Se)-SeH (AUDIT-FRN)
    "telluroic_Te_acid": "[CX3](=O)[TeX2H1]",    # R-C(=O)-TeH (parallel; AUDIT-FRN)
    "telluroic_O_acid": "[CX3](=[TeX1])[OX2H1]", # R-C(=Te)-OH (parallel; AUDIT-FRN)
    "ditelluroic_acid": "[CX3](=[TeX1])[TeX2H1]",# R-C(=Te)-TeH (parallel; AUDIT-FRN)
    # Carbamic acid (IUPAC): N-C(=O)-OH (free acid, not ester)
    # Wave2 T3d: the amino N must NOT itself bear a second N — else N-N-C(=O)-OH
    # (a hydrazinecarboxylic acid) is mis-read as carbamic acid and the
    # senior carbamic path DROPS the terminal N (wrong structure). The negated
    # recursive keeps ordinary carbamic acids (NC(=O)O / CNC(=O)O — N has no N-neighbour).
    # W3-P05: the amino N must be a NEUTRAL amine N with NO oxygen
    # neighbour — else the nitro N of O2N-C(=O)-OH (nitroformic acid) false-matches
    # and the senior carbamic path emits a WRONG 'carbamic acid' (structure loss:
    # the nitro group is dropped). ``+0`` excludes the cationic nitro [N+];
    # ``!$([NX3]~[OX1])`` excludes any N bearing a terminal =O/[O-] (nitro, N-oxide).
    # Both constraints are inside atom-1's brackets, so the 4-atom match tuple is
    # unchanged. Nitroformic acid is named by its own exact-SMILES @40 key.
    # R1 (the Blue Book): a carbamic N that is a RING atom is
    # excluded (``!R``). A -C(=O)-OH on a ring nitrogen is a ring-N carboxylic acid
    # (``pyrrolidine-1-carboxylic acid (PIN)``), and "the carboxylic acid is senior
    # to the carbonic acid derivative" (the Blue Book). Acyclic carbamic acids (the
    # carbamate free-acid class) keep the carbamic name; only a ring N is reclaimed.
    "carbamic_acid": "[NX3;+0;!R;!$([NX3][NX3]);!$([NX3]~[OX1])][CX3](=O)[OX2H1]",  # R2N-C(=O)-OH -> carbamic acid
    # functional-group perception fix/ (169.7): require a C neighbour on S/P (sulfonic/phosphonic
    # are CARBON acids). Recursive-env `$(...)` adds the constraint WITHOUT changing the
    # match-tuple arity, so inorganic oxoacids (sulfamic NS(=O)(=O)O, phosphoric OP(=O)(O)O)
    # stop false-matching while C-attached acids still match. Free inorganic oxoacids are
    # perceived by their own keys below and named as functional parents (/).
    # R2 (the Blue Book + Table 6.2, the Blue Book): a sulfonic acid whose S is
    # linked to a RING nitrogen is a ring-N substitutive sulfonic acid
    # (``piperidine-1-sulfonic acid``), parallel to the ring-N carboxylic acid
    # (the Blue Book). Widen the C-neighbour guard to ``C OR ring-N`` so the ring-N
    # form is perceived. An ACYCLIC N stays excluded: ``H2N-SO2-OH`` (sulfamic
    # acid) is a NONCARBON oxoacid whose whole molecule has no carbon, so
    # it keeps the noncarbon-oxoacid framework, not a substitutive sulfonic name.
    "sulfonic_acid": "[SX4;$([SX4][#6]),$([SX4][#7;R])](=O)(=O)[OX2H1]",
    # W3-P04 (/ /): FRN-modified sulfur-oxo-acid
    # suffix acids. Each is a C-attached ([#6] guard) sulfonic/sulfinic acid whose
    # -OH oxygen or =O is functionally replaced, so the generic sulfonic_acid/
    # sulfinic_acid SMARTS above CANNOT match (their [OX2H1] must sit DIRECTLY on S).
    # Checked (and suppressed over the generics) in the disambiguation resolver below.
    # -SO2-OOH sulfonoperoxoic acid (BB). Match tuple
    # (S, =O, =O, inner-O, hydroperoxy-OH). The inner O is on S (not C), so the
    # hydroperoxide SMARTS [OX2H][OX2][#6] cannot claim the -OOH either.
    "sulfonoperoxoic_acid": "[SX4;$([SX4][#6])](=O)(=O)[OX2][OX2H1]",
    # -SO2-SH sulfonothioic S-acid (BB, preselected suffix).
    # The -OH of sulfonic acid is replaced by -SH. Match tuple (S, =O, =O, S-H).
    # The thiol SMARTS [SX2H][#6] cannot claim the -SH (its S is on S, not C).
    "sulfonothioic_S_acid": "[SX4;$([SX4][#6])](=O)(=O)[SX2H1]",
    # -S(=NH)-OH sulfinimidic acid (BB, =NH replacement of the
    # sulfinic-acid =O). SX3 (sulfinic-derived). Match tuple (S, =NH, -OH). The
    # required [OX2H1] keeps this from stealing sulfinimidamide -S(=NH)-NH2 (the
    # third neighbour is N, not OH there).
    "sulfinimidic_acid": "[SX3;$([SX3][#6])](=[NX2])[OX2H1]",
    # -S(=O)(=NH)-OH sulfonimidic acid (BB, one =O of the
    # sulfonic acid replaced by =NH). SX4 (sulfonic-derived). Match tuple
    # (S, =O, =NH, -OH). Required [OX2H1] keeps it from stealing sulfonimidamide
    # -S(=O)(=NH)-NH2. The N may itself bear an -OH (=N-OH): that is the
    # N-hydroxy hydroximic derivative, handled downstream.
    "sulfonimidic_acid": "[SX4;$([SX4][#6])](=O)(=[NX2])[OX2H1]",
    # R2 (the Blue Book + Table 6.2, the Blue Book): ring-N sulfinic acid
    # (``piperidine-1-sulfinic acid``) — widen the C-neighbour guard to
    # ``C OR ring-N`` exactly as for sulfonic_acid above; an acyclic N stays
    # excluded (noncarbon-oxoacid), a sulfinamide by the required [OX2H1].
    "sulfinic_acid": "[SX3;$([SX3][#6]),$([SX3][#7;R])](=O)[OX2H1]",
    "sulfenic_acid": "[SX2]([OX2H])[#6]",  # IUPAC R-S-OH
    # a phase (/ Table 6.2): selenium & tellurium analogues of the
    # sulfonic/sulfinic suffix acids, C-attached (parallel [#6] guard) so the
    # free chalcogen oxoacids are not mis-claimed -> ethaneselenonic acid etc.
    "selenonic_acid": "[SeX4;$([SeX4][#6])](=O)(=O)[OX2H1]",  # R-Se(=O)2-OH
    "seleninic_acid": "[SeX3;$([SeX3][#6])](=O)[OX2H1]",      # R-Se(=O)-OH
    "telluronic_acid": "[TeX4;$([TeX4][#6])](=O)(=O)[OX2H1]", # R-Te(=O)2-OH
    "tellurinic_acid": "[TeX3;$([TeX3][#6])](=O)[OX2H1]",     # R-Te(=O)-OH
    "phosphonic_acid": "[PX4;$([PX4][#6])](=O)([OX2H1])[OX2H1]",
    # Phosphinic acid: R2P(=O)(OH) - two C attached to P
    "phosphinic_acid": "[PX4](=O)([OX2H1])([#6])[#6]",
    # --- organo-oxoacids of the heavier pnictogens (As, Sb) -------------
    # Exact analogues of the two phosphorus patterns above. the Blue Book
    # gives all four as PRESELECTED names:
    #   AsH(O)(OH)2 arsonic acid   AsH2(O)OH arsinic acid
    #   SbH(O)(OH)2 stibonic acid  SbH2(O)OH stibinic acid
    # These are NOT organometallics -- never applies to them. The
    # `$([...][#6])` carbon guard mirrors phosphonic_acid and is what keeps the
    # FREE inorganic oxoacids (arsoric acid As(O)(OH)3 / stiboric acid, which
    # are separate preselected names) out of the organo-acid class.
    # Bismuth has NO oxoacid analogue in the BB, so the family stops at Sb.
    "arsonic_acid": "[AsX4;$([AsX4][#6])](=O)([OX2H1])[OX2H1]",
    "arsinic_acid": "[AsX4](=O)([OX2H1])([#6])[#6]",
    "stibonic_acid": "[SbX4;$([SbX4][#6])](=O)([OX2H1])[OX2H1]",
    "stibinic_acid": "[SbX4](=O)([OX2H1])([#6])[#6]",
    # --- trivalent -ous organo-oxoacids of P, As, Sb (a phase) --
    # The trivalent (X3, NO =O) analogues of the -onic/-inic block above. BB gives
    # the free parents as PRESELECTED (the Blue Book):
    #   HP(OH)2  phosphonous acid   H2P(OH)  phosphinous acid
    #   HAs(OH)2 arsonous acid      H2As(OH) arsinous acid
    #   HSb(OH)2 stibonous acid     H2Sb(OH) stibinous acid
    # and the substituent-prefix PINs verbatim: (C6H5)2As(OH) diphenylarsinous
    # acid (the Blue Book), C6H5-Sb(OH)2 phenylstibonous acid (the Blue Book),
    # (naphthalene-2,6-diyl)bis(phosphonous acid) (the Blue Book). The `$([...][#6])`
    # carbon guard on -onous (and the two literal [#6] on -inous) is what keeps the
    # FREE inorganic -ous oxoacids -- phosphorous P(OH)3, arsorous As(OH)3, stiborous
    # Sb(OH)3 (separate preselected names, tabled in inorganic_acids.py) -- out of
    # the organo class, exactly as the -onic/-inic guard does. Trivalent (no =O)
    # distinguishes -ous from -ic; a P=N/P=S form is a different FG and never X3.
    "phosphonous_acid": "[PX3;$([PX3][#6])]([OX2H1])[OX2H1]",   # R-P(OH)2
    "phosphinous_acid": "[PX3]([OX2H1])([#6])[#6]",             # R2P-OH
    "arsonous_acid": "[AsX3;$([AsX3][#6])]([OX2H1])[OX2H1]",    # R-As(OH)2
    "arsinous_acid": "[AsX3]([OX2H1])([#6])[#6]",               # R2As-OH
    "stibonous_acid": "[SbX3;$([SbX3][#6])]([OX2H1])[OX2H1]",   # R-Sb(OH)2
    "stibinous_acid": "[SbX3]([OX2H1])([#6])[#6]",              # R2Sb-OH
    # === FREE INORGANIC OXOACIDS (functional-group perception fix/, 169.7: functional parents) ===
    # Perceived so they are NOT silently dropped or mis-cast as carbon acids (the old
    # `OP(=O)(O)O → trihydrophosphate` malformed bug; now blocked by the [#6]-tightened
    # phosphonic_acid above). NO carbon on the central atom (that is what distinguishes
    # them from the carbon acids). NAMING is functional-parent (downstream); here
    # the goal is perception completeness + correct mis-cast prevention. The resolver
    # below suppresses the carbon-acid generics on their atoms for robustness.
    "phosphoric_acid": "[OX2H1][PX4](=O)([OX2H1])[OX2H1]",   # HO-P(=O)(OH)OH
    "sulfuric_acid": "[OX2H1][SX4](=O)(=O)[OX2H1]",          # HO-S(=O)2-OH
    "nitric_acid": "[OX2H1][NX3+](=O)[O-]",                  # HO-N(+)(=O)O-
    "carbonic_acid": "[OX2H1][CX3](=O)[OX2H1]",              # HO-C(=O)-OH

    # === ACID DERIVATIVES ===
    "anhydride": "[CX3](=O)[OX2][CX3](=O)",
    "ester": "[CX3](=O)[OX2][#6]",
    # a phase Tier FRN-D: iminoester / imidate -- additive per internal notes
    # AUDIT DECISION (AUDIT-FRN): [NX2H1] only (=NH form); N-substituted iminoesters
    # (R-C(=NR')-O-R'') deferred to a phase per Open Question 4. Free imidic acid form
    # (R-C(=NH)-OH) deferred per internal notes. Cyclic imidates deferred per RESEARCH
    "iminoester": "[CX3](=[NX2H1])[OX2][#6]",     # R-C(=NH)-O-R' ("alkyl alkanimidate")
    # W2F-P6: N-substituted carbamimidate ester
    # R''2N-C(=NR')-O-R -> "R N'-R'-N,N-R''2-carbamimidate". A DEDICATED pattern
    # (imino N-substitution ALLOWED, plus a REQUIRED second amino N) so the
    # restricted [NX2H1] iminoester pattern above stays untouched (its
    # AUDIT-FRN 2.4 =NH guard holds). Atom order: (central_C, imino_N, amino_N,
    # ester_O, alkyl_C).
    "carbamimidate": "[CX3](=[NX2])([NX3])[OX2][#6]",  # R''2N-C(=NR')-O-R
    # Imidic acid R-C(=NH)-OH (/ Table 4.3 'imidic acid'). W3-P02-1
    # the imidic C may bear an H (methanimidic HC(=NH)-OH, PIN
    # 'methanimidic acid'), so the third neighbour is NO LONGER required to be
    # [#6] — it may be H or C. The `!$([CX3]([#7,#8])...)` guard still keeps
    # N=C(O)O / N=C(N)O routing to the exact-SMILES carbonimidic/carbamimidic
    # inorganic-acid entries (third neighbour = O/N -> excluded). Match tuple
    # stays (C, imino-N, hydroxyl-O).
    "imidic_acid": "[CX3;$([CX3](=[NX2H1])[OX2H1]);!$([CX3]([#7,#8])(=[NX2H1])[OX2H1])](=[NX2H1])[OX2H1]",
    # Hydrazonic acid R-C(=N-NH2)-OH (/ Table 4.3 'hydrazonic acid'),
    # the =O -> =N-NH2 replacement analogue of imidic acid. W3-P02-3. The
    # geminal C-OH (sp2 C) is NOT perceived by the [OX2H][CX4] alcohol pattern,
    # so without this FG the group mis-reads as a plain hydrazone and the -OH is
    # dropped. Match tuple (C, imino-N, amino-N, hydroxyl-O). The terminal
    # amino N is [NX3H2] (unsubstituted hydrazono); the
    # `!$([CX3]([#7,#8])...)` guard keeps the third C neighbour H or carbon
    # (excludes an extra N/O, e.g. hydrazono-carbonic/amidrazone hybrids).
    "hydrazonic_acid": "[CX3;!$([CX3]([#7,#8])(=[NX2][NX3])[OX2H1])](=[NX2][NX3H2])[OX2H1]",
    # Hydroximic acid R-C(=N-OH)-OH, the =O -> =N-OH replacement
    # analogue. W3-P02-5. Per the PIN is the N-hydroxy derivative
    # of the corresponding imidic acid (N-hydroxyethanimidic acid), NOT the
    # general-only '-hydroximic acid' suffix; the dedicated handler builds that.
    # The geminal C-OH (sp2 C) is not seen by the alcohol pattern, so without
    # this FG the group mis-reads as a plain oxime and the -OH is dropped. Match
    # tuple (C, imino-N, O-on-N, hydroxyl-O). The `!$([CX3]([#7,#8])...)` guard
    # keeps the third C neighbour H or carbon (excludes amidoxime CC(=NO)N and
    # any hydroxyimino-carbonic hybrid).
    # The acid chalcogen may also be S, Se or Te: the PIN is then the N-hydroxy
    # derivative of the imidothioic / imidoselenoic / imidotelluroic acid,
    # 'N-hydroxycyclohexanecarboximidoselenoic acid (PIN)' (
    # the Blue Book); for those the third C neighbour is H or carbon only.
    "hydroximic_acid": ("[CX3;!$([CX3]([#7,#8])(=[NX2][OX2H1])[OX2H1]);"
                        "!$([CX3]([!#6;!#1])(=[NX2][OX2H1])[#16,#34,#52;X2H1])]"
                        "(=[NX2][OX2H1])[#8,#16,#34,#52;X2H1]"),
    # An imidic acid whose N carries a carbon group, R-C(=N-R')-XH (X = O, S, Se, Te;
    # the Blue Book; 'N-sulfanylcyclopentanecarboximidic acid (PIN)';
    # 'N-ethyl-N-methylcarbamimidic acid (PIN)'): the N-substituted derivative of the
    # imidic, imidothioic, imidoselenoic or imidotelluroic acid of the chalcogen X, as the hydroximic acid is
    # the N-hydroxy one. Without it the -XH reads as a thiol / selenol and the =N-R as an imine, so the
    # acid is named as a thiol ('1-(methylimino)ethane-1-thiol'), which the acid outranks (
    # class 7a). The acid carbon has H or carbon beside the group (a heteroatom there is a
    # carbonic acid derivative); the N is not a ring atom (a ring N is a lactim, named as a ring) and has a
    # carbon or a terminal SH, SeH, TeH on it ('N-sulfanylcyclopentanecarboximidic acid (PIN)'; the
    # N-OH is the hydroximic acid, the N-NH2 the hydrazonic acid). Match tuple (C, imino N, XH): the group
    # on the N is not an atom of the match.
    "n_substituted_imidic_acid": ("[CX3;H1,$([CX3][#6])](=[NX2;!R;$([NX2][#6,$([SX2H1,SeX2H1,TeX2H1])])])"
                                  "[#8,#16,#34,#52;X2H1]"),
    # Imidic and hydrazonic acids whose -OH is replaced by -SH, -SeH or -TeH
    # (the Blue Book
    # '-C(=NH)-SH carboximidothioic acid', '-C(=NH)-SeH carboximidoselenoic acid'):
    # 'propanimidothioic acid (PIN)', 'butanehydrazonoselenoic acid (PIN)'
    #. Without these the -SH / -SeH reads as a thiol / selenol suffix and
    # the =NH as an 'imino' prefix. The third C neighbour is H or carbon, as for
    # imidic_acid (a heteroatom there makes a carbonic acid derivative,
    # 'carbamimidothioic acid'). Match tuples (C, imino-N, chalcogen)
    # and (C, imino-N, amino-N, chalcogen).
    "imidothioic_acid": "[CX3;!$([CX3]([!#6;!#1])(=[NX2H1])[SX2H1])](=[NX2H1])[SX2H1]",
    "imidoselenoic_acid": "[CX3;!$([CX3]([!#6;!#1])(=[NX2H1])[SeX2H1])](=[NX2H1])[SeX2H1]",
    "imidotelluroic_acid": "[CX3;!$([CX3]([!#6;!#1])(=[NX2H1])[TeX2H1])](=[NX2H1])[TeX2H1]",
    "hydrazonothioic_acid": "[CX3;!$([CX3]([!#6;!#1])(=[NX2][NX3])[SX2H1])](=[NX2][NX3H2])[SX2H1]",
    "hydrazonoselenoic_acid": "[CX3;!$([CX3]([!#6;!#1])(=[NX2][NX3])[SeX2H1])](=[NX2][NX3H2])[SeX2H1]",
    "hydrazonotelluroic_acid": "[CX3;!$([CX3]([!#6;!#1])(=[NX2][NX3])[TeX2H1])](=[NX2][NX3H2])[TeX2H1]",
    # a ring C(=O)-S bond is no functional-class ester but a pseudoketone of its ring ('1,3-thiazolidine-2,4-dione',
    # 'thiophen-2(5H)-one'): heading "PSEUDOKETONES" (the Blue Book), "Cyclic anhydrides, esters and amides
    # are named as pseudoketones"; class 9 "lactones and other cyclic esters are named as heterocycles"
    "thioester": "[CX3](=O)!@[SX2][#6]",
    # a phase Tier FRN-E: chalcogen-ester (ester extension) -- additive per internal notes
    "selenoester": "[CX3](=O)!@[SeX2][#6]",         # R-C(=O)-Se-R' (Se-alkyl alkaneselenoate)
    "telluroester": "[CX3](=O)!@[TeX2][#6]",        # R-C(=O)-Te-R' (Te-alkyl alkanetelluroate)
    # W3-P07 (/): PSEUDOESTER — a carboxylic acid whose
    # ester oxygen carries a Group-13/14/15 organyl (Si/Ge/Sn/Pb/B/Al/Ga/In/Tl/
    # P/As/Sb/Bi) instead of carbon (CH3-CO-O-Si(CH3)3 -> 'trimethylsilyl
    # acetate'). The generic 'ester' pattern requires [#6] on the ester O and
    # never matches these, so without this FG the molecule reads as 'unknown'.
    # Match tuple: (carbonyl_c, carbonyl_o, ester_o, Z). Named by the shared
    # non-carbon-ester handler (build the neutral carboxylic acid -> '-ate' +
    # organyl-Z substituent). Ranked at the ester tier.
    "pseudoester": "[CX3](=O)[OX2][Si,Ge,Sn,Pb,B,Al,Ga,In,Tl,P,As,Sb,Bi]",
    # (the Blue Book) lists "N(cyclic)" too: an open ester O on a neutral ring N is a traditional
    # ester ('2,5-dioxopyrrolidin-1-yl cyclohexanecarboxylate', as 'borinan-1-yl acetate (PIN)'); an open-chain N is
    # not ('1-[(dimethylamino)oxy]ethan-1-one (PIN)'), nor a ring O on N (a cyclic hydroxamate). Kept apart from
    # 'pseudoester' (no principal-group rank): the ring_n_pseudoester handler offers the ester name ahead of the ring
    # producers, which keep their name when it cannot be built. Match tuple as 'pseudoester'.
    "ring_n_pseudoester": "[CX3](=O)[OX2;!R][#7;R;+0]",
    # W3-P07: SULFONIC / SULFINIC esters R-SO2-O-R' / R-S(=O)-O-R'
    # ('methyl methanesulfonate'). No carbonyl -> the 'ester' pattern never
    # matches; without these the molecule reads 'unknown'. The recursive
    # $([S..][#6]) requires a CARBON on S (C-S bond of a genuine sulfonic/sulfinic
    # acid) so sulfate/sulfite esters (C-O-S-O-C, no C-S) are excluded. Match
    # tuples: sulfonate (S, =O, =O, ester_o, alkyl_c); sulfinate (S, =O, ester_o,
    # alkyl_c). Named by the shared non-carbon-ester handler.
    "sulfonic_ester": "[SX4;$([SX4][#6])](=O)(=O)[OX2][#6]",
    "sulfinic_ester": "[SX3;$([SX3][#6])](=O)[OX2][#6]",
    "acid_chloride": "[CX3](=O)[Cl]",
    "acid_bromide": "[CX3](=O)[Br]",
    "acid_fluoride": "[CX3](=O)[F]",
    "acid_iodide": "[CX3](=O)[I]",  # IUPAC
    # W3-P11 (/ /): acid halide of a sulfonic /
    # sulfinic acid — R-SO2-X / R-S(=O)-X (X = F,Cl,Br,I). Named by the two-word
    # functional-class grammar '{stem}sulfonyl {halide}' / '{stem}sulfinyl
    # {halide}' (BB 'ethanesulfonyl chloride', 'propane-1-sulfonyl
    # chloride', '4-isocyanatobenzene-1-sulfonyl chloride (PIN)'). The
    # $([SX4/SX3][#6]) guard requires a CARBON on S (a genuine C-sulfonic/sulfinic
    # acid halide), so sulfuryl/thionyl halides (no C-S) are excluded. Neither the
    # sulfone (2 C on S) nor the halogen 'chloro' ([ClX1][#6], halide on C) SMARTS
    # can claim these atoms, so R-SO2-X was previously perceived as nothing ->
    # 'unknown'. Match tuples: sulfonyl (S, =O, =O, X); sulfinyl (S, =O, X).
    "sulfonyl_halide": "[SX4;$([SX4][#6])](=[OX1])(=[OX1])[F,Cl,Br,I]",
    "sulfinyl_halide": "[SX3;$([SX3][#6])](=[OX1])[F,Cl,Br,I]",
    # -3 (the Blue Book 'CH3-SO2-CN methanesulfonyl cyanide
    # (PIN)'): the cyanide of a sulfonic acid, named by functional class because
    # a nitrile cannot be expressed substitutively over a sulfonyl centre. The -C#N
    # replaces the -OH. Match tuple (S, =O, =O, cyanide-C, N).
    #
    # The same cyanide of the sulfinic, selenonic, seleninic, telluronic and tellurinic
    # acids (the Blue Book "Cyanides corresponding to the sulfur, selenium, and
    # tellurium acids"; 'C6H5-SeO-CN benzeneseleninyl cyanide (PIN)'). Without a group of its
    # own the -E(=O)-C#N unit was read as a nitrile on a sulfoxide / selenoxide / selenone /
    # telluroxide / tellurone, named '(benzenesulfinyl)methanenitrile', which is not the PIN. Match
    # tuples: (E, =O, cyanide-C, N) for the -inyl groups, (E, =O, =O, cyanide-C, N) for the -onyl
    # groups; the code reads the cyanide carbon and the nitrogen from the END of the tuple.
    #
    # The guard of every group needs, besides the cyanide carbon, a SECOND neighbour of E that is a
    # carbon (the organyl R of R-EOx-CN) or a ring nitrogen: the acid is then named by its suffix on a
    # parent hydride, ("Sulfonic, sulfinic, etc., acids are named substitutively by
    # adding an appropriate suffix ... to the name of a parent hydride"), and a ring nitrogen is a
    # position of a parent hydride that takes it: 'pyrrolidine-1-sulfonamide (PIN)'
    # "Sulfonamides, sulfinamides, and related selenium and tellurium amides". (The
    # cyanide carbon alone satisfied the old $([SX4][#6]) guard of 'sulfonyl_cyanide', so a sulfamoyl,
    # sulfonate or thiosulfonate cyanide was claimed too and left to fail at the acid name.) An E on
    # an acyclic N, O or S is another class: sulfamic, sulfonic ester ('sulfurocyanidic acid').
    "sulfonyl_cyanide": "[SX4;$([SX4]([#6,$([#7;R])])[#6])](=[OX1])(=[OX1])[CX2]#[NX1]",
    "sulfinyl_cyanide": "[SX3;$([SX3]([#6,$([#7;R])])[#6])](=[OX1])[CX2]#[NX1]",
    "seleninyl_cyanide": "[SeX3;$([SeX3]([#6,$([#7;R])])[#6])](=[OX1])[CX2]#[NX1]",
    "selenonyl_cyanide": "[SeX4;$([SeX4]([#6,$([#7;R])])[#6])](=[OX1])(=[OX1])[CX2]#[NX1]",
    "tellurinyl_cyanide": "[TeX3;$([TeX3]([#6,$([#7;R])])[#6])](=[OX1])[CX2]#[NX1]",
    "telluronyl_cyanide": "[TeX4;$([TeX4]([#6,$([#7;R])])[#6])](=[OX1])(=[OX1])[CX2]#[NX1]",
    # a phase: acyl halides of the CHALCOGEN / IMIDO analogues of
    # carboxylic acid — R-C(=NH)-X (imidoyl), R-C(=S)-X (carbothioyl), R-C(=Se)-X
    # (carboselenoyl). Named by the two-word functional class '{parent}carbo{imidoyl
    # |thioyl|selenoyl} {halide}' for a ring parent, or '{chain-stem}{imidoyl|thioyl}
    # {halide}' for a chain (the Blue Book 'cyclohexanecarboximidoyl chloride (PIN)',
    # 31442 'cyclohexanecarbothioyl chloride (PIN)'). The $([CX3][#6]) carbon guard
    # keeps this to a genuine C-acyl halide (excludes carbonimidoyl/carbamimidoyl
    # halides, whose acyl C bears N/O, and the 1-carbon methanimidoyl edge). The
    # broad 'imine' / 'thioketone' / halo SMARTS otherwise claimed only the fragments
    # and left the acyl unnamed -> abstain. Match tuple (C, =X, halide).
    "imidoyl_halide": "[CX3;$([CX3][#6])](=[NX2])[F,Cl,Br,I]",
    "carbothioyl_halide": "[CX3;$([CX3][#6])](=[SX1])[F,Cl,Br,I]",
    "carboselenoyl_halide": "[CX3;$([CX3][#6])](=[SeX1])[F,Cl,Br,I]",
    # Wave2 T6c: acyl PSEUDOhalides (— functional-class PINs
    # 'butanoyl azide' / 'propanoyl cyanide' / 'acetyl isocyanate'). Without
    # these the bare azido/isocyanate/nitrile SMARTS claim only the tail and
    # the acyl C=O is DROPPED (1-azidobutane / isocyanatoethane — wrong
    # constitution). class-10 pseudohalogen seniority: N3 > CN > NCO.
    "acyl_azide": "[CX3](=[OX1])[NX2]=[NX2,NX3+]=[NX1-]",
    "acyl_cyanide": "[CX3;!$([CX3][OX2]);!$([CX3][NX3])](=[OX1])[CX2]#[NX1]",
    # the acyl carbon of an ester, an anhydride, an acid or a thioester ([OX2], [SX2] ...) is no acyl carbon of
    # a pseudohalide, as in acyl_cyanide: 'ethyl isothiocyanatomethanoate' is an ester, and
    # keeps the carbamoyl groups (a carbon with N) as the class
    "acyl_isocyanate": "[CX3;!$([CX3][OX2,SX2,SeX2,TeX2])](=[OX1])[NX2]=[CX2]=[OX1]",
    "acyl_isothiocyanate": "[CX3;!$([CX3][OX2,SX2,SeX2,TeX2])](=[OX1])[NX2]=[CX2]=[SX1]",

    # === NITROGEN ACID DERIVATIVES ===
    "primary_amide": "[CX3](=O)[NX3H2]",
    "secondary_amide": "[CX3](=O)[NX3H1][#6]",
    "tertiary_amide": "[CX3](=O)[NX3]([#6])[#6]",
    "hydrazide": "[CX3](=O)[NX3][NX3]",
    # Wave2: thiohydrazide R-C(=S)-NH-NH2 (chalcogen analogue of
    # hydrazide). Cascade-suppresses thioamide + hydrazine_fg on its atoms.
    "thiohydrazide": "[CX3](=S)[NX3][NX3]",
    "imide": "[CX3](=O)[NX3][CX3](=O)",
    # a phase Tier FRN-B: chalcogen-on-amide (+) -- additive per internal notes
    # AUDIT DECISION (AUDIT-FRN): single-permissive [NX3] (NOT 3-way primary/secondary/tertiary
    # split) captures all 3 N-substitution levels per Open Question 2 + RESEARCH line 265.
    # CR-fix (post-merge regression closure): require explicit C neighbor on the chalcogen-carbonyl
    # carbon so thiocarbamates (R-O-C(=S)-N-, R-S-C(=S)-N-) and chalcogen-ureas (N-C(=S)-N) route
    # through their own pathways rather than over-matching as thio-/seleno-/telluro-amides.
    # Task 3 (v52 P3): admit R=H (the C1 case, H-C(=S)-NH2 = methanethioamide).
    # First attempt dropped the positive carbon-neighbor requirement entirely and relied only on
    # the two negative $(...) guards below -- that also admitted a halogen/hetero-substituted
    # acyl C (Cl-C(=S)-NH2 etc.), a false PIN: those are acid halides of thiocarbamic acid
    # (senior to amides per), not thioamides, and must abstain as before.
    # Fix a performance pass: require the acyl C be EITHER H1 (atom's own total-H count, which correctly
    # counts an implicit H -- unlike a bonded-neighbor "[#1]" branch, which needs an explicit H
    # atom object and never matches implicit H) OR carbon-substituted ($([CX3][#6])); a
    # halide/O/S-substituted acyl C matches neither positive branch and is excluded. The two
    # negative guards still exclude thiourea (2 N neighbors on the acyl C) and thiocarbamate
    # (an ether/thioether O or S neighbor).
    "thioamide": "[CX3;H1,$([CX3][#6]);!$([CX3]([NX3])[NX3]);!$([CX3]([OX2,SX2])[NX3])](=[SX1])[NX3]",  # R-C(=S)-N(H,R), R=C or H
    "selenoamide": "[CX3;$([CX3]([#6])(=[SeX1])[NX3])](=[SeX1])[NX3]",  # R-C(=Se)-N, R=C only
    "telluroamide": "[CX3;$([CX3]([#6])(=[TeX1])[NX3])](=[TeX1])[NX3]", # R-C(=Te)-N, R=C only (parallel)

    # === SULFONAMIDES ===
    "primary_sulfonamide": "[SX4](=O)(=O)[NX3H2]",
    "secondary_sulfonamide": "[SX4](=O)(=O)[NX3H1][#6]",
    "tertiary_sulfonamide": "[SX4](=O)(=O)[NX3]([#6])[#6]",
    # C1 fix: R-SO2-NH-NH2 is a sulfonohydrazide, the N-analogue of
    # sulfonic acid. The carbonyl-based hydrazide SMARTS above never matches a
    # sulfonyl S; mirror primary_sulfonamide but with the second N.
    "sulfonohydrazide": "[SX4](=O)(=O)[NX3][NX3]",
    # Wave2 (item 20): sulfonimidamide -S(=O)(=NH)-NH2,
    # a preselected suffix ranked just below sulfonamide (the Blue Book). The whole
    # group used to drop (CS(=O)(=N)N -> 'unknown'). SMARTS mirrors
    # primary_sulfonamide with one =O replaced by the imido =NH. On sulfur, so
    # NO overlap with the carbon-based imine/oxime/hydrazone SMARTS (the
    # composite-N carbon families that need the perception-priority prototype).
    "sulfonimidamide": "[SX4](=[OX1])(=[NX2])[NX3H2]",
    # Task Y (Table 6.1 item 24): sulfinamide -SO-NH2, a
    # PRESELECTED suffix -- "Sulfonamides, sulfinamides, and the analogous
    # selenium and tellurium amides are named substitutively using the following
    # suffixes: ... -SO-NH2 sulfinamide (preselected suffix)" (/),
    # with the worked PIN `butane-2-sulfinamide`. The whole class used
    # to be unnameable (CS(=O)N -> 'unknown organic compound').
    #
    # Mirrors the primary/secondary/tertiary split of sulfonamide above, and the
    # split is LOAD-BEARING, not cosmetic: a single permissive [NX3] bucket would
    # send CS(=O)NC down the generic suffix path and silently DROP the N-methyl
    # carbon -- exactly the defect recorded in rules/sulfonamides.py. With the
    # split, secondary/tertiary have no producer yet and so fail CLOSED instead.
    #
    # The $([SX3][#6]) carbon guard is REQUIRED (parallels sulfinic_acid /
    # sulfinyl_halide): without it the pattern claims H2N-S(=O)-OH, and
    # states "the name sulfinamidic acid is not an approved name". It also keeps
    # out the S-free sulfurous diamide O=S(N)N.
    #
    # Measured disjoint (20-molecule RDKit matrix, zero shared matches) from
    # sulfinic_acid, sulfinic_ester, sulfinyl_halide, sulfinimidamide, sulfoxide,
    # primary/secondary/tertiary_amine, primary_sulfonamide,
    # sulfinohydrazonohydrazide and sulfenic_acid -> no suppression rows needed.
    # The split also excludes CS(=O)NN (sulfinohydrazide, N is H1 with no C) and
    # CS(=O)NO (N-hydroxy), so neither is misnamed.
    "primary_sulfinamide": "[SX3;$([SX3][#6])](=[OX1])[NX3H2]",
    "secondary_sulfinamide": "[SX3;$([SX3][#6])](=[OX1])[NX3H1][#6]",
    "tertiary_sulfinamide": "[SX3;$([SX3][#6])](=[OX1])[NX3]([#6])[#6]",
    # Wave2 (item 25): sulfinimidamide -S(=NH)-NH2 = the
    # shipped sulfonimidamide with the S(=O) removed (SX4->SX3, one fewer O).
    # SX3-vs-SX4 makes it disjoint from every shipped SMARTS -> no suppression.
    "sulfinimidamide": "[SX3](=[NX2])[NX3H2]",
    # Wave-2 P1AM (the Blue Book): Se analogues named "similarly" --
    # -seleninimidamide (preselected) / -selenonimidamide. Te analogues are
    # DEFERRED until an OPSIN oracle exists for the -telluron- form
    # (methanetellurinimidamide parses; the selenon/telluron =O forms were
    # only OPSIN-verified for Se during planning). Fail-closed by absence.
    "seleninimidamide": "[SeX3](=[NX2])[NX3H2]",
    "selenonimidamide": "[SeX4](=[OX1])(=[NX2])[NX3H2]",
    # -S(=N-NH2)-NH-NH2 (cannot collide with sulfinimidamide --
    # the S-NH- nitrogen here is H1, not the [NX3H2] amide N).
    "sulfinohydrazonohydrazide": "[SX3](=[NX2][NX3])[NX3][NX3]",

    # === CARBAMATES (must check before esters -- N-C(=O)-O is more specific) ===
    "carbamate": "[NX3][CX3](=O)[OX2][#6]",

    # === UREA (must check before amides -- N-C(=O)-N is more specific) ===
    # R1 (the Blue Book parallel): both urea nitrogens must be
    # NON-ring (``!R``). A -C(=O)-NH2 (or -C(=O)-NR2) on a ring nitrogen is a ring-N
    # carboxamide (``piperidine-1-carboxamide (PIN)``), senior to the urea (carbonic
    # diamide) re-framing — exactly as the ring-N carboxylic acid is senior to
    # carbamic acid (the Blue Book). Acyclic ureas (both N exocyclic, incl. phenylurea)
    # are unchanged; a ring-N urea reframes to the ring-carboxamide suffix instead.
    "urea": "[NX3;!R][CX3](=O)[NX3;!R]",

    # === THIOUREA (Wave-2 completion): thio-analogue of urea,
    # N-C(=S)-N. Prefix form 'carbamothioylamino' (mirror of urea's
    # carbamoylamino). More specific than thioamide (which requires a C
    # neighbour) and primary_amine — suppresses those on its atoms below.
    #
    # R3: broadened from [SX1] to the whole chalcogen set.
    # ("Chalcogen analogues of urea and isourea", the Blue Book
    #): "Chalcogen analogues of urea are named by functional replacement
    # nomenclature using the prefixes 'thio', 'seleno', and 'telluro'." The
    # section's own worked example is a Se compound —
    # "N-(butan-2-yl)selenourea (PIN)". Before the broadening the Se/Te
    # analogues were not perceived at all, so the collision resolver below never
    # suppressed the terminal-amine read and NC(=[Se])N was named 'methanamine'
    # — a SILENT CHALCOGEN DROP (gate-suppressed in production, but fabricated).
    # The FG name stays 'thiourea'; consumers select the stem from the actual
    # chalcogen (see composer._try_name_thiourea) and the PREFIX path fails
    # closed for Se/Te, whose prefixes does not enumerate.
    "thiourea": "[NX3][CX3](=[S,Se,Te;X1])[NX3]",

    # === GUANIDINE (must check before imines -- N-C(=N)-N is more specific) ===
    "guanidine": "[NX3][CX3](=[NX2])[NX3]",

    # === CYANAMIDE: H2N-C#N and its N-substituted
    # derivatives use 'cyanamide' as the retained parent ((propan-2-yl)cyanamide,
    # dimethylcyanamide). ACYCLIC amine N only ([NX3;!R]) — a ring N-C#N stays
    # 'piperidine-1-carbonitrile'. Collision resolver below suppresses the
    # nitrile + amine reads on these atoms so principal_group becomes None. ===
    "cyanamide": "[NX3;!R][CX2]#[NX1]",

    # === AMIDINE (IUPAC C(=N)N, less specific than guanidine) ===
    # D1: broadened from [CX3](=[NX2H])[NX3H2] (both N unsubstituted) to
    # [CX3](=[NX2])[NX3] so N-/N'-substituted amidines are classified too. This
    # matches the benzene handler's proven SMARTS (benzene.py). The broadened
    # pattern also matches the guanidine central C; the atom-overlap
    # guanidine-suppresses-amidine rule below removes those matches. Match-tuple
    # order stays (amidine_C, imino_N, amino_N) -> chains.py _TERMINAL_C_FGS
    # ['amidine']=0 remains correct. =[NX2] (not =O) still excludes urea; the N
    # (not O) neighbour still excludes imidates (COC(=N)C).
    # W3-P15: the amino-N guard ``!$([NX3]~[OX1])`` excludes an N
    # bearing a terminal =O/[O-] (a nitro / nitroso / N-oxide nitrogen). Without
    # it a nitrolic acid R-C(=N-OH)-NO2 false-matched amidine (its nitro N is an
    # [NX3]), suppressing the real oxime and abstaining. Real amidine amino-N's
    # never carry an oxygen, so no amidine regresses. Match-tuple arity unchanged
    # (C, imino_N, amino_N).
    "amidine": "[CX3](=[NX2])[NX3;!$([NX3]~[OX1])]",  # / D1 / W3-P15
    # Wave2 (BB Table 6.1 items 17-18): amidrazone / hydrazonamide
    # R-C(=N-NH2)-NH2 — an amidine whose imido =NH is a hydrazono =N-NH2. The
    # =[NX2][NX2,NX3] (imino N bonded to another N) is the discriminant vs plain
    # amidine (=NH, no N-neighbour). Ranks just below amidine; cascade-suppresses
    # amidine/hydrazone/primary_amine on its atoms.
    "hydrazonamide": "[CX3](=[NX2][NX2,NX3])[NX3]",
    # Wave2 (the Blue Book): hydrazidine / hydrazonohydrazide
    # R-C(=N-NH2)-NH-NH2 — the [NX3][NX3] hydrazido side is the discriminant vs
    # amidrazone's single [NX3]. Cascade-suppresses hydrazone/amidine/hydrazonamide/
    # hydrazine_fg on its atoms.
    "hydrazidine": "[CX3](=[NX2][NX3])[NX3][NX3]",
    # Wave-2 P1AM Task 7 (the Blue Book): the R-C(=NH)-NH-NH2
    # amidrazone tautomer -> 'imidohydrazide' suffix. Terminal =NH (D1)
    # distinguishes it from hydrazonamide (C=N-N) and hydrazidine
    # (C=N-N + N-N). Cascade-suppresses amidine/hydrazine_fg.
    "imidohydrazide": "[CX3](=[NX2;D1])[NX3][NX3H2]",

    # === ISOCYANATES/ISOTHIOCYANATES (cumulated double bonds) ===
    "isocyanate": "[#6][NX2]=[CX2]=[OX1]",
    "isothiocyanate": "[#6][NX2]=[CX2]=[SX1]",

    # === N-OXIDES ===
    "n_oxide_aromatic": "[n+][O-]",
    "n_oxide_aliphatic": "[NX4+]([#6])([#6])([#6])[O-]",
    # W4-I4 (/): imine (nitrone) N-oxide — an sp2 N+ double-
    # bonded to C and single-bonded to a terminal O- (named '<imine> N-oxide').
    "n_oxide_imine": "[NX2,NX3;+](=[#6])[OX1-]",

    # === BORONIC ACIDS ===
    "boronic_acid": "[#6][BX3]([OX2H])([OX2H])",

    # === NITRILES ===
    "nitrile": "[CX2]#[NX1]",
    "isocyanide": "[#6][NX2]#[CX1]",

    # === CARBONYLS ===
    # Aldehyde: carbonyl C with 1 or 2 H (: H2 added for formaldehyde;
    # collision resolution suppresses false positives on amides/acids)
    "aldehyde": "[CX3;H1,H2](=O)",
    "ketone": "[#6][CX3](=O)[#6]",
    "thioaldehyde": "[CX3H1](=S)",
    "thioketone": "[#6][CX3](=S)[#6]",
    # a phase Tier FRN-C: chalcogen-on-aldehyde/ketone -- additive per internal notes
    "selenoaldehyde": "[CX3H1](=[SeX1])",         # R-C(=Se)H
    "telluroaldehyde": "[CX3H1](=[TeX1])",        # R-C(=Te)H (parallel)
    "selenoketone": "[#6][CX3](=[SeX1])[#6]",     # R-C(=Se)-R'; selone PIN suffix form
    "telluroketone": "[#6][CX3](=[TeX1])[#6]",    # R-C(=Te)-R' (parallel); tellone PIN suffix form

    # === ALCOHOLS AND ANALOGS ===
    # Generic catch-all: any OH on sp3 carbon (IUPAC)
    # Complements specific sub-type patterns below; ensures detection of
    # OH on carbons with non-carbon neighbors (halogens, nitrogen, sulfur)
    "alcohol": "[OX2H][CX4]",  # generic catch-all per
    "primary_alcohol": "[OX2H][CX4H2]",
    "secondary_alcohol": "[OX2H][CX4H1]([#6])[#6]",
    "tertiary_alcohol": "[OX2H][CX4]([#6])([#6])[#6]",
    "phenol": "[OX2H][cX3]",
    "enol": "[OX2H][CX3]=[CX3]",
    "thiol": "[SX2H][#6]",
    # Wave2 T3a: carbon in match (parallel to thiol/tellurol) so
    # PG_ATTACHMENT_INDICES["selenol"] = [1] can point at the locant-bearing C.
    "selenol": "[SeX2H][#6]",
    # functional-group perception fix/ (169.7): tellurol — Te analogue of -ol/-thiol/-selenol.
    # Defines the resolver ref at line ~298 (was a dead ref, audit Dim-02 #2).
    "tellurol": "[TeX2H1][#6]",

    # === HYDROPEROXIDES ===
    "hydroperoxide": "[OX2H][OX2][#6]",
    "peroxide": "[#6][OX2][OX2][#6]",
    # === CHALCOGEN HYDROPEROXOL ANALOGUES (DD2 Fix C, Phase D: /) ===
    # The -OOH (peroxol) sulfur/mixed analogues. Each is BOTH a suffix-capable
    # principal group (-SO-/-OS-/dithioperoxol) and, when demoted, a substituent
    # prefix (hydroxysulfanyl / sulfanyloxy / disulfanyl). The -S-OH key REPLACES
    # the Blue-Book-retired `sulfenic_acid` PIN (verbatim, the Blue Book
    # the Blue Book: `CH3-S-OH -> methane-SO-thioperoxol (PIN) (not methanesulfenic
    # acid)`); the collision resolver below suppresses `sulfenic_acid` on its atoms.
    # W3-P03-4: the leading [#6] must be a NON-acyl carbon. An acyl
    # carbon (CH3-CO-S-OH / CH3-CO-O-SH) is a (thioperoxoic) SO-/OS-acid, NOT an
    # alcohol-class thioperoxol; matching it here emitted a WRONG name
    # ('ethane-1-OS-thioperoxol' for CC(=O)OS). Excluding acyl/thioacyl carbons
    # fails those closed (-> 'unknown') until the peroxoic-acid FRN suffix path
    # gains S/Se-infix + italic OS/SO letter-locants (OPSIN has no oracle for that
    # word-form). Genuine sp3 R-O-SH / R-S-OH (CCOS / CCSO) still match.
    "so_thioperoxol": "[#6;!$([CX3]=[OX1]);!$([CX3]=[SX1])][SX2][OX2H]",   # R-S-OH  -> -SO-thioperoxol (was retired sulfenic acid)
    "os_thioperoxol": "[#6;!$([CX3]=[OX1]);!$([CX3]=[SX1])][OX2][SX2H]",   # R-O-SH  -> -OS-thioperoxol
    "dithioperoxol": "[#6][SX2][SX2H]",    # R-S-SH  -> dithioperoxol (suffix) / disulfanyl (prefix)
    # the selenium and tellurium analogues of Table 6.1 (the Blue Book): '-diselenoperoxol' -SeSeH
    # and '-ditelluroperoxol' -TeTeH, demoted to 'diselanyl' / 'ditellanyl'
    "diselenoperoxol": "[#6][SeX2][SeX2H]",
    "ditelluroperoxol": "[#6][TeX2][TeX2H]",

    # === HYDROXYLAMINES (functional-group perception fix/, 169.7: class 21) ===
    # R-NH-OH / R2N-OH — the N bears an -OH and >=1 carbon. MUST be checked before
    # amines/alcohol (resolver suppresses those on its atoms). Excludes hydroxamic
    # acid (C(=O)-NH-OH, carbonyl present) and oxime (C=N-OH) via the carbonyl/=*
    # recursive exclusions. The O is on N (not C) so the `[OX2H][CX4]` alcohol never
    # matches it. Specifying only the OH + one C neighbour leaves the 3rd N connection
    # free (implicit H for R-NH-OH, or a 2nd C for R2N-OH) — so it matches BOTH forms.
    "hydroxylamine": "[OX2H1][NX3;!$([NX3][CX3]=[OX1,SX1,SeX1,TeX1]);!$([NX3]=*)][#6]",
    # Wave2 T2b: -O-NH2 on carbon = 'aminooxy' preselected prefix
    # (BB PIN '2-(aminooxy)ethan-1-amine'; no o-elision).
    # NX3H2 pins the terminal unsubstituted N (its only heavy neighbour is the
    # O), so N-substituted forms R'-NH-O-R stay unperceived → fail-closed
    # (their PIN is O-substituted-hydroxylamine territory).
    "aminooxy": "[NX3H2][OX2][#6]",
    # W3-P11: -O-NO2 nitrooxy preselected prefix (ester of nitric
    # acid, named by concatenating the acyl 'nitro' onto 'oxy'). BB verbatim
    # '-O-NO2 nitrooxy (preselected prefix)' -> '3-(nitrooxy)propanoic acid'.
    # The nitro N+ is bonded to the ester O (not carbon), so the C-attached
    # `nitro` SMARTS [NX3+;$([NX3+][#6])] cannot claim it and there is no overlap
    # with any existing FG (R-O-NO2 was previously perceived as nothing ->
    # 'unknown'). Match tuple (O-, N+, =O, ester-O, C); the C attachment is last,
    # mirroring aminooxy. Only the O/N heteroatoms enter get_chain_excluded_atoms.
    "nitrooxy": "[OX1-][NX3+](=[OX1])[OX2][#6]",
    # Wave2 T2b: -NH-X N-haloamines → compound prefixes fluoroamino/
    # chloroamino/bromoamino/iodoamino (BB verbatim '-NH-Cl
    # chloroamino (preselected prefix)'). NX3H1 with the halogen + one C pins
    # the mono-halo N-H form; N,N-dihalo and N-halo-N-alkyl stay unperceived
    # → fail-closed.
    "n_fluoroamine": "F[NX3H1][#6]",
    "n_chloroamine": "Cl[NX3H1][#6]",
    "n_bromoamine": "Br[NX3H1][#6]",
    "n_iodoamine": "I[NX3H1][#6]",
    # === AMINES ===
    # task 9: the N carries !R — a RING nitrogen is a
    # skeletal heteroatom of a ring parent hydride (morpholine, pyrrolidine,
    # piperidine), never an amine characteristic group. Without it the
    # ring N matched tertiary_amine, became the principal group, and the
    # amine emitter CUT the ring ('N,N-dibutyl-N-cyclohexylcyclohexan-1-
    # amine' for cyclohexylmorpholine). Only the N is !R: the carbon
    # neighbours may be ring atoms (N-cyclohexylamines still match).
    "primary_amine": "[NX3;H2;!R;!$([NX3][CX3]=O);!$([NX3][CX3]=[NX2])][#6]",  # sp2/sp3, excludes amide/urea/guanidine N
    "secondary_amine": "[NX3;H1;!R;!$([NX3][CX3]=O);!$([NX3][CX3]=[NX2])]([CX4,cX3,$([CX3]=[CX3;!R])])[CX4,cX3,$([CX3]=[CX3;!R])]",  # +: sp3, aromatic, or acyclic vinyl C; exclude amides/guanidines
    "tertiary_amine": "[NX3;H0;!R;!$([NX3][CX3]=O);!$([NX3][CX3]=[NX2])]([CX4,cX3,$([CX3]=[CX3;!R])])([CX4,cX3,$([CX3]=[CX3;!R])])[CX4,cX3,$([CX3]=[CX3;!R])]",  # +: sp3, aromatic, or acyclic vinyl C; exclude amides/guanidines
    "aromatic_amine": "[NX3H2][cX3]",

    # === IMINES ===
    # Wave2: broadened from [CX3]=[NX2H] to admit
    # N-SUBSTITUTED imines R-CH=N-R' (BB VERBATIM 'N-methylethanimine
    # (PIN)'). Guards keep the old blast radius: !R on N — a ring C=N is a
    # skeletal feature of the ring parent (kekulized azirine/dihydroazine
    # rings must NOT gain an imine FG); the $-exclusions keep oxime
    # (C=N-OH), oxime ethers (C=N-OR), hydrazones (C=N-N<) and N-halo
    # imines (named as amides) out — each is its own class.
    "imine": "[CX3]=[NX2;!R;!$([NX2][OX2]);!$([NX2][NX2]);!$([NX2][NX3]);!$([NX2][F,Cl,Br,I])]",
    "oxime": "[CX3]=[NX2][OX2H]",
    "hydrazone": "[CX3]=[NX2][NX3]",
    "hydrazine_fg": "[NX3;H1;!$([NX3][CX3]=O)][NX3H2]",  # -NH-NH2, excludes hydrazides

    # === ETHERS (no suffix - substitutive naming) ===
    "ether": "[OX2]([CX4])[CX4]",
    "vinyl_ether": "[OX2]([#6])[CX3]=[CX3]",
    "aromatic_ether": "[OX2]([#6])[cX3]",
    "thioether": "[SX2]([#6])[#6]",
    # functional-group perception fix/ (169.7): selenide/telluride — Se/Te ether analogues.
    # Named selenoether/telluroether to match (and make LIVE) the dead resolver refs
    # at lines ~284-285 (audit Dim-02 #2). Prefix form = (alkyl)selanyl/tellanyl.
    "selenoether": "[SeX2]([#6])[#6]",   # R-Se-R'; selanyl prefix
    "telluroether": "[TeX2]([#6])[#6]",  # R-Te-R' (parallel); tellanyl prefix
    "disulfide": "[#6][SX2][SX2][#6]",  # 

    # === PHOSPHORUS COMPOUNDS (check more specific first) ===
    # Phosphate esters (C-O-P bonds, not C-P bonds) - check before phosphine oxide
    "phosphate_triester": "[PX4](=O)([OX2][#6])([OX2][#6])[OX2][#6]",
    "phosphate_diester": "[PX4](=O)([OX2][#6])([OX2][#6])[OX2H1]",
    "phosphate_monoester": "[PX4](=O)([OX2][#6])([OX2H1])[OX2H1]",
    # tail #16: phosphorous-acid TRIESTER -- a TRIVALENT P (no P=O)
    # bearing three ester oxygens (distinct from the PX4 phosphates above). The
    # ester O may carry a carbon (triethyl phosphite) or a sulfenyl -S-R
    # (tris(dodecylsulfanyl) phosphite). Trivalent-P phosphites were otherwise
    # UNPERCEIVED (pg=None) -> a garbage skeletal-replacement name / abstention.
    # name_phosphate_ester already carries the phosphite stem ((False,0)); this
    # is the perception that finally reaches it. Each OX2 excludes P-O-P bridges.
    "phosphite_triester": "[PX3]([OX2][#6,#16])([OX2][#6,#16])[OX2][#6,#16]",
    # tail #17: phosphonic-acid DIESTER R-P(=O)(OR')2 -- a P=O with
    # exactly ONE P-C ligand and two ester oxygens (the '$([PX4][#6])' P-C guard
    # separates it from a phosphate triester, which has none). name_phosphate_ester
    # names the P-C ligand as the stem's carbon prefix (diisopropyl
    # (1-cyano-1-isocyanoethyl)phosphonate). Phosphonate diesters were otherwise
    # unperceived; the free-acid 'phosphonic_acid' row (2 OH) does not match.
    "phosphonate_diester": "[PX4;$([PX4][#6])](=O)([OX2][#6])[OX2][#6]",
    # a review (class 9): the phosphinic/arsinic/stibinic
    # acid ESTER R2E(=O)(OR') -- TWO E-C bonds, one =O, one ester -O-C. This is the
    # exact shape the multiplicative pnictogen guard declines (two identical/aryl
    # C-E bonds), so declining the multiplicative name (1,1'-(methoxyphosphoryl)-
    # dibenzene) hands the molecule to name_pnictogen_inate_ester -> the PIN
    # 'methyl diphenylphosphinate' / 'methyl diphenylarsinate'. As/Sb had no ester
    # perception at all; the two E-C guards separate this from the 1-C phosphonate
    # diester and the 0-C phosphate triester above.
    "phosphinate_ester": "[PX4]([#6])([#6])(=O)[OX2][#6]",
    "arsinate_ester": "[AsX4]([#6])([#6])(=O)[OX2][#6]",
    "stibinate_ester": "[SbX4]([#6])([#6])(=O)[OX2][#6]",
    # v50 B2: esters of sulfuric acid H2SO4 (a mononuclear noncarbon
    # oxoacid) -- R-O-SO2-O-R' / R-O-SO2-OH. The S(VI) bears two =O and
    # its remaining single bonds are all to O; there is NO S-C bond (an S-C bond
    # is a sulfonate ester 'ethyl benzenesulfonate', already owned by
    # 'sulfonic_ester' above). Diester = two ester -O-C (0 free -OH) -> 'dialkyl
    # sulfate'; monoester = one ester -O-C + one free -OH -> 'alkyl hydrogen
    # sulfate' (the Blue Book 'methyl hydrogen sulfate'). These shapes were UNPERCEIVED
    # (pg=None -> abstain / a garbage skeletal-replacement name). name_sulfate_ester
    # (rules/sulfur_oxoacid.py) is the functional-class namer they reach.
    "sulfate_diester": "[SX4](=O)(=O)([OX2][#6])[OX2][#6]",
    "sulfate_monoester": "[SX4](=O)(=O)([OX2][#6])[OX2H1]",
    # Phosphine oxide: R3P=O - three C attached to P(V)
    "phosphine_oxide": "[PX4](=O)([#6])([#6])[#6]",
    # Phosphines (P(III)) - check last as parent hydride
    "tertiary_phosphine": "[PX3]([#6])([#6])[#6]",
    "secondary_phosphine": "[PX3H1]([#6])[#6]",
    "primary_phosphine": "[PX3H2][#6]",

    # === SULFUR OXIDATION STATES (check more specific first) ===
    # Sulfone: S with 2 =O and 2 C neighbors (R-SO2-R')
    "sulfone": "[SX4](=[OX1])(=[OX1])([#6])[#6]",
    # Sulfoxide: S with 1 =O and 2 C neighbors (R-SO-R')
    "sulfoxide": "[SX3](=[OX1])([#6])[#6]",
    # -6I (the Blue Book): Se/Te analogues of sulfone/sulfoxide.
    # the Blue Book "selenium and tellurium ... named in the same way" (class names
    # selenoxide/selenone, telluroxide/tellurone). SeX4/TeX4 = R-Se(=O)2-R'
    # (selenonyl), SeX3/TeX3 = R-Se(=O)-R' (seleninyl). Two carbons are required
    # so the free seleninic/selenonic acids (one C + OH) are not mis-claimed.
    "selenone": "[SeX4](=[OX1])(=[OX1])([#6])[#6]",
    "selenoxide": "[SeX3](=[OX1])([#6])[#6]",
    "tellurone": "[TeX4](=[OX1])(=[OX1])([#6])[#6]",
    "telluroxide": "[TeX3](=[OX1])([#6])[#6]",

    # === UNSATURATION ===
    "alkene": "[CX3]=[CX3]",
    "alkyne": "[CX2]#[CX2]",

    # === HALOGENS (always prefixes) ===
    "fluoro": "[FX1][#6]",
    "chloro": "[ClX1][#6]",
    "bromo": "[BrX1][#6]",
    "iodo": "[IX1][#6]",

    # === HYDROXAMIC ACIDS (:) ===
    "hydroxamic_acid": "[CX3](=O)[NX3;H1][OX2H]",  # R-C(=O)-NH-OH: free hydroxamic acid only

    # === CYANATES / THIOCYANATES (:) ===
    "cyanate": "[OX2][CX2]#[NX1]",
    "thiocyanate": "[SX2][CX2]#[NX1]",

    # === AZO (:) ===
    "azo": "[#6][NX2]=[NX2][#6]",
    # Wave2 T2b: terminal HN=N- = 'diazenyl' preselected prefix (
    # BB 'diazenyl (preselected prefix; see)', ledger 8-diazenyl-
    # octanoic acid). NX2H1 pins the terminal =N-H (its only heavy neighbour
    # is the other N); internal R-N=N-R' stays 'azo' (C on both ends, above).
    "diazenyl": "[NX2H1]=[NX2][#6]",

    # === OTHER ===
    # functional-group perception fix/ (169.7): C-attached nitro only via recursive-env so the
    # match-tuple arity is unchanged; stops nitrate ESTERS (R-O-NO2, CCO[N+](=O)[O-]) from
    # false-matching as nitro. Aliphatic + aromatic C both satisfy [#6].
    "nitro": "[NX3+;$([NX3+][#6])](=O)[O-]",
    # -05: [#6] C-attachment guard, uniform with the sibling `nitro`.
    # Without it the N=O of a nitrite ester (R-O-N=O) false-matched `nitroso` and
    # won the collision -> `nitrosoethane` for ethyl nitrite. The guard limits
    # `nitroso` to a genuine C-nitroso (N bonded to carbon).
    "nitroso": "[NX2;$([NX2][#6])]=[OX1]",
    "azido": "[N;+0]=[N+]=[N-]",  # /C2: organic azide R-N=[N+]=[N-] (attach N is NX2 neutral; the old [NX1]=... never matched RDKit canonical azides)
    "diazo": "[#6]=[NX2+]=[NX1-]",  # diazo group
    # functional-group perception fix/ (169.7): nitrite ester R-O-N=O. Added so its O,N are
    # excludable from the skeletal-replacement backbone (see get_chain_excluded_atoms).
    "nitrite": "[#6][OX2][NX2]=[OX1]",
}

# Pre-compile all SMARTS patterns once at module load (avoid recompilation per molecule)
_COMPILED_FG_SMARTS = {}
for _fg_name, _smarts in FUNCTIONAL_GROUP_SMARTS.items():
    _pat = Chem.MolFromSmarts(_smarts)
    if _pat is not None:
        _COMPILED_FG_SMARTS[_fg_name] = _pat


# ---- Lever C (2026-09-12): conservative element pre-filter for the SMARTS search ----------
# A pattern can only match if every element it REQUIRES is present in the molecule. The
# requirement is derived conservatively from the SMARTS text: an atom contributes an element
# only when it names exactly one element with no OR (','), no NOT ('!') and no wildcard, and
# every recursive SMARTS group ``$(...)`` is stripped first (it may be negated or OR-ed). So the
# filter can only skip patterns that cannot match. ORTHONYM_FGFILTER=off disables it;
# =verify also runs the skipped patterns and raises FGFilterMismatchError if one matches.
import os as _os
import re as _re
from typing import Dict as _Dict, FrozenSet as _FrozenSet

_FG_MODE = _os.environ.get("ORTHONYM_FGFILTER", "on").strip().lower()
if _FG_MODE not in ("on", "off", "verify"):
    _FG_MODE = "on"


class FGFilterMismatchError(AssertionError):
    """Verify mode: the element pre-filter would have skipped a pattern that matches."""


_ORGANIC_Z = {"B": 5, "C": 6, "N": 7, "O": 8, "P": 15, "S": 16, "F": 9, "Cl": 17, "Br": 35, "I": 53}
_BRACKET_RE = _re.compile(r"\[([^\]]*)\]")
_PLAIN_RE = _re.compile(r"Cl|Br|[BCNOPSFI]|[cnops]")
_ELEM_RE = _re.compile(r"(Cl|Br|Si|Se|Te|As|Ge|Sn|Pb|Sb|Bi|Al|Ga|In|Tl|[BCNOPSFI]|[cnops])")


def _strip_recursive_smarts(s: str) -> str:
    """Remove every ``$( ... )`` group (balanced parentheses), whatever its sign."""
    out = []
    i = 0
    while i < len(s):
        if s.startswith("$(", i):
            depth = 0
            j = i + 1
            while j < len(s):
                if s[j] == "(":
                    depth += 1
                elif s[j] == ")":
                    depth -= 1
                    if depth == 0:
                        break
                j += 1
            i = j + 1
        else:
            out.append(s[i])
            i += 1
    return "".join(out)


def _required_elements(smarts: str) -> _FrozenSet[int]:
    """Atomic numbers every match of *smarts* must contain (conservative, see above)."""
    s = _strip_recursive_smarts(smarts)
    req = set()
    pt = Chem.GetPeriodicTable()
    for m in _BRACKET_RE.finditer(s):
        body = m.group(1)
        if any(t in body for t in (",", "!", "*")):
            continue
        prim = body.split(";")[0].split("&")[0]
        mm = _re.match(r"#(\d+)", prim)
        if mm:
            req.add(int(mm.group(1)))
            continue
        mm = _ELEM_RE.match(prim)
        if mm:
            sym = mm.group(1)
            req.add(_ORGANIC_Z.get(sym.capitalize(), pt.GetAtomicNumber(sym.capitalize())))
    rest = _BRACKET_RE.sub(" ", s)
    if "*" in rest:
        return frozenset(req)
    for sym in _PLAIN_RE.findall(rest):
        req.add(_ORGANIC_Z[sym.capitalize()])
    return frozenset(req)


_REQUIRED_ELEMENTS: _Dict[str, _FrozenSet[int]] = {
    _n: _required_elements(FUNCTIONAL_GROUP_SMARTS[_n]) for _n in _COMPILED_FG_SMARTS
}


def _mol_elements(mol) -> _FrozenSet[int]:
    return frozenset(a.GetAtomicNum() for a in atoms_of(mol))


# W3-P06 (/ /): anhydride BRIDGE variants whose bridge
# is NOT the carbon/O-only single O of the base ANHYDRIDE_SMARTS
# ([CX3](=O)[OX2][CX3](=O)). Each match is FOLDED into the 'anhydride'
# functional-group bucket in detect_functional_groups() (below) so
# get_principal_group() returns 'anhydride' and rules.anhydrides.name_anhydride
# (which re-detects the bridge type on the mol) produces the functional-class PIN.
# Kept SEPARATE from FUNCTIONAL_GROUP_SMARTS so the base-FG count contract and the
# per-FG collision resolver are untouched; the folded tuples are shape-heterogeneous
# but every 'anhydride' consumer (get_anhydride_consumed_atoms, _filter_consumed,
# the resolver) iterates atoms only.
_ANHYDRIDE_BRIDGE_SMARTS = {
    # sulfonic anhydride R-SO2-O-SO2-R' (the Blue Book 'benzenesulfonic anhydride')
    "sulfonic_anhydride": "[SX4](=O)(=O)[OX2][SX4](=O)(=O)",
    # mixed anhydride of a sulfonic or sulfinic acid with a sulfinic or carboxylic acid R-S(O)x-O-CO-R',
    # R-SO2-O-SO-R' ("Mixed anhydrides", the Blue Book 'benzenesulfinic ethanesulfonic anhydride
    # (PIN)', 'chloroacetic 4-nitrobenzene-1-sulfonic anhydride (PIN)'). Without the fold the acyl side
    # reads as the organyl of a sulfonate ester ('acetyl methanesulfonate'). The acyl carbon bears carbon or
    # hydrogen only (a carboxylic or formic acid, as for the nitric anhydride below)
    "sulfur_mixed_anhydride":
        "[$([SX4]([#6])(=O)=O),$([SX3]([#6])=O)][OX2]"
        "[$([SX3]([#6])=O),$([CX3;$([CX3]([#6])(=O)O),$([CH1](=O)O)]=O)]",
    # chalcogen-bridge anhydride R-CO-X-CO-R', X = S/Se/Te (the Blue Book
    # 'benzoic thioanhydride'). The bridge is S/Se/Te, not O, so the base core misses it.
    "chalcogen_anhydride": "[CX3](=O)[SX2,SeX2,TeX2][CX3](=O)",
    # peroxy anhydride R-CO-OO-CO-R' (the Blue Book 'acetic peroxyanhydride').
    # The -O-O- bridge cannot match the single-O base core (no single O bonded to
    # both carbonyls), so this NEVER double-fires as a plain anhydride.
    "peroxy_anhydride": "[CX3](=O)[OX2][OX2][CX3](=O)",
    # (the Blue Book): -SS-, -SeSe-, -TeTe- junctions ('acetic dithioperoxyanhydride (PIN)');
    # the mixed ones (-OS-, 'thioperoxyanhydride') OPSIN 2.9.0 does not read
    "chalcogen_peroxy_anhydride": "[CX3;$([CX3]=[O,S,Se,Te]),$([CX3](=[NX2H1])[NX3])](=[O,S,Se,Te,NX2])[$([SX2]-[SX2]),$([SeX2]-[SeX2]),$([TeX2]-[TeX2])]-[SX2,SeX2,TeX2][CX3;$([CX3]=[O,S,Se,Te]),$([CX3](=[NX2H1])[NX3])]=[O,S,Se,Te,NX2]",
    # W8-P4 (/): mixed organic/cyanic(-thio) acid anhydride
    # R-CO-O-C#N / R-CO-S-C#N (the Blue Book 'CH3-CO-O-CN acetic cyanic
    # anhydride (PIN)'). Neither side is a second carbonyl, so the base
    # ANHYDRIDE_SMARTS never matches this; without folding it into 'anhydride'
    # the molecule perceives as ester+cyanate/thiocyanate and mis-names.
    "cyanic_anhydride": "[CX3](=O)[OX2][CX2]#[NX1]",
    "thiocyanic_anhydride": "[CX3](=O)[SX2][CX2]#[NX1]",
    # mixed anhydride of a carboxylic acid and nitric acid R-CO-O-NO2 (
    # the Blue Book, "Mixed anhydrides with carbonic acid, cyanic acid, and
    # inorganic acids are named as anhydrides"): 'acetic nitric anhydride'. Without
    # the fold the acyl-O-NO2 reads as the 'nitrooxy' prefix on a chain. The acyl
    # carbon bears carbon or hydrogen only (a carboxylic or formic acid partner);
    # a carbamic or carbonic partner needs its own acid name and keeps the
    # substitutive read.
    "nitric_anhydride":
        "[CX3;$([CX3]([#6])(=O)O),$([CH1](=O)O)](=O)[OX2][NX3+](=[OX1])[OX1-]",
    # the same with nitrous acid HO-N=O, R-CO-O-N=O ('acetic nitrous anhydride';
    # "... and inorganic acids are named as anhydrides"; an
    # '-ous' inorganic acid as in 'benzoic phosphinous anhydride (PIN)')
    "nitrous_anhydride":
        "[CX3;$([CX3]([#6])(=O)O),$([CH1](=O)O)](=O)[OX2][NX2]=[OX1]",
    # R-SO2-S-C(=S)-R' ('benzenecarbothioic ethanesulfonic thioanhydride (PIN)')
    "sulfonyl_acyl_chalcogenoanhydride":
        "[$([SX4]([#6])(=O)=O),$([SX3]([#6])=O)][SX2,SeX2,TeX2][CX3;$([CX3][#6]),$([CH1])]=[O,S,Se]",
    # R2E-O-O-ER2 of monobasic noncarbon acids ('dimethylborinic peroxyanhydride (PIN)')
    "noncarbon_peroxy_anhydride": "[P,As,Sb,B;!R]([#6])[OX2][OX2][P,As,Sb,B;!R][#6]",
    # an acyl-O-halogen: the anhydride of a hypohalous acid ('benzoic hypoiodous anhydride (PIN)')
    "hypohalous_anhydride": "[CX3;$([CX3]([#6])(=O)O),$([CH1](=O)O)](=O)[OX2][F,Cl,Br,I;X1]",
    # D: thio/seleno-ACYL anhydrides
    # R-C(=X1)-Y-C(=X2)-R' where an acyl chalcogen X1/X2 is S or Se (a
    # '...thioic'/'...selenoic' acid component, the Blue Book), with an
    # O bridge ('propanethioic anhydride') or an S/Se/Te bridge
    # ('ethanethioic propanethioic thioanhydride'). The existing bridge SMARTS
    # all require [CX3](=O) acyls, so the C(=S)/C(=Se) case is missed entirely
    # (a trace: principal_group=None, name_anhydride never reached). These broad
    # SMARTS also match the (=O,=O) acyls already covered above, so the fold
    # below DEDUPS them by atom-set against the existing 'anhydride' matches --
    # only the genuinely-new thio/seleno-acyl motifs are added. Named by
    # rules.anhydrides._name_thioacyl_anhydride (component acid affix from the
    # acyl chalcogen; class word from the bridge chalcogen).
    "thioacyl_oxo_anhydride":
        "[CX3](=[OX1,SX1,SeX1])[OX2][CX3](=[OX1,SX1,SeX1])",
    "thioacyl_chalcogen_anhydride":
        "[CX3](=[OX1,SX1,SeX1])[SX2,SeX2,TeX2][CX3](=[OX1,SX1,SeX1])",
}
# D: the two broad thio/seleno-acyl SMARTS overlap the base O-bridge and
# chalcogen-bridge matches, so their fold is DEDUPED by atom-set (below).
_BROAD_ACYL_ANHYDRIDE = {"thioacyl_oxo_anhydride", "thioacyl_chalcogen_anhydride"}
#: the bridges folded into the 'anhydride' class only when no group senior to the anhydrides is present: beside one,
#: the substitutive read of the molecule stands ('4-(acetyldisulfanyl)-4-oxobutanoic acid')
SUBSTITUTIVE_ANHYDRIDE_BRIDGES = frozenset({
    "chalcogen_anhydride", "thioacyl_chalcogen_anhydride", "nitric_anhydride", "nitrous_anhydride",
    "chalcogen_peroxy_anhydride", "hypohalous_anhydride", "noncarbon_peroxy_anhydride",
    "sulfonyl_acyl_chalcogenoanhydride"})
_COMPILED_ANHYDRIDE_BRIDGE = {}
for _bk, _bsmarts in _ANHYDRIDE_BRIDGE_SMARTS.items():
    _bpat = Chem.MolFromSmarts(_bsmarts)
    if _bpat is not None:
        _COMPILED_ANHYDRIDE_BRIDGE[_bk] = _bpat


def _add_resonance_twin_matches(mol, results: Dict[str, List[Tuple[int, ...]]]) -> None:
    """ADD the resonance-shifted twins of ``azido``/``diazo`` that the fixed
    single-bond-order SMARTS above cannot see (a phase a trace,
    `internal notes` Q1/Q2/Q3). Purely
    additive: the existing SMARTS matches are kept untouched, and a chain the
    SMARTS already found is skipped here (atom-set dedup), so canonical-
    drawing detection -- and its downstream naming -- is byte-identical.

    Match-tuple SHAPE mirrors each SMARTS exactly, so every existing consumer
    (attach-point discovery, consumed-atom accounting) needs no changes:
      * ``azido``: 3 N atoms, attach-adjacent first (the SMARTS never
        includes the external attach atom).
      * ``diazo``: attach atom + 2 N atoms (the SMARTS's ``[#6]=...`` DOES
        include the attach carbon).

    Diazonium is intentionally not added here -- see
    ``perception.ions._resonance_twin_internal_atoms`` for why.
    """
    from ..data.resonance_templates import find_resonance_chains
    already = {
        'azido': {frozenset(m) for m in results.get('azido', ())},
        'diazo': {frozenset(m) for m in results.get('diazo', ())},
    }
    for cls, chain in find_resonance_chains(mol):
        if cls == 'azido':
            match: Tuple[int, ...] = tuple(chain[1:])
        elif cls == 'diazo':
            match = tuple(chain)
        else:
            continue
        key = frozenset(match)
        if key in already[cls]:
            continue
        results[cls].append(match)
        already[cls].add(key)


def scope_n_substituted_imidic_acids(mol, results):
    """``results`` with the ``n_substituted_imidic_acid`` matches kept only where the group is built
    (``rules.n_substituted_acids``, imported late: the rules read this module)."""
    if not results.get("n_substituted_imidic_acid"):
        return results
    from ..rules.n_substituted_acids import scope_n_substituted_imidic_acids as _scope
    return _scope(mol, results)


def _detect_functional_groups_impl(mol) -> Dict[str, List[Tuple[int, ...]]]:
    """
    Detect all functional groups in a molecule.

    Args:
        mol: RDKit Mol object

    Returns:
        Dictionary mapping functional group names to lists of atom index tuples.
        Each tuple contains the indices of atoms in one instance of that group.

    Example:
        >>> mol = Chem.MolFromSmiles("CC(=O)O")  # acetic acid
        >>> groups = detect_functional_groups(mol)
        >>> "carboxylic_acid" in groups
        True
        >>> len(groups["carboxylic_acid"])
        1
    """
    results = defaultdict(list)

    have = _mol_elements(mol) if _FG_MODE != "off" else None
    for fg_name, pattern in _COMPILED_FG_SMARTS.items():
        if have is not None and not _REQUIRED_ELEMENTS[fg_name] <= have:
            if _FG_MODE == "verify" and mol.GetSubstructMatches(pattern, uniquify=True):
                raise FGFilterMismatchError(fg_name)
            continue
        matches = mol.GetSubstructMatches(pattern, uniquify=True)
        for match in matches:
            results[fg_name].append(match)

    _add_resonance_twin_matches(mol, results)

    # A ring-internal C=N-N is the backbone of an azoline/azole ring (e.g.
    # 4,5-dihydro-1H-pyrazole), NOT a hydrazone principal group (a hydrazone is
    # the acyclic R2C=N-NH2). Drop hydrazone matches whose C=N AND N-N bonds are
    # BOTH ring bonds, so the ring namer (not the hydrazone PCG path) handles
    # them. Acyclic hydrazones keep their match; aromatic azoles never match the
    # explicit-'=' SMARTS. (ring features vs hydrazone PCG.)
    if results.get("hydrazone"):
        kept = []
        for match in results["hydrazone"]:
            c_idx, n1_idx, n2_idx = match[0], match[1], match[2]
            b_cn = mol.GetBondBetweenAtoms(c_idx, n1_idx)
            b_nn = mol.GetBondBetweenAtoms(n1_idx, n2_idx)
            ring_internal = (b_cn is not None and b_cn.IsInRing()
                             and b_nn is not None and b_nn.IsInRing())
            if not ring_internal:
                kept.append(match)
        if kept:
            results["hydrazone"] = kept
        else:
            del results["hydrazone"]

    # W3-P06: fold anhydride bridge-variant matches into the
    # 'anhydride' bucket so principal_group -> 'anhydride' (name_anhydride
    # re-detects the bridge type). Run BEFORE the collision resolver so the
    # ('anhydride', [...]) suppression rule clears the sub-component reads
    # (thioester/peroxide/ketone) on the folded atoms.
    #
    # a chalcogen-bridge anhydride (-CO-S/Se/Te-CO-) that
    # is SUBORDINATE to a senior principal characteristic group (e.g. a free
    # carboxylic acid — ranked above 'anhydride' in SENIORITY_ORDER) is NOT a
    # 'carboxylic anhydride': the senior acid owns the suffix and the linkage is
    # expressed substitutively (in-chain acyl C -> oxo, acyl-S -> acylsulfanyl,
    #). So SKIP the chalcogen-anhydride fold when a senior-to-anhydride
    # group is present; the underlying thio/seleno/telluro-ester base FG then
    # survives the (atom-scoped) collision resolver and the existing thioester
    # group-split emits e.g. '9-(acetylsulfanyl)-9-oxononanoic acid'. Genuine
    # anhydrides (no senior co-group) fold exactly as before -> byte-identical.
    # Scoped to the chalcogen bridge (its substitutive ester read + oxo/acyl-
    # sulfanyl split are already built); the O/peroxy/cyanic bridges keep folding
    # unconditionally (their subordinate substitutive path is not wired -> they
    # stay fail-closed, never wrong).
    from orthonym.rules.seniority import SENIORITY_ORDER as _SEN_ORDER
    _anh_rank = _SEN_ORDER.index("anhydride")
    _senior_to_anh_present = any(
        fg in _SEN_ORDER and _SEN_ORDER.index(fg) < _anh_rank for fg in results
    )
    # D: the S/Se/Te-bridge THIOACYL variant joins the subordinate skip
    # (like chalcogen_anhydride, its substitutive read is owned by a senior
    # co-group when one is present). The O-bridge thioacyl variant folds
    # unconditionally, matching the base O-bridge (fail-closed, never wrong).
    # The nitric mixed anhydride joins it too: under a senior group its
    # substitutive read ('3-(nitrooxy)-3-oxopropanoic acid') is the one built.
    _SUBSTITUTIVE_BRIDGE = SUBSTITUTIVE_ANHYDRIDE_BRIDGES
    # D: dedup the BROAD acyl folds by atom-set against everything already
    # in the 'anhydride' bucket (base O-bridge FG + the earlier bridge keys), so
    # a (=O,=O) match is not double-added -- only the new thio/seleno-acyl motifs.
    _seen_anh = {frozenset(m) for m in results["anhydride"]}
    for _bk, _bpat in _COMPILED_ANHYDRIDE_BRIDGE.items():
        if _bk in _SUBSTITUTIVE_BRIDGE and _senior_to_anh_present:
            continue  # subordinate chalcogen-anhydride -> keep substitutive read
        _dedup = _bk in _BROAD_ACYL_ANHYDRIDE
        for _bm in mol.GetSubstructMatches(_bpat, uniquify=True):
            _fs = frozenset(_bm)
            if _dedup and _fs in _seen_anh:
                continue
            results["anhydride"].append(_bm)
            _seen_anh.add(_fs)

    # v52 P3T5: a 4-membered ring where the two ring carbonyls are
    # bridged BOTH by the anhydride's O (this match, atoms C1-O-C2-...) AND,
    # independently, by a ring N (the base 'imide' SMARTS C1-N-C2) is a
    # cyclic-imide/anhydride TOPOLOGICAL COINCIDENCE, not a real diacid
    # anhydride: there is no carbon chain on either side of the O bridge (both
    # ring bonds off each carbonyl carbon terminate directly at a heteroatom),
    # so decomposing it as '{diacid} anhydride' silently drops the ring N (a
    # wrong-molecule emission -- measured: 'ethanedioic anhydride' for
    # O=C1NC(=O)O1, which actually round-trips to a different structure). The
    # Blue Book lists this exact shape, 1,3-oxazetidine-2,4-dione, as an IMIDE
    # example directly beside pyrrolidine-2,5-dione and 1H-pyrrole-2,5-dione
    # (the Blue Book) -- not as an anhydride. Drop the anhydride match
    # whenever a base 'imide' match (5-tuple C1,O,N,C2,O) shares its
    # carbonyl-carbon pair with it; imide then wins seniority unopposed. A
    # genuine cyclic anhydride (malonic/succinic/glutaric/...) has its second
    # ring bridge made of CARBON, so 'imide' never matches it and this is a
    # no-op there (verified: oxetane-2,4-dione, oxolane-2,5-dione unaffected).
    if results.get("imide") and results.get("anhydride"):
        _imide_carbon_pairs = {
            frozenset((m[0], m[3])) for m in results["imide"] if len(m) == 5
        }
        _kept_anh = [
            m for m in results["anhydride"]
            if not (len(m) == 5 and frozenset((m[0], m[3])) in _imide_carbon_pairs)
        ]
        if _kept_anh:
            results["anhydride"] = _kept_anh
        else:
            del results["anhydride"]

    # Post-processing: remove generic FG matches that overlap with more-specific FGs (N-imidic acid: scoped)
    results = _resolve_fg_collisions(scope_n_substituted_imidic_acids(mol, results))

    # (+): a ring-carbon exocyclic =O on a MANCUDE ring
    # (residual unsaturation) is a heterone — the senior principal-characteristic
    # group ("Ketones, pseudoketones and heterones ... are senior to
    # ... amines, and imines in the seniority order of classes"). The ketone
    # SMARTS "[#6][CX3](=O)[#6]" needs two C neighbours, so a ring c=O adjacent to
    # a ring heteroatom (pyridinone/pyrimidinone/quinolinone/...) is missed and the
    # amine wrongly wins the principal-group slot. Register it here (AFTER the
    # collision resolver, so the resolver never strips it) so get_principal_group
    # ranks it (ketone > amine, seniority.py) and the mancude-oxo namer
    # partial_saturation.name_cyclic_oxo_compound fires with the retained ring name
    # + parenthetical added-H. SCOPED to residual-unsaturation rings so fully
    # saturated lactams/lactones/ketones (piperidin-2-one, oxolan-2-one,
    # barbituric acid) are untouched — they route to their existing saturated
    # handlers.
    _ri = mol.GetRingInfo()
    _ring_atoms = set(a for r in _ri.AtomRings() for a in r)
    if _ring_atoms:
        # The chalcogen analogues of the heterone rank after it (ketones,
        # pseudoketones and heterones "in the order O, S, Se, Te") and are senior to
        # amines in the same way: a ring c=S beside a ring heteroatom is a thione
        # (pyrimidine-2(1H)-thione), not a 'sulfanylidene' prefix on an amine parent.
        # Each analogue is registered only when the ring carries no senior heterone
        # (the oxo registered first stays the principal group and the c=S remains a
        # 'sulfanylidene' prefix, rhodanine-like) and only for a carbon no other
        # functional group already reads (a thioamide / thiourea carbon is theirs).
        _HETERONE_CLASSES = (('O', 'ketone'), ('S', 'thioketone'),
                             ('Se', 'selenoketone'), ('Te', 'telluroketone'))
        _CHALCOGEN_SYMBOLS = {_s for _s, _c in _HETERONE_CLASSES}
        _read_atoms = {_i for _ms in results.values() for _m in _ms for _i in _m}
        _per_class = {}
        _carbonyl_cs = set()
        for _a in _ring_atoms:
            _at = mol.GetAtomWithIdx(_a)
            if _at.GetSymbol() != 'C':
                continue
            for _b in _at.GetBonds():
                _o = _b.GetOtherAtom(_at)
                if (_o.GetIdx() not in _ring_atoms
                        and _o.GetSymbol() in _CHALCOGEN_SYMBOLS
                        and _b.GetBondTypeAsDouble() == 2.0
                        and _o.GetDegree() == 1):
                    # tuple (carbonylC, carbonylC, X): index [1] is the principal
                    # atom per PG_ATTACHMENT_INDICES['ketone'] == [1] (seniority.py:32).
                    # carbonylC is used at both [0] and [1] to avoid the flanking-atom
                    # locant misread (a heterone C is flanked by ring N, not C).
                    _per_class.setdefault(_o.GetSymbol(), []).append(
                        (_a, _a, _o.GetIdx()))
                    _carbonyl_cs.add(_a)
        if _per_class:
            # residual-unsaturation gate (mirrors name_cyclic_oxo_compound scope):
            # aromatic ring, or a ring-internal C=C not part of a carbonyl.
            _res = any(mol.GetAtomWithIdx(i).GetIsAromatic() for i in _ring_atoms)
            if not _res:
                for _b in bonds_of(mol):
                    _i, _j = _b.GetBeginAtomIdx(), _b.GetEndAtomIdx()
                    if (_b.GetBondTypeAsDouble() == 2.0
                            and _i in _ring_atoms and _j in _ring_atoms
                            and _i not in _carbonyl_cs and _j not in _carbonyl_cs):
                        _res = True
                        break
            _per_class, _res = _saturated_ring_chalcogen_carbonyls(mol, _per_class, _ring_atoms, _res)
            # Only supply the heterone when no genuine 2-carbon ketone is read (never clobber an acyclic ketone read).
            if _res:
                for _sym, _cls in _HETERONE_CLASSES:
                    _het_matches = _per_class.get(_sym)
                    if not _het_matches:
                        continue
                    if _sym == 'O':
                        # Ketones, pseudoketones and heterones are ONE class (
                        # the Blue Book, 'There is no seniority order difference
                        # between ketones and pseudoketones'): the class holds the SMARTS
                        # ketones AND the ring heterones, each carbonyl carbon once. A
                        # heterone was registered only when no SMARTS ketone existed, so
                        # beside a chain ketone the ring C=O was dropped, the parent
                        # selection counted one ketone (on the chain) and none on the ring,
                        # and the chain won over a ring that carries ring C=O (
                        # 'a ring is always selected as the parent hydride').
                        if _cls not in results:
                            results[_cls] = _het_matches
                        else:
                            _read_ketone_cs = {_m[1] for _m in results[_cls]}
                            results[_cls] = list(results[_cls]) + [
                                _m for _m in _het_matches
                                if _m[1] not in _read_ketone_cs]
                        continue
                    # a chalcogen analogue only where no ketone is read at all, one
                    # class at a time (S before Se before Te), on carbons no other
                    # functional group reads
                    if 'ketone' in results or any(
                            _c in results for _s, _c in _HETERONE_CLASSES[1:]):
                        continue
                    _het_matches = [_m for _m in _het_matches
                                    if _m[0] not in _read_atoms]
                    if _het_matches:
                        results[_cls] = _het_matches

    _reclassify_classes(mol, results)

    return dict(as_pseudoketones(mol, results))     # an acyl group on a ring nitrogen is a pseudoketone


def _reclassify_classes(mol, results) -> None:
    """The ring heterols and the hydroxamic acids beside amides, moved to the classes that name them."""
    _reclassify_ring_heterols(mol, results)
    _hydroxamic_acids_beside_amides(mol, results)


#: classes ranks below a carboxamide (class 11 "in the order of the corresponding acids", the Blue Book:
#: carbothioic and sulfonic acids after carboxylic; class 12 hydrazides) that the perception order puts above the
#: hydroxamic acid; beside one of them the N-hydroxy amide is the principal group ('N-hydroxy-3-sulfamoylpropanamide')
_BELOW_CARBOXAMIDE = ("thioamide", "selenoamide", "telluroamide", "primary_sulfonamide", "secondary_sulfonamide",
                      "tertiary_sulfonamide", "sulfonimidamide", "selenonimidamide", "primary_sulfinamide",
                      "secondary_sulfinamide", "tertiary_sulfinamide", "sulfinimidamide", "seleninimidamide",
                      "sulfonohydrazide", "sulfinohydrazonohydrazide", "hydrazidine", "hydrazide", "thiohydrazide")


def _hydroxamic_acids_beside_amides(mol, results) -> None:
    """``## ...`` (the Blue Book): "Hydroxamic acids have the generic structure R-CO-NH-OH
    and are named as *N*-hydroxy amides". Beside another amide the hydroxamic acid is one more amide group of the
    principal class (the parent with the most principal groups: 'N1-hydroxy-N4-methylbutanediamide'), and so
    is a second hydroxamic acid ('N1,N4-dihydroxybutanediamide'); its
    match (C, =O, N, O on N) has the shape of a ``secondary_amide`` match (C, =O, N, the N substituent). Alone it keeps
    its own class and handler ('N-hydroxyacetamide (PIN)'), and so does one that shares no carbon parent with
    another amide group: behind an amide nitrogen it stands in that amide's N-substituent, whose prefix names it
    ('N-[7-(hydroxyamino)-7-oxoheptyl]pyrimidine-5-carboxamide'). Mutates ``results`` in place."""
    hydroxamic = results.get("hydroxamic_acid") or []
    amides = [m for k in ("primary_amide", "secondary_amide", "tertiary_amide") for m in (results.get(k) or [])]
    acyl = {m[0] for m in hydroxamic} | {m[0] for m in amides}
    joined = [m for m in hydroxamic if (_carbon_reach(mol, m[0]) & acyl) - {m[0]}
              or any(results.get(k) for k in _BELOW_CARBOXAMIDE)]
    if joined:
        results["secondary_amide"] = sorted(set(results.get("secondary_amide") or []) | set(joined))
        results["hydroxamic_acid"] = [m for m in hydroxamic if m not in joined]


def _carbon_reach(mol, start: int) -> Set[int]:
    """The carbons joined to the carbon ``start`` through carbons only."""
    seen, stack = {start}, [start]
    while stack:
        for nb in mol.GetAtomWithIdx(stack.pop()).GetNeighbors():
            if nb.GetAtomicNum() == 6 and nb.GetIdx() not in seen:
                seen.add(nb.GetIdx())
                stack.append(nb.GetIdx())
    return seen


def _reclassify_ring_heterols(mol, results) -> None:
    """(Heterols) / (Hydroperoxides): an -OH or -OOH attached to a
    RING heteroatom is a suffix-eligible hydroxy/hydroperoxy compound
    (``piperidin-1-ol``, ``pyrrolidine-1-peroxol``, ``3,4,5,6-tetrahydro-1λ4,2-thiazin-
    1-ol``), NOT the non-suffix ``hydroxylamine`` / ``sulfinimidic_acid`` functional
    parent -- those structurally cannot exist once the heteroatom is a ring atom (its
    other valences are ring bonds, so there is no open functional-parent linkage). Move
    such matches to the generic ``alcohol`` / ``hydroperoxide`` classes so the ordinary
    ``-ol``/``-peroxol`` suffix machinery and the demotion cascade handle them
    (demoting to a ``hydroxy``/``hydroperoxy`` prefix when a senior group is present,
    e.g. ``1-hydroxypiperidine-3-carbonitrile``). Mutates ``results`` in place.
    """
    def _in_ring(idx):
        return mol.GetAtomWithIdx(idx).IsInRing()

    # (a) hydroxylamine [OX2H1][NX3...][#6] where the N is a RING atom -> heterol -ol.
    #     alcohol tuple is (O, bearer); attachment index 1 = the ring N (PG_ATTACHMENT
    #     ['alcohol'] == [1]).
    if 'hydroxylamine' in results:
        keep, moved = [], []
        for m in results['hydroxylamine']:
            o_idx, n_idx = m[0], m[1]
            if _in_ring(n_idx) and not _in_ring(o_idx):
                moved.append((o_idx, n_idx))
            else:
                keep.append(m)
        if moved:
            results.setdefault('alcohol', []).extend(moved)
            if keep:
                results['hydroxylamine'] = keep
            else:
                del results['hydroxylamine']

    # (b) sulfinimidic_acid [SX3](=[NX2])[OX2H1] where S and N are BOTH ring atoms
    #     (intra-ring S=N) -> the -OH on the ring S is a heterol -ol. Match is
    #     (S, N, O); build the alcohol tuple (O, S).
    if 'sulfinimidic_acid' in results:
        keep, moved = [], []
        for m in results['sulfinimidic_acid']:
            s_idx, n_idx, o_idx = m[0], m[1], m[2]
            if _in_ring(s_idx) and _in_ring(n_idx) and not _in_ring(o_idx):
                moved.append((o_idx, s_idx))
            else:
                keep.append(m)
        if moved:
            results.setdefault('alcohol', []).extend(moved)
            if keep:
                results['sulfinimidic_acid'] = keep
            else:
                del results['sulfinimidic_acid']

    # (c) -OOH on a ring heteroatom (no carbon-only SMARTS covers it) -> hydroperoxide
    #     -peroxol. Detect structurally: a terminal O(H)-O- whose inner O is bonded to
    #     a ring N/S/... heteroatom. hydroperoxide tuple is (O_outer, O_inner, bearer).
    for atom in atoms_of(mol):
        if atom.GetSymbol() != 'O' or atom.GetTotalNumHs() != 1 or atom.IsInRing():
            continue
        nbrs = [nb for nb in atom.GetNeighbors()]
        if len(nbrs) != 1:
            continue
        inner = nbrs[0]
        if inner.GetSymbol() != 'O' or inner.IsInRing():
            continue
        bearers = [nb for nb in inner.GetNeighbors() if nb.GetIdx() != atom.GetIdx()]
        if len(bearers) != 1:
            continue
        bearer = bearers[0]
        if bearer.GetSymbol() in ('C', 'H') or not bearer.IsInRing():
            continue  # carbon bearer is the ordinary hydroperoxide SMARTS' job
        tup = (atom.GetIdx(), inner.GetIdx(), bearer.GetIdx())
        results.setdefault('hydroperoxide', [])
        if tup not in results['hydroperoxide']:
            results['hydroperoxide'].append(tup)


# Per-molecule memoization (perf, 2026-08-28). `detect_functional_groups` was
# measured at ~37 calls PER MOLECULE (decomposition + retry/recovery cascades each
# re-perceive), the #1 self-time hot spot on the best-effort path. The result is a
# pure function of the molecule (SMARTS matches + ring reads, no context flags), so
# it is safe to compute once per mol object and reuse. Keyed by the RDKit Mol via a
# WeakKeyDictionary (mols are weakref-able), so the entry is freed when the mol is;
# distinct Mol objects for the same structure simply miss (correctness preserved).
# A fresh shallow copy is returned each call so a caller mutating its dict/lists can
# never corrupt the cached value (the tuples inside are immutable).
_FG_CACHE: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


def _ring_chalcogen_carbonyl(mol, carbon: int, ring_atoms) -> bool:
    """The ring carbon ``carbon`` is single-bonded to a ring S, Se or Te atom."""
    return any(_b.GetBondTypeAsDouble() == 1.0 and _b.GetOtherAtom(mol.GetAtomWithIdx(carbon)).GetSymbol() in ('S', 'Se', 'Te')
               and _b.GetOtherAtomIdx(carbon) in ring_atoms for _b in mol.GetAtomWithIdx(carbon).GetBonds())


def _saturated_ring_chalcogen_carbonyls(mol, per_class, ring_atoms, residual):
    """The ring heterones to register, and whether to register them. A ring with residual unsaturation registers all; a
    saturated ring keeps its own handlers (lactams, lactones) except for a ring C=O bonded to a ring S, Se or Te atom, a
    thiolactone-type pseudoketone that no other group reads now that a ring C(=O)-S is no thioester (the Blue Book)."""
    if residual:
        return per_class, True
    kept = {_k: [_m for _m in _v if _ring_chalcogen_carbonyl(mol, _m[0], ring_atoms)] for _k, _v in per_class.items()}
    kept = {_k: _v for _k, _v in kept.items() if _v}
    return kept, bool(kept)


def detect_functional_groups(mol) -> Dict[str, List[Tuple[int, ...]]]:
    """
    Detect all functional groups in a molecule (memoized per mol object).

    Returns a dictionary mapping functional group names to lists of atom index
    tuples. Each tuple contains the indices of atoms in one instance of that group.

    Example:
        >>> mol = Chem.MolFromSmiles("CC(=O)O")  # acetic acid
        >>> groups = detect_functional_groups(mol)
        >>> "carboxylic_acid" in groups
        True
        >>> len(groups["carboxylic_acid"])
        1
    """
    from ..assembly.two_readings import relaxed_active
    if relaxed_active():                      # the relaxed reading (assembly.two_readings) never shares this cache
        return {k: list(v) for k, v in _detect_by_structure(mol).items()}
    cached = _FG_CACHE.get(mol)
    if cached is None:
        cached = _detect_by_structure(mol)
        try:
            _FG_CACHE[mol] = cached
        except TypeError:                     # mol not weakref-able (defensive) — skip cache
            return cached
    return {k: list(v) for k, v in cached.items()}


def _detect_by_structure(mol):
    """Lever K (2026-09-12): a second cache level keyed by the fragment's canonical SMILES plus
    RDKit's atom output order and each atom's neighbour order, i.e. by the IDENTICAL indexed
    graph (the same argument the fused_core memo uses). Fragment mols are new objects on every cut, so the weak-key level
    above misses; two objects with the same indexed graph get the same index tuples. Scope =
    one naming call (assembly.memo). RWMol is never cached. FGFILTER verify mode recomputes and
    compares on a hit."""
    if _FG_MODE == "off" or isinstance(mol, Chem.RWMol):
        return _detect_functional_groups_impl(mol)
    try:
        from ..assembly.memo import pure_cache_or_compute, _cache_var
        if _cache_var.get() is None:
            return _detect_functional_groups_impl(mol)
        smi = Chem.MolToSmiles(mol)
        order = mol.GetProp("_smilesAtomOutputOrder") if mol.HasProp("_smilesAtomOutputOrder") else None
        if order is None:
            return _detect_functional_groups_impl(mol)
        # The order of each atom's neighbours too: the matcher walks them in that order, so two molecules with one
        # canonical SMILES and one atom order but bonds added in another order list a match's atoms in another order
        # ('secondary_alcohol' (13, 12, 11, 2) and (13, 12, 2, 11)); the value of this process-wide entry then
        # depended on which molecule of the run reached it first.
        from ..assembly.two_readings import relaxed_active
        # the reading of an imidic acid's N-substituent (assembly.two_readings) is part of the key
        key = (smi, order, tuple(tuple(n.GetIdx() for n in a.GetNeighbors()) for a in mol.GetAtoms()), relaxed_active())
    except Exception:
        return _detect_functional_groups_impl(mol)
    # Perf lever A8: the key is the canonical SMILES + atom output order, so the value is
    # a pure function of the structure and survives the naming scope. The dict is copied on
    # every return because callers may mutate the per-class match lists.
    result = pure_cache_or_compute("fg_detect", key, lambda: _detect_functional_groups_impl(mol))
    result = {k: list(v) for k, v in result.items()}
    if _FG_MODE == "verify":
        fresh = _detect_functional_groups_impl(mol)
        if dict(fresh) != dict(result):
            raise FGFilterMismatchError(("fg_detect cache", key[0]))
    return result


def detect_features(mol) -> Dict[str, List[Tuple[int, ...]]]:
    """functional-group perception fix (a phase) — the single shared feature-perception entry point.

    The ONE place every route (neutral and charged) reads functional-group classes
    from, so a mis-route can never produce a DIFFERENT feature set (audit Dim-02
    #1: "two parallel detectors with disjoint coverage"). Today it is a thin wrapper
    over ``detect_functional_groups`` (which now includes the charged + missing-class
    SMARTS); the orthogonal charge-SITE scan (``ions.get_ion_sites``) stays separate
    — it answers "where are the charges", not "what FG classes are present". Keeping
    a single accessor lets future consolidation route through one function.
    """
    return detect_functional_groups(mol)


# functional-group perception fix/ (a phase): prefix-only characteristic groups whose heteroatoms
# (N/O) are NOT skeletal/parent-chain atoms (/ /). They must never be
# walked into an aza/oxa chain (e.g. azidomethane CN=[N+]=[N-] -> wrong '2,3-diazabutane').
_CHAIN_EXCLUDED_FG = frozenset({
    "azido", "diazo", "nitroso", "nitrite", "nitro",
    "n_oxide_aromatic", "n_oxide_aliphatic", "n_oxide_imine",
    # W3-P11: nitrooxy -O-NO2 is a prefix-only characteristic
    # group; its O/N heteroatoms must never be walked into an oxa/aza skeletal
    # chain (parallel to nitro/nitrite). Only the carbon attachment is preserved.
    "nitrooxy",
})


def get_chain_excluded_atoms(mol) -> Set[int]:
    """Return the N/O atom indices of every prefix-only characteristic group
    (``_CHAIN_EXCLUDED_FG``) present in *mol*.

    These graph indices, derived from perception's OWN ``detect_functional_groups``
    matches (NOT a per-FG SMARTS blocklist — internal notes), are the atoms that must
    be excluded from skeletal/parent-chain finding. Only the heteroatoms (N=7, O=8)
    of each match are returned, so the carbon attachment point is preserved (the
    chain can still terminate there).
    """
    results = detect_functional_groups(mol)
    excluded: Set[int] = set()
    for fg_name in _CHAIN_EXCLUDED_FG:
        for match in results.get(fg_name, []):
            for idx in match:
                if mol.GetAtomWithIdx(idx).GetAtomicNum() in (7, 8):
                    excluded.add(idx)
    return excluded


# For a collision fg_specific whose SMARTS captures a trailing ANCHOR atom that is
# not part of the characteristic group, restrict the suppression atom set to the real
# group atoms. hydroxylamine SMARTS is [OX2H1][NX3...][#6] -> only O(0),N(1) belong to
# the group; the [#6] anchor(2) must not suppress an unrelated FG on that carbon.
_SUPPRESS_ATOM_SLICE = {
    'hydroxylamine': slice(0, 2),
    'secondary_alcohol': slice(0, 2),
    'tertiary_alcohol': slice(0, 2),
}


# (the Blue Book): the chalcogen analogues of the imidic and hydrazonic acids own their
# geminal C(=NH)(XH) / C(=N-NH2)(XH) unit; the -XH matches thiol / selenol / tellurol and the =N- the imine /
# hydrazone patterns. A hydroximic acid whose acid chalcogen is S, Se or Te owns its -XH the same way.
# (the Blue Book): the cyanide of a sulfinic, selenonic, seleninic, telluronic or tellurinic
# acid owns its whole E(=O)x-C#N unit, so the nitrile read on the -C#N and the sulfoxide / selenone / selenoxide /
# tellurone / telluroxide read on the E are suppressed (the sibling of the 'sulfonyl_cyanide' row, whose sulfone
# read is suppressed in _resolve_fg_collisions). Atom-scoped: a separate nitrile or sulfoxide elsewhere is untouched.
_OXOACID_CYANIDE_COLLISIONS = [
    ('sulfinyl_cyanide', ['nitrile', 'sulfoxide']),
    ('seleninyl_cyanide', ['nitrile', 'selenoxide']),
    ('selenonyl_cyanide', ['nitrile', 'selenone']),
    ('tellurinyl_cyanide', ['nitrile', 'telluroxide']),
    ('telluronyl_cyanide', ['nitrile', 'tellurone']),
]

_CHALCOGEN_IMIDIC_COLLISIONS = [
    ('imidothioic_acid', ['imine', 'thiol']),
    ('imidoselenoic_acid', ['imine', 'selenol']),
    ('imidotelluroic_acid', ['imine', 'tellurol']),
    ('hydrazonothioic_acid', ['hydrazone', 'imine', 'thiol']),
    ('hydrazonoselenoic_acid', ['hydrazone', 'imine', 'selenol']),
    ('hydrazonotelluroic_acid', ['hydrazone', 'imine', 'tellurol']),
    ('hydroximic_acid', ['thiol', 'selenol', 'tellurol']),
    # the C=N-R of an N-substituted imidic acid matches the imine SMARTS and its -XH the alcohol,
    # enol, thiol ... patterns; the group owns the whole geminal C(=N-R)(XH) unit (the carbon group on the N is not an
    # atom of the match and keeps its own groups)
    ('n_substituted_imidic_acid', ['imine', 'alcohol', 'primary_alcohol', 'secondary_alcohol', 'tertiary_alcohol',
                                   'enol', 'thiol', 'selenol', 'tellurol']),
]


def _resolve_fg_collisions(results):
    """Remove generic FG matches that overlap with more-specific FGs.

    Collision rules:
    - urea atoms should NOT also be detected as primary_amide/secondary_amide/tertiary_amide
    - guanidine atoms should NOT also be detected as imine
    - carbamate atoms should NOT also be detected as ester or amide (primary/secondary/tertiary)
    - isocyanate/isothiocyanate atoms should NOT also be detected as nitrile or primary_amide
    """
    for fg_specific, fg_generic_list in [
        ('urea', ['primary_amide', 'secondary_amide', 'tertiary_amide']),
        # Wave-2 completion: thiourea N-C(=S)-N owns its whole
        # unit — suppress the terminal-N amine perception and any thioamide/
        # thioketone match on its atoms (thiourea is the more specific FG).
        ('thiourea', ['thioamide', 'thioketone',
                      'primary_amine', 'secondary_amine', 'tertiary_amine']),
        ('guanidine', ['imine']),
        # cyanamide N-C#N owns its whole unit — suppress the
        # nitrile and amine reads on its atoms so principal_group -> None and the
        # cyanamide handler names it. Atom-scoped: a separate nitrile/amine
        # elsewhere is untouched.
        ('cyanamide', ['nitrile', 'primary_amine', 'secondary_amine',
                       'tertiary_amine']),
        ('carbamate', ['ester', 'primary_amide', 'secondary_amide', 'tertiary_amide']),
        ('isocyanate', ['nitrile', 'primary_amide']),
        ('isothiocyanate', ['nitrile', 'primary_amide']),
        # Wave2 T6c: acyl pseudohalides own their whole
        # C(=O)-pseudohalogen unit — atom-overlap-scoped, so a separate
        # azide/nitrile/ketone elsewhere in the molecule is untouched.
        # a phase: imidoyl / carbothioyl / carboselenoyl halides are
        # named by their handler ONLY when they are the principal group (a bare
        # cycloalkane/chain acyl halide). We deliberately DO NOT suppress the broad
        # imine (=NH) / thioketone / selenoketone / halo reads on the acyl C=X:
        # when a SENIOR group (e.g. a carboxylic acid) is the parent, the acyl-halide
        # FG is non-principal and has no substitutive prefix form, so the substituent
        # layer must fall back to the atom-level 'chloro' + 'imino'/'sulfanylidene'
        # prefixes ('5-chloro-5-iminopentanoic acid') rather than drop the group and
        # abstain (essential-substituent citation; degrade, never silence).
        # In the principal case the handler builds the whole name and ignores these
        # co-present reads, so keeping them is harmless there.
        ('acyl_azide', ['azido', 'ketone', 'aldehyde', 'imine', 'azo']),
        ('acyl_cyanide', ['nitrile', 'ketone', 'aldehyde']),
        # -3: a sulfonyl cyanide R-SO2-C#N owns its whole
        # unit -- suppress the plain nitrile read on the -C#N and the sulfone read
        # on the S(=O)2 (S bears methyl + cyanide C) so the sulfonyl_cyanide
        # handler names it 'methanesulfonyl cyanide'. Atom-scoped.
        ('sulfonyl_cyanide', ['nitrile', 'sulfone']),
        *((g, [p, 'ketone', 'aldehyde', 'imine', 'nitrile', 'primary_amide', 'secondary_amide'])
          for g, p in (('acyl_isocyanate', 'isocyanate'), ('acyl_isothiocyanate', 'isothiocyanate'))),
        # Carbamic acid: N-C(=O)-OH must NOT also match carboxylic_acid or amide
        ('carbamic_acid', ['carboxylic_acid', 'primary_amide', 'secondary_amide', 'tertiary_amide']),
        # Thiocarboxylic acids: SH in C(=O)SH or C(=S)SH must NOT match thiol
        # C(=O)SH must NOT match thioester either (C(=O)S is substructure of both)
        ('thioic_S_acid', ['thiol', 'thioester']),
        # W3-P03-3: the C1 case H-C(=S)-SH / H-C(=S)-OH bears an H on
        # the thiocarbonyl C, so the broad thioaldehyde SMARTS [CX3H1](=S) also
        # matches it (exactly parallel to thioic_S_acid suppressing the broad
        # aldehyde below). The thio/dithio-acid FG owns that carbon -> suppress
        # thioaldehyde so C1 acids don't gain a spurious '1-thioxo' prefix
        # (e.g. methanethioic O-acid OC=S; the C2+ cases never matched thioaldehyde
        # because their carbon has no H).
        ('dithioic_acid', ['thiol', 'thioketone', 'thioaldehyde']),
        # C(=S)OH should not collide with carboxylic_acid (different SMARTS: =S vs =O)
        # but suppress thioketone/thioaldehyde matches on the C=S carbon
        ('thioic_O_acid', ['thioketone', 'thioaldehyde']),
        # a phase Tier FRN-A: chalcogen-acid suppressions
        # (mirror thioic_S_acid -> thiol+thioester at line 228 above; AUDIT-FRN)
        # Forward-reference note: selenoester/telluroester/tellurol added in
        # commits 163-02-03 (chalcogen-ketones) + 163-02-05 (chalcogen-esters);
        # unknown FG names are harmlessly no-op'd by the resolver loop below.
        ('selenoic_Se_acid', ['selenol', 'selenoester', 'thioester']),
        ('diselenoic_acid', ['selenol', 'selenoketone']),
        ('selenoic_O_acid', ['selenoketone', 'carboxylic_acid']),
        ('telluroic_Te_acid', ['tellurol', 'telluroester', 'thioester']),
        ('ditelluroic_acid', ['tellurol', 'telluroketone']),
        ('telluroic_O_acid', ['telluroketone', 'carboxylic_acid']),
        # a phase Tier FRN-B: chalcogen-amide suppressions (AUDIT-FRN + RESEARCH).
        # Single-permissive [NX3] match captures =[S,Se,Te]-N(H,R) at all 3 N-degrees;
        # downstream N-degree inspection happens at assembly time.
        # Task 3 (v52 P3): thioamide SMARTS now admits R=H (methanethioamide);
        # that H-substituted acyl C also matches the broad thioaldehyde SMARTS [CX3H1](=S),
        # so suppress thioaldehyde here -- mirrors 'primary_amide' -> 'aldehyde' at
        # on the oxygen side.
        ('thioamide', ['thioketone', 'thioaldehyde', 'primary_amine', 'secondary_amine', 'tertiary_amine']),
        ('selenoamide', ['selenoketone', 'primary_amine', 'secondary_amine', 'tertiary_amine']),
        ('telluroamide', ['telluroketone', 'primary_amine', 'secondary_amine', 'tertiary_amine']),
        # a phase Tier FRN-C: chalcogen-aldehyde/ketone suppressions (AUDIT-FRN + RESEARCH).
        # Defensive suppression mirrors existing thioaldehyde discipline; =O vs =Se/=Te should not
        # overlap structurally but the cascade preserves parallelism for downstream safety.
        ('selenoaldehyde', ['aldehyde', 'ketone']),
        ('telluroaldehyde', ['aldehyde', 'ketone']),
        ('selenoketone', ['selenoether', 'selenoester']),
        ('telluroketone', ['telluroether', 'telluroester']),
        # a phase Tier FRN-D: iminoester suppressions (AUDIT-FRN + RESEARCH + Risk B).
        # Risk B mitigation: iminoester -> ester defensive suppression mirrors the existing thio*
        # cascade discipline; imine/primary_amine suppress the =NH from being double-claimed;
        # ether suppresses the -O-C portion from being double-claimed.
        ('iminoester', ['ester', 'imine', 'primary_amine', 'ether']),
        # W2F-P6: the N-substituted carbamimidate ester
        # R''2N-C(=NR')-O-R owns its whole -O-C(=N-)-N unit. Suppress the
        # constituent ester (O-C), imine/amine (the two N's), and ether reads so
        # they are not double-claimed. Also suppress the FALSE-POSITIVE amidine
        # match: a C bearing =N + N + an ester -O-C is a carbamimidate ESTER,
        # not a plain amidine (amidine is R-C(=NH)-NH2, no O). This makes the
        # imidate handler win over the amidine namer for the N-substituted case
        # (the unsubstituted case already routes via iminoester, which outranks
        # amidine in SENIORITY_ORDER). Atom-overlap-scoped -> a separate amidine
        # elsewhere is untouched.
        ('carbamimidate', ['ester', 'imine', 'primary_amine',
                           'secondary_amine', 'tertiary_amine', 'ether',
                           'amidine']),
        # a phase Tier FRN-E: chalcogen-ester suppressions (AUDIT-FRN + RESEARCH).
        # Note: Tier FRN-A suppressions at lines above already declared
        # ('selenoic_Se_acid', ['selenol', 'selenoester', 'thioester']) and
        # ('telluroic_Te_acid', ['tellurol', 'telluroester', 'thioester']) anticipating
        # the existence of selenoester/telluroester per RESEARCH line 306. Now that
        # those SMARTS exist, the suppression cascade works as designed.
        ('selenoester', ['selenol']),
        ('telluroester', ['tellurol']),
        # Ester O-Ar bond should NOT also match aromatic_ether.
        # The ester oxygen in -C(=O)-O-Ar is part of the ester, not a separate
        # aromatic ether; without this, phenyl esters double-name as both
        # "phenoxy" and "phenoxycarbonyl".
        ('ester', ['aromatic_ether']),
        # broadened aldehyde [CX3;H1,H2](=O) now matches C=O in acid
        # derivatives (formates, formamides, etc.); suppress aldehyde on overlap
        ('carboxylic_acid', ['aldehyde']),
        ('ester', ['aldehyde']),
        # W3-P06: a chalcogen-bridge anhydride folded into
        # 'anhydride' also matches thio/seleno/telluro-ester (CO-X-CO); a peroxy
        # anhydride (CO-OO-CO) matches 'peroxide' on its bridge. Suppress those
        # sub-component reads (+ defensively ketone) so the whole bridge unit is
        # owned by the anhydride handler. W8-P4: the cyanic/thiocyanic mixed-
        # anhydride fold also matches 'ester' (acyl-O-) and 'cyanate'/
        # 'thiocyanate' (-O-C#N/-S-C#N) on the SAME atoms; suppress those too so
        # 'acetic cyanic anhydride' is not mis-perceived as an ester.
        ('anhydride', ['aldehyde', 'thioester', 'selenoester', 'telluroester',
                       'ketone', 'peroxide', 'ester', 'cyanate', 'thiocyanate',
                       'nitrooxy', 'nitrite']),
        ('acid_chloride', ['aldehyde']),
        ('acid_bromide', ['aldehyde']),
        ('acid_fluoride', ['aldehyde']),
        ('primary_amide', ['aldehyde']),
        ('secondary_amide', ['aldehyde']),
        ('tertiary_amide', ['aldehyde']),
        ('hydrazide', ['aldehyde']),
        ('imide', ['aldehyde']),
        ('thioic_S_acid', ['aldehyde']),
        ('carbamic_acid', ['aldehyde']),
        # imide suppresses overlapping amide matches to prevent
        # double-counting C=O groups (one as amide, one as ketone)
        ('imide', ['primary_amide', 'secondary_amide', 'tertiary_amide']),
        # broadened amine pattern overlaps with aromatic_amine on aromatic carbons
        ('aromatic_amine', ['primary_amine']),
        # hydroxamic acid suppresses amide + alcohol false positives
        ('hydroxamic_acid', ['primary_amide', 'secondary_amide', 'primary_alcohol',
                             'secondary_alcohol', 'tertiary_alcohol', 'carboxylic_acid']),
        # cyanate/thiocyanate suppress ether/thioether + nitrile
        ('cyanate', ['ether', 'nitrile']),
        ('thiocyanate', ['thioether', 'nitrile']),
        # azo suppresses imine
        ('azo', ['imine']),
        # guanidine suppresses amidine (guanidine is more specific)
        ('guanidine', ['amidine']),
        # Wave2 completion C: the diazo C=[N+] matches the imine
        # SMARTS, injecting a bogus 'imino' prefix that the validity gate
        # then suppressed (ethyl diazoacetate / diazomethane were unknown).
        ('diazo', ['imine']),
        # Wave2 completion: the acyl -OOH matches the hydroperoxide
        # SMARTS; the peroxy-acid FG owns those atoms.
        ('peroxy_acid', ['hydroperoxide', 'peroxide', 'ester', 'ketone',
                         'aldehyde', 'carboxylic_acid']),
        # Wave2 completion: the C=NH of an imidic acid matches
        # the imine SMARTS and its -OH the alcohol/enol patterns.
        ('imidic_acid', ['imine', 'alcohol', 'primary_alcohol',
                         'secondary_alcohol', 'tertiary_alcohol', 'enol']),
        # W3-P02-3: the C=N-NH2 of a hydrazonic acid matches the
        # hydrazone SMARTS; the hydrazonic_acid FG owns the whole geminal
        # C(=N-NH2)(OH) unit (suffix 'hydrazonic acid' / demoted hydroxy +
        # hydrazinylidene). Also defensively clears imine/alcohol/enol on its
        # atoms (the sp2 C keeps alcohol/enol from matching anyway).
        ('hydrazonic_acid', ['hydrazone', 'imine', 'alcohol', 'primary_alcohol',
                             'secondary_alcohol', 'tertiary_alcohol', 'enol']),
        # W3-P02-5: the C=N-OH of a hydroximic acid matches the
        # oxime SMARTS; the hydroximic_acid FG owns the whole geminal
        # C(=N-OH)(OH) unit (PIN = N-hydroxy + imidic acid; demoted = hydroxy +
        # hydroxyimino). Clears oxime + defensively imine/alcohol/enol.
        ('hydroximic_acid', ['oxime', 'imine', 'alcohol', 'primary_alcohol',
                             'secondary_alcohol', 'tertiary_alcohol', 'enol']),
        # Wave2 completion: the S-hydrazido/hydrazono N pairs
        # match the hydrazine/hydrazone/imine/amine patterns.
        ('sulfinohydrazonohydrazide', ['hydrazine_fg', 'sulfinimidamide',
                                       'hydrazone', 'imine', 'primary_amine']),
        # Wave2 composite-N precedence (ORDER LOAD-BEARING — the resolver
        # applies top-to-bottom on live results):
        #  1. hydrazidine (R-C(=N-NH2)-NH-NH2, the most specific: 2-N hydrazido
        #     side) clears hydrazonamide/hydrazone/amidine/hydrazine_fg/primary_amine/
        #     imine on its atoms.
        # Wave-2 P1AM Task 7: the imidohydrazide tautomer
        # R-C(=NH)-NH-NH2 -- terminal =NH (D1) -- clears the amidine (the
        # C=NH + first NH) and hydrazine_fg (the NH-NH2) matches on its atoms.
        # Placed BEFORE hydrazidine so the most-specific composite wins first.
        ('imidohydrazide', ['amidine', 'hydrazine_fg', 'imine']),
        ('hydrazidine', ['hydrazonamide', 'hydrazone', 'amidine',
                         'hydrazine_fg', 'primary_amine', 'imine']),
        #  2. hydrazonamide (amidrazone, 1-N amino side) clears amidine/hydrazone/
        #     primary_amine. Placed BEFORE ('guanidine',['hydrazonamide']) so on the
        #     carbonic-diamide NC(=NN)N it strips amidine/hydrazone first, THEN
        #     guanidine strips hydrazonamide -> guanidine cleanly wins.
        ('hydrazonamide', ['amidine', 'hydrazone', 'primary_amine']),
        #  3. guanidine (3-N carbon) owns the carbonic-diamide case.
        ('guanidine', ['hydrazonamide', 'hydrazidine']),
        # + Wave2 T3d: amidine suppresses imine/primary_amine, AND oxime
        # (the amidoxime -C(=N-OH)-NH2 is a N'-hydroxy amidine, NOT an
        # oxime; atom-scoped so standalone oximes CC=NO are untouched).
        ('amidine', ['imine', 'primary_amine', 'oxime']),
        # W3-P02-7 (/): an N-acyl amidine R-C(=NH)-N(R')-C(=O)-R''
        # is a carboxAMIDE bearing an N-imidoyl substituent, NOT a free amidine —
        # carboxamide is SENIOR to carboximidamide. When an amidine's
        # amino-N is (also) an amide nitrogen (secondary/tertiary amide match
        # shares that N and/or the imidoyl C), suppress the amidine so the amide
        # is the sole principal group and the C(=NH)- becomes the N-'{stem}animidoyl'
        # substituent (the Blue Book: 'N-ethanimidoyl-N-methylacetamide'). Atom-overlap-
        # scoped: a genuinely separate amidine elsewhere is untouched. Placed AFTER
        # the amidine rule above so amidine's own imine/oxime suppressions fire first.
        ('secondary_amide', ['amidine']),
        ('tertiary_amide', ['amidine']),
        # Wave2: thiohydrazide suppresses thioamide + hydrazine_fg.
        ('thiohydrazide', ['thioamide', 'hydrazine_fg']),
        # acid iodide suppresses aldehyde (parallel to other acid halides)
        ('acid_iodide', ['aldehyde']),
        # disulfide suppresses thioether if S atoms overlap
        ('disulfide', ['thioether']),
        # DD2 Fix C (Phase D, /): the chalcogen hydroperoxol
        # analogues supersede the legacy/retired generics on their atoms.
        # -S-OH (`so_thioperoxol`) REPLACES the Blue-Book-retired `sulfenic acid`
        # PIN; it also pre-empts any `thiol`/`thioether` read on its divalent S.
        ('so_thioperoxol', ['sulfenic_acid', 'thiol', 'thioether', 'alcohol',
                            'primary_alcohol', 'secondary_alcohol', 'tertiary_alcohol']),
        # -O-SH (`os_thioperoxol`): the S bears the H but is bonded to O, not C, so
        # `thiol` would not match anyway; suppress any `ether`/`thioether` read.
        ('os_thioperoxol', ['thiol', 'ether', 'thioether']),
        # -S-SH / -Se-SeH / -Te-TeH: terminal; `thiol` and the carbon-flanked `disulfide` cannot match (defensive)
        ('dithioperoxol', ['thiol', 'thioether', 'disulfide']),
        ('diselenoperoxol', ['selenol', 'selenoether']), ('ditelluroperoxol', ['tellurol']),
        # hydrazine suppresses primary_amine on its -NH2 nitrogen
        ('hydrazine_fg', ['primary_amine']),
        # hydrazide is more specific than hydrazine_fg
        ('hydrazide', ['hydrazine_fg']),
        # C1 fix: sulfonohydrazide (R-SO2-NH-NH2) is the most specific
        # read on its N-N atoms -- suppress the generic hydrazine and any
        # sulfonamide/hydrazide read that shares those atoms. (The carbonyl-based
        # hydrazide SMARTS cannot match a sulfonyl anyway; suppress defensively.)
        ('sulfonohydrazide', ['hydrazine_fg', 'primary_sulfonamide',
                              'secondary_sulfonamide', 'tertiary_sulfonamide',
                              'hydrazide']),
        # specific alcohol subtypes suppress generic "alcohol" on same atoms
        ('primary_alcohol', ['alcohol']),
        ('secondary_alcohol', ['alcohol']),
        ('tertiary_alcohol', ['alcohol']),
        ('phenol', ['alcohol']),
        ('enol', ['alcohol']),
        # hydroxamic acid suppresses generic alcohol too
        ('hydroxamic_acid', ['alcohol', 'aldehyde']),    # the formyl of an N-hydroxyformamide is its acyl carbon
        # functional-group perception fix (169.7): hydroxylamine (R-NH-OH) suppresses amine + alcohol on its
        # N/O atoms (the N is an amine-N and the O an -OH to the generic patterns).
        ('hydroxylamine', ['primary_amine', 'secondary_amine', 'tertiary_amine',
                           'aromatic_amine', 'alcohol', 'primary_alcohol',
                           'secondary_alcohol', 'tertiary_alcohol']),
        # functional-group perception fix (169.7): carbonic acid (HO-C(=O)-OH) suppresses the carboxylic_acid
        # + ester generics on its carbon (it is a functional parent, not a
        # carboxylic acid).
        ('carbonic_acid', ['carboxylic_acid', 'ester']),
        # functional-group perception fix (169.7): free inorganic oxoacids suppress the (now [#6]-tightened)
        # carbon-acid + ester generics on their atoms for robustness (parents).
        ('phosphoric_acid', ['phosphonic_acid', 'phosphate_monoester',
                             'phosphate_diester', 'phosphate_triester']),
        ('sulfuric_acid', ['sulfonic_acid']),
        # W3-P04: the -OO- modified sulfonic acid owns its whole
        # R-SO2-OOH unit. The generics cannot structurally match (verified: the
        # -OH is not on S, the inner peroxo-O is on S not C, the S bears only one
        # C) but suppress defensively so a future SMARTS broadening cannot steal
        # the group or double-name the -OOH as a hydroperoxy prefix.
        ('sulfonoperoxoic_acid', ['sulfonic_acid', 'sulfuric_acid', 'sulfone',
                                  'hydroperoxide', 'peroxide']),
        # W3-P04: the -SH-modified sulfonic acid owns its whole
        # R-SO2-SH unit. Generics cannot match (the -SH S is on S not C; the
        # sulfonyl S bears one C) but suppress defensively.
        ('sulfonothioic_S_acid', ['sulfonic_acid', 'sulfuric_acid', 'sulfone',
                                  'thiol', 'thioether', 'disulfide']),
        # W3-P04: the =NH-modified sulfinic acid owns its
        # R-S(=NH)-OH unit; suppress the generic sulfinic read and any imine
        # (S=N) / alcohol (S-OH) reads defensively.
        ('sulfinimidic_acid', ['sulfinic_acid', 'imine', 'alcohol',
                               'primary_alcohol', 'secondary_alcohol',
                               'tertiary_alcohol']),
        # W3-P04 (/): the =NH-modified sulfonic acid owns
        # its R-S(=O)(=NH)-OH unit; suppress the generic sulfonic/sulfone read
        # and any imine (S=N) / oxime (=N-OH, the N-hydroxy variant) /
        # hydroxylamine / alcohol reads on its atoms.
        ('sulfonimidic_acid', ['sulfonic_acid', 'sulfuric_acid', 'sulfone',
                               'imine', 'oxime', 'hydroxylamine', 'alcohol',
                               'primary_alcohol', 'secondary_alcohol',
                               'tertiary_alcohol']),
        ('nitric_acid', ['nitro', 'nitroso']),
        # -05: a nitrite ester (R-O-N=O) suppresses any residual
        # `nitroso` on its atoms — makes the O-vs-C precedence explicit/robust on
        # top of the [#6] guard above.
        ('nitrite', ['nitroso']),
    ] + _CHALCOGEN_IMIDIC_COLLISIONS + _OXOACID_CYANIDE_COLLISIONS:
        if fg_specific in results:
            specific_atoms = set()
            _slice = _SUPPRESS_ATOM_SLICE.get(fg_specific)
            for match in results[fg_specific]:
                specific_atoms.update(match[_slice] if _slice else match)

            for fg_generic in fg_generic_list:
                if fg_generic in results:
                    # Remove generic matches where ANY atom overlaps with specific
                    results[fg_generic] = [
                        m for m in results[fg_generic]
                        if not any(atom in specific_atoms for atom in m)
                    ]
                    # Clean up empty lists
                    if not results[fg_generic]:
                        del results[fg_generic]

    # Phosphate specificity: more-specific phosphate esters suppress
    # less-specific phosphate esters for the same P atom.
    # NOTE: phosphonic_acid is NOT suppressed -- it remains as principal group
    # candidate for molecules with C-O-P(=O)(OH)2 because the naming pipeline
    # uses its "phosphono" prefix. Full phosphate principal group naming is
    # deferred to a future phase.
    _phosphate_suppress = [
        ('phosphate_triester', ['phosphate_diester', 'phosphate_monoester']),
        ('phosphate_diester', ['phosphate_monoester']),
    ]
    for fg_specific, fg_generic_list in _phosphate_suppress:
        if fg_specific in results:
            # Collect P atom indices from specific matches (P is always first atom in SMARTS)
            specific_p_atoms = {m[0] for m in results[fg_specific]}
            for fg_generic in fg_generic_list:
                if fg_generic in results:
                    results[fg_generic] = [
                        m for m in results[fg_generic]
                        if m[0] not in specific_p_atoms
                    ]
                    if not results[fg_generic]:
                        del results[fg_generic]

    # v50 B2: the fully-esterified sulfate (diester, 0 free -OH)
    # suppresses the partial-ester read on the same S. A pure diester carries no
    # -OX2H1, so the monoester SMARTS cannot structurally match it; suppress by S
    # atom (S is the first atom in both SMARTS) defensively so a future broadening
    # cannot double-perceive the same sulfur.
    if 'sulfate_diester' in results:
        _sulfate_s_atoms = {m[0] for m in results['sulfate_diester']}
        if 'sulfate_monoester' in results:
            results['sulfate_monoester'] = [
                m for m in results['sulfate_monoester']
                if m[0] not in _sulfate_s_atoms
            ]
            if not results['sulfate_monoester']:
                del results['sulfate_monoester']

    return results


def count_functional_groups(mol) -> Dict[str, int]:
    """
    Count occurrences of each functional group.
    
    Args:
        mol: RDKit Mol object
        
    Returns:
        Dictionary mapping functional group names to counts
    """
    groups = detect_functional_groups(mol)
    return {name: len(matches) for name, matches in groups.items()}
