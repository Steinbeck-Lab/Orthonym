"""The single mandatory parent-selection chokepoint for charged species.

a phase Plan 03 (CHOKE-01, CHOKE-02). ROOT CAUSE of the flat round-trip
wall (V20 audit): every charged class (alkoxide / phenolate / carbanion /
thiolate / carbenium / onium / diazonium / aminium-fallback / radical) decided
its own parent through a *parallel carbon-counting stub* that ignores
connectivity, substituents and unsaturation — the literal ``heptanolate`` bug
(``CCCCCCC[O-]`` -> ``heptanolate``, dropping the locant and every substituent).
Those stubs BYPASS the sound ``select_parent`` cascade for 91% of wrong-parent
failures.

This module makes the chokepoint STRUCTURAL: ``route_charged(mol, style)`` is the
ONE funnel every charged dispatch handler delegates to. It GENERALIZES the proven
``_name_oxoacid_anion`` template (``ions.py:911``, the 169.5 fix that
round-trips):

    neutralize the chosen fragment -> re-enter the FULL pipeline
    ``Orthonym(style, _disable_opsin_validity_gate=True).name(neutral_smi)``
    -> re-apply the class-correct ionic suffix via ``apply_ion_suffix_to_name``.

A correct parent auto-corrects the locants (95% co-occurrence) on the same
molecule — this is the multi-defect-collapsing fix, not a per-class patch.

The four IUPAC-2013 guards (SYNTHESIS-authoritative-cascade.md; /
/), applied IN ORDER:

  GUARD 1  FG-class-before-suffix (the ``heptanolate`` fix). A ``-S(=O)2-O-`` is
           an acid anion -> ``-sulfonate``, NOT a hydroxy anion
           -> ``-olate``. ``classify_anion`` picks the FG class;
           the per-class ``allowed_suffixes`` subset gates the textual seam so a
           sulfonate stem can NEVER mis-fire to ``-olate``.
  GUARD 2 ionic-center-count-first (a-c / a-b). On a multi-center
           ion the parent maximizes anionic / ``ide`` / ``uide`` center count
           BEFORE length is considered (dicarboxylate dianions). Realized
           by neutralizing ALL same-sign centers and letting the re-entered
           pipeline name the multi-suffix parent (``butanedioate``), exactly as
           the proven anion seam already does.
  GUARD 3 skeletal-charge element seniority (d / c):
           N > P > As > Sb > Bi > Si > Ge > Sn > Pb > B > Al > Ga > In > Tl > O
           > S > Se > Te > C. When the charge sits on a skeletal heteroatom the
           senior element bearing it is the parent, not the longest carbon chain.
  GUARD 4 zwitterion anion-is-parent override. The anion is FORCED as
           the parent; a separable cation (the betaine quaternary
           ammonium) is demoted to a structured ``(…azaniumyl)`` substituent
           prefix (``substituent_naming.cation_to_prefix``); a skeletal cation
           (a ring N+ of pyridinium-2-carboxylate) is deferred to the
           legacy path (the cumulative ium+ate suffix is out of scope this
           plan). 169.6-04 (was a Plan-03 detect-and-defer seam).

Returns '' on any failure / out-of-scope shape (metal complex, multi-fragment
salt, zwitterion, malformed re-entered parent) so the caller falls through to the
existing retained/legacy cascade — preserving the byte-identical no-crash
contract.

NO carbon-counting. NO ``.replace``. NO molecule-specific branch. The router is
GENERAL (fix-methodology.md).
"""

from typing import Optional

from rdkit import Chem

from ..data.multipliers import multiplier_table
from ..perception.ions import _get_internal_charge_atoms, get_ion_sites
from .ion_locants import ring_ylium_may_be_locant_free
from .ions import (
    _has_metal,
    apply_ion_suffix_to_name,
    classify_anion,
    classify_cation,
)
from .azaniumyl_zwitterions import fully_ionised_azaniumyl_zwitterion
from .retained_alkoxides import retained_alkoxide_or
from .ester_zwitterions import phosphodiester_zwitterion_name, phosphonate_zwitterion_name
from .olate_anions import olate_anion_name, olate_on_nitrogen_must_read_back
from .ring_position_kinds import one_kind_of_substitutable_position
from ..data.locant_text import render_locants

# =============================================================================
# The charged route sets no size limit. Its re-entry of the full naming pipeline
# (``_reenter*`` -> ``Orthonym().name(neutral_smi)``) is a nested ``name()``
# call, so it spends the budgets armed once at the outermost ``name()``
# (``assembly.fragment_naming.enter_name_scope``): the fragment-attempt budget
# ``_WORK_BUDGET`` (once spent, every further fragment attempt abstains), and the
# inner-operation budget ``_PERF_BUDGET`` and analysis-call budget
# ``_ANALYSIS_CALL_BUDGET``, whose exhaustion raises ``PerfBudgetExceeded``; that
# unwinds to the outermost boundary and becomes a clean abstention. Recursion
# through the route is bounded by ``_MAX_ROUTE_DEPTH`` below. The work, not the
# heavy-atom count, is bounded.
#
# One ask per ion. Several naming paths ask the route for the SAME ion of one molecule
# (``salts.name_salt``, ``ions.name_anion``, ``dispatch_table._handle_anion_small``,
# ``composer.assemble_ion_name``, ``namer._retry_cascade_on_gate_rejection``, and the
# radical handlers on a radical piece), and a refusal costs the whole re-entry each time:
# the 108-heavy-atom sulfate anion of a ChEBI glycolipid was routed 8 times at 48-107
# analysis calls each, 483 of the 500 the molecule gets, so the budget ran out and the
# molecule was not named (measured, fresh process, best-effort tier). ``route_charged`` is
# memoised for the outermost ``name()`` by ``_memoised_route`` below, a refusal included.
# =============================================================================

# charged-species fix, 169.6 caveats (a phase): canonical SMILES of retained charged species
# that LACK a valid systematic PIN — their neutralize->re-name chokepoint path yields
# an OPSIN-unparseable form (the 169.6 'unknown'/wrong-retained regression). These use
# their sanctioned retained name (//). NARROW by design: alkoxides and
# carboxylate (poly)anions have valid systematic PINs (-olate / deferred -ate)
# and are NOT here, so GUARD 1/2 routing is preserved. Add a species here ONLY if its
# chokepoint systematic form is genuinely OPSIN-unparseable (verify before adding).
_RETAINED_FIRST_CHARGED = frozenset({
    '[SH3+]',                                     # sulfonium
    'N[O-]',                                      # aminoxide
    '[NH-]O',                                     # hydroxyazanide (the Blue Book preselected)
    'O=S(=O)([N-]S(=O)(=O)C(F)(F)F)C(F)(F)F',     # bistriflimide
    # Wave2: the retained alkoxide names ARE the PINs
    # ("sodium methoxide (PIN) sodium methanolate" — BB verbatim), so the
    # salt path must hit them BEFORE the systematic -olate chokepoint (the
    # standalone-anion path already resolves them via RETAINED_ANIONS).
    # Exact bare skeletons only; substituted alkoxides keep systematic
    # -olate. isopropoxide is general nomenclature (PIN propan-2-olate) and
    # is deliberately absent.
    'C[O-]',                                      # methoxide
    'CC[O-]',                                     # ethoxide
    'CCC[O-]',                                    # propoxide
    'CCCC[O-]',                                   # butoxide
    'CC(C)(C)[O-]',                               # tert-butoxide
    '[O-]c1ccccc1',                               # phenoxide
})


# =============================================================================
# GUARD 3 — element seniority for a skeletal (non-O, on-the-atom) charge.
# / (SYNTHESIS §"TIER -1", verbatim order). Lower index =
# more senior. Carbon is LAST: a charge on any heteroatom outranks a carbanion /
# carbenium for the parent-bearing-atom choice.
# =============================================================================
_ELEMENT_SENIORITY = {
    el: i for i, el in enumerate(
        ['N', 'P', 'As', 'Sb', 'Bi', 'Si', 'Ge', 'Sn', 'Pb', 'B',
         'Al', 'Ga', 'In', 'Tl', 'O', 'S', 'Se', 'Te', 'C']
    )
}


# =============================================================================
# GUARD 1 — per-class allowed_suffixes (the heptanolate fix).
# classify_anion / classify_cation -> the FG class -> the subset of neutral
# suffixes in the Plan-02 _ANION_SUFFIX_MAP / _CATION_SUFFIX_MAP that this class
# may take. The seam (apply_ion_suffix_to_name) is restricted to this subset so a
# sulfonate stem (allowed={'sulfonic acid'}) can never match the bare 'ol' key.
#
#   anion 'sulfonate'/'sulfinate'/'phosphonate' -> the matching oxoacid suffix
# (acid anions -> -ate/-ite).
# anion 'carboxylate' -> {'oic acid','carboxylic acid'}
# anion 'alkoxide'/'phenolate' -> {'ol'} (hydroxy anions -> -olate)
# anion 'thiolate' -> {'thiol'}
# anion 'carbanion' -> None -> bare -> -ide
# anion 'aminide' -> {'amine'}
# anion 'iminide' -> {'imine'} (the =N- imine anion)
# =============================================================================
_ANION_ALLOWED_SUFFIXES = {
    'sulfonate': frozenset({'sulfonic acid'}),
    'sulfinate': frozenset({'sulfinic acid'}),
    'phosphonate': frozenset({'phosphonic acid', 'phosphinic acid',
                              'phosphoric acid', 'ous acid'}),   # -ous acid -> -ite
    'carboxylate': frozenset({'oic acid', 'carboxylic acid'}),
    # the carbo(di)thioate acid anion (R-C(=S)-S- / R-C(=O)-S-). Its
    # neutral form is a (di)thioic acid ending '-oic acid' (propanedithioic acid),
    # so it takes the -oate seam -> propanedithioate. Restricting to {'oic acid'}
    # keeps GUARD-1 tight (a stem must genuinely end in the acid suffix).
    'carbodithioate': frozenset({'oic acid'}),
    'alkoxide': frozenset({'ol'}),
    'phenolate': frozenset({'ol'}),
    'thiolate': frozenset({'thiol'}),
    'aminide': frozenset({'amine'}),
    # the imine anion (=N-) -> {'imine'} -> -iminide.
    'iminide': frozenset({'imine'}),
    # 'carbanion' -> None (bare -> -ide via the resolvers empty-suffix path).
}

# (a phase): anion class -> the FG name forced as principal when a SENIOR
# neutral acid (carboxylic) would otherwise hijack the re-entry's principal slot.
# Per /the CHARGED group is the principal characteristic group of an
# anion: O=C(O)CCS(=O)(=O)[O-] -> 2-carboxyethanesulfonate (carboxy PREFIX,
# sulfonate suffix), not the carboxylic-principal 'propanoate' the neutral
# seniority (carboxylic > sulfonic) yields for the di-acid skeleton.
_ANION_PRINCIPAL_FG = {
    'carboxylate': 'carboxylic_acid',   #.3: carboxylate is the senior anion acid class
    'sulfonate': 'sulfonic_acid',       # 173.6 - byte-identical, do not change
    'sulfinate': 'sulfinic_acid',       # 173.6 - byte-identical, do not change
    'phosphonate': 'phosphonic_acid',   # 173.6 - byte-identical, do not change
}

# anion acid-class seniority (highest first) for the charge-first PCG pick.
# Declarative single source of truth (the "class-keyed transform table" pattern):
# the carboxylate > sulfonate > sulfinate > phosphonate order mirrors the
# anion-acid-class seniority used when several ionized acid centres coexist.
_ANION_PCG_SENIORITY = ('carboxylate', 'sulfonate', 'sulfinate', 'phosphonate')


def classify_charged_pcg(mol, sites) -> Optional[str]:
    """Charge-first PCG classifier (.3, /). Runs on the ORIGINAL
    (un-neutralized) mol. Returns the FG-name to FORCE as the principal
    characteristic group (a detect_functional_groups KEY: 'carboxylic_acid',
    'sulfonic_acid', 'sulfinic_acid', 'phosphonic_acid'), or None when the
    charged class has NO neutral FG anchor (carbanion/alkoxide/thiolate/
    aminide/phenolate -> handled by the.2 emit_parent_hydride_cumulative_
    suffix primitive / the existing suffix seam, NOT this override) or when a
    different route owns the molecule.

    Ordering (anions / cations / zwitterion / radical):
      1. radical present -> None (radical>anion>cation; the -yl primitive owns it)
      2. mixed-sign (zwitterion) -> None (_route_zwitterion owns it)
      3. anion(s): senior ionized acid class per -> its acid-FG key
      4. cation(s) only -> None (the aminium / class-keyed cation transforms own it)
    The forced FG MUST be a features.functional_groups key (namer.py:1821) or it
    silently no-ops; for a class with no neutral FG anchor return None.
    the Blue Book (radical>anion>cation seniority)."""
    # Rule 1: a radical co-occurring outranks the ionic centre; the
    # -yl/-ylidene primitive owns it, not this override.
    from ..perception.ions import get_radical_sites
    if get_radical_sites(mol):
        return None
    # Rule 2: a mixed-sign zwitterion is owned by _route_zwitterion
    # (anion-is-parent + azaniumyl prefix), never the charge-first override here.
    if sites.get('cations') and sites.get('anions'):
        return None
    # Rule 3: pick the senior ionized acid class present among the anions.
    anions = sites.get('anions') or []
    if anions:
        acls = {classify_anion(mol, a) for a in anions}
        for senior in _ANION_PCG_SENIORITY:
            if senior in acls:
                return _ANION_PRINCIPAL_FG[senior]
        # No anion class has a neutral FG anchor (all carbanion/alkoxide/
        # phenolate/thiolate/aminide) -> handled by the suffix primitive, not here.
        return None
    # Rule 4: cation-only (or charge-free) fragments are not this classifier's job.
    return None


#: The functional groups (``perception.functional_groups`` keys) whose hydron the centre of an
#: 'olate' anion lacks, and the neutral suffix that names the group. A hydroxy group's pattern
#: starts with its chalcogen, so the first atom of a match is the centre of the group.
_OLATE_GROUPS = {
    'alkoxide': (('primary_alcohol', 'secondary_alcohol', 'tertiary_alcohol', 'alcohol', 'enol'), 'ol'),
    'phenolate': (('phenol',), 'ol'),
    'thiolate': (('thiol',), 'thiol'),
}
_HYDROXY_CLASS_GROUPS = ('primary_alcohol', 'secondary_alcohol', 'tertiary_alcohol', 'alcohol',
                         'phenol', 'enol', 'thiol')


def olate_with_senior_neutral_group(mol, sites, neutral_smi: str, style: str) -> str:
    """The name of a mono-anion whose centre is the oxygen or sulfur of a hydroxy or thiol group
    and whose neutral form has a group of a class senior to the hydroxy compounds, or ''.

    "SENIORITY ORDER FOR CLASSES" (the Blue Book), Table 4.1: class 4 'Anions' is
    senior to class 7 'Acids' and to every class below it, so the anion is the parent and its
    group is the principal characteristic group, as for '5-carboxypentanoate (PIN)',
    whose acid group is cited as a prefix. "Anions derived from hydroxy compounds"
    : the centre is named by the suffix 'olate' or 'thiolate', and "Partial
    salts of polyols and their chalcogen analogues are named substitutively on the basis of the
    corresponding anion": 'sodium 3-hydroxypropan-1-olate (PIN)'.

    ``route_charged`` names the neutral form and gives its suffix the ending of the anion; that
    fails where the neutral name does not end in the hydroxy suffix, because a senior neutral
    group is its principal group (the arsonous acid of '4-(dihydroxyarsanyl)-2-nitrophenol' is the
    parent of '(4-hydroxy-3-nitrophenyl)arsonous acid'). Here the neutral form is named again with
    the hydroxy or thiol group forced as the principal group (the senior group becomes a prefix),
    by the PIN tier's machinery alone (``_reenter_forced_at_pin_tier``), and that name takes the
    ending. Only for one anion, no cation and no radical, and only when the anion's group is the
    only hydroxy or thiol group of the molecule: another one would be a second suffix, or a
    prefix of a name the two forms do not share, and it is left to the routes that name it. The
    name is read back by its full InChIKey before it is returned.

    Built, for a benzene ring, a chain, an aliphatic ring, a heteroaromatic ring and an amino
    acid: the carboxylic, sulfonic, phosphonic, arsonic and stibonic acid groups, an amide, a
    nitrile, an aldehyde, a ketone and an acid halide, and on a benzene ring an ester
    ('4-(methoxycarbonyl)phenolate'). Declined, because the producer that
    names the neutral form decides the principal group of its own: an ester on a chain
    ('3-methoxy-3-oxopropan-1-olate' is the PIN shape, and no producer cites an ester
    as 'alkoxy...oxo' on a chain whose principal group is a sulfonic acid, an aminium or an olate:
    the neutral 'methyl 3-sulfopropanoate' is declined too), a lactone, a fused or
    polycyclic ring system, and a selenium or tellurium centre (``classify_anion`` does not know
    those anions). The caller then names the anion as it did before."""
    anions = sites.get('anions') or []
    if len(anions) != 1 or sites.get('cations') or Chem.GetFormalCharge(mol) != -1:
        return ''
    from ..perception.ions import get_radical_sites
    if get_radical_sites(mol):
        return ''
    keys, suffix = _OLATE_GROUPS.get(classify_anion(mol, anions[0]), (None, None))
    if keys is None:
        return ''
    centre = anions[0]['atom_idx']
    neutral = Chem.RWMol(mol)
    atom = neutral.GetAtomWithIdx(centre)
    atom.SetFormalCharge(0)
    atom.SetNumExplicitHs(atom.GetNumExplicitHs() + 1)
    try:
        Chem.SanitizeMol(neutral)
    except Exception:  # noqa: BLE001 -- no neutral form, no name
        return ''
    from ..perception.functional_groups import detect_functional_groups
    groups = detect_functional_groups(neutral)
    if {m[0] for key in _HYDROXY_CLASS_GROUPS for m in groups.get(key) or ()} != {centre}:
        return ''
    own = [key for key in keys if any(m[0] == centre for m in groups.get(key) or ())]
    if not own:
        return ''
    try:
        forced = _reenter_forced_at_pin_tier(neutral_smi, style, own[0])
    except (RecursionError, ValueError, RuntimeError):
        return ''
    if not forced or _is_malformed_parent(forced):
        return ''
    name = apply_ion_suffix_to_name(forced, -1, allowed_suffixes=frozenset({suffix}))
    return name if name and _full_inchikey_rt_ok(mol, name) else ''

# CATION class -> (cation_class arg for apply_ion_suffix_to_name, allowed_suffixes).
# The class-keyed cation transforms (ylium/acylium/diazonium) are NOT plain suffix
# swaps (Plan-02 _CLASS_KEYED_CATION_TRANSFORMS); they are passed via cation_class.
# 'aminium' is a plain map swap (amine->aminium) gated to {'amine'}.
_CATION_SPEC = {
    'ylium': ('ylium', None),       # ane->ylium (methane->methylium)
    'diazonium': ('diazonium', None),  # append diazonium to the hydride
    'aminium': (None, frozenset({'amine'})),  # amine->aminium (map swap)
    # 'onium' (oxonium/sulfonium/phosphonium on a heteroatom hydride) -> handled
    # via the generic map empty->'ium' default (no class key, no allowed subset).
}


# / 169.5 (reused verbatim): a re-entered parent that lost its
# chain/ring stem (the deferred fused-ring limitation) leaves a bare
# unsaturation marker glued onto a suffix stem or a locant ('anesulfonic acid',
# 'ene-1-...'). A descriptive fallback ('unknown ...', 'not supported') is
# likewise not a valid parent. Refuse to propagate either; fall through instead.
import re as _re

_DEGENERATE_PARENT_RE = _re.compile(r'^(?:ane|ene|yne)(?:sulf|phosph|arso|boro|[0-9(-])')


def _is_malformed_parent(neutral_name: str) -> bool:
    """True if a re-entered neutral parent name must NOT be ionized (169.5)."""
    low = neutral_name.lstrip().lower()
    return bool(
        _DEGENERATE_PARENT_RE.match(low)
        or 'unknown' in low
        or 'not supported' in low
        or 'wildcard' in low
    )


def _is_zwitterion(sites) -> bool:
    """GUARD 4: a single fragment carrying BOTH a (non-internal)
    cationic and a (non-internal) anionic center is a zwitterion. Routed by
    ``_route_zwitterion`` (anion-is-parent override + the structured cation
    prefix producer); 169.6-04 (was a Plan-03 detect-and-defer seam).
    """
    return bool(sites.get('cations')) and bool(sites.get('anions'))


def _cation_is_skeletal_to_anion_parent(mol, cation_idx: int, anion_idx: int) -> bool:
    """vs discriminator.

    the cationic atom is INSIDE the parent hydride that bears the
    anionic characteristic group — i.e. it is a ring atom of the SAME ring
    system the anion is attached to (the ring N+ of a pyridinium-2-carboxylate).
    Such a cation is kept on the parent as an ``-ium`` suffix, NOT demoted to a
    prefix.

    the cationic atom sits on a DIFFERENT parent (a quaternary
    ammonium hanging off the anion chain) -> the cation becomes a substituent
    prefix.

    Heuristic (structural, not per-molecule): the cation is skeletal iff it is a
    ring atom AND the anion's attachment carbon is in the SAME ring system
    (shares a ring with the cation). A non-ring (acyclic) quaternary ammonium is
    always (the betaine case).
    """
    cat = mol.GetAtomWithIdx(cation_idx)
    if not cat.IsInRing():
        return False  # acyclic cation -> separate parent (betaine)
    ri = mol.GetRingInfo()
    # The anion's parent-attachment atom = the heavy neighbour of the anion atom
    # (e.g. the carboxylate carbon). If that atom shares a ring with the cation,
    # the cation is skeletal to the anion's parent ring system.
    an = mol.GetAtomWithIdx(anion_idx)
    anchor_atoms = [n.GetIdx() for n in an.GetNeighbors() if n.GetSymbol() != 'H']
    for ar in ri.AtomRings():
        if cation_idx in ar and any(a in ar for a in anchor_atoms):
            return True
    return False


def _sever_cation_build_anion_parent(mol, cation_idx: int,
                                     parent_attach_idx: int) -> str:
    """Build the NEUTRAL anion-parent SMILES for.

    Breaks the bond between the cationic atom and ``parent_attach_idx`` (the
    parent side of the attachment), discards the cation fragment, neutralizes
    the anion (re-protonate -> the neutral acid/alcohol form), and returns the
    canonical neutral SMILES of the parent fragment. Returns '' on failure.

    The cation atoms are NOT named here (they are re-expressed by the
    ``…azaniumyl`` prefix); only the anionic parent skeleton is named.
    """
    rw = Chem.RWMol(mol)
    bond = rw.GetBondBetweenAtoms(cation_idx, parent_attach_idx)
    if bond is None:
        return ''
    rw.RemoveBond(cation_idx, parent_attach_idx)
    # Cap the parent side with an explicit H (the severed valence becomes C-H).
    parent_atom = rw.GetAtomWithIdx(parent_attach_idx)
    parent_atom.SetNumExplicitHs(parent_atom.GetNumExplicitHs() + 1)
    # Neutralize every anion in place (re-protonate): the parent becomes the
    # neutral acid / alcohol that the pipeline can name.
    internal = _get_internal_charge_atoms(mol)
    for atom in rw.GetAtoms():
        ch = atom.GetFormalCharge()
        if ch < 0 and atom.GetIdx() not in internal:
            atom.SetFormalCharge(0)
            atom.SetNumExplicitHs(atom.GetNumExplicitHs() + abs(ch))
    built = rw.GetMol()
    try:
        frags = Chem.GetMolFrags(built, asMols=True, sanitizeFrags=False)
        frag_idx_tuples = Chem.GetMolFrags(built, asMols=False, sanitizeFrags=False)
    except Exception:
        return ''
    # Keep the fragment that does NOT contain the cationic atom (the anion
    # parent). The cation fragment contains cation_idx.
    parent_mol = None
    for fr_mol, fr_idxs in zip(frags, frag_idx_tuples):
        if cation_idx not in fr_idxs:
            parent_mol = fr_mol
            break
    if parent_mol is None:
        return ''
    try:
        Chem.SanitizeMol(parent_mol)
    except Exception:
        return ''
    smi = Chem.MolToSmiles(parent_mol, canonical=True)
    return smi or ''


def _attachment_locant_on_anion_parent(mol, anion_idx: int,
                                       parent_attach_idx: int):
    """Locant of the cation-substituent attachment carbon on the anion parent.

    For a carboxylate anion, C1 is the carboxyl carbon (the anion O's heavy
    neighbour). The attachment locant = bond distance from that C1 to
    ``parent_attach_idx`` + 1. Returns None if no chain path exists (the
    substituent attaches off-chain — defer locant).
    """
    from rdkit.Chem import rdmolops
    an = mol.GetAtomWithIdx(anion_idx)
    anchors = [n.GetIdx() for n in an.GetNeighbors() if n.GetSymbol() != 'H']
    if not anchors:
        return None
    c1 = anchors[0]  # the carboxyl / characteristic-group carbon = locant 1
    path = rdmolops.GetShortestPath(mol, c1, parent_attach_idx)
    if not path:
        return None
    return len(path)  # distance(c1, attach) + 1 = the 1-indexed locant


def _ring_attachment_locant_on_anion_parent(mol, anion_idx: int, cation_idx: int,
                                            parent_attach_idx: int):
    """Locant of the cation substituent on a CARBOCYCLIC MONOCYCLE that is the anion parent
    (``phenolate``, ``cyclohexanolate``, ``benzoate``, ``cycloheptane-1-carboxylate``), or
    None when the anion parent is not exactly such a ring.

    The ring atom that carries the anionic group is numbered 1 (the suffix of
    the Blue Book: "principal characteristic groups and free valences (suffixes)"), and
    the one substituent takes the lower of the two directions round the ring. The cation is
    SEVERED before the parent is named, so the parent is bare: every heavy atom outside the
    cation's own substituent must be a ring atom or an atom of the anionic group, and the
    cation must hang from a ring atom. Anything else (a fused ring, a ring with other
    substituents, a chain between the ring and the cation) returns None, and the caller keeps
    its chain rule."""
    from rdkit.Chem import rdmolops
    anion = mol.GetAtomWithIdx(anion_idx)
    heavy = [n for n in anion.GetNeighbors() if n.GetAtomicNum() > 1]
    if len(heavy) != 1:
        return None
    first = heavy[0]
    ri = mol.GetRingInfo()
    group = {anion_idx}
    if ri.NumAtomRings(first.GetIdx()):
        ring_atom = first.GetIdx()                       # phenolate, cycloalkanolate
    else:
        # carboxylate: the carboxyl carbon and its two oxygens, bonded to the ring atom
        if first.GetSymbol() != 'C':
            return None
        others = [n for n in first.GetNeighbors()
                  if n.GetIdx() != anion_idx and n.GetAtomicNum() > 1]
        ring_nbrs = [n.GetIdx() for n in others if ri.NumAtomRings(n.GetIdx())]
        oxygens = [n.GetIdx() for n in others if n.GetSymbol() == 'O' and n.GetDegree() == 1]
        if len(ring_nbrs) != 1 or len(oxygens) != 1:
            return None
        ring_atom = ring_nbrs[0]
        group |= {first.GetIdx(), oxygens[0]}
    if ri.NumAtomRings(ring_atom) != 1:
        return None
    ring = next(set(r) for r in ri.AtomRings() if ring_atom in r)
    if not 3 <= len(ring) <= 10 or parent_attach_idx not in ring:
        return None
    if any(mol.GetAtomWithIdx(a).GetAtomicNum() != 6 or ri.NumAtomRings(a) != 1 for a in ring):
        return None
    # the cation's own substituent: what is reached from the cation without passing the ring atom
    # it hangs from
    side = {cation_idx}
    stack = [cation_idx]
    while stack:
        cur = stack.pop()
        for nb in mol.GetAtomWithIdx(cur).GetNeighbors():
            ni = nb.GetIdx()
            if ni == parent_attach_idx or ni in side or nb.GetAtomicNum() <= 1:
                continue
            side.add(ni)
            stack.append(ni)
    rest = {a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1} - side
    if rest != ring | group:
        return None
    if parent_attach_idx == ring_atom:
        return 1                                         # on the atom of the anionic group
    path = rdmolops.GetShortestPath(mol, ring_atom, parent_attach_idx)
    if not path or any(a not in ring for a in path):
        return None
    around = min(len(path) - 1, len(ring) - (len(path) - 1))
    return around + 1


def _reenter_anion_parent(parent_smi: str, style: str, cite_every_locant: bool) -> str:
    """The neutral name of the severed anion parent. Citation of locants
    (the Blue Book): the substituent of a ring parent is cited with its locant, and the
    suffix of the parent then cites its own ('1-(...)cycloheptane-1-carboxylate'), so a ring
    parent is named with every locant cited."""
    if not cite_every_locant:
        return _reenter(parent_smi, style)
    from ..assembly.fragment_naming import isolated_naming_session
    from ..assembly.locant_omission import forced_locant_scope
    with forced_locant_scope('zwitterion_ring_prefix'), isolated_naming_session(reset_cache=True):
        return _reenter(parent_smi, style)


def _amine_on_unbranched_chain(parent_smi: str) -> bool:
    """True if the neutral anion parent is a primary amine on the end of an unbranched, saturated, acyclic chain of
    two or more carbons and nothing else (``CCN``, ``CCCN``). The amine carbon is C1 of such a chain whatever it is
    called, so the bond distance from it is the locant of a group on the chain, and the amine cites its own locant
    once a group stands on the chain (the Blue Book: 'ethan-1-amine'). Read from the structure of the
    parent, not from its name."""
    parent = Chem.MolFromSmiles(parent_smi) if parent_smi else None
    if parent is None or len(Chem.GetMolFrags(parent)) != 1 or parent.GetRingInfo().NumRings():
        return False
    carbons = [a for a in parent.GetAtoms() if a.GetSymbol() == 'C']
    nitrogens = [a for a in parent.GetAtoms() if a.GetSymbol() == 'N']
    if len(carbons) < 2 or len(nitrogens) != 1 or len(carbons) + 1 != parent.GetNumAtoms():
        return False
    amine = nitrogens[0]
    if amine.GetFormalCharge() or amine.GetDegree() != 1 or amine.GetTotalNumHs() != 2:
        return False
    if any(b.GetBondType() != Chem.BondType.SINGLE for b in parent.GetBonds()):
        return False
    carbon_neighbours = {c.GetIdx(): sum(1 for n in c.GetNeighbors() if n.GetSymbol() == 'C') for c in carbons}
    amine_carbon = amine.GetNeighbors()[0]
    return max(carbon_neighbours.values()) <= 2 and carbon_neighbours.get(amine_carbon.GetIdx()) == 1


def _zwitterion_locant_prefix(mol, anion_idx: int, parent_attach_idx: int, parent_anion_name: str,
                              ring_attach_locant, parent_smi: str = '') -> str:
    """``'2-'`` for the cation prefix on the anion parent, or ''. A ring parent cites the locant
    that ``_ring_attachment_locant_on_anion_parent`` gives; a chain parent the distance from the
    carboxyl carbon, when its name admits a chain locant, or from the amine carbon of an amine on the
    end of an unbranched chain (``_amine_on_unbranched_chain``)."""
    if ring_attach_locant is not None:
        return f'{ring_attach_locant}-'
    attach_locant = _attachment_locant_on_anion_parent(mol, anion_idx, parent_attach_idx)
    if attach_locant is not None and attach_locant >= 2 and (
            _parent_has_chain_locants(parent_anion_name) or _amine_on_unbranched_chain(parent_smi)):
        return f'{attach_locant}-'
    return ''


def _record_ring_suffix_without_locant(composed: str, parent_anion_name: str, acls: str,
                                       ring_attach_locant) -> None:
    """(the Blue Book): with the locant of the substituent cited, the suffix of a
    cycloalkane parent cites its own ('1-(...)cycloheptane-1-carboxylate'); the neutral ring name
    that is re-entered leaves it out, so the name is valid, OPSIN reads it once, and it is not the
    preferred spelling."""
    if (ring_attach_locant is not None and acls == 'carboxylate' and parent_anion_name.startswith('cyclo')
            and 'carboxylate' in parent_anion_name and not parent_anion_name.endswith('-carboxylate')):
        from ..metrics.provenance import record_non_pin_fragment
        record_non_pin_fragment(composed)


def _cite_cation_prefix(cat_unit: str, parent_anion_name: str) -> str:
    """The name of the anion parent with ``cat_unit``, the locanted cation prefix ('4-(trimethylazaniumyl)'),
    cited in it (the Blue Book). A parent without prefixes of its own takes it in front of its
    name ('3-(trimethylazaniumyl)propanoate'). A parent that cites prefixes takes it among them in the order of
    with a hyphen after its closing mark: '3-(acetyloxy)-4-(trimethylazaniumyl)
    butanoate', never '4-(trimethylazaniumyl)3-(acetyloxy)butanoate'. '' when that cannot be written with certainty
    (a prefix without its locant, a parent whose numbering a new prefix may move); the neutral-form path then names
    the molecule. The parent's stereodescriptors describe the parent without the cation: a block of R/S descriptors is
    left out (the CIP ranks differ: '(3S)' in the parent of L-carnitine, which is (3R)) and the molecule's are cited
    afterwards; a block with an E/Z descriptor stays in front, because the descriptors cited
    afterwards give an exocyclic '-ylidene' bond the substituent's own locant ('(1Z)-2-ethylidene...', not '(2Z)',
    ). A descriptor the cation would change does not read back and the name is not used."""
    from ..assembly.identical_prefixes import merge_prefix_into_chain_carboxylate
    from .stereochemistry import _STEREO_PREFIX_RE
    m = _STEREO_PREFIX_RE.match(parent_anion_name)
    stereo = m.group(0) if m is not None and _re.search(r'[EZ]', m.group(0)) else ''
    parent_anion_name = parent_anion_name[m.end():] if m is not None else parent_anion_name
    if not parent_anion_name[:1].isdigit():
        return f'{stereo}{cat_unit}{parent_anion_name}'
    merged = merge_prefix_into_chain_carboxylate(cat_unit, parent_anion_name)
    return f'{stereo}{merged}' if merged else ''


def _parent_has_chain_locants(parent_anion_name: str) -> bool:
    """True if the anion-parent name is a systematic chain name that admits a
    substituent locant (``…anoate``, ``…enoate``, ``…ynoate``, ``…dioate``).
    A retained 2-carbon ``acetate`` (and other locant-free retained anion names)
    carries no chain numbering, so the OPSIN-default position is used (no spurious
    locant)."""
    return parent_anion_name.endswith(('anoate', 'enoate', 'ynoate', 'dioate'))


def _attachment_locant_on_polyacid_parent(mol, anion_idxs, parent_attach_idx):
    """Cation-substituent attachment locant on a MULTI-carboxylate anion parent
    (a phase, the ``_attachment_locant_on_anion_parent`` sibling for >= 2
    carboxylates).

    The cation was SEVERED before the parent was re-entered/renamed
    (``_sever_cation_build_anion_parent``), so the bare polyacid (e.g.
    pentanedioic acid) carries no other substituent and its two ends are
    numbering-equivalent — /lowest-locants then picks
    whichever end gives the SMALLER locant for the one substituent that will
    be cited (the azaniumyl prefix). Compute the candidate distance+1 from
    EVERY carboxyl-carbon anchor (every anion site) to ``parent_attach_idx``
    and return the minimum -- e.g. glutamate's alpha carbon is 4 bonds from
    one carboxyl and 2 from the other; the correct PIN locant is 2, matching
    the lower candidate. Returns None if no path exists to any anchor.
    """
    from rdkit.Chem import rdmolops
    best = None
    for anion_idx in anion_idxs:
        an = mol.GetAtomWithIdx(anion_idx)
        anchors = [n.GetIdx() for n in an.GetNeighbors() if n.GetSymbol() != 'H']
        for c1 in anchors:
            path = rdmolops.GetShortestPath(mol, c1, parent_attach_idx)
            if not path:
                continue
            d = len(path)  # distance(c1, attach) + 1 = the 1-indexed locant
            if best is None or d < best:
                best = d
    return best


def _name_ester_anion_zwitterion(mol, cation_idx: int, anion_idx: int) -> str:
    """Name a choline-family acid-ester-anion ZWITTERION (a phase B1).

    forces the anion (a P/S oxoacid mono-ester anion)
    as the parent -- but here, unlike the betaine path in `_route_zwitterion`
    below (cation on a DIFFERENT parent, severed and re-attached as
    a `(...azaniumyl)` prefix), the cation sits INSIDE the ester-owner arm R
    itself (``R-O-SO3[-]``, ``R`` = ``2-(trimethylazaniumyl)ethyl``). So the
    owner substituent is named WITH the cation in place (the shipped
    cation-bearing-substituent capability) via the same recursive
    ``_p_ester_owner_group`` helper the neutral/pure-anion acid-ester
    producers use (`phosphorus.py`, `acid_ester_anion.py`), and the acid word
    (``sulfate`` / ``hydrogen phosphate`` / ...) is derived IN PLACE from the
    surviving free ``-OH`` count via ``conjugate_controller`` (— never
    neutralize-then-rename): ``'{owner} {word}'``
    (``2-(trimethylazaniumyl)ethyl sulfate``).

    ``anion_idx`` is ANY one terminal acidic O of the acid centre -- the
    central P/S and every one of its OTHER terminal oxygens are discovered by
    walking ``central``'s own bonds, so a mono-ester DIANION (two independent
    ``[O-]`` "sites" on the same P, `get_ion_sites` being per-atom) is handled
    correctly regardless of which one the caller passes.

    Fail-closed (``''``) off anything but a clean single-centre, non-ring,
    neutral-P/S, single-ester-owner, single-acid-group shape: any non-O
    double bond (thio), any P-N/S-C substituent, a second ester owner
    (diester), a P-O-P bridge, a cation NOT on the owner arm, or an owner
    fragment `name_substituent` cannot spell all decline. The final
    atom-coverage check (owner_frag union {central, dbl-bonded O's, ester-O,
    terminal O's} must equal EVERY heavy atom in the molecule) is the 0-wrong
    guard -- it never lets a dropped atom through. The outer /OPSIN
    gate RT-verifies the returned name as the ultimate backstop.
    """
    from .conjugate_controller import PHOSPHATE_WORD, SULFATE_WORD, _terminal_acid_oxygens
    from .phosphorus import _p_ester_owner_group

    anion_atom = mol.GetAtomWithIdx(anion_idx)
    if anion_atom.GetSymbol() != 'O' or anion_atom.GetFormalCharge() >= 0:
        return ''
    central_candidates = list(anion_atom.GetNeighbors())
    if len(central_candidates) != 1:
        return ''
    central = central_candidates[0]
    if central.GetSymbol() not in ('P', 'S') or central.GetFormalCharge() != 0 \
            or central.IsInRing():
        return ''
    central_idx = central.GetIdx()

    accounted = {central_idx}
    ester_oxygens, carbon_on_p = [], []
    dbl_oxo = 0
    for b in central.GetBonds():
        nb = b.GetOtherAtom(central)
        bt = b.GetBondType()
        sym = nb.GetSymbol()
        if bt == Chem.BondType.DOUBLE:
            if sym != 'O':
                return ''                          # P=S / P=C / S=C -> thio, defer
            dbl_oxo += 1
            accounted.add(nb.GetIdx())
            continue
        if bt != Chem.BondType.SINGLE:
            return ''
        if sym == 'C' and central.GetSymbol() == 'P' and not carbon_on_p:
            carbon_on_p.append(nb.GetIdx())        # R-P: a phosphonic monoester (``phosphonate_zwitterion_name``)
            continue
        if sym != 'O':
            return ''                              # P-N / a second P-C / S-C -> defer
        others = [x for x in nb.GetNeighbors() if x.GetIdx() != central_idx]
        if not others:
            # A terminal O: the counted [O-], a second [O-] (dianion), or a
            # free -OH. A bare terminal O with neither charge nor H is
            # ambiguous -> defer.
            if nb.GetFormalCharge() == 0 and nb.GetTotalNumHs() == 0:
                return ''
            accounted.add(nb.GetIdx())
        elif len(others) == 1 and others[0].GetSymbol() == 'C' \
                and nb.GetFormalCharge() == 0:
            ester_oxygens.append(nb.GetIdx())      # -O-C ester owner
            accounted.add(nb.GetIdx())
        else:
            return ''                              # P-O-P bridge / charged owner O -> defer

    if carbon_on_p:
        return (phosphonate_zwitterion_name(mol, cation_idx, central_idx, ester_oxygens[0], carbon_on_p[0])
                if len(ester_oxygens) == 1 and dbl_oxo == 1 else '')
    if len(ester_oxygens) == 2:
        return phosphodiester_zwitterion_name(mol, cation_idx, central_idx, ester_oxygens)
    if len(ester_oxygens) != 1:
        return ''                                  # need exactly one ester owner
    ester_o_idx = ester_oxygens[0]

    required_dbl_oxo = 2 if central.GetSymbol() == 'S' else 1
    if dbl_oxo != required_dbl_oxo:
        return ''

    prot, _anion_n = _terminal_acid_oxygens(mol, central_idx, ester_o_idx)
    word_table = SULFATE_WORD if central.GetSymbol() == 'S' else PHOSPHATE_WORD
    word = word_table.get(prot)
    if not word:
        return ''

    got = _p_ester_owner_group(mol, ester_o_idx, central_idx)
    if not got:
        return ''
    owner, owner_frag = got
    if not owner or owner == 'substituent' or not isinstance(owner, str):
        return ''
    if cation_idx not in owner_frag:
        return ''                                  # cation not on the owner arm -> defer
    if any(mol.GetAtomWithIdx(i).GetFormalCharge() < 0 for i in owner_frag):
        return ''                                  # an anion on the owner arm ('carboxy' for a carboxylate): its own route

    accounted |= owner_frag
    if accounted != set(range(mol.GetNumAtoms())):
        return ''                                  # atom-coverage guard -- never drop an atom

    return f'{owner} {word}'


def _atom_coverage_ok_for_polyacid_zwitterion(mol, cation_idx: int,
                                              parent_attach_idx: int,
                                              anion_idxs: list) -> bool:
    """Finding A (a phase review) -- atom-coverage guard for
    ``_name_polyacid_zwitterion``.

    That function severs the cation and names the poly-acid parent, but its
    ``parent_attach_idx`` is computed from the shortest path to ``anions[0]``
    ONLY. Its own docstring scopes the cation to "a protonated amine OR
    quaternary onium" -- a quaternary onium can carry MULTIPLE branches, so if
    a second (or third) carboxylate sat on a DIFFERENT branch than
    ``anions[0]``, that atom would be discarded with the cation fragment by
    ``_sever_cation_build_anion_parent`` -- a silent atom/charge drop never
    asserted internally (only the outer /OPSIN gate would eventually
    catch the resulting wrong molecule).

    Mirror ``_name_ester_anion_zwitterion``'s ``accounted`` discipline
    (-519 above): split the molecule at the SAME bond
    ``_sever_cation_build_anion_parent`` is about to cut and require every
    anion atom to land in the fragment that does NOT contain the cation --
    the severed-parent fragment atoms union the cation-side fragment atoms is
    ALWAYS every atom of the molecule (``RemoveBond`` drops no atom, only
    splits connectivity), so "every anion is on the parent side" is the whole
    coverage guarantee. Returns False (fail closed) if any anion is stranded
    on the cation side, or if the cut does not even disconnect the graph
    (e.g. a ring bridges the two atoms some other way) so no cation-free
    fragment exists at all.
    """
    rw = Chem.RWMol(mol)
    bond = rw.GetBondBetweenAtoms(cation_idx, parent_attach_idx)
    if bond is None:
        return False
    rw.RemoveBond(cation_idx, parent_attach_idx)
    frag_idx_tuples = Chem.GetMolFrags(rw.GetMol(), asMols=False, sanitizeFrags=False)
    cation_side = None
    for fr_idxs in frag_idx_tuples:
        if cation_idx in fr_idxs:
            cation_side = set(fr_idxs)
            break
    if cation_side is None:
        return False  # unreachable in practice (cation_idx is always in SOME fragment); fail closed
    return not any(idx in cation_side for idx in anion_idxs)


def _is_primary_protonated_amine(atom) -> bool:
    """True for a PRIMARY protonated amine ``-NH3+``: N, charge +1, three H and
    exactly one heavy neighbour (the scope of the azaniumyl builder
    ``_name_primary_amine_azaniumyl_zwitterion``, which names it from the
    neutral amine name)."""
    if (atom.GetSymbol() != 'N' or atom.GetFormalCharge() != 1
            or atom.GetTotalNumHs() != 3):
        return False
    return sum(1 for nb in atom.GetNeighbors() if nb.GetSymbol() != 'H') == 1


def _dicarboxylate_parent_chain(mol, anion_idxs):
    """The acyclic parent chain of a DI-carboxylate anion: the atoms of the
    shortest path between the two carboxyl carbons (both ends included), or
    None when the anions are not exactly two carboxylates on two distinct
    acyclic carbons joined by an acyclic path.

    For an acyclic dicarboxylic acid the principal chain is this path
    (the chain carries both suffix groups``-dioic acid``
    counts the two carboxyl carbons as chain atoms), so an atom off this path
    is an atom of a SUBSTITUENT of the parent chain, not a parent atom.
    """
    from rdkit.Chem import rdmolops
    carbons = []
    for idx in anion_idxs:
        heavy = [n for n in mol.GetAtomWithIdx(idx).GetNeighbors()
                 if n.GetSymbol() != 'H']
        if len(heavy) != 1 or heavy[0].GetSymbol() != 'C':
            return None
        carbons.append(heavy[0].GetIdx())
    if len(set(carbons)) != 2:
        return None
    path = rdmolops.GetShortestPath(mol, carbons[0], carbons[1])
    if not path or any(mol.GetAtomWithIdx(a).IsInRing() for a in path):
        return None
    return frozenset(path)


def _severed_side(mol, keep_idx: int, cut_idx: int):
    """Atom indices on the ``cut_idx`` side of the bond ``keep_idx``-``cut_idx``
    (the fragment holding ``cut_idx`` once that bond is removed), or None when
    the bond is absent or the cut leaves the graph connected (ring bond)."""
    rw = Chem.RWMol(mol)
    if rw.GetBondBetweenAtoms(keep_idx, cut_idx) is None:
        return None
    rw.RemoveBond(keep_idx, cut_idx)
    for fr in Chem.GetMolFrags(rw.GetMol(), asMols=False, sanitizeFrags=False):
        if cut_idx in fr:
            return None if keep_idx in fr else frozenset(fr)
    return None


def _name_polyacid_zwitterion(mol, cations: list, anions: list, style: str) -> str:
    """generalized to a MULTI-carboxylate anion parent (a phase).

    A single cation (protonated amine or quaternary onium) riding on a
    POLY-carboxylate parent -- >= 2 ``-C(=O)[O-]`` groups on one acyclic
    skeleton, e.g. the glutamate zwitterion anion
    ``[NH3+]C(CCC(=O)[O-])C(=O)[O-]`` -> ``2-azaniumylpentanedioate`` (RT-
    verified 2026-08-17) -- mirrors the established single-anion
    branch below (sever the cation -> neutralize EVERY anion in place ->
    re-enter the full pipeline -> convert the resulting polyacid name via the
    SAME ``name_carboxylate_anion`` transform that already turns
    ``'pentanedioic acid'`` into ``'pentanedioate'``), generalized from
    exactly-one to >= 2 carboxylate anions.

    Deliberately WITHOUT the single-anion branch's protonated-amine defer
    (``_route_zwitterion`` below): that defer exists because a
    MONO-carboxylate protonated-amine zwitterion has an established
    retained/neutral-form name (glycine, GABA, ...) reachable via the legacy
    amino-acid-zwitterion path. A >= 2-carboxylate one does not --
    ``_name_amino_acid_zwitterion``'s neutral-form dispensation is licensed
    only for the monoamino MONOcarboxylic Table-10.4 amino acids,
    so for a diacid amino acid the systematic azaniumyl-prefixed acid-anion
    form built here IS the name (and the neutral 'glutamic acid'/'aspartic
    acid' fallback the legacy path might otherwise reach is a DIFFERENT,
    lower-charge molecule the outer /net-charge check would reject
    anyway).

    SCOPE (fail-closed on anything else, per invariant "0-wrong ABSOLUTE"):
    exactly 1 cation, >= 2 anions, EVERY anion classified 'carboxylate' (a
    mixed carboxylate + sulfonate/alkoxide/etc. zwitterion declines), the
    cation NOT a ring atom (a ring-skeletal cation is out of scope
    here), and a real severable cation-attach bond. Returns '' on any decline
    -- the caller falls through to the existing exactly-one-anion scope check
    and the legacy amino-acid-zwitterion path, unchanged. 0 behaviour change
    for anything but this new multi-carboxylate shape; the top-level
    /OPSIN gate is the final backstop as elsewhere in this module.
    """
    from rdkit.Chem import rdmolops

    if len(cations) != 1 or len(anions) < 2:
        return ''
    if any(classify_anion(mol, a) != 'carboxylate' for a in anions):
        return ''  # mixed anion types -> out of scope, decline

    cation_idx = cations[0]['atom_idx']
    cation_atom = mol.GetAtomWithIdx(cation_idx)
    if cation_atom.IsInRing():
        return ''  # skeletal cation -> out of scope here (defer)

    anion_idx0 = anions[0]['atom_idx']
    path = rdmolops.GetShortestPath(mol, cation_idx, anion_idx0)
    if len(path) < 2:
        return ''
    parent_attach_idx = path[1]  # the cation neighbour leading into the parent
    anion_atom_idxs = [a['atom_idx'] for a in anions]

    # The composition below, ``{locant}-{prefix}{parent anion name}``, is right
    # only when the prefix substitutes the PARENT CHAIN and the parent carries
    # no other prefix. For an acyclic dicarboxylate both are structural facts:
    # the parent chain is the path between the two carboxyl carbons
    # (``_dicarboxylate_parent_chain``). When the cation's neighbour is OFF that
    # chain, the cation rides on a substituent ARM ([NH3+]CH2- on C2 of
    # butanedioate): severing only the cation would leave the arm's carbons in
    # the parent ('methylbutanedioic acid') and the composition would read
    # '3-azaniumylmethylbutanedioate' -- a compound prefix without its
    # enclosing marks and with the locant of the wrong atom. The arm is then
    # severed as a whole at the chain atom and named as one compound prefix
    # (/ '[(trimethylazaniumyl)methyl]'). A PRIMARY -NH3+ on
    # an arm is left to the builder below
    # (``_name_primary_amine_azaniumyl_zwitterion``), which names it from the
    # neutral amine name ('2-(aminomethyl)butanedioic acid' ->
    # '2-(azaniumylmethyl)butanedioate', the 'azaniumylmethyl' spelling).
    # The arm is named by the substituent namer. A carbon-substituted N+ is
    # labelled below the PIN there (``record_amine_cation_prefix``: its PIN form
    # is the '-aminiumyl' one), which also covers the
    # amidinium arm, whose onium composer writes the compound N-substituent
    # without marks ('diaminomethylideneazaniumyl'
    # "(chloromethyl)(methyl)silane (PIN)"), recorded in TRIAGE.
    chain = _dicarboxylate_parent_chain(mol, anion_atom_idxs)
    sever_from, sever_at = cation_idx, parent_attach_idx
    cat_prefix = ''
    if chain is not None and parent_attach_idx not in chain:
        if _is_primary_protonated_amine(cation_atom):
            return ''
        on_chain = [k for k, a in enumerate(path) if a in chain]
        if not on_chain or on_chain[0] < 2:
            return ''
        sever_at = path[on_chain[0]]          # the chain atom carrying the arm
        sever_from = path[on_chain[0] - 1]    # the arm's root atom
        arm = _severed_side(mol, sever_at, sever_from)
        if arm is None or cation_idx not in arm:
            return ''
        from ..assembly.substituent_enumerator import name_substituent
        try:
            arm_token = name_substituent(mol, arm, sever_from)
        except Exception:  # noqa: BLE001 - a producer bug must degrade, not crash
            return ''
        if not isinstance(arm_token, str) or not arm_token or arm_token == 'substituent':
            return ''
        cat_prefix = arm_token
    if not _atom_coverage_ok_for_polyacid_zwitterion(
            mol, sever_from, sever_at, anion_atom_idxs):
        return ''  # Finding A: an anion is stranded on the cation side of the
                   # severed bond -> would be silently dropped -- fail closed
    if chain is not None:
        # The parent must be the BARE chain: every heavy atom of the component
        # that stays on the parent side is a chain atom or an oxygen of one of
        # the two carboxyl carbons. Otherwise the parent name carries a prefix
        # of its own and the cation prefix cannot simply be put in front of it
        # (alphanumerical order, locants).
        cation_side = _severed_side(mol, sever_at, sever_from)
        if cation_side is None:
            return ''
        ends = {nb.GetIdx() for idx in anion_atom_idxs
                for nb in mol.GetAtomWithIdx(idx).GetNeighbors()
                if nb.GetSymbol() == 'C'}
        component = next(fr for fr in Chem.GetMolFrags(mol, asMols=False,
                                                        sanitizeFrags=False)
                         if sever_at in fr)
        for i in component:
            atom = mol.GetAtomWithIdx(i)
            if i in cation_side or i in chain or atom.GetAtomicNum() == 1:
                continue
            if atom.GetSymbol() == 'O' and any(
                    nb.GetIdx() in ends for nb in atom.GetNeighbors()):
                continue
            return ''
        locant_atom = sever_at
    else:
        locant_atom = parent_attach_idx

    if not cat_prefix:
        from ..assembly.substituent_naming import cation_to_prefix
        cat_prefix = cation_to_prefix(mol, cation_idx, parent_attach_idx)
    if not cat_prefix:
        return ''  # ylide / non-N onium / unnameable -> honest-fail

    parent_smi = _sever_cation_build_anion_parent(mol, sever_from, sever_at)
    if not parent_smi:
        return ''
    try:
        neutral_name = _reenter(parent_smi, style)
    except (RecursionError, ValueError, RuntimeError):
        return ''
    if not neutral_name or _is_malformed_parent(neutral_name):
        return ''

    from .ions import name_carboxylate_anion
    parent_anion_name = name_carboxylate_anion(neutral_name)
    if not parent_anion_name:
        return ''

    # Attachment locant: the MINIMUM candidate over every carboxyl anchor (the
    # severed-cation parent is numbering-symmetric with no other substituent to
    # break the tie -- lowest locants picks the smaller end).
    locant_prefix = ''
    attach_locant = _attachment_locant_on_polyacid_parent(
        mol, anion_atom_idxs, locant_atom)
    if attach_locant is not None and attach_locant >= 2:
        if _parent_has_chain_locants(parent_anion_name):
            locant_prefix = f'{attach_locant}-'
        else:
            # Finding B (a phase review): the parent-anion name is not a
            # form `_parent_has_chain_locants` recognizes (e.g. a 3+-carboxylate
            # `...tricarboxylate` from `name_carboxylate_anion` -- --
            # which matches none of anoate/enoate/ynoate/dioate). A required
            # locant (>= 2, so omitting it is NOT one of the
            # licences) would then silently stay uncited, letting OPSIN default
            # the azaniumyl onto the wrong ring/chain position (is
            # deny-by-default). Fail closed rather than ship an unlocanted
            # prefix on a parent form this producer cannot locant correctly.
            return ''

    # a SIMPLE (unsubstituted) prefix like a bare protonated-amine
    # 'azaniumyl' is cited WITHOUT enclosing marks (BB '2-aminopentanedioic
    # acid (PIN)' pattern -- no parens around 'amino'); a COMPOUND/substituted
    # one (a quaternary 'trimethylazaniumyl') still takes them, matching the
    # established single-anion branch's ``({cat_prefix})`` convention below.
    # Reuse the general compound/complex test rather than a new ad hoc rule.
    from ..assembly.naming_utils import enclose_if_compound
    enclosed_cat_prefix = enclose_if_compound(cat_prefix)
    composed = f'{locant_prefix}{enclosed_cat_prefix}{parent_anion_name}'

    # Defensive: never ship a malformed composition where the prefix glues
    # directly onto a parent locant with no separator (mirrors the
    # single-anion branch's identical guard below).
    from ..assembly.naming_utils import _STEREO_PAREN_RE
    _after = _STEREO_PAREN_RE.sub('', parent_anion_name, count=1).lstrip('-')
    if not locant_prefix and _after[:1].isdigit():
        return ''
    return composed


# =============================================================================
# charged Slice B — primary protonated-amine azaniumyl PIN.
#
# (the Blue Book item (e)): a zwitterion whose ionic centres sit
# in ONE parent is NOT named as a neutral suffix-bearing compound; its PIN is the
# IONIC form -- the ANION is the parent (keeps its -oate/... suffix) and each
# protonated-amine CATION becomes an ``azaniumyl`` substituent prefix (two or
# more of the same kind -> ``bis(azaniumyl)`` / ``tris(azaniumyl)``).
#
# The betaine SEVER path below cannot serve a PRIMARY amino-acid
# zwitterion: severing the -NH3+ and capping its carbon with H DESTROYS the alpha
# stereocentre, so it can never spell the ``(2R)``/``(2S)`` descriptor the ionic
# PIN needs (measured: S-methylcysteine's C2 is a stereocentre only WHILE the N
# is attached). This builder instead NEUTRALIZES the whole zwitterion in place
# (-NH3+ -> -NH2, -COO- -> -COOH), names the neutral amino acid through the full
# pipeline (which keeps every stereocentre + numbering + substituent order),
# converts the acid to its carboxylate anion via the proven
# ``name_carboxylate_anion`` transform, and re-expresses the grouped ``amino``
# prefix as the ionic ``azaniumyl`` prefix. Replacing -NH2 by -NH3+ does not
# change the alpha carbon's CIP priorities, so the descriptor is invariant
# between the two forms (verified: the neutral and ionic InChIKeys share the same
# stereo layer). Every emission is full-InChIKey RT-gated (charges + stereo), so
# a wrong transform / wrong descriptor / dropped charge fails CLOSED (0-wrong).
# =============================================================================

# Simple multiplying prefix (di/tri/...) that the neutral namer uses to group
# identical detachable ``amino`` prefixes, and the multiplicative prefix
# (bis/tris/...) that the azaniumyl ionic prefix takes instead (
# ``bis``/``tris`` are used before a substituted/parenthesised substituent group
# name; ``2,5-bis(azaniumyl)pentanoate`` is OPSIN-RT verified).
_SIMPLE_MULTIPLIER = multiplier_table(6, one='')
_MULTIPLICATIVE_PREFIX = multiplier_table(6, kind='complex')


def _full_inchikey_rt_ok(mol, name: str) -> bool:
    """0-wrong gate for the azaniumyl builder: OPSIN-parse ``name`` and require
    its FULL standard InChIKey (constitution + net charge + stereo) to equal the
    input's, the same radical graph, and the same protonation sites (the key's
    mobile /p layer does not place a hydron). Fail CLOSED on a missing jar / parse failure / any mismatch. This is
    the producer's OWN backstop, independent of the namer's gate (which is
    constitution-only on the default path and would miss a wrong descriptor or a
    neutralised net charge) -- mirrors ``added_carbon_parent._whole_name_stereo_ok``.
    """
    from ..namer import _validity_gate_name_to_smiles
    from ..validation.read_back_policy import reading_for
    from ..validation.twin_spellings import opsin_spelling
    with reading_for(mol):      # a radical fragment of a closed-shell input keeps its '-yl' names
        # a PIN spelling OPSIN has no grammar for is read as its twin ('(N,N-dimethylmethanaminiumyl)' as '(trimethylazaniumyl)')
        smi = _validity_gate_name_to_smiles(name) or _validity_gate_name_to_smiles(opsin_spelling(name))
    if not smi:
        return False
    parsed = Chem.MolFromSmiles(smi)
    if parsed is None:
        return False
    try:
        if Chem.MolToInchiKey(parsed) != inchikey_of(mol):
            return False
    except Exception:
        return False
    # An equal full key is not enough for a radical (it encodes neither radical
    # electrons nor bond order): validation/radical_identity.py; nor for a
    # protonated atom (the key's /p layer does not say which atom carries the
    # hydron): validation/protonation_identity.py.
    from ..validation.protonation_identity import protonation_site_verdict
    from ..validation.radical_identity import radical_identity_verdict
    in_smi = Chem.MolToSmiles(mol)
    return (radical_identity_verdict(in_smi, smi) != "mismatch"
            and protonation_site_verdict(in_smi, smi, name) != "mismatch")


def _iminide_omit_locants(name: str, mol) -> str:
    """locant omission for an ``-iminide`` anion name -- RE-ANCHORED and
    full-InChIKey RT-AUDITED, so it can never change the structure (0-wrong).

    The ``=N-`` anion nitrogen carries NO substitutable hydrogen, which unlocks two
    licences the NEUTRAL imine name cannot claim (its ``=NH`` is a second
    kind of substitutable H):

      * the imine-position suffix locant drops -- ``butan-1-iminide`` ->
        ``butaniminide`` (the Blue Book, the terminal ``=N`` group, family);
      * the substituent locants on the sole heteroatom parent centre drop when that
        centre carries the only kind of substitutable H:
        ``P,P,P-trimethyl-λ5-phosphaniminide`` -> ``trimethyl-λ5-phosphaniminide``
        (the Blue Book). Contrast the NEUTRAL ``As,As,As-trimethyl-λ5-arsanimine``
        (the Blue Book), which KEEPS them because its ``N-H`` is a second kind of H.

    Only these two structurally-licensed patterns are stripped (never an arbitrary
    locant), and EVERY candidate is verified with :func:`_full_inchikey_rt_ok`, so a
    strip that would change the molecule -- an internal ``butan-2-iminide`` collapsing
    to the position-1 default ``butaniminide`` -- is REJECTED and the locanted form is
    kept. Returns the maximally-omitted RT-verified name, or ``name`` unchanged (which
    is itself RT-valid, so the row still ships as RIGHT-molecule).
    """
    import re
    if not name.endswith('iminide'):
        return name
    candidates = [name]
    # (a) drop the numeric imine-position suffix locant: '...-<n>-iminide'.
    a = re.sub(r'-\d+-iminide$', 'iminide', name)
    if a != name:
        candidates.append(a)
    # (b) drop a leading run of identical element locants on the parent centre
    #     ('P,P,P-'/'As,As,As-'): a capitalised element token repeated and joined
    #     by commas. Substituent prefixes are lowercase and descriptors start with
    #     '(', so a leading capitalised token is an element locant.
    for base in list(candidates):
        b = re.sub(r'^([A-Z][a-z]?)(?:,\1)*-', '', base)
        if b != base and b not in candidates:
            candidates.append(b)
    # Prefer the maximally-omitted form that still RT-matches the input EXACTLY.
    for cand in sorted(candidates, key=len):
        if _full_inchikey_rt_ok(mol, cand):
            return cand
    return name


def _amino_prefix_to_azaniumyl(anion_name: str, n: int) -> str:
    """Re-express the grouped neutral ``amino`` prefix of a carboxylate-anion name
    as the ionic ``azaniumyl`` prefix. ``n`` = the number of primary
    protonated amines.

    Re-anchored, not blind string surgery: the builder's scope guarantees the
    molecule carries EXACTLY ``n`` nitrogen atoms, all primary -NH3+, so the
    neutral name contains exactly one detachable amino cluster -- ``amino``
    (n=1) or ``{di|tri|...}amino`` (n>=2) -- and no other occurrence of the
    substring. Swap that single locanted token for ``azaniumyl`` (n=1) or
    ``{bis|tris|...}(azaniumyl)`` (n>=2), preserving its locant set. Returns ''
    (fail-closed) if the expected token is absent or ambiguous; the caller then
    abstains. The whole result is full-InChIKey RT-gated by the caller.
    """
    simple = _SIMPLE_MULTIPLIER.get(n)
    if simple is None:
        return ''
    token = simple + 'amino'
    if n == 1:
        repl = 'azaniumyl'
    else:
        mult = _MULTIPLICATIVE_PREFIX.get(n)
        if not mult:
            return ''
        repl = mult + '(azaniumyl)'
    # The token must appear exactly once and be a STANDALONE detachable prefix,
    # not a substring inside a larger token (e.g. a compound '...ylamino'): reject
    # only when the char immediately before it is a LETTER. Both start-of-name
    # (idx == 0, an UNLOCANTED amino such as glycine's ``aminoacetate``) and a
    # preceding locant separator ('-', e.g. ``2,3-diamino...``) are valid prefix
    # boundaries. The whole result is full-InChIKey RT-gated by the caller.
    if anion_name.count(token) != 1:
        return ''
    idx = anion_name.find(token)
    if idx > 0 and anion_name[idx - 1].isalpha():
        return ''
    return anion_name[:idx] + repl + anion_name[idx + len(token):]


def _name_primary_amine_azaniumyl_zwitterion(mol, cations, anions, style) -> str:
    """azaniumyl PIN for a PRIMARY protonated-amine zwitterion
    (net-zero amino-acid-shaped OR net-charged mixed-sign, e.g. a protonated
    diamino-acid). The anion is the parent, each -NH3+ an ``azaniumyl`` prefix.

    SCOPE (fail-closed '' on anything else -> caller falls through unchanged):
      * every cation is a PRIMARY protonated ammonium -NH3+ (N, +1, 3 H, bonded
        to exactly one heavy atom) -- quaternary betaines keep the SEVER path;
      * EVERY nitrogen in the molecule is one of those cations (so the neutral
        name has exactly one grouped ``amino`` prefix and no stray N token);
      * every anion is a carboxylate (the ``name_carboxylate_anion`` transform);
      * any cation/anion counts. ``_route_zwitterion`` tries
        ``_name_polyacid_zwitterion`` first, so the 1-cation/>=2-anion region
        reaches this builder only when that sever path declined -- e.g. the
        -NH3+ rides on a substituent ARM of the dicarboxylate chain
        ([NH3+]CH2- on butanedioate), which the sever path hands over because
        this builder spells the arm from the neutral amine name
        ('2-(aminomethyl)butanedioic acid' -> '2-(azaniumylmethyl)butanedioate').

    All four RT-verified targets are carboxylate; a sulfinate/sulfonate amino
    acid is out of scope here (declines -> abstain) and is left for a later
    widening. Every emission is full-InChIKey RT-gated.
    """
    if not cations or not anions:
        return ''
    # Every cation a primary protonated ammonium -NH3+.
    if not all(_is_primary_protonated_amine(mol.GetAtomWithIdx(c['atom_idx']))
               for c in cations):
        return ''
    # No OTHER nitrogen -> the neutral name's only detachable N prefix is the
    # grouped ``amino`` cluster (guards the re-expression against a stray amino).
    n_nitrogen = sum(1 for a in mol.GetAtoms() if a.GetSymbol() == 'N')
    if n_nitrogen != len(cations):
        return ''
    # Every anion a carboxylate.
    if any(classify_anion(mol, a) != 'carboxylate' for a in anions):
        return ''

    n = len(cations)
    from .salts import _neutralize_zwitterion
    neutral = _neutralize_zwitterion(mol)
    if neutral is None:
        return ''
    neutral_smi = Chem.MolToSmiles(neutral, canonical=True)
    if not neutral_smi:
        return ''
    from ..assembly.naming_utils import amino_cited_as_azaniumyl
    from .amino_acids import retained_amino_acid_names_left_out
    try:
        # the neutral name is ordered and numbered for the ion's prefix, and is the systematic one ('aminoacetic acid')
        with amino_cited_as_azaniumyl(), retained_amino_acid_names_left_out():
            neutral_name = _reenter(neutral_smi, style)
    except (RecursionError, ValueError, RuntimeError):
        return ''
    if not neutral_name or _is_malformed_parent(neutral_name):
        return ''

    from .ions import name_carboxylate_anion
    anion_name = name_carboxylate_anion(neutral_name)
    if not anion_name:
        return ''

    composed = _amino_prefix_to_azaniumyl(anion_name, n)
    if not composed:
        return ''

    # 0-wrong: full-InChIKey RT gate (charges + stereo). Never ship on a mismatch.
    if not _full_inchikey_rt_ok(mol, composed):
        return ''
    return composed


def _zwitterion_name(mol, sites, style: str) -> str:
    """The name of a zwitterion: the route's (anion as the parent, the cation a prefix) while it reads back,
    else the azanide parent's where the anion is a nitrogen centre (``_zwitterion_azanide_parent``), else the route's
    name, which the gate then judges as it always did. The route spells the composed name of a chain amine anion that
    already carries prefixes ('N-methylethan-1-aminide') without the merged citation of both prefix lists, and the
    azanide of the groups names that anion by the groups."""
    name = _route_zwitterion(mol, sites, style)
    if name and _full_inchikey_rt_ok(mol, name):
        return name
    return (_zwitterion_azanide_parent(mol, sites, style)
            or fully_ionised_azaniumyl_zwitterion(mol, sites['cations'], sites['anions'], style) or name)


def _zwitterion_azanide_parent(mol, sites, style: str) -> str:
    """INTRODUCTION (the Blue Book): "in zwitterionic compounds anionic centers ... become the
    parent structure, into which the cationic part is substituted". A zwitterion whose ONE anion is a nitrogen
    centre of an amide, sulfonamide or amine (``-[N-]-``, ``=[N-]``) is the azanide / aminide of its groups, and
    every cation sits in one of them as an 'azaniumyl' / '-ium-yl' prefix (``cation_to_prefix``, CATIONIC
    PREFIX NAMES): the sulfonamide anion with an ammonium on its other arm is
    ``[2-(azaniumyl)ethyl](methanesulfonyl)azanide``. The azanide of the groups is what builds the single amine
    anion (``_aminide_alternative``); GUARD 4 declines every anion that is no carboxylate, so this builds only
    what was a decline, and its name is read back to the full InChIKey, charges included. '' on any decline."""
    anions, cations = sites['anions'], sites['cations']
    if len(anions) != 1 or not cations:
        return ''
    if classify_anion(mol, anions[0]) not in ('aminide', 'acyl_azanide', 'iminide'):
        return ''
    if mol.GetAtomWithIdx(anions[0]['atom_idx']).GetSymbol() != 'N':
        return ''
    name = _aminide_alternative(mol, sites, style)
    if name:   # the Blue Book gives no zwitterion of an amide or sulfonamide anion: the name is valid, no PIN
        from ..metrics.provenance import record_non_pin_fragment
        record_non_pin_fragment(name)
    return name


def _route_zwitterion(mol, sites, style: str) -> str:
    """GUARD 4: zwitterion anion-is-parent override.

    (verbatim): "anionic centers ... become the parent structure, into
    which the cationic part is substituted." So: FORCE the anion as the parent.

    - (cation on a DIFFERENT parent, e.g. the betaine quaternary
      ammonium): name the anion parent (neutralize ALL charges -> re-enter ->
      re-apply the anionic suffix) and PREFIX the structured cation-substituent
      ``(…azaniumyl)`` produced by ``cation_to_prefix``.
    - (cation INSIDE the anion's parent hydride, e.g. ring N+ of a
      pyridinium-2-carboxylate): the cation is kept on the parent as an ``-ium``
      suffix, NOT a prefix -> DEFER to the legacy path (returns '' here so the
      existing pipeline names it; route_charged does not own the skeletal-ium
      cumulative-suffix construction this plan — honest scope boundary).

    Sequencing: amino-acid zwitterions + betaines first. Ylides /
    amine-oxides / 1,n-dipolar are out of scope -> '' (honest-fail).

    Returns the IUPAC name, or '' to fall through to the legacy path.
    """
    from rdkit.Chem import rdmolops

    cations = sites['cations']
    anions = sites['anions']

    # a phase B1 (choline-family acid-ester-anion zwitterion):
    # a cation sitting INSIDE the ester-owner arm R of a P/S oxoacid mono-ester
    # anion (e.g. R-O-SO3[-], R = 2-(trimethylazaniumyl)ethyl -> choline
    # sulfate). Tried FIRST, before the single-cation/single-anion scope check
    # below, because `get_ion_sites` is per-ATOM: a mono-ester phosphate
    # DIANION (R-O-PO3^2-) surfaces as TWO independent anion "sites" (each
    # [O-] its own atom) even though it is ONE acid-ester anion functional
    # group -- GUARD 2's ionic-center-count-first philosophy already documented
    # above (a multi-center anion on one FG is one named entity, not per-atom).
    # `_name_ester_anion_zwitterion`'s own shape + atom-coverage validation
    # declines ('') anything that is not a clean single-cation, single-P/S-
    # centre mono-ester, so this is a pure ADD: every existing zwitterion class
    # (carboxylate betaine, amino-acid, ring carboxylate, ...) has an anion
    # whose sole neighbour is a carbon, so `central.GetSymbol() not in ('P',
    # 'S')` declines INSTANTLY and falls through unchanged to the scope check
    # and legacy paths below -- 0 behaviour change for anything but the new
    # shape.
    if len(cations) == 1 and len(anions) >= 1:
        est_name = _name_ester_anion_zwitterion(
            mol, cations[0]['atom_idx'], anions[0]['atom_idx'])
        if est_name:
            return est_name

    # a phase (generalized to a MULTI-carboxylate anion parent):
    # a single non-ring cation (protonated amine or quaternary onium) riding
    # on a POLY-carboxylate anion parent -- e.g. the glutamate/aspartate
    # zwitterion anion [NH3+]C(CCC(=O)[O-])C(=O)[O-] -> 2-azaniumylpentane-
    # dioate. Tried BEFORE the exactly-one-anion scope check below (which
    # would otherwise decline this shape outright): `_name_polyacid_zwitterion`
    # self-validates the shape (single non-ring cation, EVERY anion a
    # carboxylate) and returns '' on anything else, so this is a pure ADD --
    # 0 behaviour change for the established single-anion amino-acid / betaine
    # majority.
    if len(cations) == 1 and len(anions) >= 2:
        poly_name = _name_polyacid_zwitterion(mol, cations, anions, style)
        if poly_name:
            return poly_name

    # charged Slice B: PRIMARY protonated-amine azaniumyl PIN.
    # Handles the two shapes the sever paths above cannot: (a) a single-cation
    # single-anion amino acid whose alpha stereocentre must survive into the
    # ``(2R)-2-azaniumyl...oate`` descriptor (severing destroys it), and (b) a
    # MULTI-cation / net-charged protonated diamino-acid -> ``bis(azaniumyl)``.
    # Self-validates its scope (primary -NH3+ only, no other N, carboxylate
    # anions, counts disjoint from the polyacid region above) and full-InChIKey
    # RT-gates every emission, so this is a pure ADD: a quaternary betaine
    # (0 H on N) declines instantly and falls through to the sever paths below,
    # 0 behaviour change for the established betaine/choline majority.
    azm = _name_primary_amine_azaniumyl_zwitterion(mol, cations, anions, style)
    if azm:
        return azm

    # Scope: exactly one cationic and one anionic center (the amino-acid /
    # betaine majority). Multi-center dipolar zwitterions are deferred.
    if len(cations) != 1 or len(anions) != 1:
        return ''

    cation_idx = cations[0]['atom_idx']
    anion_idx = anions[0]['atom_idx']
    cation_atom = mol.GetAtomWithIdx(cation_idx)

    # F- (DD3): the cationic centre is a RING atom skeletal to the
    # anion's parent ring (the ring N+ of a pyridinium carboxylate). It is kept on
    # the parent as an -ium suffix and combined with the anion's -carboxylate into
    # the cumulative '<ring>-<N-locant>-ium-<carboxyl-locant>-carboxylate' (cation
    # cited before anion). Previously deferred (the line-413 skeletal check below
    # returned ''), which let the legacy path neutralize it to 'nicotinic acid'
    # (charge dropped). Attempt this BEFORE the protonated-amine defer (a
    # protonated ring N has totalH>0 and would otherwise be deferred). Fail-closed
    # ('' here) preserves every existing zwitterion (amino acid / betaine / ylide)
    # path: a non-ring cation, or a non-carboxylate anion, declines and falls
    # through to the established handling below. (The helper self-validates that
    # the cation is a ring atom AND the carboxylate hangs off that same ring;
    # _cation_is_skeletal_to_anion_parent is NOT a usable precondition here — it
    # inspects the anion's DIRECT neighbour, the exocyclic carboxyl carbon, which
    # is not a ring atom, so it returns False for exactly these molecules.)
    from .ions import emit_zwitterion_ring_carboxylate
    zwit = emit_zwitterion_ring_carboxylate(mol, cation_idx, anion_idx)
    if zwit:
        return zwit

    # SCOPE: this single-cation SEVER path (below) builds GUARD 4's
    # (azaniumyl) prefix for a QUATERNARY ammonium (0 H) betaine, whose severed
    # cation carbon is not a stereocentre. A PROTONATED amine (NH3+/NH2+/NH+, >0
    # H) whose azaniumyl PIN was buildable has ALREADY been named by
    # `_name_primary_amine_azaniumyl_zwitterion` above (charged Slice B,
    # — the stereo-preserving neutralize-in-place builder, tried
    # before the scope check). Reaching HERE with a protonated amine therefore
    # means that builder DECLINED (out of scope for it: a non-carboxylate anion,
    # a stray extra nitrogen, or a failed RT gate). The sever path cannot help
    # such a case (it would drop the alpha stereocentre), so defer to the legacy
    # path — which, on the DEFAULT tier, now abstains per (the neutral
    # form is not the PIN; salts.name_zwitterion best-effort-gates that fallback).
    if cation_atom.GetSymbol() == 'N' and cation_atom.GetTotalNumHs() > 0:
        return ''

    # cation skeletal to the anion's parent ring -> keep on parent as
    # an -ium suffix. route_charged does NOT build the cumulative ium+ate suffix
    # here; defer to the legacy path (honest scope boundary).
    if _cation_is_skeletal_to_anion_parent(mol, cation_idx, anion_idx):
        return ''

    # separable cation -> substituent prefix on the anion parent.
    # 1. The cation prefix (structured producer; '' on out-of-scope cation).
    path = rdmolops.GetShortestPath(mol, cation_idx, anion_idx)
    if len(path) < 2:
        return ''
    parent_attach_idx = path[1]  # the cation neighbour leading into the anion parent

    # SCOPE: GUARD 4 confidently handles the amino-acid / betaine majority
    # (a carboxylate anion) and clean hydroxy/thio anion parents. A phosphate /
    # sulfate ESTER oxygen ([O-] bonded to P or to an S that bears =O) is
    # mis-classified 'alkoxide' by classify_anion but is NOT a real alkoxide — a
    # large multifunctional phospholipid is out of scope -> decline so the
    # neutral-form path names it (honest-fail, not a malformed -olate).
    anion_atom = mol.GetAtomWithIdx(anion_idx)
    if anion_atom.GetSymbol() == 'O':
        for nb in anion_atom.GetNeighbors():
            if nb.GetSymbol() == 'P':
                return ''  # phosphate ester O- -> out of scope
            if nb.GetSymbol() == 'S' and any(
                    b.GetBondType() == Chem.BondType.DOUBLE
                    for b in nb.GetBonds()):
                return ''  # sulfate/sulfonate ester O- -> out of scope

    from ..assembly.substituent_naming import cation_to_prefix
    cat_prefix = cation_to_prefix(mol, cation_idx, parent_attach_idx)
    if not cat_prefix:
        return ''  # ylide / non-N onium / unnameable -> honest-fail

    # 2. The anion parent name (the anion is the parent). The cationic
    # part is a SEPARATE parent: SEVER the cation substituent from the
    # anion parent (break the cation-atom <-> parent_attach bond, cap the parent
    # side with H), keep ONLY the anion fragment, neutralize the anion, re-enter,
    # then re-apply the anionic suffix. (Neutralizing the quaternary cation in
    # place is impossible without breaking a bond — RDKit valence error — which
    # is exactly why demotes it to a prefix instead.)
    acls = classify_anion(mol, anions[0])

    parent_smi = _sever_cation_build_anion_parent(mol, cation_idx,
                                                  parent_attach_idx)
    if not parent_smi:
        return ''
    ring_attach_locant = _ring_attachment_locant_on_anion_parent(
        mol, anion_idx, cation_idx, parent_attach_idx)
    try:
        neutral_name = _reenter_anion_parent(parent_smi, style, ring_attach_locant is not None or acls == 'aminide')
    except (RecursionError, ValueError, RuntimeError):
        return ''
    if not neutral_name or _is_malformed_parent(neutral_name):
        return ''

    if acls == 'carboxylate':
        # CARBOXYLATE parent: use the proven retained-name-aware transform
        # (name_carboxylate_anion handles 'ic acid'->'ate' as well as
        # 'oic acid'->'oate': acetic acid->acetate, propanoic acid->propanoate),
        # exactly as the deferred-carboxylate anion path does. The generic
        # apply_ion_suffix_to_name map keys only 'oic acid'/'carboxylic acid' and
        # cannot convert the retained 'acetic acid'.
        from .ions import name_carboxylate_anion
        parent_anion_name = name_carboxylate_anion(neutral_name)
    else:
        anion_total_charge = sum(a['charge'] for a in anions)
        parent_anion_name = apply_ion_suffix_to_name(
            neutral_name, anion_total_charge,
            allowed_suffixes=_ANION_ALLOWED_SUFFIXES.get(acls),
        )
    if not parent_anion_name:
        return ''

    # 3. Compute the attachment locant on the anion parent chain (PIN cites all
    # locants — the contributor guide pitfall 3). For a carboxylate parent C1 is the carboxyl
    # carbon; the locant of the cation-substituent carbon = its bond distance
    # from the carboxyl carbon + 1. Omit only when the parent is too short for an
    # ambiguity (a 1-carbon attach on a 2-carbon acetate, where OPSIN's default
    # is already correct and the retained 'acetate' carries no chain locant).
    locant_prefix = _zwitterion_locant_prefix(
        mol, anion_idx, parent_attach_idx, parent_anion_name, ring_attach_locant, parent_smi)

    # 4. Compose: {locant}-(cation-prefix)anion-parent (— prefix the
    # cation to the anionic parent). Enclosing marks per (complex
    # prefix), in the nesting order when the prefix carries its own
    # marks: '[ethyldi(methyl)azaniumyl]acetate' (the Blue Book).
    from ..assembly.naming_utils import apply_enclosing_marks
    composed = _cite_cation_prefix(f'{locant_prefix}{apply_enclosing_marks(cat_prefix, -1)}', parent_anion_name)
    if composed:
        _record_ring_suffix_without_locant(composed, parent_anion_name, acls, ring_attach_locant)
    return composed


def _diazonium_sever_parts(mol, cation_idx: int):
    """Locate the three atoms of a terminal -N#N+/-N=N+ diazonium group given a
    cation N index: ``(proximal_n, terminal_n, parent_attach)`` — or ``None`` when
    the shape is not a genuine terminal diazonium.

    ``proximal_n`` is whichever N of the pair is directly bonded to the parent;
    ``terminal_n`` is the OTHER one (degree 1); ``parent_attach`` is the parent-
    hydride atom the group hangs off. Handles the resonance twin (charge drawn on
    the terminal N) exactly as ``_name_diazonium`` used to inline. Shared by
    ``_name_diazonium`` (single site) and ``_name_poly_diazonium`` (>= 2 sites)."""
    try:
        cat = mol.GetAtomWithIdx(cation_idx)
    except (RuntimeError, IndexError, OverflowError):
        return None
    diazo_n = None
    parent_attach = None
    for nb in cat.GetNeighbors():
        b = mol.GetBondBetweenAtoms(cation_idx, nb.GetIdx())
        if (nb.GetSymbol() == 'N' and b is not None
                and b.GetBondType() in (Chem.BondType.DOUBLE, Chem.BondType.TRIPLE)):
            diazo_n = nb.GetIdx()
        else:
            parent_attach = nb.GetIdx()
    if diazo_n is None:
        return None

    proximal_n, terminal_n = cation_idx, diazo_n
    if parent_attach is None:
        # Resonance-shifted twin: cation_idx has no non-N neighbour (the charge
        # sits on the TERMINAL N), so the parent-attachment atom is two bonds
        # away -- reached via diazo_n's other neighbour, making diazo_n PROXIMAL.
        dn = mol.GetAtomWithIdx(diazo_n)
        others = [nb.GetIdx() for nb in dn.GetNeighbors() if nb.GetIdx() != cation_idx]
        if len(others) != 1:
            return None
        parent_attach = others[0]
        proximal_n, terminal_n = diazo_n, cation_idx

    if mol.GetAtomWithIdx(terminal_n).GetDegree() != 1:
        return None
    return proximal_n, terminal_n, parent_attach


def _name_poly_diazonium(mol, cation_indices, style: str) -> str:
    """(the Blue Book): a poly-diazonium cation — >= 2 terminal -N#N+
    groups on ONE ring parent hydride — named ``<ring>-<locants>-bis(diazonium)``
    (``N#[N+]c1ccc([N+]#N)cc1`` -> ``benzene-1,4-bis(diazonium)``). Suffix
    multiplication with the COMPLEX multiplier (bis/tris), mirroring the single
    -diazonium append but citing an attachment locant per group.

    Sever every -N#N+ from the parent (cap each attachment carbon with H), keep
    ONE fragment carrying all attachment atoms, name that neutral ring parent,
    number the ring for lowest locants to the attachment SET
    (``_ring_locants_lowest_to_set``), and compose. SCOPE: a single monocyclic
    ring parent (the numbering helper fails closed on fused/multi rings). The
    composed name is then RT-gated (``_cation_name_rt_ok``) so any ring-numbering
    mismatch on an exotic heteroarene abstains rather than ships a wrong locant
    (0-wrong). Returns '' on any decline."""
    from ..assembly.naming_utils import COMPLEX_MULTIPLIERS
    from .ions import _ring_locants_lowest_to_set

    # 1. Sever parts for every diazonium; collect (proximal_n, parent_attach).
    cuts = []          # (proximal_n, parent_attach)
    attach_atoms = []  # parent-hydride atoms carrying a diazonium
    diazo_ns = set()   # every N of every -N#N+ group (to identify the parent frag)
    for cidx in cation_indices:
        parts = _diazonium_sever_parts(mol, cidx)
        if parts is None:
            return ''
        proximal_n, terminal_n, parent_attach = parts
        cuts.append((proximal_n, parent_attach))
        attach_atoms.append(parent_attach)
        diazo_ns.update((proximal_n, terminal_n))
    if len(set(attach_atoms)) != len(attach_atoms):
        return ''  # two groups on one atom -> out of scope

    # 2. Sever every group on ONE index-preserving RWMol, H-capping each attach.
    rw = Chem.RWMol(mol)
    for proximal_n, parent_attach in cuts:
        rw.RemoveBond(proximal_n, parent_attach)
        pa = rw.GetAtomWithIdx(parent_attach)
        pa.SetNumExplicitHs(pa.GetNumExplicitHs() + 1)
    built = rw.GetMol()
    try:
        frags = Chem.GetMolFrags(built, asMols=True, sanitizeFrags=False)
        fidx = Chem.GetMolFrags(built, asMols=False, sanitizeFrags=False)
    except Exception:
        return ''
    # 3. The parent fragment is the one carrying every attachment atom (and no
    #    diazo N). Build an original-index -> fragment-index map for numbering.
    attach_set = set(attach_atoms)
    parent_mol = None
    orig_to_frag = None
    for fm, fi in zip(frags, fidx):
        fi_set = set(fi)
        if attach_set.issubset(fi_set):
            if fi_set & diazo_ns:
                return ''  # a diazo N landed in the parent frag -> not severed
            parent_mol = fm
            orig_to_frag = {orig: k for k, orig in enumerate(fi)}
            break
    if parent_mol is None or orig_to_frag is None:
        return ''
    try:
        Chem.SanitizeMol(parent_mol)
        parent_smi = Chem.MolToSmiles(parent_mol, canonical=True)
    except Exception:
        return ''
    if not parent_smi:
        return ''

    # 4. Name the neutral ring parent.
    try:
        parent = _reenter(parent_smi, style)
    except (RecursionError, ValueError, RuntimeError):
        return ''
    if not parent or _is_malformed_parent(parent):
        return ''
    # A composed '<ring>-<locs>-bis(diazonium)' is well-formed only for a BARE
    # ring parent (stem, no principal characteristic-group suffix and no existing
    # locants of its own); refuse anything else -> RT-gate would catch it, but
    # fail closed early.
    low = parent.lower()
    if any(tok in low for tok in ('-', 'ic acid', 'amine', 'nitrile', 'one', 'ol')):
        return ''

    # 5. Number the parent ring for lowest locants to the attachment SET.
    from ..perception.rings import get_ring_systems
    frag_attach = [orig_to_frag[a] for a in attach_atoms]
    ring_system = None
    try:
        for rs in get_ring_systems(parent_mol, include_spiro=True):
            if set(frag_attach).issubset(set(rs)):
                ring_system = rs
                break
    except (RuntimeError, ValueError):
        return ''
    if ring_system is None:
        return ''
    loc_map = _ring_locants_lowest_to_set(parent_mol, ring_system, frag_attach)
    if not loc_map:
        return ''
    try:
        locs = sorted(loc_map[a] for a in frag_attach)
    except KeyError:
        return ''

    mult = COMPLEX_MULTIPLIERS.get(len(locs))
    if not mult:
        return ''
    name = f"{parent}-{render_locants(locs)}-{mult}(diazonium)"
    # 6. 0-wrong RT-gate (ring-numbering coupling can differ from the parent
    #    name's own numbering on an exotic heteroarene): ship only if it parses
    #    back to the input structure.
    if not _cation_name_rt_ok(name, mol):
        return ''
    return name


def _name_diazonium(mol, cation_idx: int, style: str) -> str:
    """name a diazonium cation R-N2+ as ``<parent-hydride>diazonium``.

    The cationic N (``cation_idx``) sits somewhere in a terminal
    -N#N+/-N=N+ pair; WHICH of the two N atoms carries the formal charge is
    a resonance-drawing choice RDKit does not normalise (a phase a trace,
    `internal notes` Q4). The CANONICAL
    drawing (``R-N+#N``) puts the charge on the PROXIMAL N -- directly
    bonded to the parent-attachment atom. The charge-shifted TWIN
    (``R-N=N+``) puts it on the TERMINAL N instead, whose only neighbour is
    the other N -- ``classify_cation`` already returns ``'diazonium'`` for
    both, but the parent-attachment atom is then two bonds away, not a
    direct neighbour of ``cation_idx``. Locate it by walking from whichever
    N is proximal to the parent, not by assuming ``cation_idx`` itself is.

    Sever the parent from the -N#N+/-N=N+ pair, cap the parent side with H,
    discard the diazo fragment, name the neutral parent hydride (benzene /
    methane), and append 'diazonium' (``benzenediazonium`` /
    ``methanediazonium``). Returns '' on any decline.
    """
    parts = _diazonium_sever_parts(mol, cation_idx)
    if parts is None:
        return ''
    proximal_n, terminal_n, parent_attach = parts
    return (_name_diazonium_on_parent(mol, cation_idx, style, parts)
            or _name_group_diazonium(mol, cation_idx, proximal_n, terminal_n, parent_attach))


def _name_group_diazonium(mol, cation_idx: int, proximal_n: int, terminal_n: int, parent_attach: int) -> str:
    """The name of the diazonium ion as '<group>diazonium' where the parent hydride does not carry it
    (``group_diazonium.name_group_diazonium``): on a heteroatom or a heteroring."""
    from .group_diazonium import name_group_diazonium
    return name_group_diazonium(mol, cation_idx, proximal_n, terminal_n, parent_attach)


def _name_diazonium_on_parent(mol, cation_idx: int, style: str, parts) -> str:
    """The name of the diazonium ion on a parent hydride: azane for a nitrogen, else the parent of the carbon group."""
    proximal_n, terminal_n, parent_attach = parts
    if mol.GetAtomWithIdx(parent_attach).GetSymbol() == 'N':   # the parent hydride of an amino group is azane
        from .azanediazonium import name_azanediazonium
        return name_azanediazonium(mol, proximal_n, parent_attach)
    rw = Chem.RWMol(mol)
    rw.RemoveBond(proximal_n, parent_attach)
    pa = rw.GetAtomWithIdx(parent_attach)
    pa.SetNumExplicitHs(pa.GetNumExplicitHs() + 1)
    built = rw.GetMol()
    try:
        frags = Chem.GetMolFrags(built, asMols=True, sanitizeFrags=False)
        fidx = Chem.GetMolFrags(built, asMols=False, sanitizeFrags=False)
    except Exception:
        return ''
    parent_mol = None
    for fm, fi in zip(frags, fidx):
        if cation_idx not in fi:
            parent_mol = fm
            break
    if parent_mol is None:
        return ''
    try:
        Chem.SanitizeMol(parent_mol)
        parent_smi = Chem.MolToSmiles(parent_mol, canonical=True)
    except Exception:
        return ''
    if not parent_smi:
        return ''
    # The suffix decides chain choice and numbering, and a cation
    # outranks every neutral class (the Blue Book), so the parent's
    # own characteristic groups are prefixes: '2,4-dioxopentane-3-diazonium
    # (PIN)'. Appending 'diazonium' to the NEUTRAL parent's name cannot do that
    # ('pentane-2,4-dionediazonium'; 'prop-1-ene' numbered away from the
    # suffix). Name it with the group as the forced suffix first, kept only when
    # its full key round-trips; the append path below stays for the rest.
    forced = _name_diazonium_as_forced_suffix(mol, proximal_n, terminal_n, style)
    if forced and _full_inchikey_rt_ok(mol, forced):
        return forced
    # (the Blue Book): 'diazonium' appended to the name of the parent leaves out
    # its locant only on a parent of one kind of position ('benzenediazonium')
    if not one_kind_of_substitutable_position(parent_mol):
        return ''
    try:
        neutral = _reenter(parent_smi, style)
    except (RecursionError, ValueError, RuntimeError):
        return ''
    if not neutral or _is_malformed_parent(neutral):
        return ''
    return apply_ion_suffix_to_name(neutral, 1, cation_class='diazonium') or ''


# A monovalent -XH suffix group standing in for -N2+ while the neutral parent is
# named: the element must be absent from the molecule, so its suffix is the only
# one of its kind in the name. All three suffixes start with a consonant, as
# 'diazonium' does, so the parent keeps its final 'e' in both (and
# 'benzene-1,4-bis(diazonium)'): the stem transfers unchanged.
_DIAZONIUM_STAND_INS = (('S', 16, 'thiol'), ('Se', 34, 'selenol'),
                        ('Te', 52, 'tellurol'))
_STAND_IN_SUFFIX_RE = {
    sfx: _re.compile(r'^(?P<stem>.+?)(?P<loc>-\d+-)?' + sfx + r'$')
    for _el, _z, sfx in _DIAZONIUM_STAND_INS
}


def _name_diazonium_as_forced_suffix(mol, proximal_n: int, terminal_n: int,
                                     style: str) -> str:
    """(the Blue Book): "Cations containing an -N2+ group
    attached to a parent hydride are ... named ... by using the suffix
    'diazonium'", and a cation outranks every neutral characteristic group
    , so the parent's own groups become prefixes: '2,4-dioxopentane-3-
    diazonium (PIN)'.

    The -N2+ is replaced by a one-atom -XH suffix group (a chalcogen the molecule
    does not contain), the neutral is named with that group FORCED as the
    principal characteristic group -- the same forced re-entry the anion path
    uses (``_reenter_forced``) -- and its suffix is exchanged for 'diazonium'.
    Chain choice and numbering therefore follow the suffix, as they must. A
    re-entry that does not end in the stand-in suffix (the override was not
    honoured) declines; whatever ships still faces the full-key round trip."""
    present = {a.GetAtomicNum() for a in mol.GetAtoms()}
    stand_in = next(((z, sfx) for _el, z, sfx in _DIAZONIUM_STAND_INS
                     if z not in present), None)
    if stand_in is None:
        return ''
    z, sfx = stand_in
    rw = Chem.RWMol(mol)
    px = rw.GetAtomWithIdx(proximal_n)
    px.SetAtomicNum(z)
    px.SetFormalCharge(0)
    px.SetNoImplicit(True)
    px.SetNumExplicitHs(1)
    px.SetNumRadicalElectrons(0)
    rw.RemoveAtom(terminal_n)
    try:
        neutral_mol = rw.GetMol()
        Chem.SanitizeMol(neutral_mol)
        neutral_smi = Chem.MolToSmiles(neutral_mol)
    except Exception:
        return ''
    try:
        forced = _reenter_forced(neutral_smi, style, sfx)
    except (RecursionError, ValueError, RuntimeError):
        return ''
    if not forced or _is_malformed_parent(forced):
        return ''
    m = _STAND_IN_SUFFIX_RE[sfx].match(forced)
    if m is None or sfx in m.group('stem'):
        return ''
    return m.group('stem') + (m.group('loc') or '') + 'diazonium'


def _bare_parent_ion_unit(mol, ion_idx: int, kind: str):
    """Free-ion UNIT name + its linker-attachment atom for a BARE parent-ion
    centre (/ multiplicative-parent unit). A bare centre
    has EXACTLY ONE heavy neighbour — the atom of the shared linker it hangs off:

      ``kind='heteroatom_hydride_anion'`` -> ``<parent-hydride stem>ide``
          (P/As/Sb/Si/Ge/Sn/Pb: phosphanide, arsanide, silanide, …).
      ``kind='onium'``                    -> ``cation_to_prefix(as_free_ion=True)``
          (the standalone onium-cation unit: phosphanium, sulfanium, oxidanium…).

    Returns ``(unit_name, attach_idx)`` or ``None`` (out of scope: a substituted
    centre with >1 heavy neighbour, or an element with no parent-hydride stem).
    A substituted centre is refused so the repeated UNIT is unambiguously bare
    and the linker-attachment atom is the sole heavy neighbour."""
    from .ions import _HETEROATOM_HYDRIDE_IDE_STEMS
    atom = mol.GetAtomWithIdx(ion_idx)
    heavy = [nb for nb in atom.GetNeighbors() if nb.GetSymbol() != 'H']
    if len(heavy) != 1:
        return None
    attach = heavy[0].GetIdx()
    if kind == 'heteroatom_hydride_anion':
        stem = _HETEROATOM_HYDRIDE_IDE_STEMS.get(atom.GetSymbol())
        if not stem:
            return None
        # parent hydride stem ('phosphane') -> '-ide' anion, eliding the final 'e'.
        unit = (stem[:-1] if stem.endswith('e') else stem) + 'ide'
        return unit, attach
    if kind == 'onium':
        from ..assembly.substituent_naming import cation_to_prefix
        unit = cation_to_prefix(mol, ion_idx, attach, as_free_ion=True)
        if not unit:
            return None
        return unit, attach
    return None


def _divalent_skeletal_linker(mol, ion_indices, attach_atoms):
    """Name the DIVALENT skeletal LINKER joining exactly two identical parent-ion
    units that are bonded DIRECTLY to it (/). Returns
    ``(linker_name, needs_enclosing_marks)`` or ``None`` (fail closed). Two shapes:

      - a single ISOLATED benzene ring -> ``'<l1>,<l2>-phenylene'`` (the retained
        divalent arene, the two ion carbons take the lowest ring
        locants). Enclosing marks REQUIRED — the reference PIN is
        ``(1,4-phenylene)bis(phosphanide)``.
      - a linear, unbranched, saturated, acyclic all-carbon bridge whose two
        termini are the ion-attachment carbons -> ``'alkane-1,n-diyl'`` (the
        ``_walk_linear_carbon_bridge`` primitive, exactly as
        ``emit_bis_quaternary_ammonium`` uses it). NO enclosing marks (cf.
        ``hexane-1,6-diylbis(trimethylazanium)``).

    Fails closed on fused / hetero / branched / substituted linkers -> the caller
    abstains rather than shipping a wrong multiplicative parent."""
    if len(set(attach_atoms)) != 2:
        return None
    a1, a2 = attach_atoms
    # --- benzene phenylene ------------------------------------------------
    from ..perception.rings import get_ring_systems
    from .ions import _ring_locants_lowest_to_set
    try:
        ring_systems = get_ring_systems(mol, include_spiro=True)
    except (RuntimeError, ValueError):
        ring_systems = []
    for rs in ring_systems:
        if a1 in rs and a2 in rs:
            # An isolated benzene: exactly 6 members, every one an aromatic
            # carbon. A fused / heteroaromatic ring is out of the phenylene
            # scope (would need naphthalenediyl / a heteroarenediyl name).
            if len(rs) != 6 or not all(
                    mol.GetAtomWithIdx(i).GetSymbol() == 'C'
                    and mol.GetAtomWithIdx(i).GetIsAromatic() for i in rs):
                return None
            loc_map = _ring_locants_lowest_to_set(mol, rs, [a1, a2])
            if not loc_map:
                return None
            try:
                l1, l2 = sorted((loc_map[a1], loc_map[a2]))
            except KeyError:
                return None
            return f"{l1},{l2}-phenylene", True
    # --- linear alkanediyl ------------------------------------------------
    from .ions import _walk_linear_carbon_bridge
    bridge = _walk_linear_carbon_bridge(mol, ion_indices[0], ion_indices[1])
    if bridge and {bridge[0], bridge[-1]} == set(attach_atoms):
        from ..data.chain_names import get_chain_prefix
        n = len(bridge)
        try:
            stem = get_chain_prefix(n)
        except ValueError:
            return None
        return f"{stem}ane-1,{n}-diyl", False
    return None


def _name_bis_parent_ion_linker(mol, ion_indices, kind: str, style: str) -> str:
    """/ Case B (multiplicative LINKER): >= 2 IDENTICAL bare
    parent-ion units hanging off ONE di/polyvalent skeletal linker ->
    ``(LINKER)bis(UNIT)``:

        [PH-]c1ccc([PH-])cc1  -> (1,4-phenylene)bis(phosphanide)   (anion)
        [PH3+]c1ccc([PH3+])cc1 -> (1,4-phenylene)bis(phosphanium)  (cation)

    Mirrors ``emit_bis_quaternary_ammonium`` (the two units must be BYTE-IDENTICAL
    free-ion strings, the linker is named as one divalent substituent group), but
    generalises the linker from a linear carbon bridge to a benzene phenylene, and
    covers the anion (heteroatom-hydride -ide) as well as the cation (onium) side.
    ``kind`` in ``{'heteroatom_hydride_anion', 'onium'}``. RT-gated (0-wrong):
    fails closed ('') on anything not this exact bare-unit-on-divalent-linker
    class, and on any composed name that does not OPSIN-round-trip to ``mol``."""
    from ..assembly.naming_utils import COMPLEX_MULTIPLIERS
    if len(ion_indices) != 2 or len(set(ion_indices)) != 2:
        return ''
    units, attach = [], []
    for ii in ion_indices:
        r = _bare_parent_ion_unit(mol, ii, kind)
        if r is None:
            return ''
        unit, at = r
        units.append(unit)
        attach.append(at)
    if units[0] != units[1]:
        return ''  # not identical units -> fail closed (asymmetric)
    linker = _divalent_skeletal_linker(mol, ion_indices, attach)
    if linker is None:
        return ''
    linker_name, needs_encl = linker
    mult = COMPLEX_MULTIPLIERS.get(len(ion_indices))
    if not mult:
        return ''
    body = f"({linker_name})" if needs_encl else linker_name
    name = f"{body}{mult}({units[0]})"
    if not _cation_name_rt_ok(name, mol):
        return ''
    return name


def _name_bis_acyl_azanide(mol, anion_indices, style: str) -> str:
    """Case B (acyl LINKER): >= 2 identical acyl-azanide anions
    (R-CO-NH-) sharing ONE di/polyacyl linker -> ``<polyacyl>bis(azanide)``
    ([NH-]C(=O)CCC([NH-])=O -> ``butanedioylbis(azanide)``).

    The linker here carries the carbonyl carbons (an acyl-diyl, not a bare
    skeletal bridge), so it is named the same way the single ``_name_acyl_azanide``
    is: transmute EVERY anionic N -> an -OH oxygen, name the resulting neutral
    poly-ACID, convert it to the poly-ACYL group (``_acid_to_acyl``), and append
    the bis/tris(azanide) compound suffix. RT-gated (0-wrong). '' on any decline
    (a non-acyl N-, an acid whose acyl form does not round-trip -> abstain)."""
    from ..assembly.naming_utils import COMPLEX_MULTIPLIERS
    if len(anion_indices) < 2 or len(set(anion_indices)) != len(anion_indices):
        return ''
    rw = Chem.RWMol(mol)
    for ai in anion_indices:
        atom = mol.GetAtomWithIdx(ai)
        heavy = [nb for nb in atom.GetNeighbors() if nb.GetSymbol() != 'H']
        if len(heavy) != 1 or heavy[0].GetSymbol() != 'C':
            return ''
        acyl_c = heavy[0]
        if not any(b.GetBondType() == Chem.BondType.DOUBLE
                   and b.GetOtherAtom(acyl_c).GetSymbol() in ('O', 'S', 'Se')
                   for b in acyl_c.GetBonds()):
            return ''  # N- not on an acyl carbon -> not an acyl azanide
        a = rw.GetAtomWithIdx(ai)
        a.SetAtomicNum(8)         # N- -> O
        a.SetFormalCharge(0)
        a.SetNoImplicit(False)
        a.SetNumExplicitHs(0)     # let RDKit add the acid -OH hydrogen
    try:
        acid_mol = rw.GetMol()
        Chem.SanitizeMol(acid_mol)
        acid_smi = Chem.MolToSmiles(acid_mol)
    except (RuntimeError, ValueError):
        return ''
    from ..assembly.fragment_naming import name_fragment_recursively
    acid_name = name_fragment_recursively(acid_smi)
    if not acid_name:
        return ''
    from .lipids import _acid_to_acyl
    acyl = _acid_to_acyl(acid_name)
    if not acyl:
        return ''
    mult = COMPLEX_MULTIPLIERS.get(len(anion_indices))
    if not mult:
        return ''
    name = f"{acyl}{mult}(azanide)"
    if not _cation_name_rt_ok(name, mol):
        return ''
    return name


def _stereo_composed(name: str, mol) -> str:
    """``name`` with the stereo of ``mol`` composed onto it (``namer._try_compose_input_stereo``, the
    stereo-omission reclaim: OPSIN's own locants, read back to the full InChIKey), '' when it does not. The
    producer that built ``name`` is the one of the composed name (``producer_trail.carried``)."""
    from ..metrics.producer_trail import carried
    from ..namer import _self_consistency_full_key, _try_compose_input_stereo
    smiles = Chem.MolToSmiles(mol)
    key = _self_consistency_full_key(smiles)
    return (carried(name, _try_compose_input_stereo(name, smiles, key)) if key else None) or ''


def emit_secondary_amine_azanide(mol, anion_idx: int, style: str) -> str:
    """(the Blue Book``acetylazanide (PIN)``): a
    DISUBSTITUTED azanide R-[N-]-R' — a deprotonated secondary amide /
    sulfonamide / secondary amine named as azanide (NH2-) carrying two
    N-substituent prefixes. point (3) disallows the ``...aminide``
    method-(1) form for amides, so azanide IS the PIN for the acyl/sulfonyl
    arms; for a pure secondary-amine arm the PIN is technically ``...aminide``
    , and this azanide form is then a correct RT-verified
    best-effort — either way the emitted structure is exactly the input.

    Names each N-arm as a substituent prefix (the candidates of ``group_prefixes``),
    alphabetises, escalates the enclosing marks (via
    ``apply_enclosing_marks``), and appends ``azanide``. RT-gated on the FULL
    InChIKey (``_cation_name_rt_ok``) — fail closed to '' (never a wrong or
    label-dropping name). Scoped to the ACYCLIC secondary-N-anion shape: a
    non-aromatic N-, formal charge -1, no H, exactly two heavy neighbours that
    fall into DISJOINT fragments once the two N-bonds are severed (a ring
    bridging both arms back to N is an in-ring N-anion, a different class).
    A trisubstituted N- (azanediide) is out of scope here.
    """
    from ..assembly.prefix_marks import mononuclear_substituent_block
    from .group_prefixes import combinations, group_prefix_candidates
    a = mol.GetAtomWithIdx(anion_idx)
    if (a.GetSymbol() != 'N' or a.GetFormalCharge() != -1
            or a.GetTotalNumHs() != 0 or a.GetIsAromatic()):
        return ''
    neighbours = [nb.GetIdx() for nb in a.GetNeighbors()
                  if nb.GetSymbol() != 'H']
    if len(neighbours) != 2:
        return ''
    rw = Chem.RWMol(mol)
    for nb in neighbours:
        rw.RemoveBond(anion_idx, nb)
    frag = rw.GetMol()
    comps = Chem.GetMolFrags(frag, asMols=False, sanitizeFrags=False)
    idx_to_comp = {}
    for ci, atoms in enumerate(comps):
        for at in atoms:
            idx_to_comp[at] = ci
    if idx_to_comp[neighbours[0]] == idx_to_comp[neighbours[1]]:
        return ''  # arms share a ring back to N -> in-ring N-anion, not azanide
    # each arm: the prefix names the substitutive path offers for it (``group_prefixes``); the name that reads back
    # to the full InChIKey is the one that ships, so a namer that gives a wrong group cannot ship it
    candidates = []
    for nb in neighbours:
        names = group_prefix_candidates(mol, list(comps[idx_to_comp[nb]]), nb, 'yl', [anion_idx], ligand_first=False)
        if not names:
            return ''
        candidates.append(names)
    for prefixes in combinations(candidates):
        # (the Blue Book): on a mononuclear parent the first cited group has no enclosing marks
        # unless it includes a locant, the second and further groups are enclosed, and a group cited twice takes
        # the multiplier ('acetyl(methyl)azanide', 'bis(2-aminoethyl)azanide'): the block of the mononuclear hydrides
        enclosed = mononuclear_substituent_block(list(prefixes), max_count=8)
        if enclosed is None:
            continue
        name = f"{enclosed}azanide"
        if not _cation_name_rt_ok(name, mol):
            # an arm that cites no E/Z descriptor of its own double bond: the input's stereo is composed onto the
            # name by the stereo-omission reclaim, which returns it only when it reads back to the full key
            composed = _stereo_composed(name, mol)
            if not (composed and _cation_name_rt_ok(composed, mol)):
                continue
            name = composed
        from .amine_anion_label import record_non_pin_azanide
        record_non_pin_azanide(mol, anion_idx, name)  # the azanide of an amine is not its PIN, the 'aminide'
        return name
    return ''


def _charge_sites_rt_ok(name: str, mol) -> bool:
    """Strict 0-wrong read-back for a dipolar name: OPSIN reads ``name`` to the canonical isomeric SMILES of
    ``mol`` itself, so the same atoms carry the same charges, and to its full InChIKey. The full key alone
    does not tell the drawings of one dipole apart: ``CN(C)N=[N+]=[N-]`` and ``C[N+](C)=NN=[N-]`` share one, and
    a ring N-imide read with its charges elsewhere shares the key of the input. Fails closed (False) on a name
    OPSIN does not read, no OPSIN, or a structure that does not parse."""
    if not name:
        return False
    from ..validation.opsin_roundtrip import opsin_parse
    from ..validation.twin_spellings import opsin_spelling
    try:
        parsed = opsin_parse(opsin_spelling(name))
        read = Chem.MolFromSmiles(parsed) if parsed else None
        return (read is not None and Chem.MolToSmiles(read) == Chem.MolToSmiles(mol)
                and Chem.MolToInchiKey(read) == Chem.MolToInchiKey(mol))
    except Exception:  # noqa: BLE001 -- a failed read-back proves nothing, so the name is withheld
        return False


def emit_ring_cation_azanide(mol, cation_idx: int, anion_idx: int) -> str:
    """ "Anionic and cationic centers on different parent structures" (the Blue Book): the ANION is
    the parent and the cationic part is prefixed to it: a ring N+ with an exocyclic anionic nitrogen (the
    N-imide ylides) is the azanide of its group, the ring cation a prefix (
    'pyridin-1-ium-1-yl (preferred prefix)'), with the group the nitrogen carries cited beside it
    (: the first cited prefix of a mononuclear parent has no enclosing marks)::

        C1=CC=[N+](C=C1)[NH-]                    -> (pyridin-1-ium-1-yl)azanide
        C1(=CC=CC=C1)[N-][N+]1=CC=CC=C1          -> phenyl(pyridin-1-ium-1-yl)azanide
        C1=CC=C[N+]1=[N-]                        -> (1H-pyrrol-1-ium-1-ylidene)azanide

    The ring cation's prefix is ``substituent_naming.cation_to_prefix`` (``ring_cation_hydro.ring_cation_prefix``:
    one numbering, free valence at the cation); the azanide of a primary amine anion is the book's alternative to
    its 'aminide' (see ``_azanide_of_substituent``), and the Blue Book gives no ring N-imide
    example, so the name is recorded as no PIN. Read back to the canonical SMILES of ``mol`` (charges on the same
    atoms, ``_charge_sites_rt_ok``); '' on any decline."""
    from ..assembly.substituent_naming import (
        _compose_n_substituent_prefix,
        cation_to_prefix,
        name_substituent_fragment,
    )
    from ..metrics.provenance import best_effort_ctx, record_non_pin_fragment
    cat, an = mol.GetAtomWithIdx(cation_idx), mol.GetAtomWithIdx(anion_idx)
    if (len([a for a in mol.GetAtoms() if a.GetFormalCharge()]) != 2 or an.GetSymbol() != 'N'
            or an.GetFormalCharge() != -1 or an.IsInRing() or not cat.IsInRing()):
        return ''
    bond = mol.GetBondBetweenAtoms(cation_idx, anion_idx)
    groups = [n.GetIdx() for n in an.GetNeighbors() if n.GetIdx() != cation_idx and n.GetAtomicNum() > 1]
    if bond is None or len(groups) > 1:
        return ''
    # =N- holds neither a group nor a hydrogen; -N(-)- holds exactly one of them
    if (bond.GetBondType() == Chem.BondType.DOUBLE and (groups or an.GetTotalNumHs())) or (
            bond.GetBondType() == Chem.BondType.SINGLE and len(groups) + an.GetTotalNumHs() != 1):
        return ''
    if bond.GetBondType() not in (Chem.BondType.SINGLE, Chem.BondType.DOUBLE):
        return ''
    cation = cation_to_prefix(mol, cation_idx, anion_idx)
    if not cation:
        from .ring_cation_hydro import ring_cation_prefix_by_reentry   # a fused, bridged or hydro ring cation
        cation = ring_cation_prefix_by_reentry(mol, cation_idx, anion_idx)
    if not cation:
        return ''
    prefixes = [cation]
    if groups:
        rw = Chem.RWMol(mol)
        rw.RemoveBond(anion_idx, groups[0])
        group = next(list(c) for c in Chem.GetMolFrags(rw.GetMol(), asMols=False, sanitizeFrags=False)
                     if groups[0] in c)
        if cation_idx in group:
            return ''
        name = name_substituent_fragment(mol, group, groups[0], [anion_idx])
        if not name and best_effort_ctx.get():
            from ..assembly.universal_substituent import name_universal_substituent_prefix
            name = name_universal_substituent_prefix(mol, group, groups[0])
        if not name:
            return ''
        prefixes.append(name)
    azanide = f"{_compose_n_substituent_prefix(prefixes)}azanide"
    if not _charge_sites_rt_ok(azanide, mol):
        return ''
    record_non_pin_fragment(azanide)
    return azanide


def _azanide_of_substituent(mol, anion_idx: int) -> str:
    """Anionic centers on other characteristic groups (the Blue Book): "named
    on the basis of the corresponding anionic parent hydrides" (``acetylazanide (PIN)``):
    a primary amine anion R-[NH-] named as the azanide of the substituent group R, which cites
    the locant of its own free valence (General methodology for naming substituent
    groups,: "the locant '1' must be cited"). The alternative to ``-aminide`` when the
    amine locant is needed and the parent name does not carry it. RT-gated on the full
    InChIKey: '' on any decline."""
    from ..assembly.substituent_naming import name_substituent_fragment
    from ..metrics.provenance import best_effort_ctx
    neighbours = [nb.GetIdx() for nb in mol.GetAtomWithIdx(anion_idx).GetNeighbors()
                  if nb.GetSymbol() != 'H']
    if len(neighbours) != 1:
        return ''
    rw = Chem.RWMol(mol)
    rw.RemoveBond(anion_idx, neighbours[0])
    comps = Chem.GetMolFrags(rw.GetMol(), asMols=False, sanitizeFrags=False)
    sub_atoms = next((list(c) for c in comps if neighbours[0] in c), None)
    prefix = name_substituent_fragment(mol, sub_atoms, neighbours[0], [anion_idx]) if sub_atoms else ''
    if sub_atoms and not prefix and best_effort_ctx.get():
        from ..assembly.universal_substituent import name_universal_substituent_prefix
        prefix = name_universal_substituent_prefix(mol, sub_atoms, neighbours[0]) or ''
    from ..assembly.prefix_marks import mononuclear_substituent_block
    block = mononuclear_substituent_block([prefix], max_count=8) if prefix else None   #
    name = f"{block}azanide" if block else ''
    if not name or not _cation_name_rt_ok(name, mol):
        return ''
    # valid, but the preferred name of a primary amine anion is the 'aminide'
    from ..metrics.provenance import record_non_pin_fragment
    record_non_pin_fragment(name)
    return name


def emit_primary_amine_anide(mol, anion_idx: int, style: str) -> str:
    """(the Blue Book``benzenaminide (PIN)``): a PRIMARY
    amine anion R-[NH-] named on the SYSTEMATIC amine parent, converting the
    ``-amine`` suffix to ``-aminide``.

    The default ionize seam converts ``amine``->``aminide`` on the re-entered
    NEUTRAL name; that already covers a CHAIN amine (``methanaminide``,
    ``ethanaminide``, because the neutral is the systematic ``methanamine`` etc.).
    But an AROMATIC / ring primary amine re-enters as the RETAINED headline
    ``aniline`` -- which carries no ``-amine`` suffix token to convert, and the
    engine never emits the systematic ``benzenamine`` (``rules/benzene.py`` returns
    ``aniline``; ``rules/radicals.py`` fails closed on exactly this gap). So build
    the systematic amine parent here: delete the amine N, name the remaining parent
    hydride (`` -> ``benzene``), append ``amine`` (eliding the parent's
    trailing ``e``), then convert ``amine``->``aminide``.

    A parent with more than one kind of substitutable position (``toluene``,
    ``pyridine``, any parent that carries other groups) cannot leave the amine locant
    out: it is named as the azanide of its substituent group
    (``_azanide_of_substituent``). FULL-InChIKey RT-gated (0-wrong). Scope: a single
    ACYCLIC primary-amine N (charge -1, exactly one H, exactly one heavy
    neighbour, a carbon) whose parent fragment (N removed) is one connected
    component the pipeline can name. Fail-closed ('') otherwise. Placed AFTER the
    ionize seam so it only ever converts a would-be ABSTAIN (never renames an
    already-valid aminide)."""
    a = mol.GetAtomWithIdx(anion_idx)
    if (a.GetSymbol() != 'N' or a.GetFormalCharge() != -1
            or a.GetTotalNumHs() != 1 or a.IsInRing() or a.GetIsAromatic()):
        return ''
    heavy = [nb for nb in a.GetNeighbors() if nb.GetSymbol() != 'H']
    if len(heavy) != 1 or heavy[0].GetSymbol() != 'C':
        return ''
    rw = Chem.RWMol(mol)
    rw.RemoveAtom(anion_idx)
    frag = rw.GetMol()
    try:
        Chem.SanitizeMol(frag)
    except (RuntimeError, ValueError):
        return ''
    if len(Chem.GetMolFrags(frag)) != 1:
        return ''
    # (the Blue Book): the locant of 'amine' is left out on a parent of one kind
    # of position ('benzenaminide (PIN)'); any other parent cites it,
    # and its own numbering is the one of its substituent group: '(R)azanide'
    if not one_kind_of_substitutable_position(frag):
        return _azanide_of_substituent(mol, anion_idx)
    frag_smi = Chem.MolToSmiles(frag)
    if not frag_smi:
        return ''
    try:
        parent = _reenter(frag_smi, style)
    except (RecursionError, ValueError, RuntimeError):
        return ''
    if not parent or _is_malformed_parent(parent):
        return ''
    from .ions import apply_ion_suffix_to_name
    amine_name = (parent[:-1] if parent.endswith('e') else parent) + 'amine'
    aminide = apply_ion_suffix_to_name(amine_name, -1)
    if aminide and _full_inchikey_rt_ok(mol, aminide):
        return aminide
    return ''


def emit_acylium(mol, cation_idx: int, style: str) -> str:
    """(the Blue Book PIN): name an acylium cation R-C(+)=O.

    Reconstructs the ACID (adds an -OH back onto the C+, restoring R-COOH),
    names it, then applies the acid->acylium class-keyed transform
    ('carboxylic acid'->'carbonylium', 'oic acid'->'oylium', 'ic acid'->
    'ylium'; ``apply_ion_suffix_to_name`` / ``_CLASS_KEYED_CATION_TRANSFORMS
    ['acylium']``). Deliberately NOT the generic ``add_h_for_cation`` path used
    for a plain carbenium ylium -- THAT restores an ALDEHYDE (R-CHO), not an
    acid, which would misname 'acetylium' as an aldehyde-ylium.

    Mirrors ``_name_diazonium`` (sever/reconstruct, name, class-keyed
    transform), but ADDS an atom (the reconstructed -OH) instead of severing
    one. Returns '' on any decline -- the caller's generic cascade then runs
    (``add_h_for_cation`` there cannot mis-fire either: an aldehyde name never
    ends in an acid suffix, so ``apply_ion_suffix_to_name`` also returns ''
    on that fallback path -- fail-closed, never a wrong name).
    """
    try:
        cat = mol.GetAtomWithIdx(cation_idx)
    except (RuntimeError, IndexError, OverflowError):
        return ''
    if cat.GetSymbol() != 'C' or cat.GetFormalCharge() != 1:
        return ''
    rw = Chem.RWMol(mol)
    rw.GetAtomWithIdx(cation_idx).SetFormalCharge(0)
    oh_idx = rw.AddAtom(Chem.Atom('O'))
    rw.AddBond(cation_idx, oh_idx, Chem.BondType.SINGLE)
    try:
        built = rw.GetMol()
        Chem.SanitizeMol(built)
        acid_smi = Chem.MolToSmiles(built, canonical=True)
    except Exception:
        return ''
    if not acid_smi:
        return ''
    try:
        acid_name = _reenter(acid_smi, style)
    except (RecursionError, ValueError, RuntimeError):
        return ''
    if not acid_name or _is_malformed_parent(acid_name):
        return ''
    return apply_ion_suffix_to_name(acid_name, 1, cation_class='acylium') or ''


def _neutralize_fragment(mol, *, add_h_for_cation: bool = False):
    """Strip ALL non-internal formal charges and radical electrons from a single
    organic fragment, returning the sanitized canonical neutral SMILES (or '').

    GUARD 2 is realized HERE: neutralizing ALL same-sign centers (not just one)
    lets the re-entered pipeline name the multi-center parent that bears every
    ionic suffix (e.g. butanedioic acid for a dicarboxylate dianion), which is
    exactly "maximum number of anionic centers". Mirrors the verified
    _name_oxoacid_anion neutralize loop (ions.py:929-939).

    Cation neutralization is class-dependent (internal notes — which neutral form):
      - PROTON-GAIN cations (protonated amine/onium): the cation has an EXTRA H,
        so removing |charge| H restores the neutral amine/hydride
        (``[NH4+]``->``ammonia``, ``C[NH3+]``->``methylamine``).  ``add_h_for_cation
        = False``.
      - HYDRIDE-LOSS cations (carbenium ``ylium``, acylium): the cation is the
        parent hydride MINUS a hydride (H-), so ADDING |charge| H restores the
        parent hydride (``[CH3+]``->``methane``, then ``ane``->``ylium`` =
        ``methylium``). ``add_h_for_cation = True``.
    Internal (nitro/azide/N-oxide/diazo) charges are LEFT intact. Radical
    electrons are saturated with H (the suffix is re-applied by the caller).
    """
    internal = _get_internal_charge_atoms(mol)
    rw = Chem.RWMol(mol)
    changed = False
    for atom in rw.GetAtoms():
        idx = atom.GetIdx()
        n_rad = atom.GetNumRadicalElectrons()
        if n_rad:
            atom.SetNumRadicalElectrons(0)
            atom.SetNumExplicitHs(atom.GetNumExplicitHs() + n_rad)
            changed = True
        charge = atom.GetFormalCharge()
        if charge != 0 and idx not in internal:
            atom.SetFormalCharge(0)
            if charge < 0:
                # Anion: was deprotonated -> add H back.
                atom.SetNumExplicitHs(atom.GetNumExplicitHs() + abs(charge))
            elif add_h_for_cation:
                # Hydride-loss cation (ylium/acylium): restore the lost hydride.
                atom.SetNumExplicitHs(atom.GetNumExplicitHs() + charge)
            else:
                # Proton-gain cation: remove the extra proton(s).
                atom.SetNumExplicitHs(max(0, atom.GetNumExplicitHs() - charge))
            changed = True
    if not changed:
        return ''
    try:
        Chem.SanitizeMol(rw)
    except Exception:
        return ''
    smi = Chem.MolToSmiles(rw.GetMol(), canonical=True)
    return smi or ''


def _is_protonated_amine_cation(mol) -> bool:
    """True for a cation whose one charge is the +1 of an acyclic nitrogen that holds a hydrogen and
    is the only acyclic nitrogen of the molecule: the hydron the neutral amine lacks is on its suffix
    nitrogen (the Blue Book)."""
    if mol is None:
        return False
    charged = [a for a in mol.GetAtoms() if a.GetFormalCharge() != 0]
    if len(charged) != 1 or charged[0].GetFormalCharge() != 1:
        return False
    n = charged[0]
    chain_nitrogens = [a for a in mol.GetAtoms() if a.GetSymbol() == 'N' and not a.IsInRing()]
    return (n.GetSymbol() == 'N' and not n.IsInRing() and n.GetTotalNumHs() > 0
            and len(chain_nitrogens) == 1)


def _amine_principal_cation(mol, sites) -> bool:
    """True for a cation whose one charge is the +1 of an acyclic nitrogen with one to three carbon neighbours: the
    protonated amine whose parent can be the amine itself, forced as the principal group of the neutral skeleton."""
    cations = sites.get('cations') or []
    if len(cations) != 1:
        return False
    atom = mol.GetAtomWithIdx(cations[0]['atom_idx'])
    return (atom.GetSymbol() == 'N' and not atom.IsInRing()
            and 1 <= sum(1 for nb in atom.GetNeighbors() if nb.GetSymbol() == 'C') <= 3)


def _covering_neutral_name(neutral_name: str, neutral_smi: str, style: str, mol, sites) -> Optional[str]:
    """``neutral_name`` of the aminium route when it covers every heavy atom of ``neutral_smi``, else the gated
    re-entry's name when that one does (B1). When none covers: '' for a cation whose parent can be the amine itself
    (OFFER, not return: ranks cations, class 6, the Blue Book, above amides, so the parent is the
    amine and the forced re-entry derives it, shipped on a full-key read-back only), None to abstain."""
    if _reenter_atom_coverage(neutral_name, neutral_smi) is not False:
        return neutral_name
    try:
        retry = _reenter_gated(neutral_smi, style)
    except (RecursionError, ValueError, RuntimeError):
        retry = ''
    if retry and not _is_malformed_parent(retry) and _reenter_atom_coverage(retry, neutral_smi) is not False:
        return retry
    return '' if _amine_principal_cation(mol, sites) else None


def _hydron_scope(cation):
    """The scope that names the neutral amine of a protonated amine cation as if its suffix nitrogen
    held the hydron (``locant_omission.suffix_nitrogen_gains_hydron``); no scope for any other cation."""
    if _is_protonated_amine_cation(cation):
        from ..assembly.locant_omission import suffix_nitrogen_gains_hydron
        return suffix_nitrogen_gains_hydron()
    import contextlib
    return contextlib.nullcontext()


def _ion_parent_name(namer, neutral_smi: str) -> str:
    """``namer``'s name of the neutral skeleton of an ion. The ionic centre ranks above the ketone class (
    the Blue Book), so a ring heterone of that skeleton is the prefix 'oxo' of its parent, never its suffix
    ('3-methyl-9,9-dioxo-9λ6-thia-3-azabicyclo[3.3.1]nonan-3-ium chloride'): ``heterone_as_prefix``."""
    from .ring_pnictogen_heterone import heterone_as_prefix
    with heterone_as_prefix():
        return namer.name(neutral_smi)


def _reenter(neutral_smi: str, style: str) -> str:
    """Re-enter the FULL pipeline on the neutral skeleton (the chokepoint core).

    (169.5): the neutral name is an INTERMEDIATE (ionized below), so the
    OPSIN validity gate is bypassed — a malformed intermediate must not be
    suppressed to a descriptive string before the ionize step. select_parent
    (cyclic) / find_principal_chain (acyclic) run INSIDE this call; this is why
    the chokepoint is "re-enter", NOT a direct select_parent call (the SMARTS
    that find the principal group are charge-sensitive and do not match a charged
    atom — IMPLEMENTATION-MAP).
    """
    from ..namer import Orthonym
    return _ion_parent_name(Orthonym(style=style, _disable_opsin_validity_gate=True,
                     **_best_effort_reenter_kwargs()), neutral_smi)


def _reenter_for_cation(neutral_smi: str, style: str, cation) -> str:
    """``_reenter`` for the neutral amine of ``cation``: a protonated amine is named as if its
    suffix nitrogen held the hydron (``_hydron_scope``)."""
    from .lambda_convention import FUSED_RING_LAMBDA_HALOGENS, ring_halogen_ion
    if any(ring_halogen_ion(cation, a.GetIdx()) == 'cation'
           or (a.GetSymbol() in FUSED_RING_LAMBDA_HALOGENS and a.IsInRing() and a.GetNumRadicalElectrons())
           for a in cation.GetAtoms()):
        # A ring iodonium centre (or the radical this route makes of it) has no hydron to lose: this route
        # names the neutral skeleton and adds 'ium', the [IH2+] of one more hydrogen pair, which the InChI
        # key cannot tell from the [I+] (it drops them). The cation is the lambda3 hydride less a hydride
        # ion, 'ylium' (the Blue Book), which the general engine builds
        # (``lambda_convention.ring_halogen_ion``): decline here.
        return ''
    with _hydron_scope(cation):
        return _reenter(neutral_smi, style)


def _best_effort_reenter_kwargs() -> dict:
    """ breadth: when the OUTER call is best-effort, name the neutral parent
    best-effort too, so a charged molecule whose neutral parent is nameable ONLY
    under the general/best-effort tier (a complex carboxylate/ammonium/phosphate,
    ~40% of the abstention census) converts instead of abstaining -- the charge is
    incidental, not the blocker.  Reads ``best_effort_ctx`` so the PIN/default tier
    (ctx False) re-enters PIN-only exactly as before (gate byte-identical); the
    best-effort name still faces the caller's E1/ certification, so 0-wrong
    holds by construction."""
    try:
        from ..metrics.provenance import best_effort_ctx
        if best_effort_ctx.get():
            return dict(general_fallback=True, general_fallback_unverified=True,
                        allow_aromatic_general=True)
    except Exception:
        pass
    return {}


def _reenter_forced(neutral_smi: str, style: str, principal_fg: str) -> str:
    """ (a phase): re-enter the neutral skeleton with the anion's acid group
    FORCED as the principal characteristic group (/). Used only when the
    default re-entry let a senior neutral acid (carboxylic) take the principal slot,
    so the S/P-oxoacid suffix never appeared and the ionize step found no match."""
    from ..namer import Orthonym
    return _ion_parent_name(Orthonym(style=style, _disable_opsin_validity_gate=True,
                     _principal_group_override=principal_fg,
                     **_best_effort_reenter_kwargs()), neutral_smi)


def _reenter_forced_at_pin_tier(neutral_smi: str, style: str, principal_fg: str) -> str:
    """``_reenter_forced`` with the PIN tier's own machinery only: the best-effort contexts of an
    outer wider-tier call are lowered for the re-entry (as ``namer.Orthonym.
    _try_besteffort_clean_general_fallthrough`` lowers them) and the namer takes no best-effort
    flag. A neutral name that the PIN tier cannot build is '' or a malformed parent, so the caller
    keeps whatever the wider tier's producers name, and never a name those producers would have
    spelled better (a fused ring system the general engine writes as a von Baeyer system).
    The retained-name and amino-acid routes name a molecule on their own principal group ('L-serine',
    '4-hydroxybenzaldehyde'), so they are left out, as for the forced amine
    (``_reenter_amine_forced_no_retained``)."""
    from ..metrics.provenance import (allow_aromatic_general_ctx, best_effort_ctx,
                                      full_coverage_ctx, general_fallback_ctx)
    from ..namer import Orthonym
    from ..routing.dispatch_table import StoutClass
    variables = (general_fallback_ctx, best_effort_ctx, allow_aromatic_general_ctx, full_coverage_ctx)
    tokens = [var.set(False) for var in variables]
    try:
        return _ion_parent_name(Orthonym(style=style, _disable_opsin_validity_gate=True,
                        _principal_group_override=principal_fg,
                        _seed_excluded_dispatch_classes=frozenset(
                            {StoutClass.RETAINED_NAME, StoutClass.AMINO_ACID})), neutral_smi)
    finally:
        for var, token in zip(variables, tokens):
            var.reset(token)


def _reenter_gated(neutral_smi: str, style: str) -> str:
    """ B1: re-enter the neutral skeleton with the OPSIN validity gate ON.

    The default ``_reenter`` deliberately DISABLES the gate (: a valid-but-
    unparseable INTERMEDIATE must not be suppressed before the ionize step). But
    the disabled gate also lets an ATOM-DROPPING retained / natural-product name
    through unchecked (benzatropine free base -> ``tropane``, dropping the C3
    diphenylmethoxy). This gated re-entry is the RETRY used by the atom-coverage
    guard: with the gate ON, rejects the atom-dropping retained name and
    the pipeline falls through to the systematic von Baeyer / substitutive parent
    (``3-(diphenylmethoxy)-8-methyl-8-azabicyclo[3.2.1]octane``). Returns
    ``'unknown organic compound'`` (a malformed-parent sentinel) when no covering
    systematic name exists -> the caller then abstains (0-wrong)."""
    from ..namer import Orthonym
    return _ion_parent_name(Orthonym(style=style,
                     **_best_effort_reenter_kwargs()), neutral_smi)


def _reenter_amine_forced_no_retained(neutral_smi: str, style: str,
                                      amine_fg: str) -> str:
    """ B2: re-enter the neutral skeleton with the amine FORCED as the
    principal characteristic group AND the RETAINED_NAME dispatch handler
    excluded.

    A retained neutral name whose principal suffix is NOT the amine (trometamol
    is diol-principal) cannot take a valid ``-ium``/``-aminium`` suffix
    (``name_aminium_cation`` yields the OPSIN-unparseable ``trometamolium``).
    Excluding the retained headline lets the systematic amine-principal parent be
    derived instead (``1,3-dihydroxy-2-(hydroxymethyl)propan-2-amine`` ->
    ``...propan-2-aminium``, which round-trips). Returns the neutral systematic
    name, or ``'unknown organic compound'`` / '' if none exists."""
    from ..namer import Orthonym
    try:
        from ..routing.dispatch_table import StoutClass
        excl = frozenset({StoutClass.RETAINED_NAME})
    except Exception:
        excl = frozenset()
    return _ion_parent_name(Orthonym(style=style, _disable_opsin_validity_gate=True,
                     _principal_group_override=amine_fg,
                     _seed_excluded_dispatch_classes=excl,
                     **_best_effort_reenter_kwargs()), neutral_smi)


def _reenter_amine_forced_for_cation(neutral_smi: str, style: str, amine_fg: str, cation) -> str:
    """``_reenter_amine_forced_no_retained`` for the neutral amine of ``cation`` (see
    ``_reenter_for_cation``)."""
    with _hydron_scope(cation):
        return _reenter_amine_forced_no_retained(neutral_smi, style, amine_fg)


def _heavy_atom_multiset(smiles: str):
    """Counter of heavy-atom element symbols for ``smiles`` (H excluded), or None
    if it cannot be parsed. Used by the atom-coverage guard to detect an
    atom-DROPPING re-entry name (a parseable retained/NP name missing atoms)."""
    from collections import Counter
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    return Counter(a.GetSymbol() for a in m.GetAtoms() if a.GetSymbol() != 'H')


def _reenter_atom_coverage(neutral_name: str, neutral_smi: str) -> Optional[bool]:
    """ B1 atom-coverage guard (the ``covered == all-atoms``
    precondition). Re-parse ``neutral_name`` through OPSIN (PLAIN, neutral-vs-
    neutral -- valid, unaffected by 's unparseable-INTERMEDIATE concern) and
    compare its heavy-atom multiset to ``neutral_smi``:

      * True  -- the name's heavy-atom composition EQUALS the fragment's (covered).
      * False -- the name PARSES but its composition differs (the atom-DROP
                 signature: a parseable retained/NP name that silently omits
                 substituents, e.g. ``tropane`` for the benzatropine free base).
      * None -- the name is OPSIN-UNPARSEABLE. This is the legitimate
                 intermediate shape; return None so the caller LEAVES IT as-is
                 (byte-identical, no retry) -- the atom-drop bug always produces a
                 PARSEABLE name, so an unparseable one is never the bug.
    """
    from ..validation.opsin_roundtrip import opsin_parse
    try:
        parsed = opsin_parse(neutral_name)
    except Exception:
        return None
    if not parsed:
        return None
    got = _heavy_atom_multiset(parsed)
    want = _heavy_atom_multiset(neutral_smi)
    if got is None or want is None:
        return None
    return got == want


def _cation_name_rt_ok(name: str, mol) -> bool:
    """Strict 0-wrong RT gate for a hand-derived cation name, via the RELIABLE
    JPype ``opsin_parse`` (NOT the subprocess ``_quaternary_rt_ok``, which fails
    OPEN and would let an unverifiable full-stereo name -- one OPSIN cannot parse
    at ring position 3 -- ship). Parse ``name`` and require a FULL-InChIKey match
    to ``mol``. Fails CLOSED when OPSIN returns None (unparseable / jar absent):
    the caller then falls through / abstains -- never ships an unverified name."""
    if not name:
        return False
    from rdkit.Chem.inchi import MolToInchiKey

    from ..validation.opsin_roundtrip import opsin_parse
    from ..validation.twin_spellings import opsin_spelling
    try:
        parsed = opsin_parse(opsin_spelling(name))     # a PIN spelling OPSIN has no grammar for is read as its twin
        if not parsed:
            return False
        pm = Chem.MolFromSmiles(parsed)
        if pm is None:
            return False
        if MolToInchiKey(pm) != inchikey_of(mol):
            return False
        # The full key cannot place a hydron on a protonated atom (its /p layer
        # is mobile): '2-(dimethylamino)ethan-1-aminium' parses to the primary
        # aminium for the protonated tertiary amine C[NH+](C)CCN.
        from ..validation.protonation_identity import protonation_site_verdict
        return protonation_site_verdict(Chem.MolToSmiles(mol), parsed, name) != "mismatch"
    except Exception:
        return False


def _ring_aza_cation_name(neutral_name: str, mol) -> str:
    """ B1: derive the cationic name for a protonated RING nitrogen from the
    (atom-coverage-verified) neutral von-Baeyer / replacement parent name.

    A ring-N cation cannot use the acyclic ``amine -> aminium`` text transform
    (``name_aminium_cation`` would emit ``...octanium`` -- OPSIN puts the charge on
    the wrong atom). The neutral name for such a nitrogen is a skeletal ``aza``
    replacement (``...8-azabicyclo[3.2.1]octane``); the cation at that same N is
    named by EITHER the parent-hydride ``-ium`` suffix cited at the aza locant
    (``...octan-8-ium``) OR the ``azonia`` replacement (``...8-azonia-
    bicyclo[3.2.1]octane``). Both spellings are OPSIN-valid (a trace-B1
    ). Build both candidates and RETURN THE FIRST that OPSIN round-trips against
    ``mol`` via ``_cation_name_rt_ok`` (the JPype ``opsin_parse`` path -- full-InChIKey
    identity, **fail-CLOSED** whether the jar is present OR absent; NOT the subprocess
    ``_quaternary_rt_ok``, which fails OPEN when the jar is absent and would ship an
    unverifiable full-stereo name). Any full-stereo name whose descriptor sits at ring
    position 3 fails to parse -> both candidates reject -> '' (the caller abstains;
    NEVER an unverified-stereo ship).

    Returns '' (fall through to the acyclic transform) unless a skeletal ``aza`` locant is
    present and a candidate round-trips."""
    import re as _re2
    # The skeletal 'aza' replacement locants ('8-aza', '1,4-diaza', '1,4,7-triaza'). With
    # several of them the cationic nitrogen is the one whose '-ium' name the round trip
    # confirms: the check reads the position of the hydron (``_cation_name_rt_ok``).
    groups = _re2.findall(
        r'(?<![0-9a-z])(\d+[a-z]?(?:,\d+[a-z]?)*)-(?:di|tri|tetra|penta|hexa)?aza(?=[a-z])',
        neutral_name)
    locs = sorted({loc for group in groups for loc in group.split(',')},
                  key=lambda loc: (int(_re2.match(r'\d+', loc).group()), loc))
    if len(locs) > 1 and (
            'spiro' in neutral_name
            or not _re2.search(r'aza(?:bi|tri|tetra|penta|hexa)cyclo\[', neutral_name)):
        return ''   # several aza locants are read only on a von Baeyer parent of one skeleton
    candidates = []
    for loc in locs:
        # (1) parent-hydride '-ium' at the aza locant: '...octane' -> '...octan-8-ium'.
        if neutral_name.endswith('e'):
            candidates.append(f"{neutral_name[:-1]}-{loc}-ium")
    if len(locs) == 1:
        # (2) 'azonia' skeletal-replacement cation: '{loc}-aza' -> '{loc}-azonia'.
        candidates.append(
            _re2.sub(rf'(?<![0-9a-z]){_re2.escape(locs[0])}-aza(?=[a-z])',
                     f'{locs[0]}-azonia', neutral_name, count=1))
    for cand in candidates:
        if cand and _cation_name_rt_ok(cand, mol):
            if 'azonia' in cand:
                # 'SKELETAL REPLACEMENT ('a') NOMENCLATURE FOR CATIONS' (the Blue Book): "Method (1)
                # gives preferred IUPAC names" ('1-methyl-1-azabicyclo[2.2.1]heptan-1-ium chloride (PIN)');
                # the cationic 'azonia' prefix (method 2) is valid, never the PIN
                from ..metrics.provenance import record_non_pin_fragment
                record_non_pin_fragment('azonia')
            return cand
    return ''


def _classify_single_anion(mol, sites):
    """Return (cation_class, allowed_suffixes) for a single-/multi-anion fragment.

    GUARD 1: pick the FG class of the parent-bearing center, then its
    allowed_suffixes subset. For a multi-anion fragment the centers are
    homogeneous-by-construction here only when every center shares a class
    (the dicarboxylate case -> 'carboxylate'); a mixed multi-center fragment
    yields allowed=None (the seam runs unrestricted, matching the existing
    multi-anion neutralize-recurse behavior).
    """
    anions = sites['anions']
    classes = {classify_anion(mol, a) for a in anions}
    if len(classes) == 1:
        cls = next(iter(classes))
        return None, _ANION_ALLOWED_SUFFIXES.get(cls)  # None for 'carbanion'/'unknown'
    # Mixed classes (e.g. a carboxylate + an alkoxide): no single subset is safe;
    # leave the seam unrestricted (the re-entered multi-suffix parent name decides).
    return None, None


def _apply_guard3_reorder(mol, sites):
    """GUARD 3 (/) sanity check for a skeletal heteroatom charge.

    The neutralize->re-enter step already runs the SOUND cascade, which
    applies senior-skeletal-atom (the SAME element order) inside the
    re-entry — so for the single-center majority the senior-element parent is
    chosen automatically. This hook exists to make GUARD 3 EXPLICIT and auditable
    (and to refuse a pathological case where the only charged atom is a low-
    seniority element that the neutral cascade could mis-root); it does not
    re-implement. Returns True if the chosen-fragment charge layout is
    acceptable for re-entry, False to bail ('' -> legacy fallthrough).
    """
    # Single ionic center is always fine (no competition).
    charged = sites['anions'] + sites['cations']
    if len(charged) <= 1:
        return True
    # Multi-center: acceptable when all charged atoms are the SAME sign (handled
    # by GUARD 2 neutralize-all) OR share the senior element. A mixed-sign multi-
    # center is a zwitterion (caught earlier). Same-element or same-sign -> OK.
    elems = {mol.GetAtomWithIdx(s['atom_idx']).GetSymbol() for s in charged}
    if len(elems) == 1:
        return True
    # Different elements on multiple same-sign centers: re-entry's picks
    # the senior one; accept (the cascade is sound). The element order is recorded
    # here for auditability (the senior element is the parent-bearing one).
    senior = min(elems, key=lambda e: _ELEMENT_SENIORITY.get(e, 999))
    return senior in _ELEMENT_SENIORITY


import threading as _threading
from ..perception.molcache import canon_smiles, inchikey_of

_route_reentry = _threading.local()
# Legitimate route_charged nesting (a zwitterion -> its anion parent -> the
# neutral re-entry) is <= 2 levels deep. Deeper recursion means the re-entered
# form re-triggers charged/radical routing WITHOUT converging -- e.g. a radical
# metal atom whose neutralization cannot remove the radical, so the re-entry is
# still a radical: route_charged -> name_radical -> _reenter -> _handle_radical
# -> name_radical -> route_charged -> ... forever (the `[99Tc]` 14.5h hang).
# Bound it: beyond this depth route_charged bails to '' (legacy fallthrough)
# instead of hanging. Thread-local so the benchmark's worker threads stay
# independent.
_MAX_ROUTE_DEPTH = 3


def _reentry_guarded(fn):
    """Bound route_charged recursion depth (anti-hang invariant: a species must
    never loop through the chokepoint)."""
    def _wrapped(mol, style: str = 'pin') -> str:
        depth = getattr(_route_reentry, 'depth', 0)
        if depth >= _MAX_ROUTE_DEPTH:
            return ''
        _route_reentry.depth = depth + 1
        try:
            return fn(mol, style)
        finally:
            _route_reentry.depth = depth
    return _wrapped


def _declined_route_keeps_producer_record(fn):
    """A declined route (``''``, or an exception) leaves the producer record
    (``source``/``opsin``) as it found it.

    The route re-enters the whole pipeline on the neutral form (``_reenter``,
    ``_reenter_forced``, ``_reenter_gated``), and at the best-effort tier that naming
    can reach the general engine, which records itself as the producer of the call.
    When the route then returns no name, the caller names the species another way
    (``rules.radicals.name_radical`` after ``_handle_radical``), and the record of the
    discarded re-entry would label that name: '1-[(propan-2-yl)diselanyl]propane'
    (the Blue Book) read systematic_verified, source general_engine,
    at the best-effort tier, and pin_verified at the PIN tier, where the re-entry of
    'CC(C)[Se][SeH]' records nothing. A route that returns a name keeps the record its
    re-entries made (the name is built on the neutral name). The name-scoped records
    (non-PIN fragments and labels) only label a name that carries them, so they are
    kept either way."""
    def _wrapped(mol, style: str = 'pin') -> str:
        from ..metrics.provenance import producer_record, restore_producer_record
        record = producer_record()
        try:
            result = fn(mol, style)
        except BaseException:
            restore_producer_record(record)
            raise
        if not result:
            restore_producer_record(record)
        return result
    return _wrapped


def _parent_hydride_cation_element(mol) -> Optional[str]:
    """The symbol of the one atom outside the organic allowlist (``ions._has_metal``) of ``mol`` when that atom is a
    singly charged cation of a metal that ``data/metal_scope.py`` admits to ``PARENT_HYDRIDE_IONS`` (tin, lead) and
    ``mol`` is one fragment with no other charge; None otherwise. Such a cation is named on the metal's parent hydride
    by ``group14_centres.emit_group_ylium`` (the Blue Book: "stannane, SnH4, and plumbane, PbH4
    ... by replacing the 'ane' ending ... by the suffix 'ylium'"), which keeps its own scope checks."""
    from ..data.metal_scope import PARENT_HYDRIDE_IONS, has_mechanism
    from .ions import _ORGANIC_NONMETALS
    outside = [a for a in mol.GetAtoms() if a.GetSymbol() not in _ORGANIC_NONMETALS]
    if (len(outside) != 1 or len(Chem.GetMolFrags(mol)) != 1 or outside[0].GetFormalCharge() != 1
            or not has_mechanism(outside[0].GetSymbol(), PARENT_HYDRIDE_IONS)
            or any(a.GetFormalCharge() for a in mol.GetAtoms() if a.GetIdx() != outside[0].GetIdx())):
        return None
    return outside[0].GetSymbol()


def _parent_hydride_cation_name(mol) -> Optional[str]:
    """The name of a tin or lead cation that the table admits to PARENT_HYDRIDE_IONS (``_parent_hydride_cation_
    element``), named on the parent hydride of the metal and nowhere else (no other route of ``route_charged`` is built
    for a metal): the ylium name when it reads back, else '' (declined); None when ``mol`` is no such cation."""
    symbol = _parent_hydride_cation_element(mol)
    if symbol is None:
        return None
    from .group14_centres import emit_group_ylium
    centre = next(a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == symbol)
    ylium = emit_group_ylium(mol, centre)
    return ylium if ylium and _cation_name_rt_ok(ylium, mol) else ''


def _parent_hydride_ion_name(mol) -> Optional[str]:
    """The ylium name of a cation (:func:`_parent_hydride_cation_name`) or the uide name of an anion
    (:func:`_parent_hydride_uide_name`) of a metal named on its parent hydride; None when ``mol`` is neither."""
    name = _parent_hydride_cation_name(mol)
    return name if name is not None else _parent_hydride_uide_name(mol)


def _parent_hydride_uide_name(mol) -> Optional[str]:
    """The '-uide' name of an anion of a metal that ``data/metal_scope.py`` admits to ``PARENT_HYDRIDE_IONS`` (aluminium,
    gallium, indium, thallium, tin, lead): the metal is the one atom of ``mol`` outside the organic allowlist, carries
    the only charge (-1) and one bond more than the standard bonding number of its parent hydride. "ANIONS FORMED
    BY ADDITION OF HYDRIDE IONS" (the Blue Book): "the suffix 'uide' describes an anion formally derived by
    adding a hydride ion" ('lithium tert-butylbis(2-methylpropyl)alumanuide'). The name of
    ``ions._emit_group13_uide`` when it reads back, else '' (declined); None when ``mol`` is no such anion. The
    'aluminohydride' of the trivial table was the last resort for [AlH4-] before (user decision 2026-11-18: the -uide
    name)."""
    from ..data.metal_scope import PARENT_HYDRIDE_IONS, has_mechanism
    from .ions import _ORGANIC_NONMETALS, _UIDE_STD_VALENCE, _UIDE_STEMS, _emit_group13_uide
    outside = [a for a in mol.GetAtoms() if a.GetSymbol() not in _ORGANIC_NONMETALS]
    if (len(outside) != 1 or len(Chem.GetMolFrags(mol)) != 1 or outside[0].GetFormalCharge() != -1
            or outside[0].GetSymbol() not in _UIDE_STEMS or outside[0].GetNumRadicalElectrons()
            or not has_mechanism(outside[0].GetSymbol(), PARENT_HYDRIDE_IONS)
            or any(a.GetFormalCharge() for a in mol.GetAtoms() if a.GetIdx() != outside[0].GetIdx())):
        return None
    centre = outside[0]
    # hydrogen and carbon ligands only (the example of the book): a halide complex keeps its additive name
    # ('tetrachloroaluminate'); and one bond more than the standard bonding number of the parent hydride
    if (any(n.GetAtomicNum() != 6 for n in centre.GetNeighbors())
            or centre.GetDegree() + centre.GetTotalNumHs() != _UIDE_STD_VALENCE[centre.GetSymbol()] + 1):
        return None
    uide = _emit_group13_uide(mol, centre.GetIdx())
    return uide if uide and _full_inchikey_rt_ok(mol, uide) else ''


def _group14_metal_radical_element(mol) -> Optional[str]:
    """'Sn' or 'Pb' when ``mol`` is a neutral molecule of one fragment whose only atom
    outside the organic allowlist (``ions._has_metal``) is a single tin or lead atom, and
    that atom carries the molecule's only radical electrons; None otherwise.

    'Specific method and retained names' (the Blue Book): "A radical
    formally derived by the removal of two hydrogen atom from one skeletal atom of a
    mononuclear parent hydride of an element of Group 14 ... is named by replacing the 'ane'
    ending of the systematic name of the parent hydride by the suffix '-ylidene'" (
    'silylidene (preselected name)', 'benzylsilylidene (PIN)')
    gives '-yl' for one hydrogen atom removed. The Group-14 radicals of silicon and
    germanium (in the allowlist) reach the radical path below; tin and lead (``stannane``,
    ``plumbane``, ``radicals._GROUP14_HYDRIDE_RADICAL``) are metals to ``_has_metal`` and
    were refused at step 1. Ions stay out of scope: a formal charge anywhere, a second
    fragment, a second metal atom or a second radical site gives None, and so does a tin
    atom with no radical electron (tetramethylstannane is no radical).

    Only for the molecule that IS the caller's input (``_is_the_callers_input``). A tin or
    lead piece of a mixture is a COMPONENT of it (the Blue Book: "Names are
    formed by citing the names of individual compounds ..."), named by a nested ``name()``
    (``rules.adducts._name_component``) or by the salt writer, and a radical word cannot
    stand in a multi-component name: OPSIN reads none of
    '3,5,5-trimethylhexanoic acid—dioctylstannylidene (2/1)', so the adduct would not be
    named at all where its component's lambda-convention name ('9λ2-stannaheptadecane') is
    read back (measured: 2 eval molecules, 4 rows, lost at best-effort without this
    condition). The piece keeps that naming. With an OPSIN that reads adducts with a radical component, the last
    producer of a mixture name may still use the radical word (``_radical_component_of_last_resort``).

    The Group 13 metals named on their parent hydrides (``data.metal_scope.GROUP_13_HYDRIDE_METALS``: 'alumane',
    'gallane', 'indigane', 'thallane', preselected names, "PRESELECTED NAMES", the Blue Book) take the
    same path at the best-effort tier, for the caller's own input only: 'Monovalent radicals',
    "named by adding the suffix 'yl' to the name of the parent hydride, eliding the final letter 'e'", and
    'General method' for '-ylidene'; lists 'alumanyl' ... 'thallanyl' as preselected
    prefixes. '[(1E)-but-1-en-1-yl]alumanylidene' for ``CC/C=C/[Al]``. No such name is a PIN, so the
    other tiers keep their refusal and its reason."""
    try:
        from rdkit import Chem as _Chem
        if len(_Chem.GetMolFrags(mol)) != 1:
            return None
        from .ions import _ORGANIC_NONMETALS
        outside = [a for a in mol.GetAtoms() if a.GetSymbol() not in _ORGANIC_NONMETALS]
        from ..data.metal_scope import GROUP_13_HYDRIDE_METALS
        group13 = len(outside) == 1 and outside[0].GetSymbol() in GROUP_13_HYDRIDE_METALS
        if len(outside) != 1 or (outside[0].GetSymbol() not in ('Sn', 'Pb') and not group13):
            return None
        if any(a.GetFormalCharge() for a in mol.GetAtoms()):
            return None
        radical_atoms = [a.GetIdx() for a in mol.GetAtoms() if a.GetNumRadicalElectrons()]
        if radical_atoms != [outside[0].GetIdx()]:
            return None
        if group13:
            from ..metrics.provenance import best_effort_request_ctx   # not best_effort_ctx: rescues at
            if not (best_effort_request_ctx.get() is True and _is_the_callers_input(mol)):   # every tier set it
                return None
        elif not (_is_the_callers_input(mol) or _radical_component_of_last_resort()):
            return None
        return outside[0].GetSymbol()
    except Exception:
        return None


def _radical_component_of_last_resort() -> bool:
    """True while the last producer of a mixture name names its components
    (``rules.adducts.in_component_adduct_scope``) and the OPSIN in use reads adducts with a radical component
    (``opsin_capabilities.radical_adduct_enabled``; OPSIN 2.9.0 reads none). The producers before it keep the
    lambda-convention name of the piece, so a mixture named today keeps its name."""
    from .adducts import in_component_adduct_scope
    if not in_component_adduct_scope():
        return False
    from ..opsin_capabilities import radical_adduct_enabled
    return radical_adduct_enabled()


def _is_the_callers_input(mol) -> bool:
    """True when ``mol`` is the molecule the caller of the outermost ``name()`` gave
    (``namer._caller_input``: its string while that call runs), or when no ``name()`` is
    running (a direct call of a producer names the molecule it is given). False for a piece
    of it (a component of a mixture) and when either side cannot be read.

    The depth of the ``name()`` stack does not say it: the default tier runs the caller's
    molecule a second time inside the first call (``Orthonym._name_with_pin_promotion``),
    one level down, and a component of an adduct is named by a nested ``name()`` too."""
    try:
        from ..namer import _caller_input
        given = _caller_input()
        if given is None:
            return True
        from rdkit import Chem as _Chem
        whole = _Chem.MolFromSmiles(given)
        return whole is not None and _Chem.MolToSmiles(whole) == _Chem.MolToSmiles(mol)
    except Exception:
        return False


def _has_tin_or_lead(mol) -> bool:
    """True when ``mol`` holds an atom whose radical centre ``_group14_metal_radical_element`` may admit: tin, lead
    or a Group 13 parent-hydride metal (the admission depends on whether ``mol`` is the caller's input)."""
    return any(a.GetAtomicNum() in (13, 31, 49, 50, 81, 82) for a in mol.GetAtoms())


def _route_memo_key(mol, style: str):
    """The memo key of one ``route_charged`` ask, or None when the molecule cannot be
    keyed (the ask then runs unmemoised).

    The route re-enters the whole naming pipeline on the neutral form, so its value is
    a function of the ion and of everything that pipeline reads from its context: the
    style, the breadth contexts of the call (general-fallback, best-effort,
    aromatic-general, full-coverage), the N-acyl float scope, the peptide substitutive
    attempt, the forced-locant and isotope scopes, the gate re-entry and the
    session depth and a stand-in-capped probe (``rules.centre_ligands``) (the same set the decomposition memos key on,
    ``decomposition.engine._name_fragment_t4_rescue``), of whether a tin, lead or Group 13 piece is the
    caller's whole input or a piece of it and of the best-effort request (``_group14_metal_radical_element``), and of
    the route's own nesting depth: a route that sits ``_MAX_ROUTE_DEPTH - 1`` levels down has
    its own re-entry cut off, which a route at the top is not. The ion is its canonical isomeric SMILES
    (isotopes and radical electrons included)."""
    try:
        smiles = Chem.MolToSmiles(mol)
    except Exception:
        return None
    from ..assembly.fragment_naming import _fragment_guard
    from ..assembly.locant_omission import (_ISOTOPE_PARENT_POSITIONAL,
                                            _ISOTOPIC_NAMING_SCOPE,
                                            forced_locant_reason)
    from ..assembly.substituent_enumerator import _gate_is_reentrant
    from ..decomposition.engine import nacyl_float_refusing
    from ..metrics.provenance import (allow_aromatic_general_ctx, best_effort_ctx, best_effort_request_ctx,
                                      full_coverage_ctx, general_fallback_ctx)
    from ..routing import dispatch_table as _dispatch_table
    from .centre_ligands import capped_probe_ctx
    return (smiles, style, getattr(_route_reentry, 'depth', 0), capped_probe_ctx.get(),
            general_fallback_ctx.get(), best_effort_ctx.get(),
            allow_aromatic_general_ctx.get(), full_coverage_ctx.get(),
            nacyl_float_refusing(), _dispatch_table._PEPTIDE_SUBST_ACTIVE, _dispatch_table._PEPTIDE_NAME_STANDS,
            forced_locant_reason(), _ISOTOPIC_NAMING_SCOPE.get(),
            _ISOTOPE_PARENT_POSITIONAL.get(), _gate_is_reentrant(),
            getattr(_fragment_guard, 'session_depth', 0),
            _is_the_callers_input(mol) if _has_tin_or_lead(mol) else None, best_effort_request_ctx.get())


def _memoised_route(fn):
    """Ask the route once per ion for the outermost ``name()``: a repeat of the same ask
    gets the value of the first, without running the re-entry again.

    The scope-bound replay memo of nested namings (``assembly.nested_memo``): the value
    kept is a RETURNED one, a refusal (``''``) included; an exception, a spent hang
    budget (``PerfBudgetExceeded``) or the cap of an optional naming
    (``OptionalNamingCapExceeded``), passes through and keeps nothing, so a repeat after
    one asks again. A hit replays the provenance the first ask wrote and spends no
    budget (``replay_budgets=False``): the repeat is the same deterministic work whose
    outcome is already known, and charging its cold cost per hit is what ran the 500
    analysis calls out. The memo sits UNDER ``_declined_route_keeps_producer_record``,
    so a hit that carries a refusal is put back to the producer record of the caller
    exactly as a fresh refusal is, and OVER the body only; ``_reentry_guarded``'s depth
    bail-out stays outside it and is never kept. ``ORTHONYM_MEMO=off`` or no scope: the
    ask is always run (``assembly.memo``)."""
    def _wrapped(mol, style: str = 'pin') -> str:
        key = _route_memo_key(mol, style)
        if key is None:
            return fn(mol, style)
        from ..assembly.nested_memo import cached_nested_call
        return cached_nested_call("route_charged", key, lambda: fn(mol, style),
                                  replay_budgets=False)
    return _wrapped


# A neutral oxoacid OH (carboxylic, sulfur or phosphorus oxoacid).
_OXOACID_OH = Chem.MolFromSmarts(
    "[OX2H1]-[$([CX3]=O),$([SX4](=O)=O),$([SX3]=O),$([PX4]=O)]")


def _is_amidine_nitrogen(atom) -> bool:
    """True if ``atom`` is a nitrogen of an amidine group, C(-N)=N: a carbon with exactly two
    nitrogens and no chalcogen (a guanidine has three nitrogens, an isourea an oxygen)."""
    for c in atom.GetNeighbors():
        if c.GetAtomicNum() != 6:
            continue
        nbrs = [x for x in c.GetNeighbors()]
        if (sum(1 for x in nbrs if x.GetAtomicNum() == 7) == 2
                and not any(x.GetAtomicNum() in (8, 16, 34) for x in nbrs)):
            return True
    return False


def _aminium_or_azaniumyl(neutral_name: str, sites, mol) -> str:
    """Protonated-amine cation: '-aminium' suffix vs 'azaniumyl' prefix.

    when the amine IS the principal characteristic group the parent
    name ends in '-amine' (or is a bare hydride / 'ammonia'); the cation is the
    '-aminium' suffix -- the proven ``name_aminium_cation`` transform
    (cysteamine -> cysteaminium).

    / when a SENIOR characteristic group owns the suffix
    (-oic acid / -ol / -one / -amide ...), the neutral pipeline already expresses
    the amine as an 'amino' substituent PREFIX, with its locant, N-substituents
    and enclosing marks placed correctly. The protonated nitrogen is then the
    cationic substituent prefix 'azaniumyl' (azanium = NH4+,
    'azaniumyl' = the N-attached cation, the OPSIN-parseable form of the
    -aminiumyl PIN). The correct cation name therefore UPGRADES that prefix in
    place, KEEPING the senior suffix: '2-aminooctanoic acid' ->
    '2-azaniumyloctanoic acid'.

    This REPLACES the broken ``name + 'ium'`` fallback (ions.name_aminium_cation)
    which appended 'ium' to the whole senior-group name ('...octanoic acidium').

    Guarded so the neutral name's locant / N-substituents carry over
    unambiguously: exactly ONE cationic site and exactly ONE 'amino' prefix
    token. Any other shape (multi-amine, ring-N protonation with no 'amino'
    prefix, ambiguous) falls back to the existing suffix transform --
    byte-identical, no regression.
    """
    from .ions import name_aminium_cation
    n_cation_sites = len(sites['cations'])
    # (the Blue Book) with: the hydron of a skeletal atom of a
    # ring is cited at that atom's locant, which the name of the neutral molecule does not give
    if any(mol.GetAtomWithIdx(site['atom_idx']).IsInRing() for site in sites['cations']):
        return ''
    low = neutral_name.strip().lower()
    # (the Blue Book): the hydron of an amidine group is expressed by the
    # cationic suffix 'imidamidium' (Table 7.4,: 'amide' -> 'amidium'), the neutral name's
    # 'imidamide' with 'ium' added. The nitrogen is that of the principal group, not an 'amino'
    # prefix: swapping a free amino group of the neutral name to 'azaniumyl' would put the charge
    # on another atom.
    if (n_cation_sites == 1 and low.endswith('imidamide')
            and _is_amidine_nitrogen(mol.GetAtomWithIdx(sites['cations'][0]['atom_idx']))):
        return name_aminium_cation(neutral_name)
    is_principal = (low == 'ammonia' or low.endswith('amine')
                    or low.endswith('amin') or low.endswith('ane'))
    if (not is_principal) and n_cation_sites == 1:
        # the PIN: the cation is the principal group; also when the neutral name is a retained name with
        # no 'amino' prefix ('glycine' -> '1-carboxymethanaminium', not the 'glycinium', no PIN)
        from .protonated_aminium import name_protonated_aminium
        if (aminium := name_protonated_aminium(mol, sites['cations'][0])) and _cation_name_rt_ok(aminium, mol):
            return aminium   # read back here: a name of another molecule must not displace the branches below
    if (not is_principal) and n_cation_sites == 1 and low.count('amino') == 1:
        swapped = neutral_name.replace('amino', 'azaniumyl', 1)
        # Valid (the caller round-trips it) but never a PIN: a cation is senior
        # to every neutral class that can own the suffix here --
        # lists '6 Cations' before '7 Acids' (the Blue Book), and a
        # carboxylic acid then becomes the 'carboxy' prefix "When another group
        # is present that has priority for citation as suffix" (
        # '4-carboxy-1-methylpyridin-1-ium chloride (PIN)'). So
        # the PIN is aminium-principal ('2-carboxy-N-methylethan-1-aminium'),
        # not '3-(methylazaniumyl)propanoic acid'; a carbon-substituted
        # azaniumyl prefix is not a PIN prefix either.
        # Name-scoped label: a shipped name is demoted when it contains the
        # swapped prefix word ('methylazaniumyl', 'azaniumyl') -- also after a
        # later step rebuilds the parent around it (an amide made from the
        # swapped acid name).
        start = swapped.index('azaniumyl')
        while start > 0 and swapped[start - 1].isalpha():
            start -= 1
        from ..metrics.provenance import record_non_pin_fragment
        record_non_pin_fragment(swapped[start:swapped.index('azaniumyl') + len('azaniumyl')])
        return swapped
    return name_aminium_cation(neutral_name) or ''


def _quaternary_rt_ok(name: str, mol) -> bool:
    """Mono-cation OPSIN round-trip backstop for the quaternary-aminium name.

    a phase.1 (183 precedent): parse the generated ``name`` back
    through OPSIN and confirm it reconstructs the SAME structure as ``mol`` (strict
    RDKit-canonical identity). A malformed quaternary name therefore fails CLOSED
    (the caller returns '') rather than shipping a structurally-wrong name.

    Fails OPEN (returns True) when the OPSIN jar is absent / the subprocess could
    NOT run (timeout / OSError), mirroring the existing fail-open-on-jar-missing
    convention so CI without OPSIN does not block. Uses the shared 10s-timeout
    ``OpsinOracle._invoke_opsin`` (NO ``-r`` flag — that radical-allowing change is
    Plan 04, not this gate). This is the targeted backstop for the rare
    quaternary class, NOT a new gate for all rows.
    """
    if not name:
        return False
    try:
        from ..assembly.retained_substitution import OpsinOracle
        # Resolve the OPSIN jar the same way the namer does (a phase/169
        # precedent); if it cannot be found the oracle's _jar stays None and
        # _invoke_opsin raises -> the outer except fails OPEN (jar-missing).
        from ..validation.opsin_roundtrip import _find_opsin_jar
        _jar = _find_opsin_jar()
        oracle = OpsinOracle(opsin_jar=_jar)
        if oracle._jar is None:
            return True  # jar missing -> fail OPEN (CI without OPSIN must not block)
        opsin_smi, ran = oracle._invoke_opsin(name)
    except Exception:
        # Oracle construction / invocation environment failure -> fail OPEN.
        return True
    if not ran:
        # Subprocess could not run (timeout / OSError / jar missing) -> fail OPEN.
        return True
    if not opsin_smi:
        # OPSIN ran and DEFINITIVELY rejected the name -> fail CLOSED.
        return False
    try:
        opsin_canon = canon_smiles(opsin_smi)
        mol_canon = Chem.MolToSmiles(mol, canonical=True)
        return opsin_canon == mol_canon
    except Exception:
        # Could not canonicalize the OPSIN structure -> fail CLOSED (the name did
        # not parse back to a comparable structure).
        return False


def _uronium_rt_ok(name: str, mol) -> bool:
    """InChIKey (resonance-tolerant) OPSIN round-trip backstop for the uronium class.

    Task 8B RC3: the parent cation ``uronium`` represents BOTH tautomeric
    structures of protonated (iso)urea, so a well-formed uronium name and its input can
    have DIFFERENT localised canonical SMILES while denoting the same delocalised cation
    (e.g. ``N,S-dimethyl-N'-phenylthiouronium`` <-> a charge-shifted resonance form).
    A strict canonical-SMILES comparison (``_quaternary_rt_ok``) would reject those
    correct names, so this compares the InChIKey — the project's headline correctness
    oracle, which normalises the resonance/tautomer difference — giving a true 0-wrong
    check for the class. Fails OPEN (True) when OPSIN cannot run (jar missing / timeout),
    mirroring ``_quaternary_rt_ok`` so CI without OPSIN does not block; fails CLOSED
    (False) on a definitive OPSIN rejection or an InChIKey mismatch.
    """
    if not name:
        return False
    try:
        from ..assembly.retained_substitution import OpsinOracle
        from ..validation.opsin_roundtrip import _find_opsin_jar
        _jar = _find_opsin_jar()
        oracle = OpsinOracle(opsin_jar=_jar)
        if oracle._jar is None:
            return True  # jar missing -> fail OPEN
        opsin_smi, ran = oracle._invoke_opsin(name)
    except Exception:
        return True
    if not ran:
        return True
    if not opsin_smi:
        return False
    try:
        from rdkit.Chem import inchi
        op_mol = Chem.MolFromSmiles(opsin_smi)
        if op_mol is None:
            return False
        op_ik = inchi.MolToInchiKey(op_mol)
        mol_ik = inchikey_of(mol)
        return bool(op_ik) and op_ik == mol_ik
    except Exception:
        return False


@_reentry_guarded
@_declined_route_keeps_producer_record
@_memoised_route
def route_charged(mol, style: str = 'pin') -> str:
    """THE single mandatory parent-selection chokepoint (CHOKE-01 / CHOKE-02).

    Generalizes _name_oxoacid_anion to every charged class. Returns the IUPAC
    name, or '' on any failure / out-of-scope shape (caller falls through to the
    legacy cascade — byte-identical contract).

    Pipeline (IMPLEMENTATION-MAP):
      1. metal complex                       -> '' (salt composition is Plan 04)
      2. multi-fragment (salt / arbitrary)   -> '' (salt composition is Plan 04)
      3. classify ionic centers + GUARDS 1-4
      4. neutralize the fragment (+ sanitize)
      5. re-enter Orthonym(style).name(neutral_smi)
      6. apply_ion_suffix_to_name(..., allowed_suffixes=<class subset>, cation_class=<class>)
    """
    if mol is None:
        return ''

    # --- Step 1: metal complex -> Plan 04 (keep the anion-path regression clean).
    # simple-metal-salt composition (<cation word> <anion>) is Plan 04;
    # for now metals fall through so the byte-identical anion seam is untouched.
    # One exception: the tin or lead atom of a neutral molecule that carries
    # all of its radical electrons is the Group-14 mononuclear parent hydride of a radical
    # ('dimethylstannylidene'), named on the path silicon and germanium take below.
    _group14_centre = _group14_metal_radical_element(mol)
    if (_ylium := _parent_hydride_ion_name(mol)) is not None or (_has_metal(mol) and _group14_centre is None):
        return _ylium or ''

    # --- Step 2: multi-fragment (dot-disconnected salt / arbitrary) -> Plan 04.
    if len(Chem.GetMolFrags(mol)) > 1:
        return ''

    # --- Step 2b (charged-species fix, 169.6 caveats, a phase): retained-name-first ONLY for
    # the CATEGORY of retained charged species that LACK a valid systematic PIN — i.e.
    # whose neutralize -> re-name -> re-apply-suffix path produces an OPSIN-unparseable
    # systematic form that the gate then suppresses to 'unknown' (the documented
    # 169.6 regression, audit Dim-08 §B Cause 1; sulfonium aminoxide/
    # bistriflimide /). This is DELIBERATELY NARROW: species WITH a valid
    # systematic PIN that the chokepoint already produces — alkoxides (-> -olate, the
    # systematic) and carboxylate (poly)anions (-> deferred -ate) — are NOT here
    # and keep their 169.6 chokepoint/defer routing (GUARD 1/2). RT-safe by construction.
    _canon = Chem.MolToSmiles(mol)
    if _canon in _RETAINED_FIRST_CHARGED:
        from ..data.ion_retained_names import get_anion_name, get_cation_name
        _retained = get_cation_name(_canon) or get_anion_name(_canon)
        if _retained:
            return _retained

    # --- Step 3: enumerate + classify ionic / radical centers.
    sites = get_ion_sites(mol)  # excludes internal nitro/azide/N-oxide/diazo
    n_anions = len(sites['anions'])
    n_cations = len(sites['cations'])
    from ..perception.ions import get_radical_sites
    radical_sites = get_radical_sites(mol)
    # a radical ion whose charge and radical sit on one atom of a
    # mononuclear ionic parent ('trimethylboranuidyl', 'propyloxidaniumyl').
    if n_anions or n_cations:
        from .radicals import _name_mononuclear_radical_ion
        _radical_ion = _name_mononuclear_radical_ion(mol)
        if _radical_ion:
            return _radical_ion

    # The common neutralize/ionize TAIL (Step 4+) is shared by the cation and anion
    # single-sign branches. One late anion-only tail fallback reads ``_single``, which
    # is assigned ONLY inside the `elif n_anions and not n_cations` branch. A
    # single-CATION shape that falls through to the tail with a falsy ``ionized`` hit
    # ``if _single == {'aminide'} …`` with ``_single`` UNBOUND -> an UnboundLocalError
    # (surfaced on a silicon cation; caught upstream as an abstain, so 0-wrong held,
    # but a caught crash is a latent robustness defect). Seed ``_single`` with a no-op
    # default so a cation reaches the final ``return ''`` cleanly. ``anion_is_iminide``
    # and ``anion_override_fg`` ALREADY have safe defaults further down before any tail
    # read; they are re-seeded here only for locality/symmetry (harmless no-ops).
    # Behaviour-preserving: the anion branch overwrites ``_single``, and the only tail
    # branch that EMITS is gated on ``anion_override_fg is not None`` -> a no-op for a
    # cation. No new emission.
    _single: set = set()
    anion_is_iminide = False
    anion_override_fg = None

    if n_anions == 0 and n_cations == 0 and not radical_sites:
        return ''  # nothing charged/radical here (internal-only charge -> neutral)

    # GUARD 4: zwitterion anion-is-parent override. The anion is FORCED
    # as the parent; a separable cation is demoted to an (…azaniumyl)
    # substituent prefix; a skeletal cation is deferred to the legacy
    # path. 169.6-04 (was a Plan-03 detect-and-defer seam).
    if _is_zwitterion(sites):
        return _zwitterion_name(mol, sites, style)

    # W4-I3: R-S+ / R-Se+ sulfanylium/selanylium. RDKit assigns a
    # 1-coordinate chalcogen cation SPURIOUS radical electrons (a valence-model
    # artifact — chemically it is a closed-shell cation, the Blue Book phenylsulfanylium
    # PIN), so it would trip the radical-ion bail below. Intercept it here as the
    # genuine cation it is. emit_chalcogen_ylium is tightly gated (S/Se, +1, 0 H,
    # one carbon substituent), so a REAL radical / other onium never matches (-> '').
    if n_cations == 1 and not n_anions:
        cc = classify_cation(mol, sites['cations'][0])
        if cc == 'onium':
            from .ions import emit_chalcogen_ylium
            cy = emit_chalcogen_ylium(mol, sites['cations'][0]['atom_idx'])
            # 0-wrong RT gate (mirrors the emit_halogen_onium / emit_onium_hydride_parent
            # siblings below): emit_chalcogen_ylium names its carbon substituent via the
            # shared classify_substituent, so a mis-named ligand (e.g. the cyano fix
            # widening what that helper returns) must be full-InChIKey verified before
            # shipping. [S+]C#N -> cyanosulfanylium is now proven, not lucky.
            if cy and _cation_name_rt_ok(cy, mol):
                return cy

    # (the Blue Book): a disubstituted halogen(III) cation R2X+ (diaryl-
    # iodanium) is named on the halogen parent hydride + '-ium' — the SYSTEMATIC PIN
    # ((C6H5)2I+ -> diphenyliodanium), the cation mirror of the diphenyliodanuide
    # -uide anion. classify_cation returns 'unknown' for a halogen centre and the generic neutralize path cannot
    # build it (drop-charge -> a neutral halogen radical; add-H -> the λ-parent): emit_halogen_onium owns it.
    # RT-gated (0-wrong). Likewise a Si/Ge/B centre that lost a hydride ion (the Blue Book, emit_group_ylium)
    # and a substituted As/Sb/Bi onium (emit_pnictogen_onium).
    if n_cations == 1 and not n_anions:
        from .group14_centres import emit_group_ylium
        from .ions import emit_halogen_onium
        from .pnictogen_onium import emit_pnictogen_onium
        ho = (emit_halogen_onium(mol, sites['cations'][0]['atom_idx'])
              or emit_group_ylium(mol, sites['cations'][0]['atom_idx'])
              or emit_pnictogen_onium(mol, sites['cations'][0]['atom_idx']))
        if ho and _cation_name_rt_ok(ho, mol):
            return ho

    # Task 8B RC3 (the Blue Book): a SUBSTITUTED uronium / thiouronium cation
    # (protonated iso/urea — a C bonded to two N + one O/S, net +1) is named on the
    # retained parent cation 'uronium'/'thiouronium' with N,N'/O/S substituent locants
    # -> N,N'-dimethyl-O-phenyluronium. The neutralize path cannot reach it (the neutral
    # isourea names as a carbamimidate ester). emit_uronium is tightly gated (2 N + one
    # O/S, >=1 substituent) so guanidinium (3 N) and the unsubstituted retained parents
    # never match; the RT gate then fails a mis-built name CLOSED (0-wrong).
    if n_cations == 1 and not n_anions:
        from .ions import emit_uronium
        ur = emit_uronium(mol, sites)
        if ur and _uronium_rt_ok(ur, mol):
            return ur

    # (the Blue Book, "ethylideneoxidanium (PIN)", "acetyloxidanium
    # (PIN)"): a SUBSTITUTED mononuclear chalcogen cation R(n)X+ (X = O/S/Se/
    # Te, +1, not in a ring, not bonded to another chalcogen) is named on the parent
    # hydride oxidane/sulfane/selane/tellane + '-ium' with alkyl / acyl / alkylidene
    # substituent prefixes -- the systematic PIN, NOT the '-a'/'-onia'-replacement
    # spelling (CC=[OH+] -> ethylideneoxidanium, not 1-oxaprop-1-en-1-ium). The
    # neutralize/re-enter path cannot build it (the neutral chalcogen is a different
    # constitution), so emit_onium_hydride_parent owns it directly. Tightly scoped
    # (mononuclear chalcogen, +1) and RT-gated (0-wrong): a mis-built name fails
    # CLOSED. Runs after the ylidene/halogen/uronium onium carve-outs above so those
    # narrower classes win first.
    if n_cations == 1 and not n_anions:
        from .ions import emit_onium_hydride_parent
        oh = emit_onium_hydride_parent(mol, sites['cations'][0]['atom_idx'])
        if oh and _cation_name_rt_ok(oh, mol):
            return oh

    # (the Blue Book): a single carbon bearing a DOUBLE (or higher) positive
    # charge is the geminal, one-atom degenerate of the poly-carbenium — two -ylium
    # free valences on ONE skeletal carbon (C[C+2]C -> propane-2,2-bis(ylium)).
    # get_ion_sites reports it as a SINGLE +2 cation, so the >=2-CENTRE poly-ylium
    # branch (in the n_cations>=2 block below) never sees it and the generic
    # neutralize/re-enter seam drops a charge (-> 'propylium', a wrong +1 molecule).
    # emit_poly_cation_ylium (generalized to a per-centre charge multiplicity) builds
    # the bis(ylium) form. RT-gated (0-wrong): a mis-built name fails CLOSED; the
    # emitter itself fails closed on rings / substituted / non-carbon shapes, so
    # every existing single-cation class (onium/ylium carve-outs above, ordinary +1
    # ylium below) is untouched (a +1 carbon does not enter this >=2-charge branch).
    if n_cations == 1 and not n_anions:
        _c0_idx = sites['cations'][0]['atom_idx']
        _c0_atom = mol.GetAtomWithIdx(_c0_idx)
        if _c0_atom.GetSymbol() == 'C' and _c0_atom.GetFormalCharge() >= 2:
            from .ions import emit_poly_cation_ylium
            _py = emit_poly_cation_ylium(mol, [_c0_idx])
            if _py and _cation_name_rt_ok(_py, mol):
                return _py

    # a phase (a trace internal notes Q4): the SAME
    # RDKit valence-model artifact documented above for R-S+/R-Se+ also hits
    # the charge-shifted diazonium TWIN (R-N=N+). Its terminal N+ is degree-1
    # with only a DOUBLE bond (valence contribution 2) against the
    # +1-charged N's required valence of 4, so RDKit fills the shortfall
    # with 2 SPURIOUS radical electrons -- the canonical drawing's proximal
    # N+ (triple bond + single bond to the parent = valence 4, exact) gets 0.
    # Chemically both drawings are the SAME closed-shell diazonium cation
    # (BB). Treat this one spurious site as not a radical at all,
    # so the ordinary single-cation path below (unchanged; still runs
    # _apply_guard3_reorder and every other guard) handles both drawings
    # exactly alike via the existing 'diazonium' -> _name_diazonium branch.
    #
    # Defense-in-depth (a review review, 2026-08-15): the condition MUST match the
    # exact artifact signature, not just "1 radical site == 1 cation site,
    # classified diazonium" -- that looser test also matches a GENUINE
    # open-shell monoradical cation such as ``c1ccccc1[N+]=N`` (1 radical
    # electron on a degree-2 N; classify_cation says 'diazonium' for it because
    # it is a terminal N2 unit, as it is for the closed-shell ion, and a radical
    # count is not part of that test). Requiring exactly 2 radical
    # electrons on a DEGREE-1 atom whose SOLE bond is a DOUBLE bond pins this
    # to the valence-shortfall artifact only -- mirrors the rigor of the R-S+/
    # R-Se+ carve-out above (which gates on element/charge/H-count/substituent
    # count, not just "1 radical + 1 cation, same atom"). A genuine radical
    # cation now falls through to the ordinary "radical ion -> bail" guard
    # below instead of building a candidate has to catch.
    if (len(radical_sites) == 1 and n_cations == 1 and not n_anions
            and radical_sites[0]['atom_idx'] == sites['cations'][0]['atom_idx']
            and radical_sites[0]['n_electrons'] == 2
            and classify_cation(mol, sites['cations'][0]) == 'diazonium'):
        _rad_atom = mol.GetAtomWithIdx(radical_sites[0]['atom_idx'])
        _rad_nbrs = _rad_atom.GetNeighbors()
        if (_rad_atom.GetDegree() == 1 and len(_rad_nbrs) == 1
                and mol.GetBondBetweenAtoms(
                    _rad_atom.GetIdx(), _rad_nbrs[0].GetIdx()
                ).GetBondType() == Chem.BondType.DOUBLE):
            radical_sites = []

    # A charged AND radical species (radical ion) is out of scope here -> bail.
    if radical_sites and (n_anions or n_cations):
        return ''

    # --- Determine the ionic-suffix obligation (GUARD 1 + class-keyed transforms).
    total_charge = sum(a['charge'] for a in sites['anions']) \
        + sum(c['charge'] for c in sites['cations'])
    cation_class: Optional[str] = None
    allowed_suffixes = None
    cation_kind: Optional[str] = None
    add_h_for_cation = False
    radical_suffix = None
    anion_override_fg: Optional[str] = None  # T3: forced principal FG for the retry
    anion_is_iminide = False  # enables the RT-audited iminide locant omission

    if radical_sites:
        # HETEROATOM-CENTRED radicals (/ parent-hydride
        # radicals azanyl/sulfanyl/boranyl/azanylidene; amine/imine/amide
        # compound suffixes methanaminyl/propan-1-iminyl/formamidyl
        # multiplicative (ethane-1,2-diyl)bis(aminyl)) are named FIRST, with the
        # correct element-keyed contraction — the carbon chokepoint below drops the
        # whole 'ane' and would emit the wrong 'azyl'/'sulfyl'/'boryl'. The namer
        # fail-closes ('') for carbon-centred / out-of-scope radicals so the carbon
        # path runs unchanged (W4-I1).
        from .radicals import name_heteroatom_radical
        _het = name_heteroatom_radical(mol, radical_sites, style)
        # Second layer over the producers' own strict round trip: a heteroatom
        # radical name must parse back to the input (full key + radical graph).
        if _het and _full_inchikey_rt_ok(mol, _het):
            return _het
        # Radicals funnel through the chokepoint too (kill radicals.py alkyl
        # carbon counting): neutralize -> re-enter -> append the -yl/
        # -ylidene/-ylidyne suffix (applied AFTER re-entry below). SCOPE: ONLY a
        # carbon-centered ALKYL/-ylidene/-ylidyne radical. The acyl (R-C(=O).),
        # oxyl (R-O.), and aryl subtypes are NOT a plain parent-hydride hydrogen
        # loss (acyl -> -oyl on the acid name; oxyl -> -oxyl; aryl -> the ring
        # radical) and keep their structured radicals.py helpers -> bail here so
        # name_radical / _handle_radical fall through to them.
        if len(radical_sites) >= 2:
            # multi-site free valences on ONE acyclic all-carbon parent.
            # Scope: every site element C, n_electrons<=3, none acyl/oxyl/aryl/
            # aminyl/thiyl (those are not plain parent-hydride H-loss). The namer
            # fail-closes ('') on anything else (hetero/ring/off-parent/mixed).
            from .radicals import classify_radical
            if any(s['element'] != 'C' or s['n_electrons'] > 3 for s in radical_sites):
                return ''
            if any(classify_radical(mol, s)['subtype'] in
                   ('acyl', 'oxyl', 'aryl', 'aminyl', 'thiyl') for s in radical_sites):
                return ''
            from .ions import emit_parent_hydride_polyvalent_suffixes
            centers = [(s['atom_idx'], s['n_electrons']) for s in radical_sites]
            # 0-wrong RT gate: this emitter names substituents via the shared
            # classify_substituent (widened by the cyano fix) and has no atom-drop
            # veto of its own, so full-InChIKey verify before shipping; '' on
            # failure. Every in-scope diyl/triyl/diylidene name round-trips, so no
            # existing polyvalent radical regresses.
            poly = emit_parent_hydride_polyvalent_suffixes(mol, centers)
            if poly and _full_inchikey_rt_ok(mol, poly):
                return poly
            return ''
        from .radicals import classify_radical
        rinfo = classify_radical(mol, radical_sites[0])
        if rinfo['subtype'] in ('acyl', 'oxyl', 'aryl', 'aminyl', 'thiyl', 'benzylic'):
            return ''  # structured helpers / out of scope -> legacy fallthrough
        # 'benzylic': bail so _handle_radical falls to name_radical, whose
        # (now-canonical) RETAINED_RADICALS lookup ships the retained PIN
        # 'benzyl' instead of the non-PIN 'toluenyl' fallback.
        n_e = radical_sites[0]['n_electrons']
        radical_suffix = {1: 'yl', 2: 'ylidene', 3: 'ylidyne'}.get(n_e)
        if radical_suffix is None:
            return ''
    elif n_cations and not n_anions:
        if not _apply_guard3_reorder(mol, sites):
            return ''
        cclasses = {classify_cation(mol, c) for c in sites['cations']}
        if len(cclasses) != 1:
            return ''  # heterogeneous multi-cation -> legacy fallthrough
        ccls = next(iter(cclasses))
        # W4-I3: MULTI-cation handling. The ONLY in-scope multi-cation
        # construction here is a homogeneous poly-AMINIUM -> the bis/tris(aminium)
        # compound-suffix form (mirror of the W4-I2 poly-anion bis(aminide) path):
        # [NH3+]CC[NH3+] -> ethane-1,2-bis(aminium) (the Blue Book). Neutralize ALL
        # centres -> re-enter -> map the neutral di/tri-amine suffix to
        # 'bis(aminium)' (NOT 'diaminium'). EVERY other multi-cation
        # shape (poly-onium on a phenylene needs a MULTIPLICATIVE engine; poly-
        # quaternary; mixed) FAILS CLOSED here so the single-cation generic seam
        # below never emits a wrong '…diaminium' — the caller's neutralize-recurse
        # then names the neutral form (suppressed by the SELF gate) rather than
        # shipping a wrong charged name.
        if len(sites['cations']) >= 2:
            # (the Blue Book): two or more hydron-addition
            # centres that are skeletal atoms of ONE ring parent hydride -> the
            # ring parent + locants + 'diium'/'triium' ('1,4-dioxane-1,4-diium
            # (PIN)'). Strict round trip with the hydrons on the same
            # atoms. First, because the constructions below name centres that are
            # not ring atoms (an -amine suffix, a linker of bare onium units); on
            # a decline they run unchanged.
            from .ions import emit_ring_poly_cation_ium
            ring_poly = emit_ring_poly_cation_ium(
                mol, [c['atom_idx'] for c in sites['cations']])
            if ring_poly and _cation_name_rt_ok(ring_poly, mol):
                return ring_poly
            if ccls == 'aminium':
                from .ions import _poly_to_bis_cation_suffix
                _neutral = _neutralize_fragment(mol)
                _nn = ''
                if _neutral:
                    try:
                        _nn = _reenter(_neutral, style)
                    except (RecursionError, ValueError, RuntimeError):
                        _nn = ''
                bis = _poly_to_bis_cation_suffix(_nn) if _nn else ''
                if bis:
                    return bis
            # (/ the Blue Book): >= 2 carbenium -ylium centres
            # on ONE acyclic all-carbon parent -> suffix multiplication
            # 'parent-<locs>-bis(ylium)' ([CH2+]C[CH2+] -> propane-1,3-bis(ylium),
            # [CH2+][CH2+] -> ethane-1,2-bis(ylium)). emit_poly_cation_ylium fails
            # closed ('') on rings (a ring poly-ylium needs Item-4 ring numbering)
            # and substituted / off-parent shapes -> fall through.
            if ccls == 'ylium':
                from .ions import emit_poly_cation_ylium
                poly_yl = emit_poly_cation_ylium(
                    mol, [c['atom_idx'] for c in sites['cations']])
                if poly_yl:
                    return poly_yl
            # >= 2 terminal -N#N+ diazonium groups on ONE
            # ring parent -> 'ring-<locs>-bis(diazonium)' (N#[N+]c1ccc([N+]#N)cc1 ->
            # benzene-1,4-bis(diazonium)). _name_poly_diazonium severs every group,
            # names the ring parent, numbers the attachment set, and RT-gates the
            # composed name (0-wrong). Fails closed ('') on non-ring / fused parents.
            if ccls == 'diazonium':
                pdz = _name_poly_diazonium(
                    mol, [c['atom_idx'] for c in sites['cations']], style)
                if pdz:
                    return pdz
            # a phase: a SYMMETRIC bis-quaternary-ammonium
            # dication joined by a straight, saturated, unbranched all-carbon
            # bridge -> the multiplicative '{bridge-diyl}bis({onium unit})'
            # assembly, e.g. hexamethonium
            # C[N+](C)(C)CCCCCC[N+](C)(C)C -> hexane-1,6-diylbis(trimethyl-
            # azanium). emit_bis_quaternary_ammonium fails closed ('') on
            # anything asymmetric / ring-borne / branched-bridge, falling
            # through unchanged to the legacy path below.
            # The substitutive '-bis(aminium)' PIN comes first (
            # emit_bis_quaternary_aminium, full-InChIKey RT-gated); the
            # multiplicative azanium name is its verified general-tier fallback
            # (cation_to_prefix labels it: record_amine_cation_prefix).
            if ccls == 'quaternary' and len(sites['cations']) == 2:
                from .ions import emit_bis_quaternary_aminium, emit_bis_quaternary_ammonium
                bis_aminium = emit_bis_quaternary_aminium(mol, sites['cations'])
                if bis_aminium:
                    return bis_aminium
                biq = emit_bis_quaternary_ammonium(mol, sites['cations'])
                if biq:
                    return biq
            # (Case B, the Blue Book): exactly 2 IDENTICAL bare
            # ONIUM units (O/S/P/Se+) on ONE divalent skeletal linker ->
            # '(LINKER)bis(onium)' ([PH3+]c1ccc([PH3+])cc1 -> (1,4-phenylene)-
            # bis(phosphanium)). Mirrors the bis-quaternary linker assembly but
            # allows a benzene phenylene linker and the free onium unit. RT-gated;
            # fails closed ('') on substituted units / non-divalent-linker shapes.
            if ccls == 'onium' and len(sites['cations']) == 2:
                biq = _name_bis_parent_ion_linker(
                    mol, [c['atom_idx'] for c in sites['cations']], 'onium', style)
                if biq:
                    return biq
            return ''
        # W4-I3: a diazonium cation R-N2+ is named by appending
        # 'diazonium' to the parent hydride obtained by SEVERING the whole -N#N+
        # group and capping the attachment with H ([N+](#N)c1ccccc1 -> benzene ->
        # benzenediazonium). The generic neutralize (drop-charge) over-valences the
        # surviving N, so a dedicated sever-and-name emitter owns it. Decline ('')
        # -> fall through.
        if ccls == 'diazonium':
            dz = _name_diazonium(mol, sites['cations'][0]['atom_idx'], style)
            if dz:
                return dz
        # W8-P5 Task 1: an acylium cation R-C(+)=O is named on the
        # RECONSTRUCTED ACID (add -OH), never the generic hydride-loss
        # ('add H' -> aldehyde) path below -- emit_acylium owns it. Mirrors the
        # diazonium interception immediately above.
        if ccls == 'acylium':
            acy = emit_acylium(mol, sites['cations'][0]['atom_idx'], style)
            if acy:
                return acy
        # method (1): a single ONIUM (P+/S+/O+/...) at a SPIRO
        # JUNCTION -- a ring hetero-cation whose four bonds are all ring bonds --
        # cannot be neutralized (the neutral atom is over-valent, SanitizeMol
        # raises) so the generic neutralize -> re-enter seam below abstains. Name
        # it as the neutral heteroatom-spiro PARENT + '-ium' at the cation locant
        # (...phosphaspiro...-ium / ...thiaspiro...-ium, the PIN method (1); NOT
        # the 'onia' cationic-replacement form). name_charged_spiro_system is
        # scoped to a spiro-ATOM cation, so it cannot override a working
        # ring-member onium; RT-gate and ship only on a full-InChIKey match.
        if ccls == 'onium' and len(sites['cations']) == 1:
            cat_idx = sites['cations'][0]['atom_idx']
            if mol.GetAtomWithIdx(cat_idx).IsInRing():
                from .spiro import name_charged_spiro_system
                spiro_ium = name_charged_spiro_system(mol, cat_idx)
                if spiro_ium and _cation_name_rt_ok(spiro_ium, mol):
                    return spiro_ium
            # (the Blue Book "General rule for systematically naming cationic
            # centers in parent hydrides"; "1,2,3-trimethyltrisulfan-2-ium
            # (PIN)", "2,2-dichloro-1,1,1-trimethyldiphosphan-1-ium (PIN)",
            # dioxidane family): a CATENATED homonuclear chalcogen /
            # pnictogen cation (trisulfan-2-ium, diphosphan-1-ium, dioxidan-1-ium)
            # or a substituted MONONUCLEAR pnictogen cation (chlorotri(methyl)-
            # phosphanium) is named on the parent hydride + '-ium', NOT the
            # '-a'/'-onia'-replacement form. The emitter declines ('') for
            # a ring / chalcogen-mononuclear / out-of-scope centre, so the existing
            # onium path is byte-identical on decline. RT-gate: ship only on a
            # full-InChIKey match.
            from .ions import emit_parent_hydride_cumulative_suffix
            ph_ium = emit_parent_hydride_cumulative_suffix(mol, cat_idx, 'ium')
            if ph_ium and _cation_name_rt_ok(ph_ium, mol):
                return ph_ium
        # (R-S+/R-Se+ sulfanylium is intercepted earlier, before the radical-ion
        # bail, because RDKit flags the 1-coordinate chalcogen cation as a radical.)
        #.1 (+ Table 7.4): a QUATERNARY ammonium N (0 H, degree
        # >= 4) CANNOT take the _neutralize_fragment path — removing the lost
        # proton leaves an over-valent neutral N and SanitizeMol raises -> ''
        # (RESEARCH Pitfall 2) — and it is NOT an azaniumyl-prefix case (
        # azaniumyl is zwitterion-only). Name it directly via the
        # demote-N -> find_principal_chain -> '-aminium' emitter on the ORIGINAL
        # mol. C[N+](C)(C)C -> N,N,N-trimethylmethanaminium.
        if ccls == 'quaternary' and len(sites['cations']) == 1:
            cat_idx = sites['cations'][0]['atom_idx']
            # W4-I3 (/): a quaternary RING N+ is named on the
            # ring parent with the -ium suffix and the exocyclic substituents at
            # the ring-N locant (C[N+]1(C)CCCCC1 -> 1,1-dimethylpiperidin-1-ium,
            # C[N+]1(C)CCOCC1 -> 4,4-dimethylmorpholin-4-ium), NOT demoted to an
            # acyclic amine chain (name_quaternary_aminium would linearize the
            # ring). The ring emitter's DEMOTE branch severs the substituents,
            # names the bare ring, and re-cites them at the centre locant. On
            # decline (fused/multi-ring) it returns '' -> fall through to the
            # acyclic quaternary-aminium emitter below.
            if mol.GetAtomWithIdx(cat_idx).IsInRing():
                from .ions import emit_parent_hydride_cumulative_suffix
                ring_ium = emit_parent_hydride_cumulative_suffix(mol, cat_idx, 'ium')
                if ring_ium:
                    return ring_ium
                # method (1): a quaternary onium at a SPIRO JUNCTION
                # (a ring N+ whose four bonds are all ring bonds) has no exocyclic
                # substituent for emit_parent_hydride's DEMOTE branch to sever, and
                # it cannot be neutralized (the neutral 4-bonded N is over-valent).
                # Name it as the neutral aza-spiro PARENT + '-ium' at the cation
                # locant (...azaspiro...-ium, the PIN; NOT ...azoniaspiro...), then
                # RT-gate: ship only on a full-InChIKey match, else abstain.
                from .spiro import name_charged_spiro_system
                spiro_ium = name_charged_spiro_system(mol, cat_idx)
                if spiro_ium and _cation_name_rt_ok(spiro_ium, mol):
                    return spiro_ium
            # (the Blue Book "pentamethylhydrazinium (PIN)"): a CATENATED
            # homonuclear N cation (a hydrazinium) is named on the retained N-N
            # parent hydride + '-ium', NOT LINEARIZED by name_quaternary_aminium
            # (CN(C)[N+](C)(C)C -> pentamethylhydrazinium, not the diazabutan-ium
            # replacement). The emitter declines ('') for a mononuclear / ring /
            # out-of-scope N, so the aminium path below is byte-identical on
            # decline. RT-gate: ship only on a full-InChIKey match.
            from .ions import emit_parent_hydride_cumulative_suffix
            q_ium = emit_parent_hydride_cumulative_suffix(mol, cat_idx, 'ium')
            if q_ium and _cation_name_rt_ok(q_ium, mol):
                return q_ium
            from .ions import name_quaternary_aminium
            result = name_quaternary_aminium(mol, sites['cations'][0])
            if not result:
                return ''   # emitter declined (out of scope) -> legacy fallthrough
            # Mono-cation OPSIN RT-gate backstop (183 precedent): a malformed
            # quaternary name fails CLOSED rather than shipping garbage. Fails OPEN
            # only when the OPSIN jar is absent (CI without OPSIN must not block).
            if not _quaternary_rt_ok(result, mol):
                return ''
            return result
        # F- (DD3): a protonated / N-substituted RING-N cation is
        # named by the ring-aware cumulative-suffix emitter (ring numbering +
        # 'e' elision + cationic-centre locant), NOT the acyclic amine->aminium
        # textual transform (which produced 'pyridineium'/'morpholineium' and,
        # for the 0-H N-substituted aromatic case, an over-valent neutralize that
        # crashed to ''). The emitter owns both the in-place (protonated) and the
        # demote (N-substituted aromatic) sub-cases. On decline it returns ''
        # and we fall through to the existing acyclic-amine path (byte-identical
        # to HEAD for the ring shapes the emitter cannot number).
        if ccls == 'aminium' and len(sites['cations']) == 1:
            cat_idx = sites['cations'][0]['atom_idx']
            if mol.GetAtomWithIdx(cat_idx).IsInRing():
                from .ions import emit_parent_hydride_cumulative_suffix
                ring_ium = emit_parent_hydride_cumulative_suffix(
                    mol, cat_idx, 'ium')
                if ring_ium:
                    return ring_ium
            # W4-I5 (/): a mono-protonated di-/polyAMINE — the
            # protonated N is the -aminium principal group, the OTHER neutral amine(s)
            # become `amino` PREFIXES (the Blue Book `2-aminoethan-1-aminium`), NOT both as
            # `diaminium`. The emitter self-declines ('') with no sibling amine (the
            # ordinary single-amine case) or an out-of-scope skeleton, preserving the
            # legacy `_aminium_or_azaniumyl` path below (including the senior-group
            # azaniumyl case, whose senior group trips the emitter's scope gate).
            else:
                from .ions import emit_mono_ionized_polyfunctional
                mono = emit_mono_ionized_polyfunctional(mol, cat_idx, 'aminium')
                if mono:
                    return mono
        # Task 8E / RC-A: a ring CARBENIUM cation (hydride loss
        # from a ring carbon) is named on the neutral ring parent with the
        # -ylium suffix at the charged-centre ring locant ([C+]1=CC=CO1 ->
        # furan-2-ylium, C1=C[CH+]C=C1 -> cyclopenta-2,4-dien-1-ylium), NOT the
        # acyclic textual 'ane'->'ylium' transform, which appended a locant-free
        # 'furanylium'/'cyclopentadienylium'. Mirrors the ring-N aminium/
        # quaternary interceptions above: the ring emitter reads the ring
        # numbering + 'e' elision and cites the -ylium at the centre locant. On
        # decline (ring bears an FG, fused shape it cannot number) it returns ''
        # and we fall through to the existing acyclic ylium path (byte-identical
        # to HEAD for those shapes).
        if ccls == 'ylium' and len(sites['cations']) == 1:
            cat_idx = sites['cations'][0]['atom_idx']
            if mol.GetAtomWithIdx(cat_idx).IsInRing():
                from .ions import emit_parent_hydride_cumulative_suffix
                ring_ylium = emit_parent_hydride_cumulative_suffix(
                    mol, cat_idx, 'ylium')
                if ring_ylium or not ring_ylium_may_be_locant_free(mol):
                    return ring_ylium
        cation_class, allowed_suffixes = _CATION_SPEC.get(ccls, (None, None))
        # ylium / acylium are HYDRIDE-LOSS cations (/):
        # neutralize by ADDING the lost hydride so the parent hydride is named.
        add_h_for_cation = ccls in ('ylium', 'acylium')
        cation_kind = ccls
    elif n_anions and not n_cations:
        if not _apply_guard3_reorder(mol, sites):
            return ''
        # CARBOXYLATE anions (mono + poly) are DEFERRED to the proven, retained-
        # name-aware carboxylate path (_name_carboxylate_systematic), which keeps
        # benzoate / 2-naphthoate / succinate / malonate byte-identical. The
        # textual chokepoint seam would flip those retained names to the
        # systematic -dioate form (a style change, NOT a fix), and the proven
        # path already neutralizes->re-enters->ionizes correctly. route_charged
        # OWNS only the deleted-stub classes (alkoxide/phenolate/carbanion/
        # thiolate/aminide) + the S/P oxoacid anions.
        if any(classify_anion(mol, a) == 'carboxylate' for a in sites['anions']):
            return ''
        #.2 (/ Table 3.4): a CARBANION has no neutral FG anchor
        # (it neutralizes to a bare hydride 'hexane' — apply_ion_suffix_to_name finds
        # no carbanion key and returns ''), so it cannot use the
        # _principal_group_override seam. Name it directly via the index-preserving
        # emitter on the ORIGINAL mol: the -ide centre gets the lowest locant
        # (orient_chain), competing with unsaturation/substituents per.
        # CCC[CH-]CC -> hexan-3-ide. The centre index comes straight off
        # sites['anions'][0]['atom_idx'] (same index space as mol) — do NOT
        # canonicalize/neutralize before reading it (Pitfall 1).
        _acls = {classify_anion(mol, a) for a in sites['anions']}
        if _acls == {'carbanion'} and len(sites['anions']) == 1:
            from .ions import emit_parent_hydride_cumulative_suffix
            center_idx = sites['anions'][0]['atom_idx']
            # The emitter now dispatches a RING carbanion through its ring branch
            # ([CH-]1CCCCC1 -> cyclohexan-1-ide), so ring carbanions are named
            # here too instead of dropping their charge (DD3 Defect C).
            # A chain carbon's =O is an 'oxo' prefix of the '-ide' parent:
            # 'acetyl anion 1-oxoethan-1-ide (PIN)' (the Blue Book).
            carbanion_name = emit_parent_hydride_cumulative_suffix(
                mol, center_idx, 'ide', oxo_prefixes=True)
            # 0-wrong RT gate: the carbanion emitter names substituents on the
            # index-preserving parent, and a mis-named substituent would ship a
            # WRONG molecule (`N#C[C-](C#N)C#N` -> `1,1,1-trimethylmethanide`
            # before the cyano fix). Full-InChIKey verify every emission; on a
            # mismatch fall through to the systematic tier (never a wrong name).
            if carbanion_name and _full_inchikey_rt_ok(mol, carbanion_name):
                return carbanion_name
            return ''   # declined / RT-rejected -> legacy fallthrough
        # W4-I2: a MULTI-carbanion on one acyclic all-carbon parent
        # hydride -> the '-di/tri-ide' PIN ([C-]#[C-] -> ethynediide, the Blue Book).
        # HEAD dropped the charge (-> the retained general 'acetylide'/'acetylene').
        if _acls == {'carbanion'} and len(sites['anions']) >= 2:
            from .ions import emit_poly_carbanion_ide
            poly = emit_poly_carbanion_ide(
                mol, [a['atom_idx'] for a in sites['anions']])
            if poly:
                return poly
            return ''   # emitter declined (out of scope) -> legacy fallthrough
        # F- (DD3): a skeletal Group-14/15 heteroatom anion
        # (P/As/Sb/Si/Ge) has no neutral FG anchor and no -ol/-thiol suffix the
        # generic seam could catch, so neutralize->re-enter->suffix-map currently
        # DROPS the charge (C[P-]C -> dimethylphosphane). Route it through the
        # same index-preserving emitter (heteroatom branch): the parent hydride is
        # named and the -anide ending added. C[P-]C -> dimethylphosphanide,
        # C[Si-](C)C -> trimethylsilanide.
        if _acls == {'heteroatom_hydride_anion'} and len(sites['anions']) == 1:
            from .ions import emit_parent_hydride_cumulative_suffix
            center_idx = sites['anions'][0]['atom_idx']
            het_name = emit_parent_hydride_cumulative_suffix(mol, center_idx, 'ide')
            if het_name:
                return het_name
            return ''   # primitive declined (un-nameable heterane) -> legacy
        # (Case B, the Blue Book): exactly 2 IDENTICAL bare
        # heteroatom-hydride -ide anions (P/As/Si/…) on ONE divalent skeletal
        # linker -> '(LINKER)bis(-ide)' ([PH-]c1ccc([PH-])cc1 -> (1,4-phenylene)-
        # bis(phosphanide)). Mirrors the onium/bis-quaternary linker assembly on
        # the anion side. RT-gated; on decline falls through to the general path
        # (byte-identical to HEAD, which abstains for these shapes anyway).
        if _acls == {'heteroatom_hydride_anion'} and len(sites['anions']) >= 2:
            biq = _name_bis_parent_ion_linker(
                mol, [a['atom_idx'] for a in sites['anions']],
                'heteroatom_hydride_anion', style)
            if biq:
                return biq
        # (Case B): >= 2 identical acyl-azanide anions
        # (R-CO-NH-) on ONE di/polyacyl linker -> '<polyacyl>bis(azanide)'
        # ([NH-]C(=O)CCC([NH-])=O -> butanedioylbis(azanide)). The acyl linker
        # is named off the reconstructed neutral poly-acid (as the single
        # _name_acyl_azanide does). RT-gated; on decline falls through unchanged.
        if _acls == {'acyl_azanide'} and len(sites['anions']) >= 2:
            biq = _name_bis_acyl_azanide(
                mol, [a['atom_idx'] for a in sites['anions']], style)
            if biq:
                return biq
        # / a -uide (hydride-addition) anion — the ate-complex
        # (B(CH3)4- / CH3-SiH4- / (CH3)4P- / (C6H5)2I-). Named by the
        # substituted-'-uide'-parent emitter (cannot neutralize: the hypervalent
        # neutral hydride is invalid). W4-I2: generalized beyond Group 13.
        if _acls == {'uide_anion'} and len(sites['anions']) == 1:
            # (the Blue Book): a RING '-uide' centre is the
            # neutral ring parent hydride with the 'uide' suffix at the centre
            # locant, its ligands as ring prefixes ('1,1-dimethylborinan-1-uide
            # (PIN)'). Strict round trip; a declined or unverified ring
            # name abstains (the mononuclear emitter below declines ring centres).
            _uide_idx = sites['anions'][0]['atom_idx']
            if mol.GetAtomWithIdx(_uide_idx).IsInRing():
                from .charged_spiro import ring_uide_name
                ring_uide = ring_uide_name(mol, _uide_idx)   # a spiro junction's parent, else the ring hydride's
                return ring_uide if ring_uide and _full_inchikey_rt_ok(mol, ring_uide) else ''
            from .ions import _emit_group13_uide
            uide = _emit_group13_uide(mol, sites['anions'][0]['atom_idx'])
            if uide:
                return uide
            return ''   # emitter declined -> legacy
        # W4-I2 (/): a HOMOGENEOUS poly compound-suffix
        # anion (a -1 on each of >=2 O/S/N atoms of the SAME class) uses the
        # olate/thiolate/aminide compound suffix multiplied by 'bis'/'tris' ('bis'
        # NOT 'di', "to avoid ambiguity"): [NH-]CC[NH-] -> ethane-1,2-
        # bis(aminide) (the Blue Book), [O-]CC[O-] -> ethane-1,2-bis(olate) (the Blue Book),
        # [S-]CC[S-] -> ethane-1,2-bis(thiolate), catechol dianion -> benzene-1,2-
        # bis(olate) (the Blue Book). HEAD's generic seam produced the WRONG di- forms
        # (ethane-1,2-diaminide / -diolate / -dithiolate). Neutralize ALL centres ->
        # re-enter -> map the '<di/tri>{suffix}' poly name to bis(<suffix>ate/ide).
        # Fails through when the neutral is NOT a suffix-form poly name (a retained
        # 'hydroquinone', or the substituent-form 'bis(sulfanyl)benzene').
        if (_acls <= {'aminide', 'alkoxide', 'phenolate', 'thiolate'}
                and len(_acls) == 1 and len(sites['anions']) >= 2):
            from .ions import _poly_to_bis_compound_suffix
            _neutral = _neutralize_fragment(mol)
            if _neutral:
                try:
                    _nn = _reenter(_neutral, style)
                except (RecursionError, ValueError, RuntimeError):
                    _nn = ''
                bis = _poly_to_bis_compound_suffix(_nn) if _nn else ''
                if bis:
                    return bis
            return ''   # not a clean suffix-form poly -> legacy fallthrough
        # W4-I5 (/): a SINGLE alkoxide/thiolate anion on a chain
        # that ALSO carries neutral sibling -OH / -SH groups is a mono-deprotonated
        # POLYOL / polythiol: the -O(-)/-S(-) is the -olate/-thiolate principal group,
        # the sibling(s) become hydroxy / sulfanyl PREFIXES (the Blue Book
        # `2-hydroxyethan-1-olate`). The emitter self-declines ('') when there is no
        # sibling (the ordinary single-alkoxide case) or the skeleton is out of scope,
        # so the byte-identical legacy path below is preserved.
        _single = {classify_anion(mol, a) for a in sites['anions']}
        if _single == {'alkoxide'} and len(sites['anions']) == 1:
            from .ions import emit_mono_ionized_polyfunctional
            mono = emit_mono_ionized_polyfunctional(
                mol, sites['anions'][0]['atom_idx'], 'olate')
            if mono:
                return mono
        elif _single == {'thiolate'} and len(sites['anions']) == 1:
            from .ions import emit_mono_ionized_polyfunctional
            mono = emit_mono_ionized_polyfunctional(
                mol, sites['anions'][0]['atom_idx'], 'thiolate')
            if mono:
                return mono
        cation_class, allowed_suffixes = _classify_single_anion(mol, sites)
        # a single =N- imine anion enables the RT-audited iminide
        # locant omission after the suffix seam (butan-1-iminide -> butaniminide).
        anion_is_iminide = (_single == {'iminide'} and len(sites['anions']) == 1)
        #.3 (/): charge-first PCG on the ORIGINAL (un-neutralized) mol.
        # The actually-ionized senior acid class anchors the name; a neutral
        # group of higher seniority is demoted to a prefix. Subsumes the old
        # per-site _ANION_PRINCIPAL_FG.get(...) lookup (same dict + seniority order).
        # The carbanion short-circuit above already returned; classify_charged_pcg
        # returns None for carbanion/alkoxide-only anyway (== the old .get() == None),
        # so the 173.6 sulfonate/sulfinate/phosphonate behavior is byte-identical.
        anion_override_fg = classify_charged_pcg(mol, sites)
    else:
        return ''  # defensive: mixed handled by zwitterion guard already

    # --- Step 4: neutralize the fragment (GUARD 2 = neutralize ALL same-sign).
    neutral_smi = _neutralize_fragment(mol, add_h_for_cation=add_h_for_cation)
    if not neutral_smi:
        return ''

    # --- Step 5: re-enter the FULL pipeline on the neutral skeleton.
    try:
        neutral_name = _reenter_for_cation(neutral_smi, style, mol)
    except (RecursionError, ValueError, RuntimeError):
        return ''
    if not neutral_name or _is_malformed_parent(neutral_name):
        return ''
    # the suffix replaces the 'ane' of the name of THE tin or lead parent
    # hydride. A neutral name that is not named on it (the tin atom is a substituent of a
    # phosphonate, a ring member, one of several skeletal atoms) is no radical of the
    # mononuclear hydride: the route declines and the other producers name it.
    if _group14_centre is not None:
        from .radicals import _GROUP14_HYDRIDE_RADICAL   # a Group 13 centre: the heteroatom radical namer alone
        if not neutral_name.endswith(_GROUP14_HYDRIDE_RADICAL.get(_group14_centre, '\0')):
            return ''

    # --- Step 5b (B1): ATOM-COVERAGE GUARD for the aminium re-entry.
    # ``_reenter`` runs with the OPSIN validity gate DISABLED, which also
    # lets an atom-DROPPING retained / natural-product name through unchecked
    # (benzatropine free base -> ``tropane``, dropping the C3 diphenylmethoxy;
    # idx10 -> ``1,2-bis(benzoyloxy)benzene``, dropping the whole amine side chain).
    # Before the ``-ium`` suffix is glued on, verify the neutral name covers ALL
    # heavy atoms of the fragment; on a PARSEABLE shortfall, retry the re-entry with
    # the gate ON (then rejects the atom-dropper and the pipeline derives
    # the systematic parent). Scoped to the aminium branch so no other charged class
    # changes. This closes the gate-disabled atom-drop door -- a 0-wrong FIX.
    if cation_kind == 'aminium':
        neutral_name = _covering_neutral_name(neutral_name, neutral_smi, style, mol, sites)
        if neutral_name is None:
            return ''  # no covering systematic name -> abstain (0-wrong)

    # --- Step 6: re-apply the class-correct ionic / radical suffix.
    if radical_suffix is not None:
        _radical_center_idx = radical_sites[0]['atom_idx']
        # an acyl radical (a radical centre with a double bond to a
        # chalcogen or N, e.g. (CH3)2P(=O). 'dimethylphosphinoyl (PIN)',
        # the Blue Book) is named from its acid, not by a suffix on the
        # neutral name ('dimethyl-lambda5-phosphanonyl'). Strict round trip inside.
        from .radicals import _name_acyl_radical_from_acid, _name_carbon_radical
        _acyl_name = _name_acyl_radical_from_acid(mol, _radical_center_idx)
        if _acyl_name:
            return _acyl_name
        # a monovalent carbon radical is named like its substituent
        # group ('cyanomethyl', not 'cyanomethanyl'); strict round trip inside.
        if radical_suffix == 'yl':
            _c_name = _name_carbon_radical(mol, _radical_center_idx)
            if _c_name:
                return _c_name
        # / Table 3.4: radicals are named as SUBSTITUENT GROUPS. A SIMPLE
        # unbranched terminal radical keeps the contracted retained form WITHOUT a
        # locant — the Blue Book lists 'CH3-CH2• ethyl (PIN)' (the Blue Book
        # Table 3.4 example), not 'ethan-1-yl'; likewise 'methyl'/'propyl'. So the
        # proven textual contraction (_apply_radical_suffix) IS the PIN for
        # those. It is ALSO the correct path for the single-carbon -ylidene/-ylidyne
        # (methylidene/methylidyne) the primitive would over-spell 'methanylidene'.
        if _is_simple_terminal_radical(mol, _radical_center_idx):
            # Verified like every other exit of this branch: the contraction is
            # textual, so an isotope label keeps the NEUTRAL's locant
            # ([CH2]C[13CH3] -> '(1-13C)propyl', the label at the wrong end). On
            # a failed round trip, fall through to the locant primitive below.
            simple = _apply_radical_suffix(neutral_name, radical_suffix)
            if simple and _full_inchikey_rt_ok(mol, simple):
                return simple
        # NON-terminal / branched / unsaturated radical: the centre needs a
        # first-class locant (/ lowest-locant for the free
        # valence, competing with unsaturation/substituents per /) —
        # exactly like the.2 carbanion -ide centre (the Blue Book
        # 'ethan-2-id-1-yl (PIN)'). Route through the 184-01 primitive so
        # CC[CH]CC -> 'pentan-3-yl', not the locant-less 'pentyl'.
        # CRITICAL (Pitfall 1): pass the ORIGINAL mol + the centre index in the
        # SAME index space — the primitive owns the atom-index-survival handling
        # (it H-saturates / re-numbers internally); do NOT canonicalize mol first.
        from .ions import emit_parent_hydride_cumulative_suffix
        emitted = emit_parent_hydride_cumulative_suffix(
            mol, _radical_center_idx, radical_suffix)
        # The same round-trip gate as the carbanion call site: the emitter and
        # the textual fallback both build a name the gate has not seen, and a
        # wrong radical site shares the input's full InChIKey.
        if emitted and _full_inchikey_rt_ok(mol, emitted):
            return emitted
        # Fallback: the primitive declined or its name did not round-trip ->
        # the textual form, verified the same way.
        textual = _textual_radical_name(neutral_name, radical_suffix)
        return textual if textual and _full_inchikey_rt_ok(mol, textual) else ''

    # (CARBOXYLATE anions are deferred to the proven path earlier; they never
    # reach this point — see the carboxylate guard in Step 3.)

    # AMINIUM (protonated amine) reuses the PROVEN name_aminium_cation
    # transform on the re-entered amine name (amine->aminium, ammonia->ammonium).
    # This is the existing _name_aminium_systematic primary path, generalized into
    # the funnel — so deleting the stub's carbon-counting FALLBACK (Task 2) keeps
    # the aminium output byte-identical (methylaminium / pyrrolidineium etc.).
    if cation_kind == 'aminium':
        # B1: a protonated RING N (reached here when the ring-aware emitters at
        # Step 3 declined -- a bridged / von-Baeyer bicyclic they cannot number)
        # takes the '-ium'/'azonia' cationic form cited at the aza locant, derived
        # from the (coverage-verified) neutral replacement name and RT-verified.
        # The acyclic amine->aminium text transform would mis-place the charge
        # (benzatropine -> 'tropanium'/'...octanium', a different molecule).
        if len(sites['cations']) == 1:
            _cat_idx = sites['cations'][0]['atom_idx']
            if mol.GetAtomWithIdx(_cat_idx).IsInRing():
                ring_cat = _ring_aza_cation_name(neutral_name, mol)
                if ring_cat:
                    return ring_cat
        # (a phase): a senior-group protonated amine becomes an 'azaniumyl'
        # substituent prefix (/), not 'ium' appended to the parent;
        # a principal amine keeps the proven '-aminium' suffix.
        naive = (_aminium_or_azaniumyl(neutral_name, sites, mol) if neutral_name else '') or ''
        # B2 (aminium-suffix correctness): the naive transform blindly appends
        # 'ium' to whatever neutral name it is handed. When that neutral name is a
        # RETAINED name whose principal suffix is NOT the amine (trometamol is
        # diol-principal), the result is OPSIN-unparseable ('trometamolium').
        # Verify the naive name round-trips; if it does NOT (and OPSIN is present),
        # re-derive from the SYSTEMATIC amine-principal parent (retained handler
        # excluded) and ship that only if IT round-trips. In a jar-absent config
        # BOTH checks fail -> the naive name is kept (byte-identical). This branch
        # never regresses an already-valid aminium (it fires only when the naive
        # name already failed RT). NOTE: on the fall-through (`return naive`) this
        # function CAN still return an unverified acyclic name in a jar-absent
        # config; the 0-wrong backstop for that path is the top-level gate,
        # NOT this branch (which only ever ships an RT-verified re-derivation).
        # wp7: also re-derive when the naive name is the 'amino' ->
        # 'azaniumyl' swap (a senior neutral group kept the suffix). That swap is a
        # valid name but never the PIN: the cation is senior to every neutral class
        # ('6 Cations', the Blue Book), so the PIN is
        # aminium-principal ('1,3-dihydroxy-2-(hydroxymethyl)propan-2-aminium',
        # '2-carboxyethan-1-aminium'). The retained neutral 'trometamol' used to
        # reach this re-derivation by failing as 'trometamolium'; with the trivial
        # name out of the PIN lookup the systematic neutral name took the
        # swap instead. A re-derived name ships only if it round-trips and is itself
        # aminium-principal; otherwise the demoted swap stays.
        # Not when the cation also carries a neutral oxoacid group: the charged
        # router builds a zwitterion by re-entering exactly this cation and then
        # ionizing its acid SUFFIX ('(1S)-1-azaniumylethane-1-phosphonate'); an
        # aminium-principal name has no acid suffix left to ionize, so the
        # zwitterion would abstain. Those keep the demoted swap (wp3).
        _naive_is_swap = (bool(naive) and 'azaniumyl' in naive
                          and 'azaniumyl' not in neutral_name
                          and not mol.HasSubstructMatch(_OXOACID_OH))
        if (len(sites['cations']) == 1
                and (not naive or _naive_is_swap or not _cation_name_rt_ok(naive, mol))):
            cat = mol.GetAtomWithIdx(sites['cations'][0]['atom_idx'])
            n_c = sum(1 for nb in cat.GetNeighbors() if nb.GetSymbol() == 'C')
            amine_fg = {1: 'primary_amine', 2: 'secondary_amine',
                        3: 'tertiary_amine'}.get(n_c)
            if amine_fg is not None:
                try:
                    sys_neutral = _reenter_amine_forced_for_cation(
                        neutral_smi, style, amine_fg, mol)
                except (RecursionError, ValueError, RuntimeError):
                    sys_neutral = ''
                if sys_neutral and not _is_malformed_parent(sys_neutral):
                    rederived = _aminium_or_azaniumyl(sys_neutral, sites, mol) or ''
                    if (rederived and 'azaniumyl' not in rederived
                            and _cation_name_rt_ok(rederived, mol)):
                        return rederived
                    if (rederived and not _naive_is_swap
                            and _cation_name_rt_ok(rederived, mol)):
                        return rederived
        return naive

    ionized = retained_alkoxide_or(mol, olate_on_nitrogen_must_read_back(mol, apply_ion_suffix_to_name(
        neutral_name, total_charge,
        allowed_suffixes=allowed_suffixes,
        cation_class=cation_class,
    )))  # (the Blue Book): '4-chlorophenoxide'
    if ionized:
        # an -iminide name inherits the neutral imine's locants
        # (butan-1-iminide, P,P,P-trimethyl-...); the =N- anion removes the N-H, so
        # licences the omission the neutral could not claim. RT-audited.
        if anion_is_iminide:
            ionized = _iminide_omit_locants(ionized, mol)
        # 0-wrong: a MIXED multi-anion (a sulfonate/phosphonate plus an
        # olate/thiolate) reaches the suffix seam with allowed_suffixes=None, and
        # the seam ionizes only the parent suffix -- the junior -O-/-S- stays the
        # neutral 'hydroxy'/'sulfanyl', so the name denotes a species with fewer
        # charges ('5-hydroxybenzene-1,3-disulfonate' is the dianion; the input
        # is the trianion). When the salt's cations do not balance the name's
        # charge OPSIN cannot duplicate the anion, and 'trisodium 5-hydroxy...'
        # shipped as pin_verified. (the Blue Book): the other
        # anionic centres are "expressed as anionic substituent group(s)". Build
        # that name (RT-gated inside), or keep the seam's name only when it
        # round-trips exactly; never return the charge-dropping name.
        if (total_charge < 0 and len(sites['anions']) >= 2
                and len({classify_anion(mol, a) for a in sites['anions']}) > 1):
            from .ions import express_junior_anionic_chalcogens
            full = express_junior_anionic_chalcogens(mol, sites['anions'], ionized)
            if full:
                return full
            return ionized if _full_inchikey_rt_ok(mol, ionized) else ''
        if (_single == {'aminide'} and len(sites['anions']) == 1
                and not _full_inchikey_rt_ok(mol, ionized)):
            # the suffix seam charged the nitrogen of the parent's own amine suffix; when the anion is
            # another nitrogen of the molecule that name is a different molecule, and the anion is named
            # on its own parent or as the azanide of its substituent group
            ionized = _aminide_alternative(mol, sites, style, demote=True) or ionized
        return ionized

    # M4: the suffix-swap above has no ``-amine``/``-imine``
    # token to convert for a disubstituted secondary-N-anion (its N is emitted as
    # a prefix / ring-N, not an ``-amine`` suffix), so it returned ''. Before
    # abstaining, try the disubstituted-azanide construction ``(A)(B)azanide``.
    # Placed AFTER the ionize seam declines (never before), so no currently-named
    # aminide changes name -- this only converts a would-be abstain, RT-gated.
    if (_single == {'aminide'} or _single == {'iminide'}) and len(sites['anions']) == 1:
        alt = _aminide_alternative(mol, sites, style)
        if alt:
            return alt

    # (a phase): the first re-entry let a SENIOR neutral acid (carboxylic,
    #) take the principal slot, so the anion's S/P-oxoacid suffix never appeared
    # and the ionize match failed. Per /the CHARGED group IS the principal
    # characteristic group of an anion -> re-enter with the anion's acid FG forced as
    # principal (carboxylic acid demoted to a 'carboxy' prefix) and ionize that:
    # O=C(O)CCS(=O)(=O)[O-] -> '2-carboxyethanesulfonic acid' -> '2-carboxyethanesulfonate'.
    if anion_override_fg is not None:
        try:
            forced = _reenter_forced(neutral_smi, style, anion_override_fg)
        except (RecursionError, ValueError, RuntimeError):
            forced = ''
        if forced and not _is_malformed_parent(forced):
            return apply_ion_suffix_to_name(
                forced, total_charge,
                allowed_suffixes=allowed_suffixes,
                cation_class=cation_class,
            )
    return olate_anion_name(mol, sites, neutral_smi, style)


def _aminide_alternative(mol, sites, style: str, demote: bool = False) -> str:
    """The name of a single amine anion the suffix seam did not give (or gave for another nitrogen)::

    * the aminide of a secondary amine anion on a ring (``ring_aminide``);
    * the disubstituted azanide ``(A)(B)azanide`` (``emit_secondary_amine_azanide``);
    * the PRIMARY aromatic/ring amine anion whose neutral is the RETAINED `aniline` (no
      `-amine` suffix token to convert) on the systematic amine parent (`benzenamine` -> `benzenaminide`),
      or the azanide of its substituent group (``emit_primary_amine_anide``).

    Each is read back to the full InChIKey; '' when neither is built."""
    anion_idx = sites['anions'][0]['atom_idx']
    from .amine_anion_symmetry import anion_equals_another_secondary_amine
    if demote and anion_equals_another_secondary_amine(mol, anion_idx):
        return ''  # the composer's aminide on the equivalent nitrogen is the name; the azanide must not pre-empt it
    if classify_anion(mol, sites['anions'][0]) == 'iminide':
        from .diazenide import emit_diazenide  # R-N=[N-] of a diazene
        from .iminide_ketene import emit_ketene_iminide  # R2C=C=[N-] of a ketene imine
        from .iminide_one_carbon import emit_one_carbon_iminide  # R2C=[N-] of an imidic ester
        from .ylidene_azanide import emit_ylidene_azanide  # R2C=[N-] as the azanide of the ylidene
        return (emit_one_carbon_iminide(mol, anion_idx) or emit_ketene_iminide(mol, anion_idx)
                or emit_diazenide(mol, anion_idx) or emit_ylidene_azanide(mol, anion_idx))
    from .amine_anion_label import ring_aminide
    # the PIN of a secondary amine anion on a ring of one kind of position, else the azanide of its groups
    # (labelled below the PIN where it is the anion of an amine, ``record_non_pin_azanide``) or of its substituent
    from .hydrazinide import emit_hydrazinide  # R2N-[NH-] of a hydrazine
    return (ring_aminide(mol, anion_idx, style) or emit_secondary_amine_azanide(mol, anion_idx, style)
            or emit_primary_amine_anide(mol, anion_idx, style) or emit_hydrazinide(mol, anion_idx)
            or emit_hetero_group_azanide(mol, anion_idx))


def emit_hetero_group_azanide(mol, anion_idx: int) -> str:
    """The azanide of a group on a heteroatom: a primary amine anion R-[NH-] whose R is no carbon group
    ('(methanesulfonyl)azanide', '(methylsulfanyl)azanide', '(dimethylphosphanyl)azanide').

    "Anionic centers on other characteristic groups" (the Blue Book): "named on the basis of the
    corresponding anionic parent hydrides" ('acetylazanide (PIN)'). 'Amine' is the suffix of a carbon parent
    and an NH- on a sulfur, a phosphorus or an oxygen has none, so the anion is the azanide of the group, which
    ``_azanide_of_substituent`` names and reads back to the full InChIKey ('' on any decline, and when R is a carbon
    group or a nitrogen: the hydrazine anion is ``emit_hydrazinide``'s). The Blue Book gives no example of such an anion
    beside the acyl one, so the name is recorded as no PIN."""
    a = mol.GetAtomWithIdx(anion_idx)
    if (a.GetSymbol() != 'N' or a.GetFormalCharge() != -1 or a.GetTotalNumHs() != 1 or a.IsInRing()
            or a.GetIsAromatic()):
        return ''
    heavy = [nb for nb in a.GetNeighbors() if nb.GetSymbol() != 'H']
    if len(heavy) != 1 or heavy[0].GetSymbol() in ('C', 'N'):
        return ''
    return _azanide_of_substituent(mol, anion_idx)


def _is_simple_terminal_radical(mol, center_idx: int) -> bool:
    """/ TRUE iff the radical is a SIMPLE substituent-group shape
    whose PIN is the contracted, locant-less ``-yl``/``-ylidene``/``-ylidyne`` form
    (``methyl``/``ethyl``/``propyl``/``methylidene``), so it must keep the proven
    ``_apply_radical_suffix`` textual contraction rather than the locant primitive.

    The contracted form is correct ONLY for an UNBRANCHED, ACYCLIC, SATURATED,
    ALL-CARBON chain whose free valence sits at a TERMINAL carbon (or a single
    carbon). In that case the free-valence locant is 1 on the unique longest chain
    and is omitted (Blue Book Table 3.4 lists ``CH3-CH2• ethyl (PIN)``).

    A BRANCHED terminal radical (e.g. isobutyl ``(CH3)2CH-CH2•`` -> the PIN
    ``2-methylpropan-1-yl`` carries the locant), a NON-terminal radical
    (``CC[CH]CC`` -> ``pentan-3-yl``), or any unsaturated/heteroatom/ring shape
    returns FALSE -> the locant primitive owns it.
    """
    try:
        center = mol.GetAtomWithIdx(center_idx)
    except (RuntimeError, IndexError, OverflowError):
        return False
    if center.GetSymbol() != 'C':
        return False
    # Whole-molecule must be an unbranched acyclic SATURATED all-carbon chain:
    #   - no rings, no heteroatoms, no multiple bonds;
    #   - every carbon has at most 2 carbon neighbours (a straight chain);
    #   - the radical centre is a terminus (<= 1 carbon neighbour) or a lone C.
    if mol.GetRingInfo().NumRings() > 0:
        return False
    for atom in mol.GetAtoms():
        if atom.GetSymbol() != 'C':
            return False
        if sum(1 for nbr in atom.GetNeighbors() if nbr.GetSymbol() == 'C') > 2:
            return False  # a branch point -> needs the locant form
    for bond in mol.GetBonds():
        if bond.GetBondType() != Chem.BondType.SINGLE:
            return False  # unsaturation -> the centre competes for the locant
    n_carbon_nbrs = sum(1 for nbr in center.GetNeighbors() if nbr.GetSymbol() == 'C')
    return n_carbon_nbrs <= 1


def _textual_radical_name(neutral_name: str, radical_suffix: str) -> str:
    """The radical suffix glued to a neutral name that cites no locant, '' for a name that does.

    Monovalent radicals, (the Blue Book) licenses the contracted form
    for "a terminal atom of an unbranched acyclic hydrocarbon, or ... any position of a
    monocyclic saturated hydrocarbon ring" and a mononuclear Group 14 hydride
    adds the suffix to the name of the parent hydride for any other position, and
    General methodology for naming substituent groups cites the position of the
    free valence ("the locant '1' must be cited"). A neutral name that cites locants numbers the
    neutral molecule and does not number the free valence, so its ending cannot carry it: the
    route names nothing and the other producers name the radical."""
    if any(ch.isdigit() for ch in neutral_name):
        return ''
    return _apply_radical_suffix(neutral_name, radical_suffix)


def _apply_radical_suffix(neutral_name: str, radical_suffix: str) -> str:
    """Apply the radical suffix to a re-entered neutral parent name.

    Replaces the deleted radicals.py carbon-counting. Structured, general:
      - alkane 'ane' -> 'yl'/'ylidene'/'ylidyne' (methane->methyl).
      - otherwise elide a single trailing 'e' before the consonant-initial
        suffix (no double 'e'); append directly if there is none.
    Returns '' if the parent name is empty (caller falls through).
    """
    if not neutral_name:
        return ''
    name = neutral_name
    # (the Blue Book): other parent hydrides take 'yl' "eliding
    # the final letter 'e'", so 'methylborane' -> 'methylboranylidene'
    # ('boranylidene (preselected prefix) (not borylidene)'). Only the
    # Group-14 hydrides and alkanes drop the whole 'ane' (silyl, methyl).
    from .radicals import _ELIDE_E_HYDRIDE_RADICAL
    if any(name.endswith(h) for h in _ELIDE_E_HYDRIDE_RADICAL.values()):
        return name[:-1] + radical_suffix
    if name.endswith('ane'):
        return name[:-3] + radical_suffix       # methane->methyl
    if name.endswith('e'):
        return name[:-1] + radical_suffix       # elide trailing e (benzene->benzyl-shape)
    return name + radical_suffix
