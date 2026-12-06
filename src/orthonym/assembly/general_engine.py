""": general substitutive chain namer with atom->token bindings.

NEW code (design: internal notes G1).
Unlike the legacy composer path, every emission carries a TokenBinding
partition over ALL heavy atoms, so the E1 certificate
(validation/e1_certificate.py) can verify no atom was silently dropped --
Java-free. Output is OPT-IN (namer general_fallback flag); it re-enters the
existing moat (>15-HA gate, P10 vetoes, OPSIN-RT) downstream.

G1 scope: neutral, single-fragment, chain-parented molecules with an
all-carbon parent chain of length >= 2 and a suffix from the supported set
(or none). Ring parents -> G2 (general ring fallback). Charged -> G3.
Anything outside scope REFUSES (returns None): fail-closed, never partial.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from rdkit import Chem

from ..data.chain_names import multiplying_prefix
from ..data.locant_text import render_locants
from ..data.multipliers import multiplier_table
from ..errors import is_refusal_sentinel
from ..perception.molcache import atoms_of

logger = logging.getLogger(__name__)

# Suffix support keyed by the SUFFIX STRING (robust to fg-name spelling):
# 'terminal' suffixes sit on chain terminus C1 (locants omitted / dioic);
# 'locant' suffixes carry explicit locants.
_SUPPORTED_SUFFIX_STYLES = {
    'oic acid': 'terminal', 'al': 'terminal', 'nitrile': 'terminal',
    'amide': 'terminal',
    'one': 'locant', 'ol': 'locant', 'amine': 'locant', 'thiol': 'locant',
}

# Task 5. An INLINE suffix ('one', 'ol', 'amine', 'thiol', 'imine')
# adds no skeletal atom: it CONVERTS one parent-hydride atom into the
# characteristic group, so its locant designates THAT atom and no other.
#
# "Cyclic ketones" (the Blue Book heading;
# sentence at) -- "Names of cyclic ketones are formed substitutively
#   by using the suffix 'one'.  As the formation of ketones is achieved by the
#   conversion of a methylene, >CH2, group into a >C=O group, the suffix 'one'
#   with appropriate locants can be added to the name of parent hydrides having
# such groups." -- "Ketones resulting from the substitution of >CH2
#   groups are named substitutively using the suffix 'one' to designate the
#   principal characteristic group."   The section's own example is
# `bicyclo[3.2.1]octan-2-one (PIN)` -- a von Baeyer ketone whose
#   locant is the carbonyl carbon, not a neighbour of it.
#
# The FG SMARTS match is NOT a proxy for that atom.  The shipped ketone pattern
# is `[#6][CX3](=O)[#6]` (perception/functional_groups.py:342), so a match also
# contains BOTH flanking carbons; the previous `min(atom_to_locant[i] for i in
# on_cage)` therefore cited whichever neighbour happened to number lowest.
_INLINE_SUFFIX_CORES = frozenset({'one', 'ol', 'amine', 'thiol', 'imine'})


def _inline_suffix_locant(pg, match, parent_set, atom_to_locant):
    """Locant of the parent atom an inline suffix converts, or ``None``.

    Delegates atom selection to ``rules.parent_selection._pg_attachment_atoms``
    -- the primitive that already owns the "which atom of this SMARTS match
    bears the locant" question, driven by ``seniority.PG_ATTACHMENT_INDICES``
    (``ketone`` -> ``[1]``, the alcohol/thiol/amine family -> the carbon(s),
    ``imine`` -> the SMARTS-leading carbon by default).  ``min()`` over the
    survivors matches that primitive's documented contract for multi-position
    groups such as ``secondary_amine`` -> ``[1, 2]``.

    ``None`` means the characteristic atom is NOT on this parent -- e.g. an
    acetyl carbon hanging off the chosen chain -- and the caller must refuse.
    Citing the attachment atom's locant instead would both misplace the suffix
    and swallow the acyl carbons into ``suffix_atoms``, emitting a name for a
    strictly smaller molecule.
    """
    from ..rules.parent_selection import _pg_attachment_atoms

    anchors = [i for i in _pg_attachment_atoms(pg, tuple(match))
               if i in parent_set]
    if not anchors:
        return None
    return min(atom_to_locant[i] for i in anchors)


# Functional groups that reach the monocycle ring-suffix path
# (``_RING_SUFFIX_STYLES``) with NO entry in ``seniority.PG_ATTACHMENT_INDICES``
# and whose SMARTS have been audited to lead with the locant-bearing atom, so
# ``_pg_attachment_atoms``' index-0 default is correct for them:
#
#   carboxylic_acid        [CX3](=O)[OX2H1]                -> 0 is the acyl C
#   ester                  [CX3](=O)[OX2][#6]              -> 0 is the acyl C
#   primary/secondary/
#     tertiary_amide       [CX3](=O)[NX3...]               -> 0 is the acyl C
#   primary/secondary/
#     tertiary_sulfonamide [SX4](=O)(=O)[NX3...]           -> 0 is the S
#   amidine                [CX3](=[NX2])[NX3;...]          -> 0 is the amidine C
#   nitrile                [CX2]#[NX1]                     -> 0 is the nitrile C
#   aldehyde               [CX3;H1,H2](=O)                 -> 0 is the carbonyl C
#
# This list is NOT decoration.  ``_pg_attachment_atoms`` silently falls back to
# SMARTS index 0 for any unknown FG, and for the ``phenol``/``aromatic_amine``/
# ``enol`` SMARTS index 0 is the HETEROATOM -- a gap that became a live
# regression once before (see the C2 block in seniority.py). Anything
# that reaches this path undeclared must be audited, not assumed; the invariant
# is enforced by tests/unit/assembly/test_general_monocycle_pg_anchor.py.
_LEADING_ANCHOR_RING_PGS = frozenset({
    "carboxylic_acid", "ester",
    "primary_amide", "secondary_amide", "tertiary_amide",
    "primary_sulfonamide", "secondary_sulfonamide", "tertiary_sulfonamide",
    "amidine", "nitrile", "aldehyde",
})


def _pg_bearing_ring_atoms(mol, pg, match, ring_set):
    """Ring atoms that BEAR the principal characteristic group.

    The raw SMARTS match is not the answer.  ``[#6][CX3](=O)[#6]`` matches a
    ring ketone's carbonyl carbon *and both of its ring neighbours*, so
    intersecting the whole match with the ring hands the numbering comparator
    three atoms for a monoketone and all six for a para-dione -- identical for
    every candidate orientation, which silently neuters the principal-group
    criterion and lets ring unsaturation win instead.
    (the Blue Book) settles the intended outcome at:
    ``1,4-benzoquinone   cyclohexa-2,5-diene-1,4-dione (PIN)`` -- the dione
    takes 1,4, the diene takes 2,5.

    So ask the one question both ring-suffix styles share: *which ring atom
    carries the group?*

    * inline suffix (``one``/``ol``/``amine``/``thiol``/``imine``) -- the
      characteristic atom is itself a ring atom; that is the answer.
    * appended suffix (``carboxylic acid``/``carbaldehyde``/``carbonitrile``/
      ``carboxamide``/``sulfonamide``/...) -- the anchor hangs off the ring, so
      the locant belongs to the ring atom it is attached to.  Intersecting the
      raw match with the ring returns *nothing* for these, which is why an
      unsubstituted ring acid numbered its own attachment carbon 4.

    Atom selection is delegated to ``parent_selection._pg_attachment_atoms``
    (driven by ``seniority.PG_ATTACHMENT_INDICES``) -- the primitive that
    already owns "which atom of this SMARTS match bears the locant".  An FG with
    neither a table entry nor a place on ``_LEADING_ANCHOR_RING_PGS`` is treated
    as undeclared and falls back to the historical whole-match behaviour rather
    than silently trusting SMARTS index 0.
    """
    from ..rules.parent_selection import _pg_attachment_atoms
    from ..rules.seniority import PG_ATTACHMENT_INDICES

    whole_match = [i for i in match if i in ring_set]
    if PG_ATTACHMENT_INDICES.get(pg) is None and pg not in _LEADING_ANCHOR_RING_PGS:
        return whole_match

    anchors = _pg_attachment_atoms(pg, tuple(match))
    on_ring = [i for i in anchors if i in ring_set]
    if on_ring:
        return on_ring

    attached = []
    for a in anchors:
        for nb in mol.GetAtomWithIdx(a).GetNeighbors():
            j = nb.GetIdx()
            if j in ring_set and j not in attached:
                attached.append(j)
    return attached or whole_match


def _urea_ring_carboxamide_match(mol, functional_groups, ring_set):
    """(the Blue Book): '...the -CO-NH2 group attached to a ring, ring
    system, or to a heteroacyclic parent' takes the ring '-carboxamide' suffix
    (``piperidine-1-carboxamide (PIN)``), NOT a 'carbamoyl' substituent prefix.

    RDKit perceives H2N-CO-N(ring) as a 'urea', which is not promoted to a
    principal characteristic group, so the amide is otherwise demoted to a
    ``carbamoyl`` prefix on the bare ring (``1-carbamoylpiperidine``). This
    returns a synthetic primary_amide match ``(carbonyl_C, carbonyl_O,
    exocyclic_NH2_N)`` -- the SMARTS order of ``[CX3](=O)[NX3H2]`` -- so the
    existing ring '-carboxamide' machinery (already correct for a -CONH2 on a
    ring CARBON: cyclohexanecarboxamide / piperidine-4-carboxamide) names the
    ring-N case identically, else ``None``.

    Fail-closed scoping leaves untouched: a genuine cyclic urea (carbonyl C in
    the ring -> imidazolidin-2-one), an acyclic/aryl ureido substituent (no urea
    N is a ring atom), and any N-substituted exocyclic nitrogen. Requirements:
    the urea carbonyl C is EXOCYCLIC, exactly ONE of its two N neighbours is a
    ring atom, and the OTHER is a terminal -NH2 (degree 1, two H)."""
    for match in (functional_groups or {}).get('urea', ()):
        c = None
        for i in match:
            a = mol.GetAtomWithIdx(i)
            if a.GetAtomicNum() == 6 and any(
                    b.GetBondTypeAsDouble() == 2.0
                    and b.GetOtherAtom(a).GetAtomicNum() == 8
                    for b in a.GetBonds()):
                c = i
                break
        if c is None or c in ring_set:
            continue
        catom = mol.GetAtomWithIdx(c)
        n_ids = [nb.GetIdx() for nb in catom.GetNeighbors()
                 if nb.GetAtomicNum() == 7]
        o_ids = [nb.GetIdx() for nb in catom.GetNeighbors()
                 if nb.GetAtomicNum() == 8
                 and mol.GetBondBetweenAtoms(
                     c, nb.GetIdx()).GetBondTypeAsDouble() == 2.0]
        if len(n_ids) != 2 or len(o_ids) != 1:
            continue
        in_ring = [n for n in n_ids if n in ring_set]
        off_ring = [n for n in n_ids if n not in ring_set]
        if len(in_ring) != 1 or len(off_ring) != 1:
            continue
        n_exo = mol.GetAtomWithIdx(off_ring[0])
        if n_exo.GetTotalNumHs() != 2 or n_exo.GetDegree() != 1:
            continue
        return (c, o_ids[0], off_ring[0])
    return None


_MULT_SIMPLE = multiplier_table(10)
_MULT_COMPLEX = multiplier_table(10, kind='complex')
# Complex prefix (needs bis/tris + enclosure): contains locants, hyphens,
# brackets, or an internal multiplying prefix.
_COMPLEX_PREFIX_RE = re.compile(r"[0-9\-\(\)\[\]]")


@dataclass(frozen=True)
class TokenBinding:
    """Atoms expressed by one emitted name token."""
    atom_ids: Tuple[int, ...]
    token: str
    # 'parent' | 'prefix' | 'suffix' | 'replacement' | 'charge'. Every value here
    # must be a key of ``binding_spine._LEGACY_ROLE_KINDS``, or the flat adapter
    # coerces it to PREFIX and records it in ``legacy_role_coerced``.
    role: str
    # a phase Task 2: charge-claim atom indices for a role='charge' binding.
    # NEVER also listed in ``atom_ids`` -- ``e1_certificate.verify_certificate``
    # treats every binding's ``atom_ids`` uniformly for its double-bind/phantom
    # checks, so a charge binding must carry ZERO ``atom_ids`` of its own (the
    # charged atom is already exclusively owned by the parent/suffix binding
    # that names it). ``charge_atom_ids`` is a separate, E1-invisible slot that
    # only ``BindingSpine.from_token_bindings`` reads, to populate P3's
    # charge-totality proof (``validation/binding_spine.py``).
    charge_atom_ids: Tuple[int, ...] = ()


@dataclass(frozen=True)
class GeneralEngineResult:
    name: str
    bindings: Tuple[TokenBinding, ...]
    # a phase Task 3: the SAME atom->locant map passed to ``_stereo_prefix``
    # when this result's leading ``(nR,nS,...)-``/``(nE,nZ,...)-`` block was
    # built -- threaded out so ``validation.binding_spine``'s P8 proof can
    # resolve the block to real atom/bond identity instead of trusting the
    # producer's string. Empty (the default) at every site that never calls
    # ``_stereo_prefix`` (the bare-fusion-word shortcut, which the P5 guard
    # only takes when the parent has NO defined stereo, and the terminal-ring
    # bare-parent tier, `_name_terminal_ring_parent` -- see that function's
    # docstring reference below for why an empty map there is a documented
    # gap, not an oversight).
    stereo_atom_to_locant: Dict[int, int] = field(default_factory=dict)


def _refuse(reason: str) -> None:
    logger.info("general_engine_declined: %s", reason)
    return None


def _common_refusal(mol, allow_charged: bool = False) -> Optional[str]:
    """Engine-wide scope refusals shared by the chain and ring paths.

    : ``allow_charged`` (set only under ``complete`` /
    ``allow_aromatic_general``) lifts the net-charge refusal so the charged
    general path can emit a ``-ylium``/``-ide``/``-uide``/``-ium`` suffix on the
    numbered parent (``_charge_suffix_text`` + fail-closed). The multi-fragment,
    radical (radical-cation) and isotope refusals STAY even when charge is
    allowed -- those remain out of scope for ``complete``.
    """
    if mol is None:
        return "no mol"
    if not allow_charged and Chem.GetFormalCharge(mol) != 0:
        return "net charge (G3 scope)"
    if len(Chem.GetMolFrags(mol)) > 1:
        return "multi-fragment (G3 scope)"
    if any(a.GetNumRadicalElectrons() for a in atoms_of(mol)):
        return "radical"
    if any(a.GetIsotope() for a in atoms_of(mol)):
        return "isotope"
    return None


def _skeletal_anion_base(mol, acls, atom_idx) -> Optional[str]:
    """skeletal-atom ``-ide``/``-uide`` base for an anion ALREADY
    known to sit on the parent-hydride skeleton (a ring/chain atom of the
    numbered parent).

    ``classify_anion`` returns ``'carbanion'``/``'heteroatom_hydride_anion'``
    (H+ loss from a skeletal C or Group-14/15 heteroatom) -> ``-ide``, and
    ``'uide_anion'`` (H- addition) -> ``-uide``. It ALSO returns ``'aminide'``
    for a deprotonated nitrogen, and for a **ring** nitrogen that has lost H+
    that aminide IS the skeletal anion -- an azolide / azinide -- spelled
    ``-ide`` on the ring parent (``pyrrol-1-ide``, ``1,2,3-triazol-1-ide``,
    ``1,3,5-triazin-1-ide``; every one OPSIN-round-trips). An ACYCLIC aminide is
    an amine substituent (``-NH-``) that is not skeletal to a hydrocarbon/ring
    parent -- the Blue Book's own ``...triazol-4-ium-3-aminide`` is an
    N-substituted EXOCYCLIC aminide the ring/cage producer cannot build -- so it
    returns None (fail closed), leaving that class to the PIN/cage path.

    The VALENCE GATE mirrors ``classify_anion``'s ``heteroatom_hydride_anion``
    branch: re-adding one H to a clean skeletal ``-ide`` N must restore standard
    N valence 3 (``degree + H + 1 == 3``), which an aromatic ring N(-) (degree 2,
    0 H) satisfies. Shared by ``_charge_suffix_text`` (net-charged single-sign)
    and ``_zwitterion_suffix_plan`` (net-neutral both-skeletal) so the two never
    disagree about what a ring-N anion spells. References: IUPAC 2013.
    """
    from ..rules.lambda_convention import ring_halogen_ion
    if ring_halogen_ion(mol, atom_idx) == 'anion':
        # a ring iodanuide centre (whatever ``classify_anion`` calls it: 'uide_anion' for two ring bonds,
        # 'unknown' with substituents on the iodine) is the removal of the hydron of the ring atom of
        # the lambda hydride, method (2): '1H-1lambda3-iodepin-1-ide'
        return 'ide'
    if acls in ('carbanion', 'heteroatom_hydride_anion'):
        return 'ide'
    if acls == 'uide_anion':
        return 'uide'
    if acls == 'aminide':
        atom = mol.GetAtomWithIdx(atom_idx)
        if (atom.GetSymbol() == 'N' and atom.IsInRing()
                and atom.GetDegree() + atom.GetTotalNumHs() + 1 == 3):
            return 'ide'
    return None


def _multiplied_ionic_suffix(kind: str, n: int) -> Optional[str]:
    """The ionic suffix ``kind`` ('ium', 'ylium', 'ide', 'uide') cited ``n`` times, or None beyond the tables.

    "General methodology" (the Blue Book), (c) "before suffixes that are composed of two or more cumulative
    suffixes", example: 'bis(ylium)' (multiple preferred suffix, describes two 'ylium' suffixes, see
    whereas 'diylium' could describe a cation radical suffix), 'ethane-1,2-bis(ylium) (PIN)'. The
    'ylium' suffix is composed of 'yl' and 'ium', so it takes 'bis', 'tris', ...; 'ium', 'ide' and 'uide' are simple suffixes
    and keep 'di', 'tri' ('1,4-dioxane-1,4-diium (PIN)', '1,3-dithiocane-1,3-diide (PIN)')."""
    if n == 1:
        return kind
    if kind == 'ylium':
        mult = _MULT_COMPLEX.get(n)
        return f"{mult}({kind})" if mult else None
    mult = _MULT_SIMPLE.get(n)
    return mult + kind if mult else None


def _charge_suffix_text(mol, atom_to_locant, parent_only: bool = False,
                        omit_locant: bool = False) -> Optional[Tuple[str, Tuple[int, ...]]]:
    """ (BB cations / anions): the charge-suffix string for
    skeletal charge(s) on the ALREADY-NUMBERED general parent --
    ``-1-ium`` / ``-2-ylium`` / ``-1-ide`` / ``-1-uide`` (or the multiplied
    ``-1,4-diium`` / ``-1,2-bis(ylium)`` / ``-1,4-diide`` forms: ``_multiplied_ionic_suffix``).

    ``parent_only``: the DEFAULT (False) keeps the GLOBAL scope --
    the whole molecule must be single-sign (a plain cation OR anion), which is
    right for ``general_engine``'s whole-molecule suffix. The universal
    coverage-floor calls it with ``parent_only=True`` because it resolves charge
    PER SPINE LEVEL and expresses off-spine charges of the OTHER sign elsewhere
    (a terminal ``[O-]``/``[NH3+]`` via ``_charged_leaf_shortcut``): in that mode
    the both-signs / single-sign test is applied only to the charges that lie ON
    THIS parent (``atom_to_locant``), so a skeletal ``-ium`` cation still gets its
    suffix even though the molecule ALSO carries a leaf-expressed anion elsewhere
    (a zwitterion). A parent that itself carries BOTH signs still declines here
    (the ``_zwitterion_suffix_plan`` cumulative path owns that), and the floor's
    top-level charge-coverage assertion still proves EVERY genuine ion atom was
    expressed somewhere, so nothing is dropped. ``general_engine``'s own call
    sites never pass it -> byte-identical.

    The locant is the ACTUAL charged atom's parent locant, so the emitted
    descriptor is structurally faithful on its own (is only the
    backstop, which fails OPEN without Java). Reuses the proven ion perception
    (``get_ion_sites``) + classifiers (``classify_cation`` / ``classify_anion``)
    rather than reinventing charge typing.

    Returns ``(suffix_text, charged_atom_ids)`` on success -- a phase Task 2
    threads the accepted sites' atom indices out so the caller can populate a
    ``charge`` binding (``binding_spine``'s P3 charge-totality proof), a fact
    this function already computes and used to discard once the suffix string
    was built.

    FAIL CLOSED (return None -> the caller abstains, never a wrong/neutral name)
    on any charge that cannot be faithfully expressed as a suffix on THIS parent:
      * a charge on a SUBSTITUENT atom (not in the parent numbering);
      * an FG-anchored anion (alkoxide/thiolate/carboxylate/sulfonate/...) whose
        charge sits on an off-parent oxygen -- the PIN charged path owns those;
      * diazonium / acylium cations -- the PIN path owns those;
      * a multiply-charged single atom, mixed sign centres, mixed suffix kinds,
        an internal-only (nitro/azide/N-oxide/diazo) charge, or a
        multiplicity beyond the simple table.
    """
    from ..perception.ions import get_ion_sites
    from ..rules.ions import classify_anion, classify_cation

    sites = get_ion_sites(mol)  # excludes internal charges
    anions = list(sites.get('anions') or [])
    cations = list(sites.get('cations') or [])
    parent_atoms = set(atom_to_locant)
    if parent_only:
        # judge single-vs-both sign over ONLY the charges on THIS parent;
        # off-parent charges of the other sign are expressed elsewhere by the
        # coverage-floor (a terminal charged leaf / another spine level).
        anions = [s for s in anions if s['atom_idx'] in parent_atoms]
        cations = [s for s in cations if s['atom_idx'] in parent_atoms]
    if bool(anions) == bool(cations):
        # neither (internal-only net charge) or BOTH (mixed-sign) -> out of scope
        return None
    charged = anions or cations
    negative = bool(anions)

    per_locant_base: List[Tuple[int, str]] = []
    for site in charged:
        idx = site['atom_idx']
        if idx not in parent_atoms:
            return None  # charge on a substituent -> not a parent suffix
        if abs(int(site.get('charge', 0))) != 1:
            return None  # multiply-charged single atom -> tight scope
        if negative:
            # skeletal -ide/-uide (incl. a ring-N azolide/azinide);
            # an FG anion (carboxylate/alkoxide/exocyclic aminide) -> None, PIN owns it.
            base = _skeletal_anion_base(mol, classify_anion(mol, site), idx)
            if base is None:
                return None
        else:
            ccls = classify_cation(mol, site)
            from ..rules.lambda_convention import ring_halogen_ion
            if ring_halogen_ion(mol, idx) == 'cation':
                ccls = 'ylium'        # a ring iodonium centre: the lambda hydride less a hydride
            if ccls == 'ylium':
                base = 'ylium'        # loss of H- from a skeletal C
            elif ccls in ('aminium', 'onium', 'quaternary'):
                base = 'ium'          # protonated / substituted skeletal heteroatom
            else:
                return None           # diazonium / acylium -> PIN path owns it
        per_locant_base.append((atom_to_locant[idx], base))

    bases = {b for _, b in per_locant_base}
    if len(bases) != 1:
        return None                   # mixed suffix kinds on one parent
    base = next(iter(bases))
    locants = sorted(loc for loc, _ in per_locant_base)
    n = len(locants)
    ending = _multiplied_ionic_suffix(base, n)
    if ending is None:
        return None
    # ``omit_locant``: (the Blue Book) for a two-carbon chain, 'chloroethynide'
    text = ending if omit_locant and n == 1 else '-' + render_locants(locants) + '-' + ending
    charged_atom_ids = tuple(sorted(site['atom_idx'] for site in charged))
    return text, charged_atom_ids


#: The order of the cumulative ionic suffixes of one parent hydride, "Ionic centers in the same parent
#: structure" (the Blue Book), sentence: "combining appropriate cumulative suffixes at the end of the name of a
#: parent hydride in the order 'ium', 'ylium', 'ide', 'uide'".
_CUMULATIVE_SUFFIX_ORDER = ('ium', 'ylium', 'ide', 'uide')


def _cumulative_charge_suffix_text(mol, atom_to_locant) -> Optional[Tuple[str, Tuple[int, ...]]]:
    """The cumulative ionic suffix of the skeletal centres of ONE numbered parent, however many of each kind it holds:
    ``-1-ium-2-uide``, ``-1,3-diium``, ``-1,3-diium-2-ide``; the ionic centres off the parent are the caller's.

    (the Blue Book): "Zwitterionic compounds with the ionic centers in the same parent structure may be
    named by combining appropriate cumulative suffixes at the end of the name of a parent hydride in the order 'ium',
    'ylium', 'ide', 'uide'" and "Multiplying prefixes 'di-', 'tri-', etc. ... are added to specify the number of
    each kind of ionic center"; the locants of one kind are cited together before its suffix, as in
    '5lambda5,7lambda5-spiro[...]-5,7-bis(ylium)-6-uide (PIN)'. The kinds are those of ``_charge_suffix_text`` (the same
    perception and classifiers, so the two never disagree about what a centre spells), here any mixture of them on the
    parent. None (the caller refuses) for a parent with no ionic centre of its own, a multiply charged atom, a centre
    that is no skeletal one (an FG anion or cation), or a multiplicity beyond the table."""
    from ..perception.ions import get_ion_sites
    from ..rules.ions import classify_anion, classify_cation
    from ..rules.lambda_convention import ring_halogen_ion

    sites = get_ion_sites(mol)
    parent_atoms = set(atom_to_locant)
    by_kind: Dict[str, List[int]] = {}
    charged_ids: List[int] = []
    for negative, group in ((False, list(sites.get('cations') or [])), (True, list(sites.get('anions') or []))):
        for site in group:
            idx = site['atom_idx']
            if idx not in parent_atoms:
                continue
            if abs(int(site.get('charge', 0))) != 1:
                return None
            if negative:
                base = _skeletal_anion_base(mol, classify_anion(mol, site), idx)
            else:
                ccls = 'ylium' if ring_halogen_ion(mol, idx) == 'cation' else classify_cation(mol, site)
                base = {'ylium': 'ylium', 'aminium': 'ium', 'onium': 'ium', 'quaternary': 'ium'}.get(ccls)
            if base is None:
                return None
            by_kind.setdefault(base, []).append(atom_to_locant[idx])
            charged_ids.append(idx)
    if not by_kind:
        return None
    text = ''
    for kind in _CUMULATIVE_SUFFIX_ORDER:
        locants = sorted(by_kind.get(kind, ()))
        if not locants:
            continue
        ending = _multiplied_ionic_suffix(kind, len(locants))
        if ending is None:
            return None
        text += '-' + render_locants(locants) + '-' + ending
    return text, tuple(sorted(charged_ids))


def _append_charge_suffix(name: str, mol, atom_to_locant,
                          has_fg_suffix: bool, omit_locant: bool = False
                          ) -> Optional[Tuple[str, Tuple[int, ...]]]:
    """Splice the P5 charge suffix onto an assembled parent ``name`` (pre-stereo).

    Elides a single trailing parent 'e' only when the charge-suffix text
    begins with a vowel (``cyclohexane``->``cyclohexan-1-ide``,
    ``1-methylpyridine``->``1-methylpyridin-1-ium``, ``...pentaene``->
    ``...pentaen-4-ium``): the single-charge bases (``-ium``/``-ylium``/
    ``-ide``/``-uide``) start with i/y/u. The MULTIPLIED forms
    (``-1,4-diium``/``-1,4-diide``/...) begin with the consonant of the
    multiplier (di/tri/...), so the terminal 'e' must be RETAINED
    (elides only before a vowel or 'y'), e.g.
    ``1,4-diazine``->``1,4-diazine-1,4-diium`` (NOT
    ``diazin-1,4-diium``). Returns ``(charged_name, charged_atom_ids)``, or
    None to FAIL CLOSED (a charge that is not expressible, or a co-occurring
    FG suffix -- the cumulative FG+charge construction is out of P5 scope)."""
    if has_fg_suffix:
        return None  # FG suffix + skeletal charge (cumulative) -> out of P5 scope
    result = _charge_suffix_text(mol, atom_to_locant, omit_locant=omit_locant)
    if result is None:
        return None
    cs, charged_atom_ids = result
    return _elide_before_ionic_suffix(name, cs), charged_atom_ids


def _elide_before_ionic_suffix(name: str, cs: str) -> str:
    """/ parent-'e' elision before an ionic suffix.

    The governing rule is "ELISION OF VOWELS"**, clause
    : *"the terminal letter 'e' in names of parent
    hydrides or endings 'ene' and 'yne' when followed by a suffix or 'en' ending
    beginning with 'a', 'e', 'i', 'o', 'u', or 'y'"*. "Ionic centers
    in the same parent structure"** restates it for ionic suffixes
    specifically: *"The final letter 'e' of the name of a parent hydride, or of
    an 'ide' or 'uide' suffix, is elided before the letter 'i' or 'y', or before
    a cumulative suffix beginning with a vowel."* (NOT which is
    "The basic numerical prefixes 'di', 'tri', 'tetra', etc." -- multiplication,
    not elision.)  The single-charge bases
    (``ium``/``ylium``/``ide``/``uide``/``olate``) start with a vowel or 'y' ->
    elide (``...pentaene`` -> ``...pentaen-6-ium``). The MULTIPLIED forms
    (``-1,4-diium``) begin with the multiplier's consonant -> the 'e' is
    RETAINED (``1,4-diazine-1,4-diium``). Extracted from ``_append_charge_suffix``
    so the zwitterion path elides by the SAME rule, not a copy."""
    first_alpha = next((c for c in cs if c.isalpha()), '')
    stem = name[:-1] if name.endswith('e') and first_alpha in 'aeiouy' else name
    return stem + cs


def _genuine_ion_sites(mol):
    """The molecule's genuine ionic centres, as ``(cations, anions)``.

    This used to subtract semipolar ``[X+]-[O-]`` oxide pairs itself, from a
    hand-written list of cation elements, because ``get_ion_sites`` reported
    such a pair as a genuine ionic centre and that suppressed the correct name
    ``4-methyl-2-oxo-1,2-oxaphospholane`` for ``CC1CO[PH+](C1)[O-]``.

    That subtraction has moved to its root cause,
    ``perception/ions.py::_semipolar_chalcogenide_atoms`` (/
    ), so ``get_ion_sites`` no longer reports the pair at all and
    every other caller is fixed too, not just this one.

    The local version is not merely redundant, it was WRONG, and it is worth
    recording why so it is not reintroduced. Keying on a cation element list
    cannot distinguish a semipolar oxide from a genuine oxoanion: measured over
    the three corpora plus 307 synthetic probes, the old code still fired on 14
    molecules after the perception fix landed, and the two of those that are
    real corpus rows -- ``[O-][I+]([O-])(O)(O)(O)O`` and
    ``[O-][I+]([O-])([O-])(O)(O)O`` -- are genuine iodine oxoanions whose
    charges it wrongly erased. The replacement proves the bonding pattern
    instead: the positive charge must be balanced locally by its terminal
    chalcogenide anions, and the uncharged multiple-bond depiction must both
    sanitise and carry the same standard InChIKey.
    """
    from ..perception.ions import get_ion_sites

    sites = get_ion_sites(mol)
    return (list(sites.get('cations') or []), list(sites.get('anions') or []))


def _has_ionic_centres(mol) -> bool:
    """True when the molecule carries a genuine (non-semipolar) ionic centre.

    Deliberately reuses the SAME perception the suffix builders use, so the
    fail-closed guard and the emitters can never disagree."""
    cations, anions = _genuine_ion_sites(mol)
    return bool(cations) or bool(anions)


def _ionic_centre_atoms(mol, parent_atoms) -> frozenset:
    """The atoms of ``parent_atoms`` that carry a cumulative ionic suffix ('-ylium', '-ium',
    '-ide', '-uide') of the parent: the genuine ionic centres of the molecule that lie in it."""
    cations, anions = _genuine_ion_sites(mol)
    parent = set(parent_atoms)
    return frozenset(s['atom_idx'] for s in cations + anions if s['atom_idx'] in parent)


def _orient_chain_for_ionic_centres(mol, chain, atom_to_locant):
    """``atom_to_locant`` of a chain parent with the numbering direction that gives its ionic
    centres the lowest locants.

    NUMBERING (the Blue Book), criterion (c) "principal characteristic groups and
    free valences (suffixes)": a cumulative suffix ('-ylium',
    "Cumulative suffixes are used to designate radicals, ions, radical ions") is a suffix, and
    it is decided before unsaturation and the detachable prefixes. The chain numbering the
    features carry does not know the charge, so 'CC[CH2+]' and '[CH2+]CC' were numbered by the
    order of their atoms ('propan-3-ylium' / 'propan-1-ylium'). A chain has two directions;
    the one that gives the ionic centres the lower locant set wins, and when both give the same
    set the features' direction stands (it is the one the later criteria chose)."""
    centres = _ionic_centre_atoms(mol, chain)
    n = len(chain)
    if not centres or sorted(atom_to_locant.get(a, 0) for a in chain) != list(range(1, n + 1)):
        return atom_to_locant
    reversed_locants = dict(atom_to_locant)
    reversed_locants.update({a: n + 1 - atom_to_locant[a] for a in chain})
    forward = sorted(atom_to_locant[a] for a in centres)
    backward = sorted(reversed_locants[a] for a in centres)
    return reversed_locants if backward < forward else atom_to_locant


# / cationic suffix bases, keyed by ``classify_cation``.
_ZWIT_CATION_BASES = {
    'aminium': 'ium', 'onium': 'ium', 'quaternary': 'ium', 'ylium': 'ylium',
}
# / SKELETAL anionic suffix bases, keyed by ``classify_anion``.
# This is the branch (BOTH ionic centres skeletal to the parent hydride)
# and it is REACHED -- not a lookup table nobody visits (the contributor guide #10). Entry
# point: ``name_general_ring``/``name_general_spiro`` -> ``_emit_ring_from_analysis``.
# Five cage zwitterions exercise it, every emitted name OPSIN-round-tripped to the
# input InChIKey; they are the parametrised cases in
# ``tests/unit/assembly/test_general_engine_zwitterion.py::SKELETAL_ZWITTERIONS``.
# NB ``classify_anion`` returns 'aminide' for a ring N(-), which is deliberately
# NOT in this table -- the Blue Book's own aminide zwitterion (
# ``N,1,4-triphenyl-1H-1,2,4-triazol-4-ium-3-aminide``) needs an N-substituted
# aminide the cage producer cannot build, so it fails closed instead.
_ZWIT_SKELETAL_ANION_BASES = {
    'carbanion': 'ide', 'heteroatom_hydride_anion': 'ide', 'uide_anion': 'uide',
}
# ``-ol`` -> ``-olate``: an anionic oxygen hanging off ONE parent atom.
_ZWIT_OLATE_ANION_CLASSES = frozenset({'alkoxide', 'phenolate'})


def _zwitterion_suffix_plan(mol, atom_to_locant, allow_fg_anion: bool = True):
    """Cumulative ionic suffixes for a NET-NEUTRAL zwitterion whose ionic
    centres lie in THIS numbered parent.

    **The governing case is "Zwitterionic compounds with at least one
    ionic center on a characteristic group" (heading). Its sentence
    : *"Zwitterionic compounds with at least one ionic center on a
    characteristic group may be named by adding the appropriate ionic suffix to
    the name of the ionic parent hydride.  In names, cationic suffixes are cited
    before anionic suffixes."* Worked (PIN) example
    ``1-methyl-4,6-diphenylpyridin-1-ium-2-carboxylate`` — a SKELETAL ring
    ``-ium`` plus a characteristic-group-derived anionic suffix, which is exactly
    the shape of the R7 target's ``-6-ium-2-olate`` (the ``-olate`` branch below).

    "Ionic centers in the same parent structure" (heading)
    governs the other branch — both centres skeletal to the parent hydride — and
    supplies the construction and elision used by BOTH branches.: *"For
    nomenclature purposes, zwitterionic compounds having the ionic centers in the
    same parent structure are not considered as neutral compounds."*:
    *"…may be named by combining appropriate cumulative suffixes at the end of
    the name of a parent hydride in the order 'ium', 'ylium', 'ide', 'uide'.  …
    In either case anionic suffixes are cited after cationic suffixes in the
    name…  The final letter 'e' … is elided before the letter 'i' or 'y'…"*

    This is the ZWITTERION widening of the -P5 charge-suffix layer. That
    layer (``_charge_suffix_text``) is gated on NET molecular charge and
    explicitly declines the mixed-sign case, so a zwitterion (net 0) reached
    neither the suffix nor the refusal and shipped a NEUTRAL name -- the error
    the Blue Book itself calls out at,
    ``2-methyl-4-oxo-3,4-dihydro-1H-2-benzoselenopyran-2-ium-3-ide (PIN)``
    *(not ``…-2-ium-3-id-4-one``)*.

    LOCANTS. closes with *"For assignment of lower locants,
    ionic centers on skeletal atoms of the parent hydride are preferred to the
    locants for positions of attachment of characteristic groups denoted by
    ionic suffixes."*  This function does NOT re-number: it consumes the
    ``atom_to_locant`` the ring/chain engine already fixed.  That is sound
    because the ionic criterion never gets a choice here — for a heterocyclic
    von Baeyer parent, fixes the numbering from the hydrocarbon
    system and then assigns *"low locants … to the
    heteroatoms considered together as a set"*, which is decided strictly BEFORE
    any ionic-suffix locant.  For the R7 target the four numberings the
    bicyclo[4.4.0] descriptor permits give heteroatom sets {1,2,4}, {1,8,10},
    {3,5,6} and {6,7,9} — all distinct, so decides alone and the
    locant sentence is satisfied VACUOUSLY (zero remaining freedom).
    See ``test_p74_1_2_ionic_locant_rule_has_no_freedom_here`` and the xfail
    ``test_von_baeyer_heteroatom_locants_should_be_lowest_set`` for the separate,
    PRE-EXISTING defect that the cage engine picks {3,5,6}.

    Returns ``(held_out_atoms, suffix_text)`` where ``held_out_atoms`` must be
    withheld from substituent discovery so the anion is not ALSO spelled as a
    neutral prefix (the ``2-oxo`` double-count), or ``None`` to FAIL CLOSED.

    Scope (tight, mirroring ``charged_router._route_zwitterion``'s scope):
    exactly one cationic and one anionic centre, each singly charged, the cation
    skeletal to this parent. The anion is either skeletal (``-ide``/``-uide``) or
    a single-bonded, H-free oxygen on a parent atom (``-olate``). Anything else
    -- an off-parent cation, a multiply-charged atom, a carboxylate/sulfonate FG
    anion (the PIN charged path owns those), a net-charged species -- declines.
    """
    from ..rules.ions import classify_anion, classify_cation

    if mol is None or Chem.GetFormalCharge(mol) != 0:
        return None  # net-charged -> the existing _charge_suffix_text path owns it

    # Semipolar [X+]-[O-] oxide pairs are internal charges, not ionic centres.
    cations, anions = _genuine_ion_sites(mol)
    if len(cations) != 1 or len(anions) != 1:
        return None
    cation, anion = cations[0], anions[0]
    if abs(int(cation.get('charge', 0))) != 1:
        return None
    if abs(int(anion.get('charge', 0))) != 1:
        return None

    # --- cationic centre: must be a numbered atom of THIS parent ---
    cation_idx = cation['atom_idx']
    if cation_idx not in atom_to_locant:
        return None
    cation_base = _ZWIT_CATION_BASES.get(classify_cation(mol, cation))
    if cation_base is None:
        return None  # diazonium / acylium -> the PIN charged path owns those
    cation_locant = atom_to_locant[cation_idx]

    # --- anionic centre ---
    anion_idx = anion['atom_idx']
    held: set = set()
    if anion_idx in atom_to_locant:
        # Shared skeletal -ide/-uide base (a ring-N azolide/azinide reads 'ide'
        # here too, via _skeletal_anion_base, so the both-skeletal zwitterion and
        # the single-sign charge suffix never disagree). _ZWIT_SKELETAL_ANION_BASES
        # stays the cage-path reference for the carbanion/hydride cases it lists.
        anion_base = _skeletal_anion_base(mol, classify_anion(mol, anion), anion_idx)
        if anion_base is None:
            return None
        anion_locant = atom_to_locant[anion_idx]
    else:
        if not allow_fg_anion:
            return None  # caller cannot hold the atom out -> would double-count
        atom = mol.GetAtomWithIdx(anion_idx)
        if (atom.GetSymbol() != 'O' or atom.GetDegree() != 1
                or atom.GetTotalNumHs()):
            return None
        if classify_anion(mol, anion) not in _ZWIT_OLATE_ANION_CLASSES:
            return None  # carboxylate/sulfonate/... -> PIN charged path
        neighbour = atom.GetNeighbors()[0]
        if neighbour.GetIdx() not in atom_to_locant:
            return None
        anion_base = 'olate'
        anion_locant = atom_to_locant[neighbour.GetIdx()]
        held.add(anion_idx)

    # cationic suffix first, then the anionic suffix.
    text = '-%s-%s-%s-%s' % (cation_locant, cation_base,
                            anion_locant, anion_base)
    return frozenset(held), text


def _prefix_spells_charge(token: str, negative: bool) -> bool:
    """True iff a substituent PREFIX token spells an ionic morpheme of the given
    sign -- the audit that a substituent-borne charge is actually expressed by
    its own name before its atom is CLAIMED as charge-covered (P3 totality).

    A cationic substituent carries ``-ium`` (``...prop-1-en-1-ium-1-yl``,
    ``iminium``, ``ylium`` -- all contain ``ium``). An anionic substituent
    carries ``-ide``/``-uide``/``-olate``, or is cited as an anionic prefix ('oxido',
    'sulfonato', 'carboxylato': ``-ido``/``-ato``). This is a necessary-condition boundary
    check, not the constitution authority: the whole-name round-trip is
    what proves the charge lands on the right atom, so a token that passes here
    but mis-places the charge is caught downstream and abstains (0-wrong)."""
    if negative:
        return any(m in token for m in ('ide', 'uide', 'olate', 'ido', 'ato'))
    return 'ium' in token


def _charge_tail(name, mol, atom_to_locant, frag_bindings, has_fg_suffix: bool, allow_charged: bool, scope: str,
                 omit_locant: bool = False):
    """The ionic part of an assembled chain or cage parent name: ``(name, charge bindings)``, or ``None`` after the
    refusal that says what was not expressible. A neutral molecule with no ionic centre passes unchanged.

    A net-charged molecule takes the one skeletal suffix of its parent (``_append_charge_suffix``) and no other: where
    that does not hold, the producers after this one name it, as they did (they name a charged group better than the
    parent that holds it does, and a ring ion of a group is theirs). A net-neutral molecule whose parent holds ionic
    centres has those take their cumulative suffixes and those of its groups their own names
    (``_distribute_ring_zwitterion_charges``, "Ionic centers in the same parent structure",
    the Blue Book, and "CATIONIC PREFIX NAMES"), every charged atom claimed by a binding. A
    parent with a suffix of its own has no cumulative ionic suffix (the scope of ``_append_charge_suffix``), a two-carbon
    chain that omits its locants has none either, and neither has a parent that holds no ionic centre itself: those
    refuse, as they did."""
    net = Chem.GetFormalCharge(mol) != 0
    if not (allow_charged and net) and not _has_ionic_centres(mol):
        return name, []
    if not _ionic_centre_atoms(mol, atom_to_locant):
        # every ionic centre is in a group of the parent: the producers of the groups, not this suffix, name it (the
        # parent of a charged group is the molecule's, and the producer that names the ion's own parent is the better one)
        return _refuse(f"no ionic centre on the {scope} parent")
    if allow_charged and net:
        charge_result = _append_charge_suffix(name, mol, atom_to_locant, has_fg_suffix=has_fg_suffix,
                                              omit_locant=omit_locant)
        if charge_result is not None:
            # a role='charge' binding with EMPTY atom_ids (see TokenBinding's docstring): it claims no atoms of its
            # own, only the charge_atom_ids the P3 proof reads
            return charge_result[0], [TokenBinding((), '', 'charge', charge_atom_ids=charge_result[1])]
        return _refuse(f"charge not expressible as a {scope}-parent suffix")
    dist = (_distribute_ring_zwitterion_charges(name, mol, atom_to_locant, frag_bindings, has_fg_suffix=False)
            if (allow_charged and not has_fg_suffix and not omit_locant) else None)
    if dist is None:
        return _refuse(f"ionic centres not expressible as a {scope}-parent suffix")
    return dist


def _distribute_ring_zwitterion_charges(
    name, mol, atom_to_locant, frag_bindings, has_fg_suffix,
):
    """NET-NEUTRAL zwitterion whose ionic centres split between the ring PARENT
    and its SUBSTITUENTS (/).

    The class: an aromatic azolide/azinide ring anion (a deprotonated ring N,
    ``-ide`` on the ring parent) conjugated to an exocyclic amidinium/iminium/
    guanidinium cation that rides inside a substituent prefix
    (``1,3-diazaprop-1-en-1-ium-1-yl`` etc., which ``name_substituent`` already
    spelled). Neither ``_charge_suffix_text`` (single-sign, net-charged) nor the
    both-skeletal ``_zwitterion_suffix_plan`` covers a parent-vs-substituent
    split, so the mixed-sign zwitterion reached the ``_has_ionic_centres``
    backstop and abstained.

    Handles three parent shapes: (a) BOTH ionic centres skeletal to the ring
    parent -> ``_zwitterion_suffix_plan`` cumulative suffix; (b) the parent bears
    one sign only (a skeletal ``-ide``/``-ium`` via ``_charge_suffix_text``
    ``parent_only``) and the OPPOSITE sign rides in substituent prefixes; (c) the
    parent is neutral and every charge rides in substituents. Every genuine
    charged atom is CLAIMED (parent suffix atoms + a per-substituent-charge
    ``role='charge'`` binding) so P3 charge-totality proves the name accounts for
    the whole charge state; then verifies the constitution.

    Returns ``(new_name, [charge TokenBindings])`` or ``None`` to FAIL CLOSED
    (a substituent charge whose prefix does not spell it; an atom no substituent
    owns; an -olate held-out the substituent path already named as a prefix).
    """
    cations_raw, anions_raw = _genuine_ion_sites(mol)
    sites = [(s, False) for s in cations_raw] + [(s, True) for s in anions_raw]
    if not sites:
        return None
    if any(abs(int(s.get('charge', 0))) != 1 for s, _ in sites):
        return None  # multiply-charged single atom -> tight scope
    parent_atoms = set(atom_to_locant)
    genuine = {s['atom_idx'] for s, _ in sites}
    claimed: set = set()
    charge_bindings: List[TokenBinding] = []

    parent_sites = [(s, neg) for s, neg in sites if s['atom_idx'] in parent_atoms]
    parent_has_cation = any(not neg for _, neg in parent_sites)
    parent_has_anion = any(neg for _, neg in parent_sites)

    # --- parent charge suffix ---
    if parent_has_cation and parent_has_anion:
        # (a) both centres skeletal to the ring parent -> cumulative
        # suffix. An -olate held-out is the cage producer's job, not this
        # substituent-discovering path, so decline it (allow_fg_anion False).
        plan = _zwitterion_suffix_plan(mol, atom_to_locant, allow_fg_anion=False)
        if plan is not None:
            held, ztext = plan
            if held:
                return None
            pids = tuple(sorted(s['atom_idx'] for s, _ in parent_sites))
        else:
            # more centres than one of each sign on the parent, or some in the substituents: the cumulative suffixes of
            # the parent's own centres
            cumulative = _cumulative_charge_suffix_text(mol, atom_to_locant)
            if cumulative is None:
                return None
            ztext, pids = cumulative
        name = _elide_before_ionic_suffix(name, ztext)
        claimed.update(pids)
        charge_bindings.append(TokenBinding((), '', 'charge', charge_atom_ids=pids))
    elif parent_sites:
        # (b) single-sign parent skeletal suffix (-ide azolide / -ium azinium).
        res = _charge_suffix_text(mol, atom_to_locant, parent_only=True)
        if res is None:
            return None
        cs, cids = res
        name = _elide_before_ionic_suffix(name, cs)
        claimed.update(cids)
        charge_bindings.append(TokenBinding((), '', 'charge', charge_atom_ids=cids))

    # --- substituent-borne charges (opposite sign, inside a named prefix) ---
    for s, neg in sites:
        idx = s['atom_idx']
        if idx in claimed:
            continue
        owner = next((fb for fb in frag_bindings if idx in fb.atom_ids), None)
        if owner is None:
            return None  # a charged atom no substituent owns -> fail closed
        if not _prefix_spells_charge(owner.token, neg):
            return None  # the prefix does not spell this charge -> fail closed
        claimed.add(idx)
        charge_bindings.append(TokenBinding((), '', 'charge', charge_atom_ids=(idx,)))

    if claimed != genuine:
        return None  # some charge left unexpressed -> fail closed
    return name, charge_bindings


def name_general_chain(
    mol, features, allow_charged: bool = False, allow_mancude: bool = False,
) -> Optional[GeneralEngineResult]:
    """Name a chain-parented molecule with a full atom->token partition.

    Returns None on ANY condition outside the verified G1 scope.

    : ``allow_charged`` (only under ``complete``) lifts the net-charge
    refusal and emits a ``-ide``/``-ylium``/``-ium``/``-uide`` suffix on the
    numbered chain parent when the charge sits on a chain skeletal atom
    (fail-closed otherwise).

    : ``allow_mancude`` (complete/best-effort tier only) lets a multi-ring
    cage SUBSTITUENT on the chain be named via the universal von-Baeyer engine
    (parent<->substituent symmetry). Default False -> PIN path byte-identical.
    """
    reason = _common_refusal(mol, allow_charged=allow_charged)
    if reason:
        return _refuse(reason)

    ring_atoms = {a.GetIdx() for a in atoms_of(mol) if a.IsInRing()}
    chain = list(getattr(features, 'principal_chain', None) or ())
    if ring_atoms and not getattr(features, 'chain_is_parent', False):
        return _refuse("ring parent (ring path owns it)")
    if len(chain) < 2:
        return _refuse("chain too short")
    if any(mol.GetAtomWithIdx(i).GetSymbol() != 'C' for i in chain):
        return _refuse("hetero parent chain (replacement nomenclature)")

    part = _partition(mol, features, chain, allow_mancude=allow_mancude,
                      allow_charged=allow_charged)
    if part is None:
        return None
    return _assemble(mol, features, chain, part, allow_charged=allow_charged,
                     allow_mancude=allow_mancude)


def _partition(mol, features, chain, allow_mancude: bool = False,
               allow_charged: bool = False) -> Optional[dict]:
    """Split heavy atoms into chain / suffix / substituent fragments.

    Suffix atoms (PG-match atoms off the chain) are folded into the
    blocked set BEFORE substituent discovery so a suffix oxygen is never
    double-expressed as a 'hydroxy'/'oxo' prefix.

    Only the HETEROATOMS of a match are suffix atoms. A principal-group SMARTS
    also matches context carbons that belong to no characteristic group: the
    N-substituent carbon(s) of a secondary / tertiary amide
    (``[CX3](=O)[NX3H1][#6]``) and the flanking carbons of a ketone
    (``[#6][CX3](=O)[#6]``). The characteristic carbon of a chain suffix is a
    chain atom, so an off-chain carbon of the match is always such a context
    atom. Folding it into the suffix left everything beyond it unreachable by
    substituent discovery, and the partition was refused. A context carbon
    bonded to a chain atom is an ordinary substituent; one bonded to the amide
    nitrogen is an N-substituent, cited with the locant *N* (
    see ``_amide_n_substituents``).
    """
    from ..rules.seniority import get_suffix
    from .substituent_enumerator import discover_substituents

    chain_set = set(chain)
    pg = getattr(features, 'principal_group', None)
    pg_matches = list(getattr(features, 'principal_group_atoms', None) or [])

    atom_to_locant = dict(getattr(features, 'atom_to_locant', None)
                          or {a: i + 1 for i, a in enumerate(chain)})
    if set(chain) - set(atom_to_locant):
        return _refuse("chain atom missing from atom_to_locant")
    if allow_charged and not getattr(features, 'principal_group', None):
        atom_to_locant = _orient_chain_for_ionic_centres(mol, chain, atom_to_locant)

    suffix_core = None
    suffix_atoms: set = set()
    pg_chain_locants: List[int] = []
    if pg:
        suffix_core = get_suffix(pg, is_ring=False)
        if suffix_core not in _SUPPORTED_SUFFIX_STYLES:
            return _refuse(f"unsupported suffix for pg={pg!r}")
        seen = set()
        for match in pg_matches:
            key = tuple(sorted(match))
            if key in seen:
                continue
            seen.add(key)
            on_chain = [i for i in match if i in chain_set]
            if not on_chain:
                return _refuse("PG instance not on parent chain")
            if suffix_core in _INLINE_SUFFIX_CORES:
                # an inline suffix CONVERTS a parent atom,
                # so its locant is that atom's -- never a flanking atom of the
                # SMARTS match, and never an attachment atom standing in for a
                # characteristic carbon that is off the chain.
                loc = _inline_suffix_locant(pg, match, chain_set,
                                            atom_to_locant)
                if loc is None:
                    return _refuse(
                        "inline suffix characteristic atom off parent chain")
            else:
                loc = min(atom_to_locant[i] for i in on_chain)
            hetero = [i for i in match
                      if i not in chain_set
                      and mol.GetAtomWithIdx(i).GetAtomicNum() not in (1, 6)]
            # The suffix heteroatoms sit on the characteristic carbon, which is a
            # chain atom; a match reaching the chain only through a context carbon
            # (its characteristic carbon off the chain) is not a suffix of it.
            if any(not any(n.GetIdx() in chain_set
                           for n in mol.GetAtomWithIdx(i).GetNeighbors())
                   for i in hetero):
                return _refuse("suffix characteristic atom off parent chain")
            suffix_atoms.update(hetero)
            pg_chain_locants.append(loc)

    # N-substituents of a chain amide (R-CO-NHR', R-CO-NR'R''), cited with the
    # italic N locant. Held out of substituent discovery, whose walk from the
    # chain cannot pass the suffix nitrogen. Fail closed (never drop an atom)
    # when any N-substituent is unnameable or the shape is out of scope.
    n_sub_atoms: set = set()
    n_sub_counts: Dict[str, int] = {}
    n_sub_bindings: List[TokenBinding] = []
    if suffix_core == 'amide':
        n_res = _amide_n_substituents(mol, pg_matches, allow_mancude,
                                      parent_atoms=chain_set | suffix_atoms)
        if n_res is None:
            return _refuse("amide N-substituent unnameable or out of scope")
        n_sub_atoms, n_sub_counts, n_sub_bindings = n_res

    try:
        subs = discover_substituents(
            mol, chain_set | suffix_atoms | n_sub_atoms, parent_type='chain',
            principal_chain=chain, atom_to_locant=atom_to_locant,
            general_fallback=True)
    except AssertionError as e:
        return _refuse(f"partition incomplete: {e}")
    if subs is None:
        # Composer1 Task 5: substituent off a suffix/FG atom the chain walk
        # cannot reach (e.g. the N-aryl ring of an amide anilide). Fail closed —
        # never drop it (wrong constitution).
        return _refuse("partition incomplete: unassigned atoms off suffix/FG")

    return {
        'suffix_core': suffix_core,
        'suffix_atoms': frozenset(suffix_atoms),
        'pg_locants': sorted(pg_chain_locants),
        'substituents': subs,
        'atom_to_locant': atom_to_locant,
        'n_sub_counts': n_sub_counts,
        'n_sub_bindings': n_sub_bindings,
    }


def _alpha_key(prefix: str) -> str:
    """Alphabetization key: letters only; sec-/tert- excluded, iso/neo/cyclo
    included (IUPAC).

    : the italicized-prefix strip is the shared primitive, not a re-derived
    copy of the literal tuple (this loop form is one of the two the
    tripwire's `startswith((...))` regex could not see).
    """
    from .naming_utils import (
        strip_alphanumerical_noise,
        strip_italicized_structural_prefix,
    )
    remainder, _ = strip_italicized_structural_prefix(prefix)
    # strip the non-alphabetising noise (Greek α/β/ξ stereodescriptors,
    # D/L configuration, isotopes, CIP) via the SHARED primitive before reducing to
    # letters — the old bare ``[^a-z]`` reduction kept the D-config ('D'->'d') and
    # left Greek out, so a sugar prefix sorted by 'd...' (β-D-) vs 'betad...' (ASCII):
    # the same substituent alphabetised differently by spelling (the greek-emit
    # regression). strip_alphanumerical_noise removes exactly what bars.
    # The letters are tier-1 letters (naming_utils._key_letters): an
    # italic 'tert'/'sec' INSIDE a compound prefix ('{2-[(tert-butoxy...)amino]
    # ...propyl}') and an isolated locant letter are not counted, exactly as in
    # alpha_sort_key / prefix_citation_sort_key -- the Blue Book cites
    # '2-(tert-butylimino)-3-methyl-...butanoic acid (PIN)', 'b' before 'm'.
    from .naming_utils import _key_letters
    return _key_letters(strip_alphanumerical_noise(remainder).lower())


def _citation_key(prefix: str) -> tuple:
    """The order of citation of a substituent prefix: its letters (``_alpha_key``), the locants inside its name
    (````, the Blue Book, under ``### ALPHANUMERICAL ORDER``: "the lowest
    locant(s) at the first point of difference"), then its R/S configuration. Prefixes that differ only in
    configuration tie in (leaves the descriptors out)```` (under
    ``### CRITERIA RELATED ONLY TO CONFIGURATION``) applies "when names based on alphanumerical
    order ... are the same" and cites R before S, whatever locant each is attached at (``Sequence
    Rule 4a``, : ``5-[(1R)-1-chloroethyl]-3-[(1S)-1-chloroethyl]``). Without these tiers the order the
    substituents were met decided it. The book gives no order for a Z and an E prefix: those keep the order
    they were met in."""
    from .naming_utils import _own_locants, rs_descriptor_rank_key
    return (_alpha_key(prefix), _own_locants(prefix), rs_descriptor_rank_key(prefix))


def _is_complex_prefix(name: str) -> bool:
    """Does ``name`` need bis/tris + enclosure (as opposed to di/tri, bare)?

    ``_COMPLEX_PREFIX_RE`` includes a hyphen in its character class, which made
    this a copy of the compound predicate carrying no carve-out — and
    because ONE regex drives both the enclosure choice and the di-vs-bis choice
    here, a 'tert-butyl' got BOTH wrong at once ('bis(tert-butyl)' where the Blue
    Book writes 'di-tert-butyl'). The carve-out is the shared primitive.
    """
    from .naming_utils import (
        is_complex_substituent,
        italicized_prefix_is_bare,
        needs_brackets,
    )
    if italicized_prefix_is_bare(name):
        return False
    # / consult the codebase's canonical "does this prefix need
    # enclosing marks" predicate. needs_brackets already knows the compound-
    # heteroatom prefixes (nitrooxy, thiocyanato, ...) that this general-engine copy
    # otherwise missed, emitting them bare ('3-nitrooxy...' instead of '3-(nitrooxy)
    # ...'). A compound prefix takes bis+enclosure, a simple one di+bare -- the same
    # criterion drives both, so unifying here keeps the enclosure and multiplier
    # choices consistent (per the milestone's "one predicate, not four" rule).
    if needs_brackets(name):
        return True
    # the regex catches locant/hyphen/bracket composites but MISSES
    # the "internal multiplying prefix" its own comment claims (a substituted
    # substituent whose locants are omitted leaves no marks) -- so a compound
    # substituent like 'pentafluoroethoxy'/'trifluoromethyl'/'dimethylamino'/
    # 'chloromethyl' went BARE where the Blue Book encloses it ((trifluoromethyl)
    # ×7, (pentafluoroethyl) verbatim). Fall back to the shared is_complex_substituent
    # predicate (which already powers substituent enclosure elsewhere and returns
    # False for methyl/ethoxy/phenyl/cyclohexyl and the tert-/sec- italic carve-outs
    # handled above), so the enclosure AND the di->bis multiplier both fire for a
    # true compound substituent.
    return bool(_COMPLEX_PREFIX_RE.search(name)) or is_complex_substituent(name)


def _mult_prefix(n: int, name: str) -> Optional[str]:
    """'2,2-' + this -> 'dimethyl' / 'bis(2-chloroethyl)'. None if n too big."""
    # a phase (B): enclose a complex prefix via the shared escalation
    # primitive ( -> [ -> { instead of a raw f"({name})", which produced a
    # double `((...)...)` when the name already held an inner mark (e.g. a
    # stereo-led substituent '(7S)-7-hydroxyoctyl').
    from .naming_utils import apply_enclosing_marks, _is_fully_enclosed

    def _enclose(nm: str) -> str:
        # A prefix that already arrives in its own marks ('{2-[...]ethoxy}', a
        # composed prefix enclosed by its producer) is not wrapped a
        # second time: '({2-[...]ethoxy})' is a mark directly around a mark.
        return nm if _is_fully_enclosed(nm) else apply_enclosing_marks(nm, -1)

    if n == 1:
        return _enclose(name) if _is_complex_prefix(name) else name
    table = _MULT_COMPLEX if _is_complex_prefix(name) else _MULT_SIMPLE
    if n not in table:
        return None
    # A simple prefix with locants is enclosed but takes 'di' ('di(propan-2-yl)', the Blue Book); the forms are
    # closed (``simple_locanted_prefix``). A catenation prefix takes 'bis' ('bis(sulfanyl)', not 'disulfanyl', the -SSH
    # group; 'bis(disulfanyl)'). Every other name keeps the choice of the enclosure test.
    from .simple_locanted_prefix import simple_prefix_with_locants
    if table is _MULT_COMPLEX and simple_prefix_with_locants(name):
        return f"{_MULT_SIMPLE[n]}{_enclose(name)}"
    from .naming_utils import CATENATION_AMBIGUOUS_PREFIXES
    if table is _MULT_SIMPLE and name in CATENATION_AMBIGUOUS_PREFIXES:
        return f"{_MULT_COMPLEX[n]}({name})"
    if table is _MULT_COMPLEX:
        return f"{table[n]}{_enclose(name)}"
    # /second leg: 'di-tert-butyl', never 'ditert-butyl'.
    from .naming_utils import multiplier_needs_hyphen
    return f"{table[n]}{'-' if multiplier_needs_hyphen(name) else ''}{name}"


def _stereo_prefix(mol, atom_to_locant) -> str:
    """Parent-scope stereodescriptor block from STRUCTURE (rdCIPLabeler via
    collect_stereodescriptors' idempotent guard). '' when achiral."""
    from ..rules.stereochemistry import (
        collect_stereodescriptors,
        format_stereodescriptor_string,
    )
    return format_stereodescriptor_string(
        collect_stereodescriptors(mol, atom_to_locant))


def _apply_parent_stereo(name: str, mol, locant_map) -> str:
    """ ST.1: inject parent-scope stereo, RT-gating the numbering at
    TOP LEVEL exactly as the sibling ring producers do (``composer.py:4615``,
    ``polycyclic.py:3354````tier_a_ring.py:546``, all Wave-E).

    The general engine used to inject via a plain ``_stereo_prefix`` with NO
    RT-gate, so an OPSIN-UNPARSEABLE stereo layer (e.g. a pseudoasymmetric
    ``(1s,4s)-``) was certified "complete" by ``general_engine_stereo_complete``
    and forced the verified branch to ABSTAIN instead of degrading to the flat
    constitution (V37-a trace-STEREO.md). Routing through
    ``inject_stereo_reanchored_rt_gated`` fixes that at 0-wrong: candidate A
    reuses the exact ``collect_stereodescriptors(mol, locant_map)`` this path
    already built, so a currently-round-tripping stereo name is returned
    BYTE-IDENTICAL; candidate B re-anchors on OPSIN's own numbering (completing
    more cages to FULL stereo); a layer that cannot be verified either way is
    STRIPPED to the constitution (stereo omitted per
    feedback_stereo_omission_is_not_wrong_molecule) — never a wrong stereoisomer.

    Sub-fragment naming (``is_top_level_naming()`` False) keeps the direct prefix
    (no per-fragment OPSIN calls); the whole-molecule gate downstream still
    applies. The reanchor fails OPEN to candidate A when OPSIN is unavailable, so
    a missing JVM never hard-fails a name.
    """
    from .fragment_naming import is_top_level_naming
    if is_top_level_naming():
        from ..rules.stereochemistry import (
            _STEREO_PREFIX_RE,
            inject_stereo_reanchored_rt_gated,
            needs_stereo_injection,
        )
        # The shared injector skips a name that already SHOWS a descriptor
        # anywhere (needs_stereo_injection, patterns) -- right for a name
        # that is complete, wrong for one whose only descriptors belong to a
        # SUBSTITUENT: '6-(beta-D-glucopyranosyloxy)-...-15-{(1S)-1-[(2S)-...]
        # ethyl}pentacyclo[...]...' carries the glycosyl and carrier
        # configuration but not the parent's nine centres (every
        # stereogenic centre is specified). This path owns the parent numbering,
        # so when the parent block is missing and the injector declined, offer
        # the parent block here and keep it only if the whole name round-trips
        # full-InChIKey exact (the contributor guide a project rule); otherwise the shared path
        # below decides exactly as before.
        prefix = _stereo_prefix(mol, locant_map)
        if (prefix and not _STEREO_PREFIX_RE.match(name)
                and not needs_stereo_injection(mol, name)):
            candidate = prefix + name
            try:
                from ..validation.opsin_roundtrip import opsin_roundtrip_check
                if opsin_roundtrip_check(Chem.MolToSmiles(mol), candidate)["passed"]:
                    return candidate
            except Exception:
                pass
        return inject_stereo_reanchored_rt_gated(name, mol, locant_map)
    return _stereo_prefix(mol, locant_map) + name


def _stem_block(mol, chain, atom_to_locant) -> Optional[Tuple[str, str]]:
    """(parent_token, hydride_block) e.g. ('but', 'but-2-ene') or
    ('hex', 'hexane'). None on an unsupported bond pattern."""
    from ..data.chain_names import get_chain_prefix
    from .composition_primitives import bond_locant_omitted_on_dinuclear_chain

    base = get_chain_prefix(len(chain))
    if not base:
        return None
    ene, yne = [], []
    pos = {a: atom_to_locant[a] for a in chain}
    for i in range(len(chain) - 1):
        bond = mol.GetBondBetweenAtoms(chain[i], chain[i + 1])
        if bond is None:
            return None
        order = bond.GetBondTypeAsDouble()
        loc = min(pos[chain[i]], pos[chain[i + 1]])
        if order == 2.0:
            ene.append(loc)
        elif order == 3.0:
            yne.append(loc)
        elif order != 1.0:
            return None  # aromatic/dative chain bond: out of scope
    ene.sort()
    yne.sort()
    if not ene and not yne:
        return base, base + "ane"
    # (the Blue Book): the one multiple bond of a two-carbon chain takes no
    # locant -- 'ethene', 'ethyne', never 'eth-1-ene' (the shared primitive says when).
    if bond_locant_omitted_on_dinuclear_chain(base, ene, yne):
        return base, base + ("ene" if ene else "yne")
    block = base
    if ene:
        mult = multiplying_prefix(len(ene)) if len(ene) > 1 else ''
        if len(ene) > 1:
            block += 'a'
        block += '-' + ','.join(map(str, ene)) + '-' + mult + 'ene'
    if yne:
        if ene:
            block = block[:-1]  # 'ene' -> 'en' before '-N-yne'
        mult = multiplying_prefix(len(yne)) if len(yne) > 1 else ''
        if len(yne) > 1 and not ene:
            block += 'a'
        block += '-' + ','.join(map(str, yne)) + '-' + mult + 'yne'
    return base, block


def _suffix_block(style: str, core: str, locants: List[int]) -> Optional[str]:
    """Suffix text WITHOUT the elision decision: '-1-ol', '-1,2-diol',
    'oic acid', 'dial'. None if unsupported multiplicity/placement."""
    n = len(locants)
    if n == 0:
        return None
    if style == 'terminal':
        if n == 1:
            if locants != [1]:
                return None  # terminal suffix must sit on C1
            return core
        if n == 2:
            return 'di' + core  # e.g. 'dioic acid', 'dial' (locants implicit)
        return None
    mult = '' if n == 1 else _MULT_SIMPLE.get(n)
    if n > 1 and mult is None:
        return None
    return '-' + render_locants(sorted(locants)) + '-' + _multiplied_core(mult, core)


def _multiplied_core(mult: Optional[str], core: str) -> str:
    """The multiplier joined to the suffix with the elision (the Blue Book
    , "the terminal letter 'a' in the names of numerical multiplicative prefixes when
    followed by a suffix beginning with 'a' or 'o'"; 'benzenehexol (PIN) (not
    benzenehexaol)'): 'tetrol', 'pentol', 'tetramine', 'tetrone', through the shared
    naming_utils._join_multiplied_suffix."""
    from .naming_utils import _join_multiplied_suffix
    return _join_multiplied_suffix(mult or '', core)


def _assemble(mol, features, chain, part,
              allow_charged: bool = False,
              allow_mancude: bool = False) -> Optional[GeneralEngineResult]:
    from .retained_c2_chain import is_alkyl_attachment, retained_c2_name
    from .substituent_enumerator import name_substituent

    atom_to_locant = part['atom_to_locant']

    stem = _stem_block(mol, chain, atom_to_locant)
    if stem is None:
        return _refuse("unsupported chain bond pattern")
    parent_token, hydride = stem

    # --- substituent prefixes (recursion reuse) ---
    groups: Dict[str, List[int]] = {}
    frag_bindings: List[TokenBinding] = []
    alkyl_prefix = False
    for sub in part['substituents']:
        frag = set(sub.frag_atoms)
        attach_nbrs = [n.GetIdx() for n in
                       mol.GetAtomWithIdx(sub.attach_mol_idx).GetNeighbors()
                       if n.GetIdx() in frag]
        if not attach_nbrs:
            return _refuse("substituent without chain attachment")
        # complete-tier cage substituent recursion (see name_general_ring).
        prefix = name_substituent(mol, frag, attach_nbrs[0],
                                  allow_mancude=allow_mancude)
        if is_refusal_sentinel(prefix):
            return _refuse("branch unnameable (tier-5 fallback)")
        groups.setdefault(prefix, []).append(sub.locant)
        alkyl_prefix = alkyl_prefix or is_alkyl_attachment(mol.GetAtomWithIdx(attach_nbrs[0]))
        frag_bindings.append(TokenBinding(tuple(sorted(frag)), prefix,
                                          'prefix'))

    # An amide N-substituent is one more detachable prefix in the same
    # alphanumerical order; its locant is the italic N, cited before
    # the numeric locants of an identical chain prefix ('N,N,2-trimethyl...
    # propanamide (PIN)', the Blue Book).
    n_counts = part.get('n_sub_counts') or {}
    prefix_parts = []
    # (the Blue Book): a two-carbon chain with its one multiple bond whose
    # decorations cannot be moved to make an isomer cites no locant: 'hydroxyethyne',
    # '(ethenyloxy)ethene', 'chloroethynide'
    from .locant_omission import two_carbon_chain_locants_omitted
    omit_2c = bool(len(chain) == 2 and not part['suffix_core'] and not n_counts
                   and two_carbon_chain_locants_omitted(mol, chain))
    names = list(groups) + [nm for nm in n_counts if nm not in groups]
    for prefix in sorted(names, key=_citation_key):
        locs = ['N'] * n_counts.get(prefix, 0) + [
            str(loc) for loc in sorted(groups.get(prefix, ()))]
        text = _mult_prefix(len(locs), prefix)
        if text is None:
            return _refuse("multiplicity beyond table")
        prefix_parts.append(text if omit_2c else render_locants(locs) + '-' + text)
    if omit_2c and len(prefix_parts) >= 2:
        from .composition_primitives import apply_mononuclear_enclosing
        prefix_parts = apply_mononuclear_enclosing(prefix_parts, is_mononuclear=True)

    # --- suffix ---
    bindings = frag_bindings + list(part.get('n_sub_bindings') or ())
    suffix_text = ''
    if part['suffix_core']:
        style = _SUPPORTED_SUFFIX_STYLES[part['suffix_core']]
        suffix_text = _suffix_block(style, part['suffix_core'],
                                    part['pg_locants'])
        if suffix_text is None:
            return _refuse("unsupported suffix placement/multiplicity")
        if part['suffix_atoms']:
            bindings.append(TokenBinding(tuple(sorted(part['suffix_atoms'])),
                                         part['suffix_core'], 'suffix'))

    # --- elision: 'ane' + vowel-initial suffix -> 'an' + suffix ---
    body = hydride
    if suffix_text:
        first_alpha = next((c for c in suffix_text if c.isalpha()), '')
        if body.endswith('e') and first_alpha in 'aeiouy':
            body = body[:-1]
        body += suffix_text

    # Prefix text abuts the stem directly ('3-ethyl-2,2-dimethylhexane').
    name = (('' if omit_2c else '-').join(prefix_parts) + body) if prefix_parts else body
    # (the Blue Book) ... a substituted two-carbon acid, nitrile, amide or aldehyde
    # is named on its retained word ('[2-(3-hydroxypropyl)quinolin-3-yl]acetic acid'), never
    # 'ethanoic acid'; the one parent binding then spells the retained word.
    retained = retained_c2_name(
        hydride=hydride, chain_length=len(chain), suffix_core=part['suffix_core'],
        pg_locants=part['pg_locants'], prefix_parts=prefix_parts, charged=Chem.GetFormalCharge(mol) != 0,
        parent_stereo=bool(_stereo_prefix(mol, {a: atom_to_locant[a] for a in chain})),
        alkyl_prefix=alkyl_prefix)
    parent_atoms = tuple(chain)
    if retained is not None:
        name, parent_token = retained
        bindings = [b for b in bindings if b.role != 'suffix']
        parent_atoms += tuple(sorted(part['suffix_atoms']))
    # charge suffix on a chain skeletal atom (fail closed otherwise).
    tail = _charge_tail(name, mol, {a: atom_to_locant[a] for a in chain}, frag_bindings,
                        bool(part['suffix_core']), allow_charged, 'chain', omit_locant=omit_2c)
    if tail is None:
        return None
    name = tail[0]
    bindings.extend(tail[1])
    # parent-scope stereo from structure (substituent-internal
    # stereo is already handled inside name_substituent's stereo route).
    # ST.1: RT-gated at top level (see _apply_parent_stereo).
    _stereo_locants = {a: atom_to_locant[a] for a in chain}
    name = _apply_parent_stereo(name, mol, _stereo_locants)
    bindings.append(TokenBinding(parent_atoms, parent_token, 'parent'))
    return GeneralEngineResult(name=name, bindings=tuple(bindings),
                               stereo_atom_to_locant=_stereo_locants)


# Ring suffix forms (get_suffix(pg, is_ring=True) values) -- all carry locants
# on a ring parent; 'appended' matches _build_parent_with_unsaturation types.
#
# widened for the high-enrichment linker/suffix groups that previously
# forced the ring engine to abstain. All are gated on the engine tier
# (allow_aromatic_general) via name_general_ring/_monocycle, so the PIN default
# is byte-identical; each emission is -verified downstream.
#   * 'sulfonamide' / 'carboximidamide' (amidine) attach directly to the ring
# carbon (like -carboxamide) -> 'appended' (/).
# * 'imine' is the aza-'-one' -> 'inline'; it shares the ketone
#     valence guard (see the suffix_core in ('one','imine') check below).
_RING_SUFFIX_STYLES = {
    'ol': 'inline', 'one': 'inline', 'amine': 'inline', 'thiol': 'inline',
    'imine': 'inline',
    'carboxylic acid': 'appended', 'carbaldehyde': 'appended',
    'carbonitrile': 'appended', 'carboxamide': 'appended',
    'sulfonamide': 'appended', 'carboximidamide': 'appended',
    # ester ring PIN is the functional-class TWO-WORD
    # `<R-yl> <ring>carboxylate`. The parent block is built with the 'appended'
    # carboxylate suffix on the acid core; the alcoholic `R-yl ` word is
    # prepended by name_general_ring (see _extract_ring_ester). Only the clean
    # acyclic mono-ester is built here; lactones / aryl / poly-esters fail closed.
    'carboxylate': 'appended',
}


def _detect_ring_lactone(mol, pg_matches, ring_set):
    """A LACTONE (cyclic ester) on THIS ring, or ``None``.

    RISK 5 Class 1. Returns ``(carbonyl_c, exo_o)`` -- the ring carbonyl carbon
    and its exocyclic double-bonded O -- when an ``ester`` match's carbonyl carbon
    AND its single-bonded (ester) O are BOTH in ``ring_set`` (the ester is
    ring-internal). The double-bonded O must be exocyclic. Fail-closed (``None``)
    for an acyclic/aryl ester (ester O off-ring), a thioester, or a malformed match
    -- those keep the existing ester/carboxylate handling. Mirrors the carbonyl-C /
    ester-O identification in ``_extract_ring_ester``, applied per match.
    """
    for match in pg_matches:
        carbonyl_c = dbl_o = single_o = None
        for i in match:
            a = mol.GetAtomWithIdx(i)
            if a.GetSymbol() != 'C':
                continue
            _d = _s = None
            for b in a.GetBonds():
                o = b.GetOtherAtom(a)
                if o.GetSymbol() != 'O':
                    continue
                if b.GetBondType() == Chem.BondType.DOUBLE:
                    _d = o.GetIdx()
                elif b.GetBondType() == Chem.BondType.SINGLE:
                    _s = o.GetIdx()
            if _d is not None and _s is not None:
                carbonyl_c, dbl_o, single_o = i, _d, _s
                break
        if carbonyl_c is None:
            continue
        # lactone <=> the carbonyl C and the ESTER (single-bond) O are both in-ring,
        # and the carbonyl (=O) O is exocyclic.
        if (carbonyl_c in ring_set and single_o in ring_set
                and dbl_o not in ring_set):
            return (carbonyl_c, dbl_o)
    return None


def _extract_ring_ester(mol, pg_matches, ring_set, allow_mancude):
    """: decompose a ring carboxylic-acid ESTER for the
    functional-class two-word PIN ``<R-yl> <ring>carboxylate``.

    Returns ``(r_word, r_frag_atoms, acid_core_atoms, ring_attach_atom)`` for
    the single clean RING-ACID mono-ester with an ACYCLIC alcohol, or ``None``
    (fail closed) for any of: more than one ester (polyester), a reverse/aryl
    ester (the ring is on the alcohol side, so the acid C is not bonded to the
    ring), a lactone / ring-bearing R, or an R the substituent namer declines.
    Never guesses the acid side.
    """
    from .substituent_enumerator import name_substituent

    seen: set = set()
    matches = []
    for m in pg_matches:
        k = tuple(sorted(m))
        if k in seen:
            continue
        seen.add(k)
        matches.append(set(m))
    if len(matches) != 1:
        return None  # mono-ester only; polyester fails closed (a phase+)
    match = matches[0]

    # Identify the acid core: a match C bearing one =O and one single-bond O.
    carbonyl_c = carbonyl_o = ester_o = None
    for i in match:
        a = mol.GetAtomWithIdx(i)
        if a.GetSymbol() != 'C':
            continue
        dbl_o = single_o = None
        for b in a.GetBonds():
            o = b.GetOtherAtom(a)
            if o.GetSymbol() != 'O':
                continue
            if b.GetBondType() == Chem.BondType.DOUBLE:
                dbl_o = o.GetIdx()
            elif b.GetBondType() == Chem.BondType.SINGLE:
                single_o = o.GetIdx()
        if dbl_o is not None and single_o is not None:
            carbonyl_c, carbonyl_o, ester_o = i, dbl_o, single_o
            break
    if carbonyl_c is None:
        return None

    # The acid carbon must attach to the ring (else the ring is the alcohol side
    # -> reverse/aryl ester, deferred). Exactly one ring neighbour.
    ring_nbrs = [n.GetIdx()
                 for n in mol.GetAtomWithIdx(carbonyl_c).GetNeighbors()
                 if n.GetIdx() in ring_set]
    if len(ring_nbrs) != 1:
        return None
    ring_attach = ring_nbrs[0]

    # R (alcoholic component): the ester-O neighbour that is NOT the acid C.
    r_starts = [n.GetIdx()
                for n in mol.GetAtomWithIdx(ester_o).GetNeighbors()
                if n.GetIdx() != carbonyl_c]
    if len(r_starts) != 1:
        return None
    r_start = r_starts[0]
    if mol.GetAtomWithIdx(r_start).IsInRing():
        return None  # lactone / aryl ester -> fail closed (acyclic R only)

    core = {carbonyl_c, carbonyl_o, ester_o}
    r_frag: set = set()
    stack = [r_start]
    while stack:
        x = stack.pop()
        if x in r_frag or x in core:
            continue
        r_frag.add(x)
        for n in mol.GetAtomWithIdx(x).GetNeighbors():
            if n.GetIdx() not in r_frag and n.GetIdx() not in core:
                stack.append(n.GetIdx())
    if not r_frag or (r_frag & ring_set):
        return None

    r_word = name_substituent(mol, r_frag, r_start, allow_mancude=allow_mancude)
    if is_refusal_sentinel(r_word):
        return None
    return r_word, r_frag, core, ring_attach


def _amide_n_substituents(mol, pg_matches, allow_mancude, parent_atoms=None):
    """The N-substituents of carboxamide / sulfonamide principal-group instances.

    The amide/sulfonamide nitrogen's non-H neighbours (other than the C=O / S
    anchor) are N-substituents, each named by ``name_substituent``. Returns
    ``(n_sub_atoms, name_counts, bindings)``: the union of the N-substituent
    fragment atoms, the count of each substituent name, and one ``prefix``
    binding per fragment. ``None`` (fail closed) if an N-substituent is
    unnameable -- never drop it (that would ship a different constitution).

    ``parent_atoms`` (the chain path passes the chain and suffix atoms) adds the
    scope checks of (the Blue Book, "... citing the
    substituents R' and R'' as prefixes preceded by the locant *N* when one amide
    group is present. In di- and polyamides ... *N* locants with superscripted
    arabic numbers ... are used"): a molecule with more than one amide group
    that carries an N-substituent needs the superscript locants, which are not
    built, so it fails closed; so does an amide nitrogen in a ring (the ring is
    then not an N-substituent) and any N-substituent fragment that reaches a
    parent atom or another N-substituent.
    """
    from .substituent_enumerator import name_substituent

    n_sub_atoms: set = set()
    name_counts: Dict[str, int] = {}
    bindings: List[TokenBinding] = []
    seen: set = set()
    amide_ns: set = set()
    for match in pg_matches:
        key = tuple(sorted(match))
        if key in seen:
            continue
        seen.add(key)
        match_set = set(match)
        n_idxs = [i for i in match_set
                  if mol.GetAtomWithIdx(i).GetSymbol() == 'N']
        if len(n_idxs) != 1:
            # >1 N (amidine / imide) -- N-substitution not handled here; the
            # bare-suffix path (no N-subs) still applies if there are none.
            continue
        n_idx = n_idxs[0]
        amide_ns.add(n_idx)
        # The FG anchor is the sulfonamide S or the carbonyl C (=O) bonded to N
        # -- NOT just any C neighbour (an N-alkyl carbon is also a C neighbour).
        anchor = None
        for nb in mol.GetAtomWithIdx(n_idx).GetNeighbors():
            if nb.GetIdx() not in match_set:
                continue
            if nb.GetSymbol() == 'S':
                anchor = nb.GetIdx()
                break
            if nb.GetSymbol() == 'C' and any(
                    b.GetBondType() == Chem.BondType.DOUBLE
                    and b.GetOtherAtom(nb).GetSymbol() == 'O'
                    for b in nb.GetBonds()):
                anchor = nb.GetIdx()
                break
        if anchor is None:
            return None  # can't locate the amide/sulfonamide anchor -> fail closed
        exclude = {n_idx, anchor}
        for nb in mol.GetAtomWithIdx(n_idx).GetNeighbors():
            j = nb.GetIdx()
            if j in exclude or nb.GetAtomicNum() <= 1:
                continue
            if parent_atoms is not None and (
                    j in parent_atoms or j in n_sub_atoms
                    or mol.GetAtomWithIdx(n_idx).IsInRing()):
                return None
            frag: set = set()
            stack = [j]
            while stack:
                x = stack.pop()
                if x in frag or x in exclude:
                    continue
                frag.add(x)
                for n2 in mol.GetAtomWithIdx(x).GetNeighbors():
                    if n2.GetIdx() not in frag and n2.GetIdx() not in exclude:
                        stack.append(n2.GetIdx())
            if parent_atoms is not None and (frag & (set(parent_atoms) | n_sub_atoms)):
                return None
            nm = name_substituent(mol, frag, j, allow_mancude=allow_mancude)
            if is_refusal_sentinel(nm):
                return None  # unnameable N-substituent -> fail closed
            n_sub_atoms |= frag
            name_counts[nm] = name_counts.get(nm, 0) + 1
            bindings.append(TokenBinding(tuple(sorted(frag)), nm, 'prefix'))
    if parent_atoms is not None and n_sub_atoms and len(amide_ns) > 1:
        return None  # N-substituted polyamide: superscript N locants not built
    return n_sub_atoms, name_counts, bindings


def _ring_amide_n_prefixes(mol, pg_matches, allow_mancude):
    """ (/): collect and format N-substituents on a
    ring carboxamide / sulfonamide.

    The N-substituents come from ``_amide_n_substituents``; each is cited with
    the italic ``N``/``N,N`` locant. Returns
    ``(n_sub_atoms, prefix_entries, bindings)`` where ``n_sub_atoms`` is the set
    of N-substituent fragment atoms to hold out of the ring-substituent set and
    the appended-suffix atoms, and ``prefix_entries`` is a list of
    ``(alpha_key, formatted_token)`` merged into the ring-substituent ordering by
    the caller. Returns ``None`` (fail closed) if any N-substituent is
    unnameable -- never drop it (that would ship a different constitution).
    """
    from .naming_utils import (
        SIMPLE_MULTIPLIERS,
        _wrap_n_substituent,
        is_complex_substituent,
    )

    found = _amide_n_substituents(mol, pg_matches, allow_mancude)
    if found is None:
        return None
    n_sub_atoms, name_counts, bindings = found

    entries: List = []
    for nm, cnt in name_counts.items():
        if is_complex_substituent(nm):
            disp = _wrap_n_substituent(nm) if '(' in nm else f"({nm})"
        else:
            disp = _wrap_n_substituent(nm)
        if cnt == 1:
            token = f"N-{disp}"
        else:
            mult = SIMPLE_MULTIPLIERS.get(cnt)
            if mult is None:
                return None
            # (the Blue Book, "to separate italic letters from
            # Roman letters", example 'di-*tert*-butyl'): the multiplier keeps
            # a hyphen before a bare italicized prefix -- 'N,N-di-tert-butyl', not
            # 'N,N-ditert-butyl' -- and none before an enclosed one (
            #). The shared primitive decides it.
            from .naming_utils import multiplier_needs_hyphen
            if multiplier_needs_hyphen(disp):
                mult += "-"
            token = f"{','.join(['N'] * cnt)}-{mult}{disp}"
        entries.append((_citation_key(nm), token))
    return n_sub_atoms, entries, bindings


def name_general_ring(
    mol, features, allow_aromatic_general: bool = False,
    allow_charged: bool = False,
) -> Optional[GeneralEngineResult]:
    """: universal von-Baeyer ring-parent path (opt-in engine only).

    : ``allow_aromatic_general`` is threaded to
    ``analyze_cage_universal(..., allow_mancude=...)`` (plumbing only; the
    mancude refusal there still fires unconditionally until P2).

    : ``allow_charged`` (only under ``complete``) lifts the net-charge
    refusal and emits a charge suffix on a von-Baeyer cage skeletal atom
    (``...pentaen-4-ium``); fail-closed otherwise.
    """
    from ..rules.ring_selection import select_principal_ring_system
    from ..rules.vonbaeyer_universal import analyze_cage_universal

    reason = _common_refusal(mol, allow_charged=allow_charged)
    if reason:
        return _refuse(reason)
    ring_atoms = {a.GetIdx() for a in atoms_of(mol) if a.IsInRing()}
    if not ring_atoms:
        return _refuse("acyclic (chain path owns it)")
    if getattr(features, 'chain_is_parent', False):
        return _refuse("chain parent (chain path owns it)")

    ring_systems = list(getattr(features, 'ring_systems', None) or [])
    if ring_systems:
        # vB-engine Piece 1: under best-effort, honour the
        # principal-group-bearing ring system in selection so the true parent is
        # not orphaned into an unnameable substituent. Passed ONLY when
        # allow_aromatic_general (best-effort) -> PIN gets no hint -> byte-identical.
        pg_hint = (list(getattr(features, 'principal_group_atoms', None) or [])
                   if allow_aromatic_general else None)
        senior = select_principal_ring_system(
            mol, ring_systems, principal_group_atoms=pg_hint)
        cage_seed = set(senior) if senior else None
    else:
        cage_seed = None

    # Roadmap N5b: a fusable ring system takes its fusion name before the von
    # Baeyer polyene (the Blue Book).
    if allow_aromatic_general and cage_seed:
        try:
            fused = _emit_fused_ring(mol, features, cage_seed, allow_aromatic_general,
                                     allow_charged=allow_charged)
        except Exception as e:  # noqa: BLE001 - the von Baeyer route stays the answer
            logger.info("fused ring tail raised %s; von Baeyer route", type(e).__name__)
            fused = None
        if fused is not None:
            return fused

    cage = analyze_cage_universal(
        mol, cage_atoms=cage_seed, allow_mancude=allow_aromatic_general)
    if cage is None:
        return _refuse("cage unanalyzable (monocycle/spiro/caps/kekulize)")

    return _emit_ring_from_analysis(
        mol, features, cage, allow_aromatic_general, allow_charged)


def _emit_ring_from_analysis(
    mol, features, cage, allow_aromatic_general: bool, allow_charged: bool,
) -> Optional[GeneralEngineResult]:
    """: shared ring-emission tail — ring suffix + substituent
    recursion + charge suffix + parent-scope stereo — for a
    ``UniversalCage`` OR ``SpiroSystem`` analysis -- two forms of the ONE field
    contract declared in ``rules/vonbaeyer_universal.RingAnalysis`` (they inherit
    it and add nothing, so a field added there reaches both by construction).

    Extracted verbatim from ``name_general_ring`` so the spiro parent producer
    (``name_general_spiro``) reuses the whole tail — ``_RING_SUFFIX_STYLES``,
    the ester functional-class two-word, amide/sulfonamide N-substituents, the
    enone valence guard, substituent recursion, charge and stereo — with zero
    duplication. Keys only on ``cage.{cage_atoms,atom_to_locant,unsaturation,
    total_atoms,hetero_prefix,descriptor}`` so it is analysis-form-agnostic."""
    from ..rules.polycyclic import _build_parent_with_unsaturation
    from ..rules.seniority import get_suffix
    from .substituent_enumerator import discover_substituents, name_substituent

    cage_set = set(cage.cage_atoms)
    atom_to_locant = dict(cage.atom_to_locant)

    # PIN-quality fusion upgrade over the VB polyene for a BARE
    # mancude FUSED parent (no suffix, no substituents). Fail-closed to the VB
    # polyene: name_fusion_parent only returns a fusion word that is a vetted
    # catalog exact-match (Java-free) or AFFIRMATIVE-RT-verified (rejects the
    # orientation slips + any stereo the bare word cannot express -> 0-wrong in
    # every environment). Skipped for spiro (not a fusion system).
    if (allow_aromatic_general and getattr(cage, 'is_mancude', False)
            and getattr(features, 'principal_group', None) is None
            and not str(cage.descriptor).startswith(
                ('spiro', 'dispiro', 'trispiro', 'tetraspiro', 'pentaspiro'))):
        from ..rules.ring_replacement import vb_lambda_for_atom
        from ..rules.stereochemistry import general_engine_stereo_complete
        from .general_fusion import name_fusion_parent
        # the bare fusion word (catalog match) carries NO lambda descriptor,
        # so it CANNOT express a non-standard-valence ring atom -- e.g. the λ4
        # sulfur of c1ccc2c(c1)O[SH2]O2, for which the catalog returns
        # '[1,3,2]benzodioxathiole' (the DIVALENT-S ring = a different molecule,
        # -suppressed -> abstain, LOSING the valid von-Baeyer name
        # '7,9-dioxa-8lambda4-thiabicyclo[4.3.0]nona-1,3,5-triene'). Mirrors the
        # stereo carve-out below: fall through to the VB polyene tail (which emits
        # the lambda descriptor and round-trips) when ANY cage atom needs a λ.
        _has_lambda = any(vb_lambda_for_atom(mol, i) is not None
                          for i in cage.cage_atoms)
        _fusion_word = None if _has_lambda else name_fusion_parent(
            mol, cage.cage_atoms)
        # Phase S Task 2: the bare fusion word carries NO stereo block, so
        # take this early-return ONLY when the parent has no defined stereo
        # element (all-or-nothing). If a mancude fused parent DID carry a
        # ring stereocentre / ring-bond E/Z, fall through to the VB polyene tail
        # (line ~893) whose _stereo_prefix expresses it — never ship a stereo-
        # dropping fusion word past the stereo-blind. For the common
        # achiral aromatic parent (the P5 win) this is byte-identical (nd == 0).
        if _fusion_word and general_engine_stereo_complete(mol, _fusion_word):
            return GeneralEngineResult(
                name=_fusion_word,
                bindings=(TokenBinding(tuple(cage.cage_atoms),
                                       _fusion_word, 'parent'),))

    # --- suffix (ring forms; every PG instance must touch the cage) ---
    pg = getattr(features, 'principal_group', None)
    if pg and allow_charged and _ionic_centre_atoms(mol, cage_set):
        pg = None   # an ion ranks above the groups, cited as prefixes (keeps an anionic one a suffix: not built)
    pg_matches = list(getattr(features, 'principal_group_atoms', None) or [])
    suffix_core = None
    suffix_atoms: set = set()
    pg_locants: List[int] = []
    ester_r_word = None          # alcoholic `R-yl ` word (functional class)
    ester_r_frag: set = set()    # R-alkyl atoms held out of discovery
    n_sub_atoms: set = set()     # amide/sulfonamide N-substituent atoms
    n_sub_entries: List = []     # (alpha_key, 'N-…' token)
    n_sub_bindings: List[TokenBinding] = []
    if pg:
        suffix_core = get_suffix(pg, is_ring=True)
        # composition lever: carbamic acid on a RING nitrogen is the ring
        # '-carboxylic acid' suffix at the N locant (see the monocycle path). The
        # N stays in the cage; the C(=O)OH is the appended suffix. Remap when the
        # carbamic N is a cage atom. Best-effort only -> PIN byte-identical.
        if suffix_core == 'carbamic acid' and any(
                mol.GetAtomWithIdx(i).GetAtomicNum() == 7 and i in cage_set
                for match in pg_matches for i in match):
            suffix_core = 'carboxylic acid'
        if suffix_core not in _RING_SUFFIX_STYLES:
            return _refuse(f"unsupported ring suffix for pg={pg!r}")
        if suffix_core == 'carboxylate':
            # ring ester -> functional-class two-word.
            # The acid core (C=O, ester O) becomes the appended 'carboxylate'
            # suffix on the ring; the alcoholic R is prepended as a word.
            er = _extract_ring_ester(
                mol, pg_matches, cage_set, allow_aromatic_general)
            if er is None:
                return _refuse("ester not a clean acyclic ring-acid mono-ester")
            ester_r_word, ester_r_frag, _acid_core, _ring_attach = er
            suffix_atoms.update(_acid_core)
            pg_locants.append(atom_to_locant[_ring_attach])
        else:
            seen = set()
            for match in pg_matches:
                key = tuple(sorted(match))
                if key in seen:
                    continue
                seen.add(key)
                on_cage = [i for i in match if i in cage_set]
                if suffix_core in _INLINE_SUFFIX_CORES:
                    # -- see _inline_suffix_locant.
                    loc = _inline_suffix_locant(pg, match, cage_set,
                                                atom_to_locant)
                    if loc is None:
                        return _refuse(
                            "inline suffix characteristic atom off cage")
                elif on_cage:
                    loc = min(atom_to_locant[i] for i in on_cage)
                else:
                    # appended suffix (e.g. -carboxylic acid): match sits fully
                    # off-cage; locant = the cage neighbor of any match atom.
                    nbrs = [n.GetIdx()
                            for i in match
                            for n in mol.GetAtomWithIdx(i).GetNeighbors()
                            if n.GetIdx() in cage_set]
                    if not nbrs:
                        # tail #22: this PG instance sits >=2 bonds off the
                        # cage (a SECOND carboxylic acid borne on an off-ring
                        # methine). It is NOT a ring suffix -- leave its atoms
                        # for discover_substituents to fold into a compound ring
                        # substituent (ring is parent; the off-ring acid
                        # becomes a `[...(carboxy)...]` prefix). Only ONE PG
                        # instance need touch the cage for the ring to bear the
                        # suffix (guarded post-loop). Previously refused whole.
                        continue
                    loc = min(atom_to_locant[n] for n in nbrs)
                pg_locants.append(loc)
                suffix_atoms.update(i for i in match
                                    if i not in cage_set
                                    and mol.GetAtomWithIdx(i).GetAtomicNum() > 1)

        # tail #22: the appended-suffix loop may have folded every off-cage
        # PG instance into substituents. At least ONE must remain a ring suffix
        # -- otherwise the ring cannot carry this principal group; fail closed.
        if pg and not pg_locants:
            return _refuse("no principal group instance attached to cage")

        # N-substituents on a ring carboxamide / sulfonamide. Held out
        # of both the appended-suffix atoms and the ring-substituent set, cited
        # with the italic N-locant. Fail closed if any is unnameable (never drop
        # an N-substituent -> that would ship a different constitution).
        if suffix_core in ('carboxamide', 'sulfonamide'):
            n_res = _ring_amide_n_prefixes(
                mol, pg_matches, allow_aromatic_general)
            if n_res is None:
                return _refuse("ring amide/sulfonamide N-substituent unnameable")
            n_sub_atoms, n_sub_entries, n_sub_bindings = n_res
            suffix_atoms -= n_sub_atoms

    # -A defense-in-depth: a ring '-one'/'-imine' locant must never
    # coincide with a ring double-bond locant -- that carbon would be both =ring
    # and =O/=N (the 5-bond-carbon class). lifted the aromatic-cage refusal
    # in analyze_cage_universal behind ``allow_mancude`` (--emit-tier complete),
    # so mancude cages reach this guard too; the guard keys on
    # ``double_bond_pairs`` (populated for both the kekulized mancude polyene and
    # the isolated ene). reproduce-first finding: RELAXING this guard to a
    # true-valence test does NOT unlock RT-valid fused enones (anthrone /
    # inden-1-one / fused dienones emit von-Baeyer names that do NOT round-trip --
    # the real blocker is the cage kekulization/numbering, a deeper Phase-4 fix),
    # and would add a jar-absent best-effort wrongness risk, so the guard is kept
    # conservative. EXTENDS it to '-imine' (the new inline aza-'-one'
    # suffix shares the same valence constraint). Fail-closed.
    if suffix_core in ('one', 'imine'):
        # both endpoints of every ring double bond are termini a =O/=N cannot share
        _ene_termini = {loc for pair in cage.unsaturation.get('double_bond_pairs', ())
                        for loc in pair}
        if _ene_termini & set(pg_locants):
            return _refuse("ring ketone/imine locant coincides with ring double "
                           "bond (valence)")

    # (the Blue Book, sentence) is the governing case for
    # the R7 shape -- a skeletal ring cation plus a characteristic-group-derived
    # anionic suffix. supplies the construction: a zwitterion
    # whose ionic centres lie in THIS parent is "not considered as a neutral
    # compound" -> cumulative ionic suffixes (cationic before anionic
    #). Planned BEFORE discovery because the anionic oxygen of an -olate
    # must be HELD OUT of the substituent partition -- otherwise it is also
    # spelled as a neutral 'oxo'/'hydroxy' prefix and the atom is counted twice.
    # Declined when an FG suffix is already present: the cumulative FG+charge
    # construction is out of scope (same rule as _append_charge_suffix).
    zwit_plan = (_zwitterion_suffix_plan(mol, atom_to_locant)
                 if (allow_charged and not suffix_core) else None)
    zwit_held: set = set(zwit_plan[0]) if zwit_plan else set()

    # --- substituent prefixes (generic ordered-atom discovery + recursion) ---
    ordered_cage = sorted(cage_set, key=lambda i: atom_to_locant[i])
    try:
        subs = discover_substituents(
            mol, cage_set | suffix_atoms | ester_r_frag | n_sub_atoms | zwit_held,
            parent_type='chain',
            principal_chain=ordered_cage, atom_to_locant=atom_to_locant,
            general_fallback=True)
    except AssertionError as e:
        return _refuse(f"partition incomplete: {e}")
    if subs is None:
        # Composer1 Task 5: unassigned atom off a suffix/FG atom -> fail
        # closed (never drop it).
        return _refuse("partition incomplete: unassigned atoms off suffix/FG")

    groups: Dict[str, List[int]] = {}
    frag_bindings: List[TokenBinding] = []
    for sub in subs:
        frag = set(sub.frag_atoms)
        attach_nbrs = [n.GetIdx() for n in
                       mol.GetAtomWithIdx(sub.attach_mol_idx).GetNeighbors()
                       if n.GetIdx() in frag]
        if not attach_nbrs:
            return _refuse("substituent without cage attachment")
        # under the complete/best-effort tier (allow_aromatic_general),
        # a multi-ring cage substituent is named via the universal von-Baeyer
        # engine (parent<->substituent symmetry). PIN default (flag off) is
        # byte-identical — name_substituent's allow_mancude defaults False.
        prefix = name_substituent(mol, frag, attach_nbrs[0],
                                  allow_mancude=allow_aromatic_general)
        if is_refusal_sentinel(prefix):
            return _refuse("branch unnameable (tier-5 fallback)")
        groups.setdefault(prefix, []).append(sub.locant)
        frag_bindings.append(TokenBinding(tuple(sorted(frag)), prefix,
                                          'prefix'))

    # Ring substituents and N-substituents are detachable prefixes cited in one
    # alphanumeric order; N-substituent tokens carry the italic N
    # locant instead of a numeral but sort by the same substituent-name key.
    prefix_entries: List = list(n_sub_entries)
    for prefix in groups:
        locs = sorted(groups[prefix])
        text = _mult_prefix(len(locs), prefix)
        if text is None:
            return _refuse("multiplicity beyond table")
        prefix_entries.append(
            (_citation_key(prefix), render_locants(locs) + '-' + text))
    prefix_entries.sort(key=lambda t: t[0])
    prefix_parts = [tok for _, tok in prefix_entries]

    # --- parent block: hetero-prefix + descriptor + parent(+ene)(+suffix) ---
    fg_suffix = None
    bindings = frag_bindings + n_sub_bindings
    if suffix_core:
        fg_suffix = {'suffix': suffix_core, 'locants': sorted(pg_locants),
                     'type': _RING_SUFFIX_STYLES[suffix_core]}
        if suffix_atoms:
            bindings.append(TokenBinding(tuple(sorted(suffix_atoms)),
                                         suffix_core, 'suffix'))
    parent_block = _build_parent_with_unsaturation(
        cage.total_atoms, cage.unsaturation, fg_suffix=fg_suffix)

    # Hyphen glue (mirrors polycyclic.py:2830): a substituent prefix keeps its
    # joining '-' only before a locant-initial hetero prefix.
    core = cage.hetero_prefix + cage.descriptor + parent_block
    if prefix_parts:
        joined = '-'.join(prefix_parts)
        head = cage.hetero_prefix or cage.descriptor
        name = joined + ('-' if head[:1].isdigit() else '') + core
    else:
        name = core

    # cumulative ionic suffixes for a net-neutral zwitterion, then the
    # net-charge suffix, then the fail-closed backstop. A molecule with a
    # genuine ionic centre must NEVER receive a neutral name -- that is a
    # different (uncharged) species, not an approximation.
    if zwit_plan is not None:
        name = _elide_before_ionic_suffix(name, zwit_plan[1])
        if zwit_held:
            bindings.append(TokenBinding(tuple(sorted(zwit_held)),
                                         zwit_plan[1].lstrip('-'), 'suffix'))
    else:
        tail = _charge_tail(name, mol, atom_to_locant, frag_bindings, bool(suffix_core), allow_charged, 'cage')
        if tail is None:
            return None
        name = tail[0]
        bindings.extend(tail[1])

    # / ST.1: parent-scope stereo from structure (VB locants),
    # routed through the RT-gated reanchor at TOP LEVEL so an OPSIN-unverifiable
    # layer degrades to the flat constitution instead of forcing an abstain.
    #
    # the functional-class ester two-word PIN prepends the
    # alcoholic component as a separate word -> `ethyl <ring>carboxylate`. The
    # stereodescriptor belongs on the ACID ring component (`ethyl (1R)-...
    # carboxylate`), so for the ester form inject it directly on the ring word
    # BEFORE the alcoholic word is prepended (the reanchor front-prepends to the
    # whole two-word string, which would misplace it as `(1R)-ethyl ...` and fail
    # RT, stripping a currently-correct descriptor). The non-ester ring form runs
    # the reanchor on its final constitution.
    if ester_r_word is not None:
        name = _stereo_prefix(mol, atom_to_locant) + name
        name = ester_r_word + ' ' + name
        bindings.append(TokenBinding(tuple(sorted(ester_r_frag)),
                                     ester_r_word, 'prefix'))
    else:
        name = _apply_parent_stereo(name, mol, atom_to_locant)

    bindings.extend(_ring_parent_bindings(cage, name, parent_block))
    return GeneralEngineResult(name=name, bindings=tuple(bindings),
                               stereo_atom_to_locant=dict(atom_to_locant))


def _emit_fused_ring(mol, features, ring_atoms, allow_aromatic_general: bool,
                     suppress_principal_group: bool = False, allow_charged: bool = False
                     ) -> Optional[GeneralEngineResult]:
    """Roadmap N5b: the ring-parent tail for a fusable ring system spelled by its
    fusion name (``rules.fused_forms.fused_system_form``) instead of the von Baeyer
    polyene, or ``None`` (the caller keeps its von Baeyer route).

    (the Blue Book): "Fusion nomenclature gives preferred IUPAC names
    only to compounds having at least two rings of at least five or more members";
    : the partly and fully saturated systems take 'hydro' prefixes;
    : every group not expressed as a suffix is a prefix, so a ring
    C=O is 'oxo' on a saturated position of the parent ('1-oxo-1,2-dihydrophthalazine').

    Scope: a parent with no principal-group suffix -- the molecule has none, or the
    caller (the assembly tier, ``suppress_principal_group``) cites every group as a
    prefix; a neutral molecule (a charge suffix on a fused parent is the ring-ion
    producers'), or under ``allow_charged`` one whose only charge is a ring iodanuide or
    iodonium of the parent (``halogen_ring_ions``: the fusion name of its lambda hydride and
    the ending 'ide' or 'ylium', '1lambda3-benziodol-1-ylium (PIN)'); every
    substituted ring atom takes a numbered locant. Substituents, their order and marks, and the parent-scope stereo come from the same
    helpers as ``_emit_ring_from_analysis``.

    The one suffix the assembly tier does cite: the ring C=O groups of the fusion parent
    when no group senior to ketones is present (``_ketone_class_ring_suffix_atoms``).
    (the Blue Book) names a ketone of a mancude parent by 'added indicated
    hydrogen' ('naphthalen-1(2H)-one (PIN)'; 'quinolin-2(1H)-one (PIN)'), and
    (PSEUDOKETONES) counts the ring lactams, the lactones and the hidden amides
    in that class: '1-oxo-1,2-dihydrophthalazine' is the parent with its group demoted to a
    prefix, which allows only where a senior group is present or the C=O
    cannot be the suffix. The hidden amide is then the acyl prefix of the ring that holds its
    nitrogen ('azetidine-1-carbonyl'). The form is built by ``fused_forms.fused_system_ketone_form``;
    a ring it does not read keeps the prefix spelling."""
    from ..rules.fused_forms import fused_system_form, locant_key
    from .substituent_enumerator import discover_substituents, name_substituent

    ring_set = set(ring_atoms)
    plan = None     # a simple suffix group on the ring ('naphthalene-2-carboxylic acid', ``fused_ring_suffix``)
    if getattr(features, 'principal_group', None) and not suppress_principal_group:
        from .fused_ring_suffix import fused_suffix_plan
        plan = fused_suffix_plan(mol, features, ring_set) if allow_aromatic_general else None
        if plan is None:
            return _refuse("fused parent with a suffix (the fusion producers' scope)")
    from .halogen_ring_ions import fused_ring_ion_view, fused_ring_ion_parent
    ion_view = fused_ring_ion_view(mol, ring_set) if allow_charged else None
    if plan and ion_view is not None:
        return _refuse("fused ring ion with a suffix: the cation ranks first (P-41 :18158)")
    if ion_view is None and (Chem.GetFormalCharge(mol) != 0 or _has_ionic_centres(mol)):
        return _refuse("fused parent with a charge")
    carriers = [a for a in sorted(ring_set)
                for nb in mol.GetAtomWithIdx(a).GetNeighbors()
                if nb.GetIdx() not in ring_set and nb.GetAtomicNum() > 1 and not (plan and nb.GetIdx() in plan[2])]
    suffix_atoms = (_ketone_class_ring_suffix_atoms(mol, features, ring_set)
                    if suppress_principal_group and getattr(features, 'principal_group', None)
                    else None)
    ketone_form = None
    if suffix_atoms:
        from ..rules.fused_forms import fused_system_ketone_form
        ketone_form = fused_system_ketone_form(
            mol, sorted(ring_set), suffix_atoms,
            [a for a in carriers if a not in suffix_atoms], printed_parents=True)
    form = None
    if ketone_form is None:
        form = fused_system_form(ion_view or mol, sorted(ring_set), None, carriers,
                                 suffix_atoms=plan[1] if plan else (), printed_parents=True)
        if form is None:
            return None
    a2l = dict((ketone_form or form).numbering)
    ordered = sorted(ring_set, key=lambda i: locant_key(a2l[i]))
    try:
        subs = discover_substituents(
            mol, ring_set, parent_type='ring', oriented_ring=ordered,
            ring_atom_to_locant=a2l, general_fallback=True)
    except AssertionError as e:
        return _refuse(f"partition incomplete: {e}")
    if subs is None:
        return _refuse("partition incomplete: unassigned atoms")
    groups: Dict[str, List] = {}
    bindings: List[TokenBinding] = []
    suffix_o: set = set()
    for sub in subs:
        frag = set(sub.frag_atoms)
        if plan and frag <= plan[2]:
            continue        # the suffix group, cited after the parent below
        if (ketone_form is not None and sub.attach_mol_idx in suffix_atoms
                and len(frag) == 1
                and mol.GetAtomWithIdx(next(iter(frag))).GetAtomicNum() == 8):
            suffix_o.update(frag)   # the =O of a ring '-one' is the suffix, not an 'oxo' prefix
            continue
        attach_nbrs = [n.GetIdx() for n in
                       mol.GetAtomWithIdx(sub.attach_mol_idx).GetNeighbors()
                       if n.GetIdx() in frag]
        if not attach_nbrs:
            return _refuse("substituent without ring attachment")
        prefix = name_substituent(mol, frag, attach_nbrs[0],
                                  allow_mancude=allow_aromatic_general)
        if is_refusal_sentinel(prefix):
            return _refuse("branch unnameable (tier-5 fallback)")
        groups.setdefault(prefix, []).append(sub.locant)
        bindings.append(TokenBinding(tuple(sorted(frag)), prefix, 'prefix'))
    if ketone_form is not None and len(suffix_o) != len(suffix_atoms):
        return _refuse("ring '-one' atoms do not match the substituent partition")
    entries = []
    for prefix, locs in groups.items():
        locs = sorted(locs, key=locant_key)
        text = _mult_prefix(len(locs), prefix)
        if text is None:
            return _refuse("multiplicity beyond table")
        entries.append((_citation_key(prefix), render_locants(locs) + '-' + text))
    entries.sort(key=lambda t: t[0])
    joined = '-'.join(tok for _k, tok in entries)
    if ketone_form is not None:
        parent = ketone_form.join()
        bindings.append(TokenBinding(tuple(sorted(ring_set)), ketone_form.parent_token(),
                                     'parent'))
        bindings.append(TokenBinding(tuple(sorted(suffix_o)), 'one', 'suffix'))
    else:
        parent = form.parent
        bindings.append(TokenBinding(tuple(sorted(ring_set)), parent, 'parent'))
        if plan:
            sfx = _ring_suffix_text(plan[0], [a2l[a] for a in plan[1]])
            if sfx is None:
                return _refuse("fused suffix multiplicity")
            first_alpha = next((c for c in sfx if c.isalpha()), '')
            parent = (parent[:-1] if parent.endswith('e') and first_alpha in 'aeiouy' else parent) + sfx
            bindings.append(TokenBinding(tuple(sorted(plan[2])), plan[0], 'suffix'))
    if ion_view is not None:
        ionic = fused_ring_ion_parent(parent, mol, ring_set, a2l, _append_charge_suffix)
        if ionic is None:
            return _refuse("ring halogen ion of a fused parent: charge not expressible")
        parent, charge_atom_ids = ionic
        bindings[-1] = TokenBinding(tuple(sorted(ring_set)), parent, 'parent')
        bindings.append(TokenBinding((), '', 'charge', charge_atom_ids=charge_atom_ids))
    name = (joined + ('-' if parent[:1].isdigit() else '') + parent) if joined else parent
    name = _apply_parent_stereo(name, mol, a2l)
    if plan and not _same_skeleton(name, mol):
        return None     # the parent resolver can drop an inner ring bond ('azulene' for 4-5-5): keep the von Baeyer route
    return GeneralEngineResult(name=name, bindings=tuple(bindings),
                               stereo_atom_to_locant=dict(a2l))


def _same_skeleton(name: str, mol) -> bool:
    """True when ``name`` reads back (OPSIN) to the constitution of ``mol`` (the first block of the InChIKey)."""
    try:
        from ..validation.opsin_roundtrip import opsin_parse
        osmi = opsin_parse(name)
        om = Chem.MolFromSmiles(osmi) if osmi else None
        return om is not None and Chem.MolToInchiKey(om)[:14] == Chem.MolToInchiKey(mol)[:14]
    except Exception:  # noqa: BLE001 - a name that cannot be read back is not used
        return False


#: Perceived classes that are NOT entries of ``SENIORITY_ORDER`` (the perception reads them as a
#: whole: an acyclic urea, carbamate, carbamimidate, guanidine or cyanamide; a ring urea is read as
#: ring C=O) and still rank above ketones. 'Seniority order of urea among amides'
#: (the Blue Book), sentence: "Amides are ranked in the same way as the corresponding
#: acids " -- class 11 of Table 4.1, the chalcogen analogue (thiourea) with it;
#: puts guanidine under 'item 11 in '; names
#: cyanamide the amide of cyanic acid; a carbamate and a carbamimidate are esters (class 9)
#: of carbamic and carbamimidic acid.
_UNRANKED_SENIOR_TO_KETONES = frozenset({
    'urea', 'thiourea', 'carbamate', 'carbamimidate', 'guanidine', 'cyanamide'})


def _ketone_class_ring_suffix_atoms(mol, features, ring_set) -> Optional[frozenset]:
    """The ring carbons of ``ring_set`` whose C=O is cited as the '-one' suffix of the ring
    parent, or None when the molecule has a group the suffix may not outrank.

    Ketones, pseudoketones and heterones are one class (the Blue Book), below
    the acids, the acid derivatives, the amides, the imides and the nitriles and above the
    alcohols and amines ('SENIORITY ORDER FOR CLASSES', classes 16 and 17). A
    group of the perceived classes that ranks above ketones keeps the C=O a prefix, except a
    hidden amide -- an acyl group on a ring nitrogen -- which names as a
    pseudoketone ('Acyclic pseudoketones, including those in which the carbonyl group is linked
    to a heteroatom of a heterocycle (hidden amides, for instance), are named substitutively
    by using the suffix 'one''). The perceived classes outside ``SENIORITY_ORDER`` that rank
    above ketones (``_UNRANKED_SENIOR_TO_KETONES``) keep it a prefix as well."""
    groups = getattr(features, 'functional_groups', None) or {}
    from ..rules.pseudoketones import _AMIDE_FGS, is_hidden_amide
    from ..rules.seniority import SENIORITY_ORDER
    ketone_rank = SENIORITY_ORDER.index('ketone')
    for name, matches in groups.items():
        if matches and name in _UNRANKED_SENIOR_TO_KETONES:
            return None
        if not matches or name not in SENIORITY_ORDER:
            continue
        if SENIORITY_ORDER.index(name) >= ketone_rank:
            continue
        for match in matches:
            if name in _AMIDE_FGS and is_hidden_amide(mol, match) is not None:
                continue
            return None
    atoms = set()
    for match in groups.get('ketone', ()):
        c = match[1]
        atom = mol.GetAtomWithIdx(c)
        if c not in ring_set or atom.GetAtomicNum() != 6:
            continue
        if any(nb.GetAtomicNum() == 8 and nb.GetIdx() not in ring_set and nb.GetDegree() == 1
               and mol.GetBondBetweenAtoms(c, nb.GetIdx()).GetBondTypeAsDouble() == 2.0
               for nb in atom.GetNeighbors()):
            atoms.add(c)
    return frozenset(atoms) or None


def _ring_parent_bindings(cage, name: str, parent_block: str
                          ) -> List[TokenBinding]:
    """ a phase T5: bind the ring parent as the tokens that SPELL it.

    The spelled parent word is ``hetero_prefix + descriptor + stem +
    (ene/yne block) (+ suffix)``. This used to be a single binding whose token
    was ``cage.descriptor`` ALONE -- ``'bicyclo[2.2.1]'`` -- claiming every cage
    atom. Two things were wrong with that, and both showed up in audit mode:

    * the token carried no stem, so the arity oracle could not decide what it
      spells (``ARITY_UNVERIFIED``, and with no other token on the molecule,
      ``PROOF_UNSUBSTANTIATED``: nothing about the name was corroborated); and
    * the replacement morphemes were bound to nothing, so P5 reported the
      leftover ``'xa'`` of ``7-oxa`` as name text no binding accounts for.

    Who claims the heteroatom is decided by the oracle, not by preference.
    ``token_arity('bicyclo[2.2.1]hept')`` is confidently **7** -- the descriptor
    arithmetic and the stem independently agree on 7 SKELETAL POSITIONS, and a
    replacement prefix does not change that count. The oracle's verdict on the
    morpheme itself is the other half: ``'oxa'`` "qualifies no skeleton, so its
    ZERO atoms replace nothing". A replacement prefix says which ELEMENT sits at
    a position the stem has already counted; it contributes no atom of its own.

    So the parent keeps the WHOLE cage (anything less is an ``ARITY_MISMATCH``
    error against a correct name -- the exact false alarm this task exists to
    remove) and each replacement morpheme binds ZERO atoms. That satisfies
    EXCLUSIVE CLAIM trivially, and agrees: the prefix replaces, the stem
    counts.

    One binding per HETEROATOM, not per distinct morpheme. ``'7,8-diaza…'``
    writes ``aza`` once and expresses the count with the multiplier ``di``, but
    P4 counts a multiplied morpheme as spelled once PER multiplicand, so it
    reads that name as spelling ``aza`` twice. Collapsing the two nitrogens into
    a single ``'aza'`` binding therefore trades the old over-claim for the
    mirror-image ``MULTIPLICITY_MISMATCH`` ("spelled 2 times but 1 binding
    claims it") -- measured, not predicted.

    The unsaturation block is deliberately left out of every token here: it
    spells BONDS, not atoms, so it binds nothing and the parent token stops at
    the stem rather than swallowing it.
    """
    cage_atoms = tuple(cage.cage_atoms)
    descriptor = str(cage.descriptor)
    single = [TokenBinding(cage_atoms, descriptor, 'parent')]

    from ..data.chain_names import get_chain_prefix
    try:
        stem = get_chain_prefix(cage.total_atoms)
    except ValueError:
        return single
    parent_token = descriptor + stem
    # Only claim a token the FINAL name really spells: P4 anchors tokens to
    # spans, so an unlocatable token would be a fresh TOKEN_ABSENT. The
    # ``parent_block`` check keeps this honest about the stem specifically
    # (spiro/other analysis shapes may not open with this stem at all).
    if not parent_block.startswith(stem) or parent_token not in name:
        return single

    bindings = [TokenBinding(cage_atoms, parent_token, 'parent')]
    hetero_per_atom = tuple(getattr(cage, 'hetero_per_atom', ()) or ())
    if cage.hetero_prefix and not hetero_per_atom:
        # Defence-in-depth, not a hard access: ``RingAnalysis`` makes this
        # unreachable for the two forms that exist today (both inherit the
        # field, neither can omit it), so this is deliberately a warning, not
        # a raise -- a future third analysis form that inherits the field but
        # never populates it degrades to the pre-af0d7262 audit finding
        # (UNBOUND_MORPHEME) rather than a wrong name, and a crash on a naming
        # path is worse than a silent audit gap. This turns that gap noisy.
        logger.warning(
            "_ring_parent_bindings: hetero_prefix=%r but hetero_per_atom is "
            "empty on %s; no replacement binding will be emitted for this "
            "morpheme (falls back to the P5 UNBOUND_MORPHEME audit finding)",
            cage.hetero_prefix, type(cage).__name__)
    for _atom_idx, morpheme in hetero_per_atom:
        if morpheme not in name:
            continue
        bindings.append(TokenBinding((), morpheme, 'replacement'))
    return bindings


def _ring_suffix_text(core: str, locants: List[int]) -> Optional[str]:
    """Ring suffix WITHOUT the parent-elision decision: '-3-ol', '-2,5-diol',
    '-2-carboxylic acid', '-1,3-dicarboxylic acid'. None on unsupported
    multiplicity. The parent-'e' elision is applied by the caller from the
    first alphabetic char of this string (mirrors chain ``_assemble``)."""
    n = len(locants)
    if n == 0:
        return None
    mult = '' if n == 1 else _MULT_SIMPLE.get(n)
    if n > 1 and mult is None:
        return None
    return '-' + render_locants(sorted(locants)) + '-' + _multiplied_core(mult, core)


def _bond_ring_locant(la: int, lb: int, n: int) -> int:
    """Ring-bond locant for a bond between ring positions ``la`` and ``lb``
    (1..n): the lower endpoint, except the wraparound bond {n, 1} which is
    cited as ``n`` (lowest-locant numbering already handled by the
    orienter; this only formats the chosen orientation)."""
    if {la, lb} == {1, n}:
        return n
    return min(la, lb)


def _orient_carbocycle(mol, ring_order, sub_positions, pg_ring_atoms, ionic=False):
    """Number an all-carbon monocycle by lowest locants to, in order:
    principal group -> ring unsaturation -> substituents -> canonical rank
    (/). Returns (oriented_ring, atom_to_locant).

    ``ionic``: the carbon that carries a cumulative ionic suffix ('-ylium') is numbered like a
    principal characteristic group: NUMBERING (the Blue Book), criterion (c)
    "principal characteristic groups and free valences (suffixes)".

    A tie of those goes to NUMBERING (the Blue Book), criterion "(g) lowest locants for
    the substituent cited first as a prefix in the name": the keys of the prefixes the ring
    carries are asked of ``heterocycles._ring_prefix_names``, as the heteromonocycle numbering does;
    when one cannot be named (g) is skipped.

    The canonical-rank final tier is a deterministic symmetry-breaker; among
    orientations that tie on every IUPAC criterion the choice is round-trip
    equivalent (is the downstream authority for the emitted string)."""
    from ..rules.heterocycles import _ring_prefix_names
    from ..rules.ring_numbering_ties import ring_numbering_tie_key
    ring_list = list(ring_order)
    n = len(ring_list)
    if ionic:
        pg_ring_atoms = pg_ring_atoms | _ionic_centre_atoms(mol, ring_list)
    canon = list(Chem.CanonicalRankAtoms(mol, breakTies=True))
    best_key = None
    tied = []
    for start in range(n):
        for direction in (1, -1):
            oriented = [ring_list[(start + direction * k) % n] for k in range(n)]
            loc = {a: i + 1 for i, a in enumerate(oriented)}
            pg = sorted(loc[i] for i in pg_ring_atoms if i in loc)
            uns = []
            dbl = []
            for i in range(n):
                a, b = oriented[i], oriented[(i + 1) % n]
                bond = mol.GetBondBetweenAtoms(a, b)
                if bond is None:
                    continue
                order = bond.GetBondTypeAsDouble()
                if order in (2.0, 3.0):
                    rl = _bond_ring_locant(loc[a], loc[b], n)
                    uns.append(rl)
                    if order == 2.0:
                        dbl.append(rl)
            uns.sort()
            dbl.sort()
            sub = sorted(loc[i] for i in sub_positions if i in loc)
            # (ii) / after the COMBINED ene+yne locant set
            # (`uns`) is made as low as possible, the remaining choice is broken
            # by giving the DOUBLE bonds (`ene`) the lower locants -- i.e.
            # cycloicos-1-en-3-yne, NOT cycloicos-3-en-1-yne. This mirrors
            # `orient_chain` criteria (b) [combined] -> (c) [doubles only]. As a
            # pure tie-break it is inert whenever `uns` already differs.
            key = (pg, uns, dbl, sub)
            if best_key is None or key < best_key:
                best_key, tied = key, []
            if key == best_key:
                tied.append(oriented)
    names = None
    if len(tied) > 1:
        names = _ring_prefix_names(mol, set(ring_list), sub_positions, pg_ring_atoms)

    def _tie_key(oriented):
        loc = {a: i + 1 for i, a in enumerate(oriented)}
        return (ring_numbering_tie_key(mol, names, loc, oriented) if names is not None else (),
                [canon[a] for a in oriented])

    best_oriented = min(tied, key=_tie_key)
    return best_oriented, {a: i + 1 for i, a in enumerate(best_oriented)}


def _carbocycle_parent_name(mol, oriented, atom_to_locant) -> Optional[str]:
    """Parent name for an all-carbon monocycle: 'benzene' (6-membered
    aromatic), 'cyclohexane' (saturated), or 'cyclohex-1-ene' style
    (unsaturated). None -> fail closed (aromatic non-6, unnameable stem)."""
    from ..data.chain_names import get_chain_prefix
    n = len(oriented)
    ring_set = set(oriented)
    if all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in oriented):
        return 'benzene' if n == 6 else None
    base = get_chain_prefix(n)
    if not base:
        return None
    ene, yne = [], []
    for i in range(n):
        a, b = oriented[i], oriented[(i + 1) % n]
        bond = mol.GetBondBetweenAtoms(a, b)
        if bond is None:
            return None
        order = bond.GetBondTypeAsDouble()
        if order == 1.0:
            continue
        loc = _bond_ring_locant(atom_to_locant[a], atom_to_locant[b], n)
        if order == 2.0:
            ene.append(loc)
        elif order == 3.0:
            yne.append(loc)
        else:
            return None  # aromatic/dative bond in a non-aromatic ring: bail
    ene.sort()
    yne.sort()
    if not ene and not yne:
        return 'cyclo' + base + 'ane'
    stem = 'cyclo' + base
    if ene:
        mult = multiplying_prefix(len(ene)) if len(ene) > 1 else ''
        if len(ene) > 1:
            stem += 'a'
        stem += '-' + ','.join(map(str, ene)) + '-' + mult + 'ene'
    if yne:
        if ene:
            stem = stem[:-1]  # 'ene' -> 'en' before '-N-yne'
        mult = multiplying_prefix(len(yne)) if len(yne) > 1 else ''
        if len(yne) > 1 and not ene:
            stem += 'a'
        stem += '-' + ','.join(map(str, yne)) + '-' + mult + 'yne'
    return stem


def name_general_monocycle(
    mol, features, allow_aromatic_general: bool = False,
    allow_charged: bool = False,
) -> Optional[GeneralEngineResult]:
    """: general LONE-monocycle ring-parent path (opt-in engine only).

    Names a molecule whose SENIOR ring system is a single (non-fused) ring
    -- benzene, pyridine, thiophene, imidazole, ... -- with its substituents
    coming from the never-None universal recursion
    (``substituent_enumerator.name_substituent``) instead of the default
    composer's finite per-class vocabulary. That is the root-cause fix for
    "bare ring names, substituted form abstains."

    The parent ring name + numbering come from the EXISTING lowest-locant
    machinery (``name_heterocycle`` + ``orient_heterocycle_with_substituents``
    for heterocycles; ``benzene``/cycloalkane for all-carbon). Fail-closed
    (returns None) on anything outside this scope; the E1 atom-partition and
    OPSIN round-trip are the downstream authorities.

    Gated behind ``allow_aromatic_general`` -- inert (returns None) when the
    flag is False, so the PIN/default path stays byte-identical.
    """
    if not allow_aromatic_general:
        return None

    from ..rules.heterocycles import orient_heterocycle_with_substituents
    from ..rules.ring_selection import select_principal_ring_system
    from ..rules.seniority import get_suffix
    from .halogen_ring_ions import ring_ion_parent_name
    from . import monocycle_ring_amide as mono
    from .substituent_enumerator import discover_substituents, name_substituent

    reason = _common_refusal(mol, allow_charged=allow_charged)
    if reason:
        return _refuse(reason)
    ring_info = mol.GetRingInfo()
    if ring_info.NumRings() == 0:
        return _refuse("acyclic (chain path owns it)")
    if getattr(features, 'chain_is_parent', False):
        return _refuse("chain parent (chain path owns it)")

    # --- identify the parent monocycle: the SENIOR ring system must be a
    #     single, non-fused ring (substituents MAY carry their own rings; the
    #     universal recursion names them). ---
    ring_systems = list(getattr(features, 'ring_systems', None) or [])
    if ring_systems:
        senior = mono.senior_ring_system(mol, ring_systems, features)
        senior_set = set(senior) if senior else None
    else:
        senior_set = None
    atom_rings = [tuple(r) for r in ring_info.AtomRings()]
    parent_ring = None
    if senior_set is not None:
        subrings = [r for r in atom_rings if set(r) <= senior_set]
        if len(subrings) == 1 and set(subrings[0]) == senior_set:
            parent_ring = subrings[0]
    elif len(atom_rings) == 1:
        parent_ring = atom_rings[0]
    if parent_ring is None:
        return _refuse("no lone monocycle parent (fused/cage or ambiguous)")

    ring_set = set(parent_ring)

    # --- suffix (ring forms; mirror name_general_ring) ---
    pg = getattr(features, 'principal_group', None)
    pg_matches = list(getattr(features, 'principal_group_atoms', None) or [])
    # (the Blue Book): a -CO-NH2 on a ring nitrogen is the ring
    # '-carboxamide' suffix (piperidine-1-carboxamide), not a carbamoyl prefix.
    # RDKit perceives H2N-CO-N(ring) as a 'urea', which is not promoted to a
    # principal group (pg stays None), so reclassify a clean ring-N urea to the
    # primary_amide ring carboxamide when nothing else claimed the suffix. The
    # helper is fail-closed (see its docstring); scoped to ``pg is None`` so it
    # never demotes a genuinely senior group.
    if pg is None:
        _urea_syn = _urea_ring_carboxamide_match(
            mol, getattr(features, 'functional_groups', None), ring_set)
        if _urea_syn is not None:
            pg, pg_matches = 'primary_amide', [_urea_syn]
    suffix_core = None
    suffix_atoms: set = set()
    pg_locants: List[int] = []
    pg_ring_atoms: set = set()
    # RISK 5 Class 1: a ring ester (LACTONE) -- carbonyl C AND the
    # single-bonded ester O both in THIS ring -- is the oxa-heterocycle bearing a
    # ring '-one', never a '<ring>-carboxylate' (the ester producer emits an
    # impossible ring-O locant + an anion suffix on a neutral: '2,5-dihydrofuran-1-
    # carboxylate'). Reclassify to a ring KETONE: the ring O stays the parent's
    # heteroatom (named by `name_heterocycle`), the exocyclic =O is the '-one'.
    # Both references decompose the ring ester at perception the same way (refR5).
    # The synthetic match `(exo_o, carbonyl_c)` puts the carbonyl C at index 1 for
    # `_pg_attachment_atoms('ketone', ...)` and leaves the exocyclic O as the sole
    # off-ring suffix atom. Verified RT: O=C1OCC=C1 -> 2,5-dihydrofuran-2-one.
    if pg == 'ester' and pg_matches:
        _lac = _detect_ring_lactone(mol, pg_matches, ring_set)
        if _lac is not None:
            _carbonyl_c, _exo_o = _lac
            pg = 'ketone'
            pg_matches = [(_exo_o, _carbonyl_c)]
    if pg:
        suffix_core = get_suffix(pg, is_ring=True)
        # composition lever: carbamic acid on a RING nitrogen ->
        # ring '-carboxylic acid' suffix at the N locant (piperazine-1-carboxylic
        # acid, morpholine-4-carboxylic acid, piperidine-1-carboxylic acid). The N
        # stays in the ring; the C(=O)OH is the appended suffix. get_suffix maps
        # carbamic_acid -> 'carbamic acid' (not a ring style), so remap when the
        # carbamic N is a ring atom. Acyclic carbamic acid never reaches this ring
        # path; an exocyclic carbamic N (not in ring_set) still refuses. Best-effort
        # only (name_general is recovery-lane gated) -> PIN byte-identical.
        if suffix_core == 'carbamic acid' and any(
                mol.GetAtomWithIdx(i).GetAtomicNum() == 7 and i in ring_set
                for match in pg_matches for i in match):
            suffix_core = 'carboxylic acid'
        if suffix_core not in _RING_SUFFIX_STYLES:
            return _refuse(f"unsupported ring suffix for pg={pg!r}")

    # --- numbering (heteroatom/pg/substituent lowest-locant) + parent name ---
    sub_positions: set = set()  # filled after suffix_atoms known; provisional below
    # First pass: collect off-ring pg (suffix) atoms so they are excluded from
    # the substituent set that drives numbering.
    if pg:
        seen = set()
        for match in pg_matches:
            key = tuple(sorted(match))
            if key in seen:
                continue
            seen.add(key)
            suffix_atoms.update(i for i in match
                                if i not in ring_set
                                and mol.GetAtomWithIdx(i).GetAtomicNum() > 1)
            pg_ring_atoms.update(
                _pg_bearing_ring_atoms(mol, pg, match, ring_set))
    for i in ring_set:
        for nb in mol.GetAtomWithIdx(i).GetNeighbors():
            j = nb.GetIdx()
            if (j not in ring_set and j not in suffix_atoms
                    and nb.GetAtomicNum() > 1):
                sub_positions.add(i)
                break

    has_hetero = any(mol.GetAtomWithIdx(i).GetSymbol() != 'C' for i in ring_set)
    if has_hetero:
        oriented, atom_to_locant = orient_heterocycle_with_substituents(
            mol, parent_ring, sub_positions, pg_ring_atoms)
        parent_name = ring_ion_parent_name(mol, ring_set, parent_ring, atom_to_locant)
    else:
        oriented, atom_to_locant = _orient_carbocycle(
            mol, parent_ring, sub_positions, pg_ring_atoms, ionic=allow_charged and not pg)
        parent_name = _carbocycle_parent_name(mol, oriented, atom_to_locant)
    # A hetero ring that carries a ring ketone/lactone '-one' is named below by the shared
    # hydrogen rule under the numbering in use, so the bare-ring name may be missing here.
    _ring_one = has_hetero and suffix_core == 'one'
    if (not parent_name or 'unknown' in parent_name.lower()) and not _ring_one:
        return _refuse("monocycle parent name underivable")
    if any(i not in atom_to_locant for i in ring_set):
        return _refuse("ring atom missing from numbering")

    # --- pg locants under the chosen numbering (mirror name_general_ring) ---
    if pg:
        seen = set()
        for match in pg_matches:
            key = tuple(sorted(match))
            if key in seen:
                continue
            seen.add(key)
            on_ring = [i for i in match if i in ring_set]
            if suffix_core in _INLINE_SUFFIX_CORES:
                # -- see _inline_suffix_locant.
                loc = _inline_suffix_locant(pg, match, ring_set,
                                            atom_to_locant)
                if loc is None:
                    return _refuse(
                        "inline suffix characteristic atom off ring")
            elif on_ring:
                loc = min(atom_to_locant[i] for i in on_ring)
            else:
                nbrs = [n.GetIdx()
                        for i in match
                        for n in mol.GetAtomWithIdx(i).GetNeighbors()
                        if n.GetIdx() in ring_set]
                if not nbrs:
                    return _refuse("PG instance not attached to ring")
                loc = min(atom_to_locant[n] for n in nbrs)
            pg_locants.append(loc)

    n_sub_atoms, n_sub_entries, n_sub_bindings, n_reason = mono.ring_amide_n_block(
        mol, suffix_core, pg_matches, ring_set, suffix_atoms, allow_aromatic_general)
    if n_reason:
        return _refuse(n_reason)
    # A '-one' on an aromatic ring carbon needs added-hydrogen machinery this
    # path does not build (pyridin-2(1H)-one); fail closed rather than emit an
    # aromatic-carbon-with-=O impossibility.
    if suffix_core == 'one' and any(
            mol.GetAtomWithIdx(i).GetIsAromatic()
            for m in pg_matches for i in m if i in ring_set):
        return _refuse("ring ketone on aromatic carbon (added-H not built)")

    # / (the Blue Book): the hydrogen of a hetero ring that
    # carries a ring '-one' is that of its mancude parent with the group accommodated, under
    # the numbering the suffix selects ('5,6-dihydro-2H-pyran-2-one', 'oxepin-3(2H)-one'):
    # the shared rule the composer applies to every heteromonocycle with an exocyclic
    # double bond. A fixed-locant retained row ('3,6-dihydro-2H-pyran') cannot follow the
    # numbering and named another isomer here; the bare-ring name is only the fallback.
    _added_hydrogen = ''
    if _ring_one and pg_locants:
        from ..rules.heterocycles import (
            heteromonocycle_parent_with_hydrogen,
            heteromonocycle_ring_hydrogen,
        )
        _one_subs = {loc: [{'is_suffix': True, 'suffix_name': 'one'}]
                     for loc in pg_locants}
        _hyd = heteromonocycle_ring_hydrogen(
            mol, parent_ring, _one_subs, atom_to_locant)
        if _hyd is not None:
            _hyd_parent = heteromonocycle_parent_with_hydrogen(
                mol, parent_ring, _hyd[0], atom_to_locant)
            if _hyd_parent is not None:
                parent_name, _added_hydrogen = _hyd_parent, _hyd[1]
    if not parent_name or 'unknown' in parent_name.lower():
        return _refuse("monocycle parent name underivable")

    # --- substituent prefixes (universal recursion; mirror name_general_ring) ---
    ordered_ring = sorted(ring_set, key=lambda i: atom_to_locant[i])
    try:
        subs = discover_substituents(
            mol, ring_set | suffix_atoms | n_sub_atoms, parent_type='chain',
            principal_chain=ordered_ring, atom_to_locant=atom_to_locant,
            general_fallback=True)
    except AssertionError as e:
        return _refuse(f"partition incomplete: {e}")
    if subs is None:
        # Composer1 Task 5: unassigned atom off a suffix/FG atom -> fail
        # closed (never drop it).
        return _refuse("partition incomplete: unassigned atoms off suffix/FG")

    groups: Dict[str, List[int]] = {}
    frag_bindings: List[TokenBinding] = []
    for sub in subs:
        frag = set(sub.frag_atoms)
        attach_nbrs = [n.GetIdx() for n in
                       mol.GetAtomWithIdx(sub.attach_mol_idx).GetNeighbors()
                       if n.GetIdx() in frag]
        if not attach_nbrs:
            return _refuse("substituent without ring attachment")
        if len(attach_nbrs) != 1:
            return _refuse(
                "substituent attaches to parent ring at >1 point "
                "(spiro/fused/bridge)")
        # complete-tier cage substituent recursion (see name_general_ring).
        prefix = name_substituent(mol, frag, attach_nbrs[0],
                                  allow_mancude=allow_aromatic_general)
        if is_refusal_sentinel(prefix):
            return _refuse("branch unnameable (tier-5 fallback)")
        groups.setdefault(prefix, []).append(sub.locant)
        frag_bindings.append(TokenBinding(tuple(sorted(frag)), prefix,
                                          'prefix'))

    # (the Blue Book): "The locant '1' is omitted: ...
    # (c) in monosubstituted homogeneous monocyclic rings" -- 'bromobenzene (PIN)'
    # '[(1R)-1-chloropropyl]benzene (PIN)'. Decided by the shared
    # licence checker over the PARENT HYDRIDE (ring + unsaturation,
    # substituents stripped), exactly as the composer does (composer.py -06):
    # one prefix instance, no suffix, no charge, an all-carbon ring whose every
    # substitutable position is equivalent. Anything else keeps its locants
    # (DENY by default).
    _omit_ring_locant = False
    if (len(subs) == 1 and not suffix_core and not has_hetero
            and Chem.GetFormalCharge(mol) == 0 and not _has_ionic_centres(mol)):
        from .naming_utils import (is_only_one_substitutable_position,
                                   should_omit_locant_one)
        try:
            _hydride = Chem.MolFromSmiles(
                Chem.MolFragmentToSmiles(mol, atomsToUse=sorted(ring_set)))
        except Exception:  # noqa: BLE001 -- fail closed: keep the locant
            _hydride = None
        _omit_ring_locant = _hydride is not None and should_omit_locant_one(
            context="prefix", is_ring=True, is_heterocyclic=False,
            is_monosubstituted=is_only_one_substitutable_position(_hydride))

    prefix_parts = mono.prefix_parts({p: sorted(g) for p, g in groups.items()}, n_sub_entries, _omit_ring_locant)
    if prefix_parts is None:
        return _refuse("multiplicity beyond table")

    # --- suffix text + parent-'e' elision ---
    bindings = frag_bindings + n_sub_bindings
    core = parent_name
    if suffix_core:
        suffix_text = _ring_suffix_text(suffix_core, pg_locants)
        if suffix_text is None:
            return _refuse("unsupported suffix multiplicity/placement")
        if _added_hydrogen:
            # 'oxepin-3(2H)-one': the added hydrogen follows the last suffix locant
            _loc_end = suffix_text.index('-', 1)
            suffix_text = (suffix_text[:_loc_end] + f"({_added_hydrogen})"
                           + suffix_text[_loc_end:])
        # for a lone suffix ('cyclohexanone (PIN)' the Blue Book,
        # 'cyclohexanethiol (PIN)'): the same deny-by-default licence the
        # composer's ring-suffix path uses (bare saturated carbocycle + one
        # suffix heteroatom, BB-evidenced suffix classes only).
        if (not prefix_parts and len(pg_locants) == 1 and features is not None
                and not _added_hydrogen):
            from .handlers._handler_shared import _ring_suffix_locant_is_trivial
            if _ring_suffix_locant_is_trivial(features, oriented, atom_to_locant):
                suffix_text = suffix_core
        first_alpha = next((c for c in suffix_text if c.isalpha()), '')
        if core.endswith('e') and first_alpha in 'aeiouy':
            core = core[:-1]
        core = core + suffix_text
        if suffix_atoms:
            bindings.append(TokenBinding(tuple(sorted(suffix_atoms)),
                                         suffix_core, 'suffix'))

    # --- glue prefixes + core (mirror name_general_ring hyphen rule) ---
    if prefix_parts:
        joined = '-'.join(prefix_parts)
        name = joined + ('-' if core[:1].isdigit() else '') + core
    else:
        name = core

    # Charge handling (best-effort / allow_charged only; PIN default is
    # byte-identical because every branch below is behind allow_charged):
    # * NET-charged, single sign on the parent -> P5 skeletal suffix.
    # * NET-neutral zwitterion -> distribute the charge: the ring
    #     parent expresses its own sign as a skeletal -ide/-ium suffix and the
    #     opposite sign rides inside a substituent's prefix (the azolide + exocyclic
    #     amidinium class), or BOTH centres are skeletal to the ring parent
    # (triazin-1-ide-5-ium). Every charged atom is CLAIMED; verifies.
    if allow_charged and Chem.GetFormalCharge(mol) != 0:
        tail = _charge_tail(name, mol, atom_to_locant, frag_bindings, bool(suffix_core), allow_charged, 'monocycle')
        if tail is None:
            return None
        name = tail[0]
        bindings.extend(tail[1])
    elif allow_charged and _has_ionic_centres(mol):
        dist = _distribute_ring_zwitterion_charges(
            name, mol, atom_to_locant, frag_bindings,
            has_fg_suffix=bool(suffix_core))
        if dist is None:
            return _refuse("zwitterion ionic centres not expressible as a "
                           "monocycle-parent suffix")
        name, extra_charge_bindings = dist
        bindings.extend(extra_charge_bindings)
    elif _has_ionic_centres(mol):
        # fail-closed backstop -- see the chain producer.
        return _refuse("ionic centres not expressible as a monocycle-parent "
                       "suffix")

    # parent-scope stereo from structure (ring locants).
    name = _stereo_prefix(mol, atom_to_locant) + name

    # E1 parent binding: a stem guaranteed to survive suffix elision.
    parent_token = parent_name[:-1] if parent_name.endswith('e') else parent_name
    bindings.append(TokenBinding(tuple(sorted(ring_set)), parent_token, 'parent'))
    return GeneralEngineResult(name=name, bindings=tuple(bindings),
                               stereo_atom_to_locant=dict(atom_to_locant))


def _principal_group_ring_atoms(mol, features, ring_atoms) -> Optional[set]:
    """Ring atoms of ``ring_atoms`` that carry the principal characteristic group: a
    ring atom of a principal-group match, or the ring atom bonded to an exocyclic atom
    of one. None when no principal group is perceived (the numbering then keeps its
    previous criteria)."""
    matches = getattr(features, 'principal_group_atoms', None) or []
    if not getattr(features, 'principal_group', None) or not matches:
        return None
    ring_atoms = set(ring_atoms)
    out = set()
    for match in matches:
        for a in match:
            if a in ring_atoms:
                if mol.GetAtomWithIdx(a).GetAtomicNum() == 6:
                    out.add(a)
                continue
            for nb in mol.GetAtomWithIdx(a).GetNeighbors():
                if nb.GetIdx() in ring_atoms:
                    out.add(nb.GetIdx())
    return out or None


def _prefix_ring_atoms(mol, features, ring_atoms) -> list:
    """One entry per substituent prefix on ``ring_atoms``: each ring atom once for every
    exocyclic heavy neighbour that is not part of a principal-group match (a gem-
    dimethyl carbon appears twice). Feeds the prefix tier of the monospiro
    numbering."""
    ring_atoms = set(ring_atoms)
    pg = {a for m in (getattr(features, 'principal_group_atoms', None) or [])
          for a in m} if getattr(features, 'principal_group', None) else set()
    out = []
    for a in sorted(ring_atoms):
        for nb in mol.GetAtomWithIdx(a).GetNeighbors():
            j = nb.GetIdx()
            if j in ring_atoms or nb.GetAtomicNum() <= 1 or j in pg:
                continue
            out.append(a)
    return out


def name_general_spiro(
    mol, features, allow_aromatic_general: bool = False,
    allow_charged: bool = False,
) -> Optional[GeneralEngineResult]:
    """: general SPIRO ring-parent path (opt-in engine only).

    The von-Baeyer cage engine refuses spiro (``<2 bridgeheads``), so a spiro
    ring system that the default per-class handlers abstain on (functionalized /
    mancude / suffix-form PIN) dies at ``name_general_ring``'s cage refusal.
    This sibling routes the senior spiro ring system through
    ``analyze_spiro_universal`` (audited) and reuses the SAME
    ``_emit_ring_from_analysis`` tail as the cage path. Fail-closed (None) on any
    non-spiro / unaudited system; the round-trip is the downstream gate.
    """
    reason = _common_refusal(mol, allow_charged=allow_charged)
    if reason:
        return _refuse(reason)
    ring_atoms = {a.GetIdx() for a in atoms_of(mol) if a.IsInRing()}
    if not ring_atoms:
        return _refuse("acyclic (chain path owns it)")
    if getattr(features, 'chain_is_parent', False):
        return _refuse("chain parent (chain path owns it)")

    # A spiro system is perceived as SEPARATE ring systems (its rings share only
    # a single atom, not a fused edge), so the senior component is just one ring.
    # The spiro PARENT is the whole cluster of rings joined through spiro atoms:
    # grow the senior component across shared-atom junctions, then hand the full
    # cluster to analyze_spiro_universal (which fail-closes if it is not pure
    # spiro — e.g. a fused/bridged cluster).
    clusters, cage_seed = _spiro_clusters(mol, features)
    if cage_seed is None:
        return _refuse("no senior ring system in a spiro cluster")
    # the whole molecule first, as always; then the ring system alone: the rings of the molecule
    # that are not in it, and a spiro atom with more than four ring bonds, are not in the way
    # (``rules.ring_cluster``)
    _result = _name_spiro_cluster(mol, features, cage_seed, (None, cage_seed),
                                  allow_aromatic_general, allow_charged)
    return _result if _result is not None else _refuse("not an analyzable spiro ring system")


def _spiro_clusters(mol, features):
    """``(clusters, senior)``: the rings of ``mol`` joined through shared atoms into clusters (a spiro
    parent is the whole cluster of rings joined through spiro atoms), and the cluster that holds the
    senior ring system, or ``None`` when there is none."""
    from ..rules.ring_selection import select_principal_ring_system
    ring_systems = list(getattr(features, 'ring_systems', None) or [])
    senior = select_principal_ring_system(mol, ring_systems) if ring_systems else None
    clusters = [set(s) for s in ring_systems]
    _merged = True
    while _merged:
        _merged = False
        for _i in range(len(clusters)):
            for _j in range(_i + 1, len(clusters)):
                if clusters[_i] & clusters[_j]:
                    clusters[_i] |= clusters[_j]
                    clusters.pop(_j)
                    _merged = True
                    break
            if _merged:
                break
    return clusters, next((c for c in clusters if senior and set(senior) <= c), None)


def _name_spiro_cluster(mol, features, seed, scopes, allow_aromatic_general, allow_charged):
    """The spiro parent of the ring-atom cluster ``seed``: the audited spiro analysis, then the
    component-name method (``_spiro_vonbaeyer_component_fallback``) for each of ``scopes``."""
    from ..rules.vonbaeyer_universal import analyze_spiro_universal
    # NUMBERING (the Blue Book): after indicated hydrogen comes "(c)
    # principal characteristic groups and free valences (suffixes)", before
    # the 'ene'/'yne' endings of (e). The monospiro numbering ranks heteroatoms, then
    # its suffix-atom tier, then ring multiple bonds (spiro.get_spiro_numbering), so
    # hand it the ring atoms that carry the principal characteristic group; without
    # them 'spiro[4.5]dec-1-en-3-one' was chosen over 'spiro[4.5]dec-3-en-2-one'.
    _pg_ring = _principal_group_ring_atoms(mol, features, seed)
    spiro = analyze_spiro_universal(
        mol, cage_atoms=seed, allow_mancude=allow_aromatic_general,
        free_valence_atoms=_pg_ring,
        prefix_atoms=_prefix_ring_atoms(mol, features, seed))
    if spiro is not None:
        return _emit_ring_from_analysis(
            mol, features, spiro, allow_aromatic_general, allow_charged)
    # fallback: analyze_spiro_universal handles a PURE spiro system;
    # a MIXED fused+spiro one (a fused/tricyclic cage spiro-joined to a
    # monocycle -- a spiro terpenoid lactone / alkaloid) is named by the
    # component-name method instead. name_spiro_vonbaeyer builds the two-
    # component spiro parent; the enrich path adds every FG (incl. a demoted
    # ester -> acetyloxy) as a prefix, and ring stereo is cited on the same
    # numbering. Best-effort only; round-trip is the correctness gate.
    for scope in scopes:
        _vb = _spiro_vonbaeyer_component_fallback(mol, scope)
        if _vb is not None:
            return _vb
    return None


def name_general_spiro_alternative(
    mol, features, allow_aromatic_general: bool = False, allow_charged: bool = False,
) -> Optional[GeneralEngineResult]:
    """The spiro parent of a ring cluster other than the one that holds the senior ring system: the
    LAST rung of the producer (``t4_coverage._spiro_alternative_candidate``), after the engine
    and the universal floor, so after every producer that names the molecule from its senior ring
    system declined.

    The senior ring system of a molecule that carries a monocycle of its own (a morpholine, a
    pyridine, a piperidine) is that monocycle ("General criteria for determining ring
    seniority", the Blue Book: "(b) has at least one nitrogen atom"), which no spiro analysis
    names, and the monocycle producer names the molecule from it. Where that and every later rung
    declined, the clusters of more than one ring, other than the senior one, are offered in a fixed
    order (rings, atoms, lowest atom index) and each is named alone (``rules.ring_cluster``). The
    name it gives has a less senior ring as its parent: it is offered only where no other rung
    names the molecule."""
    reason = _common_refusal(mol, allow_charged=allow_charged)
    if reason:
        return _refuse(reason)
    clusters, senior = _spiro_clusters(mol, features)
    if senior is None:
        return None
    rings = [set(r) for r in mol.GetRingInfo().AtomRings()]
    count = {id(c): sum(1 for r in rings if r <= c) for c in clusters}
    for seed in sorted((c for c in clusters if c is not senior and count[id(c)] > 1),
                       key=lambda c: (-count[id(c)], -len(c), min(c))):
        result = _name_spiro_cluster(mol, features, seed, (seed,), allow_aromatic_general,
                                     allow_charged)
        if result is not None:
            return result
    return None


def _ring_needs_added_hydrogen(mol, cluster) -> bool:
    """True iff a ring outside the ring system ``cluster`` holds an aromatic atom with an exocyclic
    double bond (a pyridone-type ring: ``c(=O)n``, ``c(=S)``).

    The substituent speller of the engine (``ring_substituents._decorated_fused_substituent_name``) cites
    no added hydrogen where the universal speller of the producer does: ``4-oxoquinazolin-3-yl`` for
    ``4-oxoquinazolin-3(4H)-yl``, "'Added indicated hydrogen'" (the Blue Book)
    . A name that the cluster-scoped spiro attempt builds for such a molecule would be spelled
    worse than the name it displaces, so that attempt declines and names the molecule as before."""
    cluster = set(cluster)
    return any(
        a.GetIdx() not in cluster and a.IsInRing() and a.GetIsAromatic()
        and any(b.GetBondType() == Chem.BondType.DOUBLE and not b.IsInRing() for b in a.GetBonds())
        for a in atoms_of(mol))


def _spiro_vonbaeyer_component_fallback(mol, cluster=None) -> Optional[GeneralEngineResult]:
    """component-name spiro (mixed fused+spiro) as a best-effort ring
    parent: ``name_spiro_vonbaeyer`` core + ``_enrich_complex_ring_with_subs``
    prefixes + ring stereo. Returns a GeneralEngineResult or None (fail-closed).
    A single whole-molecule parent binding certifies atom coverage (E1)
    proves the name denotes the right structure. ``cluster``: the ring atoms of the spiro
    system to name, when the molecule has other rings (``rules.ring_cluster``)."""
    from ..rules.ring_cluster import ring_cluster_scope
    from ..rules.spiro import name_spiro_vonbaeyer
    from .composer import _enrich_complex_ring_with_subs
    if cluster is not None and _ring_needs_added_hydrogen(mol, cluster):
        return None
    with ring_cluster_scope(cluster):
        r = name_spiro_vonbaeyer(mol)
    if not r:
        return None
    core_name, ring_atoms, a2l, _ = r
    if not core_name or not a2l:
        return None
    try:
        name = _enrich_complex_ring_with_subs(mol, core_name, ring_atoms, a2l)
    except Exception:
        return None
    if not name or ' ' in name:
        return None
    # Ring stereo on the int-locant (unprimed component) atoms; a primed-component
    # stereocentre is out of this best-effort scope and would abstain via RT.
    # NOTE (ST.1): deliberately NOT routed through the RT-gated reanchor. This
    # fallback emits int-locant-only (partial) stereo by design and relies on the
    # downstream _rt_match(stereo_flagged=True) SUBSET tolerance to ship it as a
    # constitution-correct stereo-omission. The reanchor demands a FULL isomeric
    # round-trip and would STRIP a partial-but-valid layer, then the stripped
    # spiro form abstains at certify (STEREO_PARENT_BLOCK_AMBIGUOUS) — a net
    # regression (measured: witness `C=C1C(=O)O[C@H]2...` shipped OLD, abstained
    # routed). Completing THESE to full stereo is the ST.3 / binding-spine
    # follow-on, not stereo-site routing.
    int_a2l = {a: l for a, l in a2l.items() if isinstance(l, int)}
    # Offered first (a project rule), for the ring system alone (``cluster``: the attempt that gave no
    # name before) where a stereocentre sits on a primed locant: the block that states every
    # stereocentre, kept only when the whole name reads back to the input's full key; otherwise the
    # unprimed block below, which is what this fallback always shipped.
    from .fragment_naming import is_top_level_naming
    if cluster is not None and len(int_a2l) < len(a2l) and is_top_level_naming():
        _full = _stereo_prefix(mol, a2l)
        if _full and _full != _stereo_prefix(mol, int_a2l):
            try:
                from ..validation.opsin_roundtrip import opsin_roundtrip_check
                if opsin_roundtrip_check(Chem.MolToSmiles(mol), _full + name)["passed"]:
                    # the map stays the unprimed one: the binding spine cannot place a primed
                    # locant, and the full-key read-back it defers to has just passed
                    all_heavy = tuple(sorted(
                        a.GetIdx() for a in atoms_of(mol) if a.GetAtomicNum() > 1))
                    return GeneralEngineResult(
                        name=_full + name,
                        bindings=(TokenBinding(all_heavy, core_name, 'parent'),),
                        stereo_atom_to_locant=int_a2l)
            except Exception:
                pass
    name = _stereo_prefix(mol, int_a2l) + name
    all_heavy = tuple(sorted(
        a.GetIdx() for a in atoms_of(mol) if a.GetAtomicNum() > 1))
    bindings = (TokenBinding(all_heavy, core_name, 'parent'),)
    return GeneralEngineResult(name=name, bindings=bindings,
                               stereo_atom_to_locant=int_a2l)


#: Ledger site id for the parent-hydride tier below. Exported so a test can
#: prove the tier EXECUTED rather than infer it from the emitted string --
#: the emitted string cannot distinguish "this tier built it" from "an existing
#: producer happened to build the same words".
TERMINAL_RING_PARENT_SITE = "general_engine._name_terminal_ring_parent"


def _name_terminal_ring_parent(
    mol, features, allow_aromatic_general: bool = False,
) -> Optional[GeneralEngineResult]:
    """: the LAST-RESORT whole-molecule PARENT-HYDRIDE tier.

    ``rules.terminal_ring.terminal_ring_name(mol, ring, free_valence_atom=None)``
    returns an audited von Baeyer / spiro / -replacement parent hydride
    and has done since PB -- but it was reachable ONLY as a ``-yl``
    substituent namer, so a bare ring system no catalog covers abstained even
    though the generator could name it. This is the parent-side sibling of the
    substituent-side wiring in
    ``substituent_enumerator._terminal_bare_ring_substituent`` (cited by symbol,
    not line: that file is edited often and a line number goes stale), and the
    same three constraints apply, each for a measured reason:

    * **Best-effort branch only** (``allow_aromatic_general``, True for
      ``complete``/``best-effort`` and False for ``pin`` --
      ``cli._emit_tier_flags``). These are valid **non-preferred** names:
      ``bicyclo[4.4.0]deca-1,3,5,7,9-pentaene`` is not the PIN for naphthalene,
      so putting them on the PIN return would break PIN byte-identity.
    * **LAST resort.** Called only after ``name_general_ring``,
      ``name_general_spiro`` and ``name_general_monocycle`` have ALL declined,
      i.e. where the molecule would otherwise abstain. PB measured that
      running its generator ahead of the existing fallback destroyed two correct
      names while ``structure_wrong`` stayed 0 in both runs, so only a
      row-by-row paired diff caught it. Order is load-bearing.
    * **Atom conservation, asserted here and not delegated.** The generator
      names a RING, so a decorated molecule named by its bare ring parent would
      DROP the decoration -- a wrong constitution, which is strictly worse than
      an abstention. E1 (``verify_certificate``) would also catch it downstream,
      but E1 is measured to be reached on a small fraction of rows, so the
      invariant is stated at the producer.

    ``allow_mancude`` is not a parameter of ``terminal_ring_name``: it delegates
    to ``analyze_cage_universal``/``analyze_spiro_universal`` with
    ``allow_mancude=True`` unconditionally (``terminal_ring.py:645``),
    which is what lets it express fused aromatics. No existing default changes.

    Every guard inside ``terminal_ring`` stays in force -- the reconstruction
    audit, the charged-skeletal-atom refusal``MAX_CAGE_ATOMS`` and
    ``MAX_CAGE_RINGS``. A refused ring system abstains, and that is correct.
    """
    if not allow_aromatic_general:
        return None
    if mol is None:
        return _refuse("no mol")
    # This tier states its own scope rather than reusing ``_common_refusal``,
    # which was written for the chain/ring producers. Three of that function's
    # four refusals are ALREADY enforced more strictly below or inside
    # ``terminal_ring``, and the fourth is wrong for this tier:
    #
    # * multi-fragment -- impossible here: the ``ring == heavy`` test plus the
    #   connectivity walk below admit only ONE connected ring system, so a second
    #   fragment refuses either as a non-ring heavy atom or as a disjoint system.
    # * net/atom charge -- ``terminal_ring_name`` refuses ANY charged skeletal
    # ring atom (is a different naming class), and every heavy atom here
    #   IS a skeletal ring atom, so its guard is the stricter of the two.
    # * isotope -- kept, explicitly: a parent hydride expresses no isotope, so
    #   naming an isotopologue with it would denote a different species.
    # * radical -- DELIBERATELY NOT refused, and this is the whole reason the
    #   tier could not fire without saying so. RDKit reports a skeletal atom in a
    #   non-standard valence state as carrying radical electrons: in
    #   ``C1CC[Al]CC1`` the ring aluminium has two bonds against a default
    #   valence of three, so ``GetNumRadicalElectrons()`` is 1. That is not a
    #   radical, it is exactly the case the lambda convention exists to express
    # and ``build_replacement_prefix`` already emits it --
    #   ``1lambda2-aluminacyclohexane``, which round-trips through OPSIN to the
    #   input. A radical on a skeletal CARBON is a genuine radical and belongs to
    # radical nomenclature, which this tier does not build, so it refuses.
    if any(a.GetIsotope() for a in atoms_of(mol)):
        return _refuse("isotope (a parent hydride expresses none)")
    if any(a.GetNumRadicalElectrons() and a.GetAtomicNum() == 6
           for a in atoms_of(mol)):
        return _refuse("radical on a skeletal carbon (P-71, not this tier)")

    heavy = {a.GetIdx() for a in atoms_of(mol) if a.GetAtomicNum() > 1}
    ring_info = mol.GetRingInfo()
    ring = {i for i in heavy if ring_info.NumAtomRings(i) > 0}
    if not ring:
        return _refuse("acyclic (parent-hydride tier names a ring)")
    if ring != heavy:
        return _refuse("decorated ring (parent-hydride tier names the ring "
                       "only; naming it would drop the decoration)")
    # ONE connected ring system: two ring systems joined by nothing have no
    # single von Baeyer / replacement descriptor between them.
    seed = min(ring)
    seen = {seed}
    stack = [seed]
    while stack:
        for nb in mol.GetAtomWithIdx(stack.pop()).GetNeighbors():
            j = nb.GetIdx()
            if j in ring and j not in seen:
                seen.add(j)
                stack.append(j)
    if seen != ring:
        return _refuse("two disjoint ring systems (no single descriptor)")
    # A principal characteristic group needs a SUFFIX on the parent, which this
    # tier does not build; the ring is bare by the ``ring != heavy`` test above,
    # so a PG here can only be a skeletal one the suffix machinery owns.
    if getattr(features, 'principal_group', None):
        return _refuse("principal characteristic group needs a parent suffix")

    from ..rules.terminal_ring import terminal_ring_name
    try:
        result = terminal_ring_name(mol, sorted(ring), None)
    except Exception as e:  # noqa: BLE001 - a generator bug must degrade
        logger.info("terminal-ring parent raised %s; refuse", type(e).__name__)
        return None
    if result is None:
        return _refuse("terminal ring namer declined (out of scope or the "
                       "reconstruction audit failed)")

    from ..metrics.candidate_ledger import Scope as _LScope
    from ..metrics.candidate_ledger import Stage as _LStage
    from ..metrics.candidate_ledger import record_candidate as _lrecord
    _lrecord(TERMINAL_RING_PARENT_SITE, _LStage.PRODUCED, result.name,
             scope=_LScope.MOLECULE, detail=f"basis:{result.basis}")
    # a phase Task 3 LEAD (raised by the Task 1 trace): ``terminal_ring_name``
    # calls no ``_stereo_prefix`` at all, so ``stereo_atom_to_locant`` is left
    # at its empty default here -- NOT an oversight, a measured non-fix.
    # Witnessed (this task, a temp dir probes): called directly, this
    # function's underlying namer DOES silently drop real, RDKit-detected
    # ring stereo it structurally cannot express -- e.g. a bare
    # 8/9-membered-ring endocyclic C=C carries a genuine defined E/Z
    # ``_CIPCode`` (admits E/Z on rings >=8) and ``terminal_ring_name``
    # emits no descriptor for it. But this tier is the LAST of five in
    # ``name_general``'s dispatch (cage/spiro/monocycle all tried first), and
    # ``name_general_monocycle`` -- which DOES thread stereo -- already
    # accepts every plain carbocycle/simple-heterocycle case tested (all-carbon
    # and the 18 Table-1.5 heteroatoms, ring sizes 3-30): a systematic sweep
    # found ZERO molecules where monocycle/ring/spiro all decline yet this
    # tier still accepts. That matches this module's own measurement elsewhere
    # ("0 abstaining a dev split rows are bare ring systems") -- the capability gap
    # is real in isolation but not known to be reachable on real input. Left
    # empty rather than guessed at: P8 (``binding_spine.py``) still flags a
    # future reachable case as ``STEREO_UNVERIFIED`` (unproven, not silently
    # passed) because that check reads the real molecule's defined stereo
    # under this binding's ``role='parent'`` atom_ids, independent of whether
    # a locant map was ever threaded.
    return GeneralEngineResult(
        name=result.name,
        bindings=(TokenBinding(tuple(sorted(ring)), result.name, 'parent'),))


#: Ledger site id for the assembly tier below.
TERMINAL_RING_ASSEMBLY_SITE = "general_engine._name_terminal_ring_assembly"


def _name_terminal_ring_assembly(
    mol, features, allow_aromatic_general: bool = False,
    allow_suffix_free: bool = False,
) -> Optional[GeneralEngineResult]:
    """: the LAST-RESORT ASSEMBLY tier -- a nameable von Baeyer ring parent
    PLUS its substituents, with every functional group cited as a PREFIX.

    Why this exists, measured rather than assumed. Of the abstaining a dev split
    rows, **0** are bare ring systems (so the parent-hydride tier above can
    never fire on them) but **71** have a nameable ring system AND every
    substituent nameable. Those rows need no new generator: the ring half and
    the decoration half both already work and nothing joins them. What blocks
    them is the SUFFIX logic in the ring producer -- `ester not a clean acyclic
    ring-acid mono-ester` (41), `PG instance not attached to cage` (21),
    `unsupported suffix for pg='ester'` (19), `inline suffix characteristic atom
    off cage` (13). Suppress the principal group and every one of those
    functional groups becomes a detachable prefix, which the existing tail can
    already spell.

    **So this reuses ``_emit_ring_from_analysis`` verbatim rather than composing
    a name.** That is not tidiness, it is the difference between working and
    not: a hand-rolled join of the same parents and prefixes was measured at
    **5 RT_EXACT of 71**, and routing the identical inputs through the existing
    tail gives **44 of 71**. The tail owns the three things a hand join gets
    wrong -- ``_mult_prefix`` (enclosing marks and ``bis``/``tris``, so
    ``15-(2-methylpropyl)`` rather than ``15-2-methylpropyl``), ``_alpha_key``
    (order), and ``_stereo_prefix``. The last one is why the gain
    lands in **rt_exact and not merely rt_constitutional**.

    ⚠ **Conformance debt, deliberately incurred and recorded.** A PG-suppressed
    name cites a ketone as ``3-oxo-…`` with NO suffix. requires the
    principal characteristic group to be the suffix, so these are valid
    descriptions of the right structure that are **not well-formed PINs**. That
    is licit on -- a project rule: "a table miss must degrade to an uglier name,
    never to a refusal" -- and it is confined to the best-effort branch, but it
    is invisible to round-trip, and E1, which is exactly the spelling
    layer the BB-conformance audit sized. It is 's axis, not a defect here.

    Order and gating are identical to the parent tier above and load-bearing for
    the same measured reasons: best-effort only, strictly last, and every
    ``terminal_ring`` guard in force -- ``terminal_ring_name`` is called as the
    GATE precisely so its emission-point re-proof of
    ``audit_von_baeyer_descriptor`` (plus the charge, ``MAX_CAGE_ATOMS`` and
    ``MAX_CAGE_RINGS`` refusals) decides whether the ring may be spelled at all.
    """
    if not allow_aromatic_general or mol is None:
        return None
    # ONLY for a suffix-free name. `allow_suffix_free` is the best-effort
    # discriminator (`general_fallback_unverified`), NOT `allow_aromatic_general`
    # -- the latter is True for `complete` as well, and a suffix-free name on
    # `complete` would assert RT-VERIFIED status for an ill-formed name.
    #
    # Scoped to the case that is actually ill-formed: with no principal
    # characteristic group there is no required suffix to omit (only
    # mandates a suffix when such a group is present), so that name is
    # well-formed and may run wherever this tier runs. Suppressing a PG that
    # DOES exist is the ill-formed construction, and that needs T4.
    _pg = getattr(features, 'principal_group', None)
    if _pg and not allow_suffix_free:
        return _refuse("suffix-free prefix name is T4-only (P-41 requires the "
                       "principal characteristic group as suffix)")
    if any(a.GetIsotope() for a in atoms_of(mol)):
        return _refuse("isotope (assembly tier expresses none)")
    if any(a.GetNumRadicalElectrons() and a.GetAtomicNum() == 6
           for a in atoms_of(mol)):
        return _refuse("radical on a skeletal carbon (P-71, not this tier)")
    if len(Chem.GetMolFrags(mol)) > 1:
        return _refuse("multi-fragment (adduct namer's scope)")
    if getattr(features, 'chain_is_parent', False):
        return _refuse("chain parent (chain path owns it)")

    from ..rules.ring_selection import select_principal_ring_system
    from ..rules.terminal_ring import terminal_ring_name
    from ..rules.vonbaeyer_universal import analyze_cage_universal

    ring_systems = list(getattr(features, 'ring_systems', None) or [])
    if not ring_systems:
        return _refuse("no ring system (assembly tier needs a ring parent)")
    senior = select_principal_ring_system(mol, ring_systems)
    if not senior:
        return _refuse("no senior ring system")
    senior = sorted(set(senior))

    # GATE. terminal_ring_name is the authority on whether this ring system may
    # be spelled at all: it kekulizes, refuses a charged skeletal atom,
    # enforces MAX_CAGE_ATOMS / MAX_CAGE_RINGS, and RE-PROVES the von Baeyer
    # reconstruction audit at the emission point. Its answer is not merely a
    # hint -- if it declines, this tier declines.
    # Roadmap N5b: a fusable senior ring system takes its fusion name, every group
    # cited as a prefix (the Blue Book), before the von Baeyer route.
    try:
        fused = _emit_fused_ring(mol, features, senior, allow_aromatic_general,
                                 suppress_principal_group=True)
    except Exception as e:  # noqa: BLE001 - the von Baeyer route stays the answer
        logger.info("fused ring tail raised %s; von Baeyer route", type(e).__name__)
        fused = None
    if fused is not None:
        from ..metrics.candidate_ledger import Scope as _LScope
        from ..metrics.candidate_ledger import Stage as _LStage
        from ..metrics.candidate_ledger import record_candidate as _lrecord
        # a name that cites its ring '-one' as the suffix is not a suffix-free name
        _suffix_free = bool(_pg) and not any(b.role == 'suffix' for b in fused.bindings)
        _lrecord(TERMINAL_RING_ASSEMBLY_SITE, _LStage.PRODUCED, fused.name,
                 scope=_LScope.MOLECULE,
                 detail=f"basis:fused_book suffix_free:{_suffix_free}")
        if _suffix_free:
            from ..metrics.provenance import record_suffix_free_prefix_name
            record_suffix_free_prefix_name(True)
        return fused

    # The gate is asked in the mechanical spelling: with the book forms on,
    # terminal_ring_name answers a fusable system with its fusion name (roadmap N5b,
    # terminal_ring._book_fused), whose numbering is not the von Baeyer numbering
    # this path spells and checks below.
    from .book_prefixes import mechanical_forms
    try:
        with mechanical_forms():
            gate = terminal_ring_name(mol, senior, None)
    except Exception as e:  # noqa: BLE001 - a generator bug must degrade
        logger.info("assembly gate raised %s; refuse", type(e).__name__)
        return None
    if gate is None:
        return _refuse("terminal ring namer declined the parent ring system")

    cage = analyze_cage_universal(mol, cage_atoms=set(senior),
                                  allow_mancude=True)
    if cage is None:
        # rank 1: von Baeyer starts at two rings, so the cage analyzer has no
        # descriptor for a monocycle and the tail cannot spell one. The
        # monocycle parent is name_general_monocycle's job, which has already
        # declined by the time we get here.
        return _refuse("monocycle (no von Baeyer descriptor for one ring)")

    # The invariant that makes the reuse legitimate: the map the parent was
    # AUDITED under and the map the substituent locants are spelled from must be
    # the same map. They are the same object today (terminal_ring_name delegates
    # to this very analyzer for rank >= 2), and if that ever stops being true a
    # substituent locant would be placed against a different numbering than the
    # parent was proven under -- a wrong name, not an ugly one. So it is checked
    # rather than trusted.
    if dict(gate.numbering) != dict(cage.atom_to_locant):
        return _refuse("parent audit numbering != spelling numbering")

    # Every functional group becomes a detachable prefix. Copied, never mutated
    # in place: the caller owns `features` and reuses it.
    import copy as _copy
    prefix_only = _copy.copy(features)
    try:
        prefix_only.principal_group = None
        prefix_only.principal_group_atoms = []
    except (AttributeError, TypeError) as e:
        logger.info("assembly tier: features not clonable (%s); refuse",
                    type(e).__name__)
        return None

    result = _emit_ring_from_analysis(
        mol, prefix_only, cage, allow_aromatic_general, allow_aromatic_general)
    if result is None:
        return None  # the tail already logged its own refusal reason

    from ..metrics.candidate_ledger import Scope as _LScope
    from ..metrics.candidate_ledger import Stage as _LStage
    from ..metrics.candidate_ledger import record_candidate as _lrecord
    _lrecord(TERMINAL_RING_ASSEMBLY_SITE, _LStage.PRODUCED, result.name,
             scope=_LScope.MOLECULE,
             detail=f"basis:{gate.basis} suffix_free:{bool(_pg)}")
    if _pg:
        # TAG, do not merely count: must be able to ENUMERATE these rows.
        from ..metrics.provenance import record_suffix_free_prefix_name
        record_suffix_free_prefix_name(True)
    return result


def name_general(
    mol, features, allow_aromatic_general: bool = False,
    allow_suffix_free: bool = False,
) -> Optional[GeneralEngineResult]:
    """ engine dispatcher: chain parent -> G1 path, ring parent -> G2 path.

    /P1: ``allow_aromatic_general`` widens the ring producer -- it is
    threaded to ``name_general_ring`` -> ``analyze_cage_universal`` (aromatic
    cages) and enables the general lone-monocycle path
    (``name_general_monocycle``). Default False -> byte-identical to pre-P0.

    : net charge is lifted ONLY under ``complete`` (``allow_charged`` ==
    ``allow_aromatic_general``); the charge becomes a ``-ylium``/``-ide``/
    ``-uide``/``-ium`` suffix on the numbered parent (fail-closed). Under
    ``valid`` / the PIN default (``allow_aromatic_general`` False) charge is
    still refused -> byte-identical to pre-P5.
    """
    # (the Blue Book): the engine's ring numberings key their prefix tier on
    # the names of the prefixes it cites, so they are asked with the argument it names them with
    from .engine_prefix_ordering import engine_prefix_ordering
    with engine_prefix_ordering(allow_aromatic_general):
        return _name_general_dispatch(mol, features, allow_aromatic_general,
                                      allow_suffix_free)


def _name_general_dispatch(
    mol, features, allow_aromatic_general: bool, allow_suffix_free: bool,
) -> Optional[GeneralEngineResult]:
    """The body of :func:`name_general` (the engine run its prefix-ordering scope covers)."""
    allow_charged = allow_aromatic_general
    ring_atoms = any(a.IsInRing() for a in atoms_of(mol)) if mol else False
    if not ring_atoms or getattr(features, 'chain_is_parent', False):
        return name_general_chain(mol, features, allow_charged=allow_charged,
                                  allow_mancude=allow_aromatic_general)
    cage_result = name_general_ring(
        mol, features, allow_aromatic_general=allow_aromatic_general,
        allow_charged=allow_charged)
    if cage_result is not None:
        return cage_result
    # spiro producer sibling — the cage engine refuses spiro, so this
    # runs before the lone-monocycle fallback. Inert unless the senior ring
    # system is an analyzable spiro (else fail-closed None -> monocycle path).
    spiro_result = name_general_spiro(
        mol, features, allow_aromatic_general=allow_aromatic_general,
        allow_charged=allow_charged)
    if spiro_result is not None:
        return spiro_result
    mono_result = name_general_monocycle(
        mol, features, allow_aromatic_general=allow_aromatic_general,
        allow_charged=allow_charged)
    if mono_result is not None:
        return mono_result
    # LAST resort, and the two must stay last -- see the docstrings on
    # _name_terminal_ring_parent / _name_terminal_ring_assembly. Both are inert
    # under the PIN default (allow_aromatic_general False) -> byte-identical.
    #
    # Parent-hydride FIRST, then assembly. Not interchangeable: the parent tier
    # only accepts a molecule that IS one bare ring system, and for such a
    # molecule the assembly tier would produce the identical string by a longer
    # route (no substituents to place). Trying assembly first would therefore
    # spend the cage analysis and the whole emission tail to reach the same
    # answer, and would route a bare ring through substituent discovery for no
    # reason.
    parent_result = _name_terminal_ring_parent(
        mol, features, allow_aromatic_general=allow_aromatic_general)
    if parent_result is not None:
        return parent_result
    return _name_terminal_ring_assembly(
        mol, features, allow_aromatic_general=allow_aromatic_general,
        allow_suffix_free=allow_suffix_free)
