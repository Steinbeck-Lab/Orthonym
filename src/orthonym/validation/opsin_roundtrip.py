"""
OPSIN round-trip diagnostic tool.

: Provides opsin_parse(), opsin_roundtrip_check(), and
opsin_parse_both_versions() for validating generated IUPAC names
against the OPSIN parser.

Uses subprocess to invoke the OPSIN CLI JAR. Requires Java runtime
and OPSIN JAR file(s) in the project root.
"""

import re
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

from orthonym.jvm_flags import JVM_HYGIENE_FLAGS
from ..jvm_bridge import REJECTED, opsin_extended_smiles  # Lever A: module-level so tests can monkeypatch

# Project root: 4 levels up from this file
# (src/orthonym/validation/opsin_roundtrip.py -> project root)
PROJECT_ROOT = Path(__file__).parent.parent.parent.parent


def _find_opsin_jar(version: Optional[str] = None) -> Optional[str]:
    """Find the OPSIN JAR file in use, or the one of the specified version.

    Args:
        version: OPSIN version string (e.g., "2.9.0", "2.8.0"); None for the OPSIN in use.

    Returns:
        Path to the pinned, checksummed jar (see ``orthonym.jars``); None for a
        version other than the pinned one, or in opt-in reduced mode. With ``ORTHONYM_OPSIN``
        set it is the jar built from OPSIN's main branch, for ``None`` and for the pinned
        version alike: one OPSIN serves a process. Raises ``orthonym.jars.JarUnavailable``
        when the jar is missing.
    """
    from ..jars import find_jar
    return find_jar("opsin", version)


@lru_cache(maxsize=1)
def _java_available() -> bool:
    """Check if Java runtime is available.

    ⚠ **CACHED.** Measured 2026-07-30: this probe re-spawned a JVM on every call
    purely to re-answer "is Java installed?". A Java runtime cannot appear or
    disappear inside one process, so caching is **provably output-neutral** — no name
    can change. ``maxsize=1`` matches the idiom in ``name_morphemes.py``; the sibling
    probe in ``perception/centres_bridge.py`` is cached identically and carries the
    full measurement.
    """
    try:
        proc = subprocess.run(
            ["java", *JVM_HYGIENE_FLAGS, "-version"],
            capture_output=True, text=True, timeout=5,
        )
        return proc.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


def opsin_parse(name: str, jar_version: str = "2.9.0",
                allow_radicals: bool = False) -> Optional[str]:
    """Parse an IUPAC name with OPSIN CLI JAR.

    Args:
        name: IUPAC name to parse.
        jar_version: OPSIN version to use (default "2.9.0").
        allow_radicals: read with OPSIN's ``-r`` (a name with a free valence parses). Off
            unless the caller reads for a structure that has radical electrons
            (``validation/read_back_policy.py``).

    Returns:
        SMILES string if OPSIN successfully parsed the name,
        or None if parsing failed.
    """
    if not name or not name.strip():
        return None

    jar_path = _find_opsin_jar(jar_version)
    if jar_path is None:
        return None

    # PERF: prefer the ONE in-process JVM (jvm_bridge, JPype) over a ~130 ms
    # process launch per name. It returns EXACTLY the bytes this `java -jar`
    # invocation would have written to stdout, so the parsing below is shared
    # verbatim between the two sources and cannot drift. `served` is False
    # whenever the in-process path cannot serve the call (jpype absent, jar
    # unresolvable, a different OPSIN version requested, an embedded newline,
    # a Java-side error) -- we then fall through to the subprocess exactly as
    # before, so correctness never depends on the optimization.
    stdout_text: Optional[str] = None
    served = False
    try:
        from ..jvm_bridge import opsin_stdout
        stdout_text, served = opsin_stdout(name, allow_radicals=allow_radicals,
                                           jar_path=jar_path)
    except ImportError:  # pragma: no cover - jvm_bridge always present
        served = False

    if not served:
        try:
            result = subprocess.run(
                ["java", *JVM_HYGIENE_FLAGS, "-jar", jar_path,
                 *(["-r"] if allow_radicals else []), "-osmi"],
                input=name,
                capture_output=True,
                text=True,
                timeout=15,
            )
            stdout_text = result.stdout
        except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
            return None

    lines = (stdout_text or "").strip().split("\n")
    out = lines[-1].strip() if lines else ""

    if not out:
        return None
    if "could not be interpreted" in out.lower():
        return None
    if "unsure of the meaning" in out.lower():
        return None

    return out


_AV_LINE_RE = re.compile(r"^(\S+)\s+\|\$_AV:(.*)\$\|\s*$")
_AV_TOKEN_RE = re.compile(r"^(\d+)('*)([a-z]?)$")

# A locant token as OPSIN's ``$_AV`` field spells it, re-typed for the stereo
# map format the injector accepts (int / (int, "'") tuple / '<int><letter>'
# string / (int, "'", 'a') tuple). See rules/stereochemistry.py
# _render_locant_token + _composite_locant_sort_key.
Locant = Union[int, str, Tuple]


def _parse_av_token(tok: str) -> Optional[Locant]:
    """Convert one OPSIN ``$_AV`` locant token to the stereo-map format.

    ``'1'`` -> 1 ; ``"1'"`` -> (1, "'") ; ``'7a'`` -> '7a' ;
    ``"3'a"`` -> (3, "'", 'a'). Returns None for anything unrecognised
    (a compound/bridge locant OPSIN may emit) — the caller drops it, so a
    stereocentre with an unmappable locant loses its descriptor (missing beats
    wrong), never gets a fabricated one."""
    m = _AV_TOKEN_RE.match(tok)
    if not m:
        return None
    n = int(m.group(1))
    primes, letter = m.group(2), m.group(3)
    if not primes and not letter:
        return n
    if primes and not letter:
        return (n, primes)
    if letter and not primes:
        return f"{n}{letter}"
    return (n, primes, letter)


class OpsinUnavailable(Exception):
    """OPSIN could not answer a call: the in-process path could not serve it and the
    subprocess timed out, could not start, or exited non-zero (the JVM did not start or
    crashed; OPSIN exits 0 on a name it rejects). That is a state of this process at this
    moment, not a property of the name, so no memo keeps it (the memo's contract is that
    the key determines the value, ``assembly.memo.pure_cache_or_compute``)."""


def _extended_smiles(name: str, jar_version: str = "2.9.0", allow_radicals: bool = False) -> Optional[str]:
    """OPSIN ``-o extendedsmi`` output line for *name* (in-process fast path;
    subprocess fallback only when the in-process path cannot serve the call), or
    None if OPSIN rejected the name / was unavailable. Memoised per name inside the
    naming scope (Lever A, 2026-09-12): the stereo re-anchor asks for the same name
    several times per molecule, and a definitive rejection used to start a fresh
    3.5 s Java process that printed the same empty line. A call OPSIN could not
    answer (``OpsinUnavailable``) also gives None but is not memoised, so the next
    call for the name asks OPSIN again. ``allow_radicals`` reads with OPSIN's ``-r``,
    for the name of a structure with radical electrons (``validation/read_back_policy.py``)."""
    try:
        return extended_smiles_or_unavailable(name, jar_version, allow_radicals)
    except OpsinUnavailable:
        return None


def extended_smiles_or_unavailable(name: str, jar_version: str = "2.9.0",
                                   allow_radicals: bool = False) -> Optional[str]:
    """``_extended_smiles``, except that a call OPSIN could not answer raises
    ``OpsinUnavailable`` instead of returning None: for a caller that keeps its own memo
    of what it builds from the answer (``rules.bridged_fused_pin.fusion_names``), which
    must not remember a transient failure either. The answers (a line, or None for a
    rejected name or an absent jar) are memoised as in ``_extended_smiles``."""
    # Perf lever A8: a pure function of (name, jar_version, allow_radicals) -> process-wide. The key of
    # the closed-shell reading is the one it always had.
    from ..assembly.memo import pure_cache_or_compute
    key = (name, jar_version, True) if allow_radicals else (name, jar_version)
    return pure_cache_or_compute("opsin_extended_smiles", key,
                                 lambda: _extended_smiles_uncached(name, jar_version, allow_radicals))


def _extended_smiles_uncached(name: str, jar_version: str = "2.9.0", allow_radicals: bool = False) -> Optional[str]:
    jar_path = _find_opsin_jar(jar_version)
    if jar_path is None:
        return None
    if allow_radicals:
        text, served = opsin_extended_smiles(name, jar_path=jar_path, allow_radicals=True)
    else:
        text, served = opsin_extended_smiles(name, jar_path=jar_path)   # module-level import (monkeypatchable)
    if served:
        return None if text == REJECTED else text
    try:
        result = subprocess.run(
            ["java", *JVM_HYGIENE_FLAGS, "-jar", jar_path, *(["-r"] if allow_radicals else []), "-o", "extendedsmi"],
            input=name, capture_output=True, text=True, timeout=15,
        )
    except (subprocess.TimeoutExpired, FileNotFoundError, OSError) as exc:
        # raised, not returned: the memo stores nothing when its compute function raises
        raise OpsinUnavailable(f"OPSIN subprocess failed for {name!r}: {type(exc).__name__}") from exc
    if result.returncode != 0:
        # the JVM did not start or crashed (e.g. out of memory under load): no answer, not a
        # rejection, which OPSIN reports with exit status 0 and an empty line
        raise OpsinUnavailable(f"OPSIN subprocess exited {result.returncode} for {name!r}")
    lines = (result.stdout or "").strip().split("\n")
    out = lines[-1].strip() if lines else ""
    if not out or "could not be interpreted" in out.lower():
        return None
    return out


def _reads_radicals(mol) -> bool:
    """True when the name of ``mol`` is read with OPSIN's ``-r``: inside the radical offer
    (``read_back_policy.radical_last_resort``) and for a structure with radical electrons. A name with a free
    valence does not parse without it, and every other caller reads as it always did."""
    from .read_back_policy import radical_last_resort_active
    return radical_last_resort_active() and any(a.GetNumRadicalElectrons() > 0 for a in mol.GetAtoms())


def opsin_atom_locant_map(
    name: str, mol, jar_version: str = "2.9.0",
) -> Optional[Dict[int, Locant]]:
    """Re-anchor an IUPAC *name*'s numbering onto *mol*'s atoms via OPSIN.

    Parses *name* with ``-o extendedsmi`` to obtain OPSIN's OWN per-atom locants
    (the authoritative numbering the name will be read back with), then maps
    those atoms onto *mol* by constitutional (stereo-insensitive) subgraph
    isomorphism.  Returns ``{mol_atom_idx: locant_token}`` (tokens in the
    injector's accepted format) or None when it cannot be built (OPSIN
    unavailable/rejecting, atom-count/parse mismatch, or no isomorphism).

    This is the ``re-anchor + audit`` primitive (the contributor guide a project rule): the
    map is derived FROM the name+structure, never trusted from a builder's
    internal numbering, and the caller RT-verifies any name decorated with it.

    Memoised for the naming call (``assembly.memo``) on the name, the indexed graph of *mol* and whether the name is
    read with OPSIN's ``-r`` (:func:`_reads_radicals`: inside the radical offer only, where a name with a free valence
    parses and outside it does not): one naming asks for the map of one name on one molecule many times, and each
    answer ranks up to 100,000 matches.
    """
    if mol is None:
        return None
    from ..assembly.memo import cache_or_compute
    graph = (tuple((a.GetAtomicNum(), a.GetFormalCharge(), a.GetIsotope(), int(a.GetChiralTag()),
                    a.GetTotalNumHs(), a.GetNumRadicalElectrons()) for a in mol.GetAtoms()),
             tuple((b.GetBeginAtomIdx(), b.GetEndAtomIdx(), int(b.GetBondType()), int(b.GetStereo()),
                    tuple(b.GetStereoAtoms())) for b in mol.GetBonds()))
    allow_radicals = _reads_radicals(mol)
    return cache_or_compute("opsin_atom_locant_map", (name, jar_version, graph, allow_radicals),
                            lambda: _opsin_atom_locant_map(name, mol, jar_version, allow_radicals))


def _opsin_atom_locant_map(name: str, mol, jar_version: str, allow_radicals: bool) -> Optional[Dict[int, Locant]]:
    """:func:`opsin_atom_locant_map` computed; ``allow_radicals``: a structure with radical electrons is read with
    OPSIN's -r (validation/read_back_policy.py), in the radical offer."""
    ext = (_extended_smiles(name, jar_version=jar_version, allow_radicals=True) if allow_radicals
           else _extended_smiles(name, jar_version=jar_version))
    if not ext:
        return None
    m = _AV_LINE_RE.match(ext.strip())
    if not m:
        return None
    smi_part, av = m.group(1), m.group(2)
    tokens = av.split(";")
    try:
        from rdkit import Chem
        omol = Chem.MolFromSmiles(smi_part)
    except ImportError:  # pragma: no cover
        return None
    if omol is None or len(tokens) > omol.GetNumAtoms():
        return None
    # The atom-value list ends at the last atom that has a label: the explicit isotopic hydrogens that
    # OPSIN writes after the atom they stand on ('[2H]' of '(2-2H)', '(2H3)methyl') have none, so a name
    # with an isotope descriptor has a list shorter than its atom count, and the atoms past the end have
    # no locant. Read as a length mismatch it left every labelled name without a map, and with it without
    # the stereo that is composed onto it (``rules.stereochemistry.inject_stereo_reanchored_rt_gated``).
    tokens = tokens + [""] * (omol.GetNumAtoms() - len(tokens))
    # Constitutional isomorphism onto the input graph (chirality ignored — the
    # locants are constitutional; the stereo layer is what we are re-deriving).
    #
    # DETERMINISM (a review -P2 F2 / a project rule): a symmetric molecule has more
    # than one automorphism, and ``GetSubstructMatch`` returns an ARBITRARY one
    # whose choice depends on the input atom order — so two SMILES spellings of,
    # e.g., meso-butane-2,3-diol would map the OPSIN locants onto different atoms
    # and yield different R/S descriptors. Both round-trip (0-wrong holds) but the
    # output is not deterministic. Enumerate the automorphisms and pick the one
    # canonical under ``CanonicalRankAtoms`` (an atom-order-INVARIANT total order),
    # so the same molecule always yields the same locant map regardless of how its
    # SMILES was written.
    # ``omol`` comes in OPSIN's atom order: matched in its canonical order, or a molecule with many symmetric leaf
    # groups never returns (``perception.substructure``)
    import numpy as np

    from ..perception.substructure import ordered_match_array
    matches = ordered_match_array(mol, omol, uniquify=False, max_matches=100_000)
    if not len(matches):
        return None
    if len(matches) == 1:
        match = tuple(matches[0].tolist())
    else:
        # the match whose ranks, read in the atom order of ``omol``, are lowest (lexicographically)
        ranks = np.asarray(list(Chem.CanonicalRankAtoms(mol, breakTies=True)), dtype=np.intp)[matches]
        match = tuple(matches[np.lexsort(ranks.T[::-1])[0]].tolist())
    result: Dict[int, Locant] = {}
    for opsin_idx, mol_idx in enumerate(match):
        loc = _parse_av_token(tokens[opsin_idx].strip())
        if loc is not None:
            result[mol_idx] = loc
    return result or None


def opsin_roundtrip_check(
    smiles: str, name: str, jar_version: str = "2.9.0"
) -> dict:
    """Full round-trip validation: name -> OPSIN -> SMILES -> InChI comparison.

    Args:
        smiles: Original SMILES string.
        name: Generated IUPAC name to validate.
        jar_version: OPSIN version to use.

    Returns:
        Dict with keys:
            - passed: bool -- True if InChI matches
            - opsin_smiles: str or None -- SMILES from OPSIN
            - inchi_match: bool -- whether InChI strings match
            - error: str or None -- error description if failed
    """
    result = {
        "passed": False,
        "opsin_smiles": None,
        "inchi_match": False,
        "error": None,
    }

    # 1. Parse name with OPSIN (in the radical offer, a structure with radical electrons is read with -r:
    #    validation/read_back_policy.py)
    from rdkit import Chem
    from ..perception.molcache import parse_smiles
    input_mol = parse_smiles(smiles)
    radical_reading = input_mol is not None and _reads_radicals(input_mol)
    if radical_reading:
        opsin_smiles = opsin_parse(name, jar_version=jar_version, allow_radicals=True)
    else:
        opsin_smiles = opsin_parse(name, jar_version=jar_version)
    if opsin_smiles is None:
        result["error"] = "opsin_parse_failed"
        return result

    result["opsin_smiles"] = opsin_smiles

    # 2. Convert both SMILES to InChI using RDKit
    try:
        from rdkit import Chem
        from ..perception.molcache import parse_smiles
        from rdkit.Chem.inchi import MolToInchi

        # Original SMILES -> InChI
        mol_orig = parse_smiles(smiles)
        if mol_orig is None:
            result["error"] = "invalid_original_smiles"
            return result
        inchi_orig = MolToInchi(mol_orig)

        # OPSIN SMILES -> InChI
        mol_opsin = parse_smiles(opsin_smiles)
        if mol_opsin is None:
            result["error"] = "invalid_opsin_smiles"
            return result
        inchi_opsin = MolToInchi(mol_opsin)

        # 3. Compare InChI strings
        if inchi_orig and inchi_opsin and inchi_orig == inchi_opsin:
            result["inchi_match"] = True
            result["passed"] = True
            # the InChI drops the hydrogens of a hypervalent halogen (validation/key_blind_hydrogens.py)
            from .key_blind_hydrogens import key_blind_hydrogen_verdict
            from .axis_identity import key_blind_verdict  # a double bond, or a biaryl axis (axis_identity.py)
            if key_blind_hydrogen_verdict(smiles, opsin_smiles) == "mismatch":
                result["passed"] = False
                result["error"] = "hydrogen_mismatch"
            # nor some double-bond configurations (an amidine C=N; validation/key_blind_double_bonds.py)
            elif key_blind_verdict(smiles, opsin_smiles, name) == "mismatch":
                result["passed"] = False
                result["error"] = "double_bond_configuration_mismatch"
            # nor does it see the radical graph: 'but-3-en-2-yl' parses to C[CH]C=C, which has the key of [CH2]C=CC
            # (validation/radical_identity.py, which includes the check above)
            elif radical_reading:
                from .radical_identity import radical_identity_verdict
                if radical_identity_verdict(smiles, opsin_smiles) == "mismatch":
                    result["passed"] = False
                    result["error"] = "radical_graph_mismatch"
        else:
            result["error"] = "inchi_mismatch"

    except ImportError:
        result["error"] = "rdkit_not_available"
    except Exception as e:
        # a check that raises after the key matched decides nothing: fail closed
        result["passed"] = False
        result["error"] = f"comparison_error: {str(e)}"

    return result


def opsin_parse_both_versions(name: str) -> dict:
    """Cross-validate name against OPSIN 2.8.0 and 2.9.0.

    Per: Test against both versions to identify version-specific
    parsing differences.

    Args:
        name: IUPAC name to parse.

    Returns:
        Dict with keys:
            - str or None -- SMILES from OPSIN 2.8.0
            - str or None -- SMILES from OPSIN 2.9.0
            - agree: bool -- whether both versions produce the same result
    """
    v28 = opsin_parse(name, jar_version="2.8.0")
    v29 = opsin_parse(name, jar_version="2.9.0")

    # Both None = agree (both failed); both same string = agree
    agree = v28 == v29

    return {
        "v28": v28,
        "v29": v29,
        "agree": agree,
    }
