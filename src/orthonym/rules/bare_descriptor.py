"""The bare stereodescriptor of a monosubstituted ring whose substitution cites no locant.

A stereodescriptor adds no locant (user decision 2026-12-07): descriptors are "preceded by a numerical or letter locant
... when such locants are present" (the Blue Book), so a monosubstituted oxirane is '(S)-phenyloxirane' like its
stereo-free twin 'phenyloxirane (PIN)'. Used by the ring producer of :mod:`orthonym.rules.heterocycles`.
"""
from __future__ import annotations

from .stereochemistry import format_stereodescriptor_string


def bare_ring_descriptor_ok(stereo_descriptors, locants) -> bool:
    """True when the ring's descriptors leave the symmetric-parent licence free to fire: none, or the one R/S descriptor
    of the substituted ring atom. A stereodescriptor adds no locant (user decision 2026-12-07): descriptors are
    "preceded by a numerical or letter locant ... when such locants are present" (the Blue Book), so a
    monosubstituted oxirane is '(S)-phenyloxirane' like its stereo-free twin 'phenyloxirane (PIN)'."""
    if not stereo_descriptors:
        return True
    locants = list(locants or ())
    return (len(stereo_descriptors) == 1 and len(locants) == 1
            and stereo_descriptors[0][0] == locants[0] and stereo_descriptors[0][1] in ('R', 'S', 'r', 's'))


def ring_stereo_prefix(stereo_descriptors, licence_fired: bool) -> str:
    """The descriptor block: bare ('(S)-') when the symmetric-parent licence omitted the substitution's locant (it fires
    with descriptors only through :func:`bare_ring_descriptor_ok`), else with its locants."""
    if licence_fired and len(stereo_descriptors) == 1:
        return f"({stereo_descriptors[0][1]})-"
    return format_stereodescriptor_string(stereo_descriptors)


def bare_lone_centre_block(name: str, mol, centres):
    """``name`` with its front block written bare ('(2R)-' -> '(R)-') when a parent compound whose substitutable
    hydrogens all sit on one atom omitted its locants (``centres``: that atom, the one R/S centre of the chain). The
    block must hold exactly that centre's CIP label; else None, and the caller declines: a body that cites no locant
    cannot carry a located descriptor."""
    import re
    m = re.match(r"\((\d+)([RSrs])\)-", name or "")
    if len(centres) != 1 or m is None:
        return None
    atom = mol.GetAtomWithIdx(int(centres[0]))
    if not atom.HasProp('_CIPCode') or atom.GetProp('_CIPCode') != m.group(2):
        return None
    return f"({m.group(2)})-{name[m.end():]}"
