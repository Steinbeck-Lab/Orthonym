"""The C=N of an acyclic amidine is cited with its E/Z descriptor, though the InChIKey does not encode it.

IUPAC 2013 (the Blue Book): every stereogenic unit is cited in a PIN.
"""

import pytest

from tests.support.pin_tiers import assert_pin_at_both_tiers

pytestmark = [pytest.mark.unit, pytest.mark.opsin_gate]


@pytest.mark.parametrize("smiles,name", [
    # CHANGED ASSERTED VALUES (lane bdl, 2026-12-09; were "(1Z)-N'-methylethanimidamide", "(1E)-..." and
    # "(1Z)-N,N'-dimethylethanimidamide"): the name cites no numeric locant, so the descriptor of the C=N is bare.
    # the Blue Book (heading "Descriptors 'E' and 'Z' to denote double bonds linked to heteroatoms"): "No locant
    # is required before the stereodescriptor when none is present in a name"; "... when such locants are
    # present". USER decision 2026-12-09 ("bare if no numbers"). Independent check: OPSIN's isomeric reading of the
    # name below (the key cannot see this C=N). Mutation: the literal '(1{code})-' in ``amidine_cn_descriptor``
    # fails these rows.
    ("C/C(N)=N/C", "(Z)-N'-methylethanimidamide"),
    ("C/C(N)=N\\C", "(E)-N'-methylethanimidamide"),
    ("CC(N)=NC", "N'-methylethanimidamide"),
    ("C/C(NC)=N/C", "(Z)-N,N'-dimethylethanimidamide"),
])
def test_names(smiles, name):
    assert_pin_at_both_tiers(smiles, name)
    from tests.support.rt_assert import _canon, _independent_parse
    read = _independent_parse(name, smiles)
    assert read and _canon(read) == _canon(smiles), (name, read)
