# SPDX-License-Identifier: Apache-2.0
"""Multimodal metadata operations shared by native and legacy assembly."""
from copy import copy
from dataclasses import replace


def shift_features(features, offset):
    """Rebase item positions without changing source metadata or copying tensors.

    Always return new feature and position objects, including offset zero:
    callers may strip parent-only payloads after assembly. Encoder input data
    and masks remain immutable shared values owned by the input lifecycle.
    """
    result = []
    for feature in features:
        shifted = copy(feature)
        if feature.mm_position is not None:
            shifted.mm_position = replace(feature.mm_position,
                                          offset=feature.mm_position.offset + offset)
        result.append(shifted)
    return result
