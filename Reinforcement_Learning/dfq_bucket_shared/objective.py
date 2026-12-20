"""Window-bucketed economic signatures with independent seed-support accounting."""
from __future__ import annotations

from copy import deepcopy

from Reinforcement_Learning.dfq_improvements.syntax import canonical
from Reinforcement_Learning.dfq_net_consensus.objective import LEAF_FAMILY, build_prior
from Reinforcement_Learning.grammar import Node

WINDOW_BINS = ((1, 5), (6, 20), (21, 60), (61, 120))


def window_label(value):
    if type(value) is not int:
        return str(value)
    for low, high in WINDOW_BINS:
        if low <= value <= high:
            return f"W{low:03d}_{high:03d}"
    return f"N:{value}"


def bucket_signature(node: Node) -> str:
    """Preserve operators/economic leaves but replace numeric windows by fixed bins."""
    node = canonical(node)
    if not node.args:
        return f"F:{LEAF_FAMILY.get(node.name, 'other')}"
    args = ",".join(bucket_signature(arg) if isinstance(arg, Node) else window_label(arg)
                    for arg in node.args)
    return f"{node.name}({args})"


def bucket_record(record):
    """Attach a bucket signature without changing any frozen economic measurement."""
    result = deepcopy(record)
    result["consensus"] = {**result.get("consensus", {}), "signature": result["bucket_signature"]}
    return result


def independent_bucket_prior(records):
    """Build support solely from independent-search records carrying bucket_signature."""
    return build_prior([bucket_record(record) for record in records])
