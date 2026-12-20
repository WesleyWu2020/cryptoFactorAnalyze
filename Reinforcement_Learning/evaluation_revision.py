"""Allow only the fingerprinted price-execution revision on archived freezes."""
from pathlib import Path
import json


def before_execution_revision(current):
    """Recover the prior evaluator fingerprints without ignoring unrelated changes."""
    path = Path(__file__).with_name("execution_price_revision.json")
    if not path.is_file():
        return current
    receipt = json.loads(path.read_text(encoding="utf-8"))
    result = dict(current)
    for key, revision in receipt["sources"].items():
        if key not in current or current[key] != revision["after"]:
            continue
        if revision["before"] is None:
            del result[key]
        else:
            result[key] = revision["before"]
    return result
