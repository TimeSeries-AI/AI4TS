"""Artifact semantic versions and nonbinding producer provenance."""

import hashlib
import re
from pathlib import Path

from ai4ts.refusals import refusal
from ai4ts.version import __version__

LEGACY_NOTICE = "This artifact predates semantic versions. Its recorded producer is shown for provenance."


def code_sha256():
    """Keep the original preparation digest algorithm for legacy execution."""
    digest = hashlib.sha256()
    root = Path(__file__).parents[2]
    for path in sorted(root.rglob("*.py")):
        digest.update(str(path.relative_to(root)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def producer_provenance():
    import numpy as np
    import pandas as pd

    return {
        "code_sha256": code_sha256(),
        "package_version": __version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
    }


def is_sha256(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def require_version(identity, versions, remedy):
    version = identity.get("semantic_version")
    if version not in versions:
        raise ValueError(f"Unsupported semantic version {version!r}. {remedy}")
    producer = identity.get("producer")
    if (
        not isinstance(producer, dict)
        or not is_sha256(producer.get("code_sha256"))
        or any(not isinstance(producer.get(key), str) for key in ("package_version", "numpy", "pandas"))
    ):
        raise refusal(
            ValueError(f"Invalid producer provenance. {remedy}"),
            "PRODUCER_IDENTITY_INVALID",
            variant="recover",
            message="The saved producer identity is missing or invalid.",
            details={"field": "producer"},
        )


def preparation_plan_identity(plan, current, known, remedy, verify):
    if "semantic_version" in plan or "producer" in plan:
        require_version(plan, known if verify else (current,), remedy)
        return {"semantic_version": plan["semantic_version"], "producer": plan["producer"]}
    legacy = plan.get("implementation")
    if (
        not isinstance(legacy, dict)
        or not is_sha256(legacy.get("code_sha256"))
        or any(not isinstance(legacy.get(key), str) for key in ("schema", "pandas", "numpy"))
    ):
        raise refusal(
            ValueError(f"Invalid legacy implementation identity. {remedy}"),
            "PRODUCER_IDENTITY_INVALID",
            variant="recover",
            message="The saved producer identity is missing or invalid.",
            details={"field": "implementation"},
        )
    if not verify and legacy["code_sha256"] != code_sha256():
        raise ValueError(f"Legacy plan code differs. {remedy}")
    return {"implementation": legacy}


def verified_result_identity(saved, planned, legacy_version, legacy_producer):
    """Bind result semantics to the saved plan while allowing different producers."""
    if "semantic_version" not in saved and "producer" not in saved and "semantic_version" not in planned:
        return {"producer": legacy_producer, "notices": [LEGACY_NOTICE]}
    version = planned.get("semantic_version", legacy_version)
    require_version(saved, (version,), "Use the original verified result artifacts.")
    return {"semantic_version": version, "producer": saved["producer"]}
