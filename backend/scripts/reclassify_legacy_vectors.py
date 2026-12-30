"""Audit and reclassify Pinecone vectors with missing/invalid access metadata.

Examples (run from the backend directory):
    ..\\.venv\\Scripts\\python.exe -m scripts.reclassify_legacy_vectors
    ..\\.venv\\Scripts\\python.exe -m scripts.reclassify_legacy_vectors --apply --level admin

The default mode is a read-only audit. ``--apply`` requires an explicit
``--level`` so legacy content is never silently exposed to a broader role.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

_BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(_BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(_BACKEND_ROOT))

from app.core.config import get_settings  # noqa: E402
from app.core.rbac import Role  # noqa: E402
from app.services.vectorstore import VectorStoreService  # noqa: E402


def is_unclassified(metadata: Optional[Dict[str, Any]]) -> bool:
    """Return True when metadata has no valid access_level classification."""
    raw = (metadata or {}).get("access_level")
    if raw is None:
        return True
    try:
        Role(str(raw).strip().lower())
    except ValueError:
        return True
    return False


def _metadata_from_vector(vector: Any) -> Dict[str, Any]:
    if isinstance(vector, dict):
        return vector.get("metadata") or {}
    return getattr(vector, "metadata", None) or {}


def _iter_batches(iterable: Iterable[str], size: int) -> Iterable[List[str]]:
    batch: List[str] = []
    for item in iterable:
        batch.append(item)
        if len(batch) >= size:
            yield batch
            batch = []
    if batch:
        yield batch


def audit_or_reclassify(
    index: Any,
    namespaces: Sequence[str],
    *,
    target_level: Optional[Role] = None,
    apply: bool = False,
    batch_size: int = 100,
    sample_limit: int = 5,
) -> Dict[str, Any]:
    """Audit (and optionally update) unclassified vectors in the namespaces."""
    if apply and target_level is None:
        raise ValueError("target_level is required when apply=True")

    summary: Dict[str, Any] = {
        "applied": apply,
        "target_level": target_level.value if target_level else None,
        "scanned": 0,
        "unclassified": 0,
        "updated": 0,
        "namespaces": {},
    }

    for namespace in namespaces:
        ns_summary: Dict[str, Any] = {
            "scanned": 0,
            "unclassified": 0,
            "updated": 0,
            "sample_unclassified_ids": [],
        }
        all_ids: List[str] = []
        for id_batch in index.list(namespace=namespace):
            all_ids.extend(str(vector_id) for vector_id in id_batch)
        for batch in _iter_batches(all_ids, max(1, batch_size)):
            response = index.fetch(ids=batch, namespace=namespace)
            vectors = getattr(response, "vectors", None)
            if vectors is None and isinstance(response, dict):
                vectors = response.get("vectors", {})
            vectors = vectors or {}
            for vector_id in batch:
                vector = vectors.get(vector_id)
                if vector is None:
                    continue
                ns_summary["scanned"] += 1
                if not is_unclassified(_metadata_from_vector(vector)):
                    continue
                ns_summary["unclassified"] += 1
                if len(ns_summary["sample_unclassified_ids"]) < sample_limit:
                    ns_summary["sample_unclassified_ids"].append(vector_id)
                if apply and target_level is not None:
                    index.update(
                        id=vector_id,
                        set_metadata={"access_level": target_level.value},
                        namespace=namespace,
                    )
                    ns_summary["updated"] += 1
        summary["scanned"] += ns_summary["scanned"]
        summary["unclassified"] += ns_summary["unclassified"]
        summary["updated"] += ns_summary["updated"]
        summary["namespaces"][namespace] = ns_summary

    return summary


def _namespace_names(stats: Any) -> List[str]:
    namespaces = getattr(stats, "namespaces", None)
    if namespaces is None and isinstance(stats, dict):
        namespaces = stats.get("namespaces", {})
    return sorted((namespaces or {}).keys())


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit or reclassify Pinecone vectors missing/invalid access_level metadata."
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Update unclassified vectors in Pinecone (default is read-only audit).",
    )
    parser.add_argument(
        "--level",
        choices=[role.value for role in Role],
        default=None,
        help="Target access_level to apply to unclassified vectors; required with --apply.",
    )
    parser.add_argument(
        "--namespace",
        action="append",
        dest="namespaces",
        default=None,
        help="Limit to a namespace (repeatable). Defaults to all namespaces in the index.",
    )
    parser.add_argument("--batch-size", type=int, default=100)
    args = parser.parse_args(argv)

    if args.apply and not args.level:
        parser.error("--level is required when using --apply")

    settings = get_settings()
    store = VectorStoreService(settings=settings)
    index_name = store.ensure_index()
    index = store.client.Index(index_name)
    stats = index.describe_index_stats()
    namespaces = sorted(set(args.namespaces)) if args.namespaces else _namespace_names(stats)
    if not namespaces:
        namespaces = [settings.pinecone_namespace]

    summary = audit_or_reclassify(
        index,
        namespaces,
        target_level=Role(args.level) if args.level else None,
        apply=args.apply,
        batch_size=args.batch_size,
    )
    summary["index_name"] = index_name
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
