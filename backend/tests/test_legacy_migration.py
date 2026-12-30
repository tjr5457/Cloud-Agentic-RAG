from types import SimpleNamespace
from typing import Any, Dict, List

from app.core.rbac import Role
from scripts.reclassify_legacy_vectors import (
    audit_or_reclassify,
    is_unclassified,
)


class FakeIndex:
    def __init__(self, namespaces: Dict[str, Dict[str, Dict[str, Any]]]):
        self.namespaces = namespaces
        self.updates: List[Dict[str, Any]] = []

    def list(self, namespace=None):
        yield list(self.namespaces.get(namespace, {}).keys())

    def fetch(self, ids, namespace=None):
        vectors = {}
        for vector_id in ids:
            if vector_id in self.namespaces.get(namespace, {}):
                vectors[vector_id] = SimpleNamespace(
                    id=vector_id,
                    metadata=self.namespaces[namespace][vector_id],
                )
        return SimpleNamespace(vectors=vectors)

    def update(self, id, set_metadata=None, namespace=None):
        self.updates.append(
            {"id": id, "set_metadata": set_metadata, "namespace": namespace}
        )
        self.namespaces[namespace][id].update(set_metadata or {})
        return {}


def test_is_unclassified_detects_missing_and_invalid_levels():
    assert is_unclassified({})
    assert is_unclassified({"access_level": None})
    assert is_unclassified({"access_level": ""})
    assert is_unclassified({"access_level": "superuser"})
    assert not is_unclassified({"access_level": "employee"})
    assert not is_unclassified({"access_level": "MANAGER"})


def test_audit_is_read_only_by_default():
    index = FakeIndex(
        {
            "ns-a": {
                "legacy-1": {"source": "old"},
                "invalid-1": {"access_level": "unknown"},
                "valid-1": {"access_level": "employee"},
            },
            "ns-b": {
                "legacy-2": {},
            },
        }
    )

    summary = audit_or_reclassify(index, ["ns-a", "ns-b"], sample_limit=10)

    assert summary["applied"] is False
    assert summary["scanned"] == 4
    assert summary["unclassified"] == 3
    assert summary["updated"] == 0
    assert index.updates == []
    assert set(summary["namespaces"]["ns-a"]["sample_unclassified_ids"]) == {
        "legacy-1",
        "invalid-1",
    }
    assert summary["namespaces"]["ns-b"]["sample_unclassified_ids"] == ["legacy-2"]


def test_apply_requires_explicit_level():
    index = FakeIndex({"ns-a": {"legacy-1": {}}})

    try:
        audit_or_reclassify(index, ["ns-a"], apply=True)
    except ValueError:
        pass
    else:
        raise AssertionError("apply without target_level must fail")

    assert index.updates == []


def test_apply_only_updates_unclassified_vectors():
    index = FakeIndex(
        {
            "ns-a": {
                "legacy-1": {"source": "old"},
                "invalid-1": {"access_level": "bad"},
                "valid-1": {"access_level": "manager"},
            }
        }
    )

    summary = audit_or_reclassify(
        index,
        ["ns-a"],
        target_level=Role.ADMIN,
        apply=True,
        batch_size=2,
    )

    assert summary["unclassified"] == 2
    assert summary["updated"] == 2
    updated_ids = {entry["id"] for entry in index.updates}
    assert updated_ids == {"legacy-1", "invalid-1"}
    assert all(
        entry["set_metadata"] == {"access_level": "admin"}
        for entry in index.updates
    )
    assert index.namespaces["ns-a"]["valid-1"] == {"access_level": "manager"}
    assert index.namespaces["ns-a"]["legacy-1"]["access_level"] == "admin"
