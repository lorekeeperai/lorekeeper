"""Reading a space's declared identities without reading its components.

Discovery reads one of these per hyperspace member, so the read has to be cheap
in bytes rather than merely in objects. Two things make that true and both are
pinned here: the declared identities serialize *ahead* of ``components``, and the
backends fetch only the prefix they live in.

The serialization-order test is the load-bearing one. Nothing else in the code
constrains field order, so a future reorder would silently turn a 2 KB read into
a whole-knowledge-base one with every test still green.
"""

from typing import Dict, List, Optional

import pytest
from botocore.exceptions import ClientError

from lorekeeper.models.schema import Component, KnowledgeBase, SpaceDeclarations
from lorekeeper.storage.local_storage import LocalStorage
from lorekeeper.storage.s3_storage import (DECLARATION_PREFIX_BYTES,
    S3Storage,
    declarations_from_prefix,
)

_SPACE = "ts-common@master"


class _RangedS3API:
    """A boto3 ``s3`` stand-in that honours ``Range`` and counts bytes served."""

    def __init__(self):
        self.objects: Dict[str, bytes] = {}
        self.bytes_served: List[int] = []

    def put_object(self, *, Bucket, Key, Body, **kwargs):
        self.objects[Key] = Body
        return {}

    def get_object(self, *, Bucket, Key, Range=None, **kwargs):
        if Key not in self.objects:
            raise ClientError({"Error": {"Code": "NoSuchKey", "Message": "missing"}}, "GetObject"
            )
        body = self.objects[Key]
        if Range is not None:
            first, last = Range.removeprefix("bytes=").split("-")
            body = body[int(first):int(last) + 1]
        self.bytes_served.append(len(body))
        return {"Body": _Body(body), "Metadata": {}}


class _Body:
    def __init__(self, payload: bytes):
        self._payload = payload

    def read(self) -> bytes:
        return self._payload


def _kb(component_count: int = 1, namespaces: Optional[List[str]] = None) -> KnowledgeBase:
    """A knowledge base with declared identities and `component_count` components."""
    return KnowledgeBase(space_id=_SPACE,
        repo_url="https://github.com/FudanSELab/ts-common.git",
        commit_sha="deadbeef",
        service_name="ts-common-service",
        package_namespaces=["edu.fudan.common.entity"] if namespaces is None else namespaces,
        components=[
            Component(id=f"{_SPACE}::edu.fudan.common.entity.Trip{i}",
                type="class",
                name=f"Trip{i}",
                qualified_name=f"edu.fudan.common.entity.Trip{i}",
                file_path=f"src/main/java/edu/fudan/common/entity/Trip{i}.java",
                start_line=1,
                language="java",
                space_id=_SPACE,
            )
            for i in range(component_count)
        ],
    )


@pytest.fixture
def s3(monkeypatch) -> _RangedS3API:
    api = _RangedS3API()
    monkeypatch.setattr("lorekeeper.storage.s3_storage.boto3.client", lambda *a, **kw: api)
    return api


# --- the order the cost argument depends on --------------------------------


def test_declared_identities_serialize_ahead_of_the_components():
    """A ranged read only works if the declarations are at the front of the object.

    This is a claim about the storage layout, so it is asserted on the serialized
    bytes rather than on the model: reordering the fields is what would break it.
    """
    raw = _kb(component_count=3).model_dump_json(indent=2)

    assert 0 < raw.index('"service_name"') < raw.index('"components"')
    assert 0 < raw.index('"package_namespaces"') < raw.index('"components"')
    assert 0 < raw.index('"kind"') < raw.index('"components"')
    assert 0 < raw.index('"owners"') < raw.index('"components"')
    # And within the prefix a declaration read actually fetches.
    assert raw.index('"components"') < DECLARATION_PREFIX_BYTES


def test_a_declaration_read_pays_for_the_prefix_not_the_components(s3: _RangedS3API):
    """The read that runs per hyperspace member must not scale with the graph."""
    storage = S3Storage(bucket_name="kb", region="us-east-1")
    storage.write_knowledge_base(_kb(component_count=500))
    full_size = len(s3.objects[f"spaces/{_SPACE}/knowledge_base.json"])
    s3.bytes_served.clear()

    declared = storage.read_declarations(_SPACE)

    # `repo_url` joined the declared shape (a module source resolves off it).
    assert declared == SpaceDeclarations(space_id=_SPACE,
        service_name="ts-common-service",
        package_namespaces=["edu.fudan.common.entity"],
        repo_url="https://github.com/FudanSELab/ts-common.git",
    )
    assert s3.bytes_served == [DECLARATION_PREFIX_BYTES]
    assert full_size > 10 * DECLARATION_PREFIX_BYTES, "the corpus KB must be the big one"


def test_a_declaration_longer_than_the_prefix_falls_back_to_the_whole_object(s3: _RangedS3API
):
    """Wrong data is not an acceptable price for a cheap read.

    A space declaring hundreds of namespaces pushes ``components`` past the prefix,
    so the prefix holds a truncated list - and returning that would silently
    under-report what the space provides.
    """
    namespaces = [f"edu.fudan.common.generated.package{i:04d}" for i in range(200)]
    storage = S3Storage(bucket_name="kb", region="us-east-1")
    storage.write_knowledge_base(_kb(namespaces=namespaces))
    s3.bytes_served.clear()

    declared = storage.read_declarations(_SPACE)

    assert declared is not None
    assert declared.package_namespaces == namespaces
    assert len(s3.bytes_served) == 2, "the truncated prefix, then the full read"


def test_a_prefix_that_stops_before_the_components_key_is_refused():
    """The parser reports "unknown", never a half-read declaration."""
    raw = _kb().model_dump_json(indent=2)
    truncated = raw[: raw.index('"package_namespaces"') + 20]

    assert declarations_from_prefix(_SPACE, truncated) is None
    assert declarations_from_prefix(_SPACE, raw) is not None


def test_an_object_written_before_kind_and_owners_reads_as_an_unowned_code_space():
    """Every knowledge base already in the store predates the two keys.

    Their absence must read as the defaults - `code`, and an empty owner list,
    not a guess - or the first declaration read after an upgrade would fail on
    the whole existing corpus.
    """
    raw = _kb().model_dump_json(indent=2)
    pre_slice = "\n".join(line for line in raw.splitlines()
        if '"kind"' not in line and '"owners"' not in line
    )

    declared = declarations_from_prefix(_SPACE, pre_slice)

    assert declared is not None
    assert declared.kind == "code"
    assert declared.owners == []


def test_a_null_kind_or_owners_reads_as_the_default_not_a_parse_error():
    """A `null` written by some other tool is read as the default."""
    raw = _kb().model_dump_json(indent=2)
    nulled = raw.replace('"kind": "code"', '"kind": null').replace('"owners": []', '"owners": null'
    )

    declared = declarations_from_prefix(_SPACE, nulled)

    assert declared is not None
    assert declared.kind == "code"
    assert declared.owners == []


def test_a_declared_identity_absent_from_the_object_reads_as_unset(s3: _RangedS3API):
    """`exclude_none` drops an undeclared `service_name`; that is not a parse error."""
    storage = S3Storage(bucket_name="kb", region="us-east-1")
    kb = _kb()
    kb.service_name = None
    storage.write_knowledge_base(kb)

    declared = storage.read_declarations(_SPACE)

    assert declared is not None
    assert '"service_name"' not in s3.objects[f"spaces/{_SPACE}/knowledge_base.json"].decode()
    assert declared.service_name is None
    assert declared.package_namespaces == ["edu.fudan.common.entity"]


def test_a_skipped_placeholder_name_is_a_declared_field_inside_the_prefix(s3: _RangedS3API):
    """The hole a space's declared name held rides the declaration read.

    A declared fact, so it sits with the other declared fields ahead of
    `components` and costs no read beyond the prefix discovery already pays for.
    """
    kb = _kb(component_count=500)
    kb.service_name_placeholder = "${SERVICE_NAME}"
    raw = kb.model_dump_json(indent=2)
    assert 0 < raw.index('"service_name_placeholder"') < raw.index('"components"')

    storage = S3Storage(bucket_name="kb", region="us-east-1")
    storage.write_knowledge_base(kb)
    s3.bytes_served.clear()

    declared = storage.read_declarations(_SPACE)

    assert declared is not None
    assert declared.service_name_placeholder == "${SERVICE_NAME}"
    assert s3.bytes_served == [DECLARATION_PREFIX_BYTES]
    assert declared == SpaceDeclarations.of(kb)


def test_a_space_with_no_placeholder_name_writes_no_key_and_reads_none(s3: _RangedS3API):
    """`exclude_none`: every knowledge base without one is byte-identical to before."""
    storage = S3Storage(bucket_name="kb", region="us-east-1")
    storage.write_knowledge_base(_kb())

    declared = storage.read_declarations(_SPACE)

    body = s3.objects[f"spaces/{_SPACE}/knowledge_base.json"].decode()
    assert '"service_name_placeholder"' not in body
    assert declared is not None and declared.service_name_placeholder is None


# --- one surface, two backends ---------------------------------------------


def test_a_missing_space_declares_nothing_on_either_backend(s3: _RangedS3API, tmp_path):
    assert S3Storage(bucket_name="kb", region="us-east-1").read_declarations("absent") is None
    assert LocalStorage(tmp_path).read_declarations("absent") is None


def test_both_backends_read_the_same_declarations(s3: _RangedS3API, tmp_path):
    """A tree copied to a bucket must discover the same identities either way."""
    kb = _kb(component_count=200)
    s3_store = S3Storage(bucket_name="kb", region="us-east-1")
    local = LocalStorage(tmp_path)
    s3_store.write_knowledge_base(kb)
    local.write_knowledge_base(kb)

    assert s3_store.read_declarations(_SPACE) == local.read_declarations(_SPACE)
    assert local.read_declarations(_SPACE) == SpaceDeclarations.of(kb)


def test_a_local_declaration_read_reads_only_the_prefix(tmp_path, monkeypatch):
    """`LocalStorage` mirrors the ranged read rather than parsing the whole file."""
    local = LocalStorage(tmp_path)
    local.write_knowledge_base(_kb(component_count=500))

    def _refuse(*args, **kwargs):
        raise AssertionError("a declaration read must not parse the whole knowledge base")

    monkeypatch.setattr(KnowledgeBase, "model_validate_json", _refuse)

    assert local.read_declarations(_SPACE).service_name == "ts-common-service"


# --- datasources (begin) -------------------------------------------------------

from lorekeeper.models.schema import DatabaseUse  # kept in this block for U4's merge


def _with_database(kb: KnowledgeBase) -> KnowledgeBase:
    kb.databases = [
        DatabaseUse(engine="mysql",
            host_var="ORDER_MYSQL_HOST",
            port_var="ORDER_MYSQL_PORT",
            database_var="ORDER_MYSQL_DATABASE",
            source="config",
            evidence="src/main/resources/application.yml:13 spring.datasource.url",
        )
    ]
    return kb


def test_a_declared_datasource_rides_the_declaration_read(s3: _RangedS3API):
    """`databases` is declared, so it sits ahead of `components` and costs
    no read beyond the prefix - U12 joins it off this read alone."""
    kb = _with_database(_kb(component_count=500))
    raw = kb.model_dump_json(indent=2)
    assert 0 < raw.index('"databases"') < raw.index('"components"') < DECLARATION_PREFIX_BYTES

    storage = S3Storage(bucket_name="kb", region="us-east-1")
    storage.write_knowledge_base(kb)
    s3.bytes_served.clear()

    declared = storage.read_declarations(_SPACE)

    assert declared is not None
    assert declared.databases == kb.databases
    assert s3.bytes_served == [DECLARATION_PREFIX_BYTES]
    assert declared == SpaceDeclarations.of(kb)


def test_a_prefix_written_before_databases_reads_as_none_declared():
    prefix = '{"space_id": "x", "service_name": "svc", "components": []}'
    declared = declarations_from_prefix("x", prefix)
    assert declared is not None and declared.databases == []


def test_both_backends_read_the_same_datasources(s3: _RangedS3API, tmp_path):
    kb = _with_database(_kb(component_count=50))
    s3_store = S3Storage(bucket_name="kb", region="us-east-1")
    local = LocalStorage(tmp_path)
    s3_store.write_knowledge_base(kb)
    local.write_knowledge_base(kb)

    assert s3_store.read_declarations(_SPACE) == local.read_declarations(_SPACE)
    assert local.read_declarations(_SPACE).databases == kb.databases


# --- datasources (end) ---------------------------------------------------------


# --- hostnames on the prefix ----------------------------------------------------


def test_an_infra_spaces_hostnames_ride_the_prefix_on_both_backends(s3: _RangedS3API, tmp_path):
    """R43: `hostnames` is a declared identity beside `gateways`, read off
    the prefix alone, and both backends agree on it."""
    kb = _kb(component_count=200).model_copy(
        update={
            "kind": "infra",
            "gateways": ["orders-api"],
            "hostnames": ["api.trainticket.example", "static.trainticket.example"],
        }
    )
    raw = kb.model_dump_json(exclude_none=True)
    assert raw.index('"hostnames"') < raw.index('"components"')
    declared = declarations_from_prefix(_SPACE, raw[:DECLARATION_PREFIX_BYTES])
    assert declared is not None and declared.hostnames == kb.hostnames
    assert declared == SpaceDeclarations.of(kb)
    s3_store = S3Storage(bucket_name="kb", region="us-east-1")
    local = LocalStorage(tmp_path)
    s3_store.write_knowledge_base(kb)
    local.write_knowledge_base(kb)
    assert s3_store.read_declarations(_SPACE) == local.read_declarations(_SPACE) == declared
