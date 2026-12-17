"""Pytest configuration and shared fixtures."""

import os
import pytest
import tempfile
from pathlib import Path

from botocore.exceptions import ClientError

from lorekeeper.models.config import (CONFIG_PATH_ENV,
    LorekeeperConfig,
)


@pytest.fixture(autouse=True)
def _no_ambient_config_file(monkeypatch, tmp_path):
    """Point config discovery at a file that does not exist.

    The config file is found relative to the working directory, so a developer's
    own one would otherwise decide what the default-asserting tests see. The
    same leak exists one layer up: exported ``LOREKEEPER_*`` variables and a
    repo-root ``.env`` sit *above* the TOML in the config precedence, so on a
    machine that actually runs Lorekeeper they would hand the default-asserting
    tests a live bucket. Only keys that are config fields are cleared -
    ``LOREKEEPER_CORPUS_DIR`` and other tooling vars in the namespace are not
    config and stay.
    """
    neutralize_ambient_config(monkeypatch, tmp_path)


# The body above, lifted out so the corpus package's guard applies the SAME
# neutralization at package scope (tests/corpus/conftest.py): this fixture is
# function-scoped, so a module-scoped corpus fixture runs before it and saw the
# live config - two copies of the rule would drift apart.
def neutralize_ambient_config(monkeypatch, directory):
    """Hide the config file, the ``LOREKEEPER_*`` config variables and ``.env``."""
    monkeypatch.setenv(CONFIG_PATH_ENV, str(directory / "absent.toml"))
    for field in LorekeeperConfig.model_fields:
        monkeypatch.delenv(f"LOREKEEPER_{field.upper()}", raising=False)
    # Nested overrides too: an exported LOREKEEPER_SEAMS__VALUES__<NAME>
    # would otherwise hand the default-asserting seams tests a value.
    nested = tuple(f"LOREKEEPER_{field.upper()}__" for field in LorekeeperConfig.model_fields)
    for name in [n for n in os.environ if n.upper().startswith(nested)]:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setitem(LorekeeperConfig.model_config, "env_file", str(directory / "absent.env"))




@pytest.fixture
def temp_dir():
    """Provide a temporary directory."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def sample_python_code():
    """Provide sample Python code for testing."""
    return """
def add(a, b):
    '''Add two numbers.'''
    return a + b

def subtract(a, b):
    '''Subtract b from a.'''
    return a - b

def calculate_total(items):
    '''Calculate total of items.'''
    total = 0
    for item in items:
        total = add(total, item)
    return total

class Calculator:
    '''A simple calculator.'''

    def __init__(self):
        self.history = []

    def add_and_store(self, a, b):
        '''Add and store in history.'''
        result = add(a, b)
        self.history.append(result)
        return result
"""


@pytest.fixture
def sample_flask_code():
    """Provide sample Flask API code."""
    return """
from flask import Flask, request
app = Flask(__name__)

@app.route('/api/users', methods=['GET'])
def get_users():
    return {'users': []}

@app.route('/api/users/<user_id>', methods=['GET'])
def get_user(user_id):
    return {'id': user_id}

@app.route('/api/users', methods=['POST'])
def create_user():
    data = request.json
    return {'id': 123}, 201
"""


@pytest.fixture
def sample_client_code():
    """Provide sample HTTP client code."""
    return """
import requests

def fetch_users():
    response = requests.get('http://user-service/api/users')
    return response.json()

def fetch_user(user_id):
    response = requests.get(f'http://user-service/api/users/{user_id}')
    return response.json()

def create_user(user_data):
    response = requests.post('http://user-service/api/users', json=user_data)
    return response.json()
"""


# --- vector index -----------------------------------------------------------


def _cosine(a, b):
    """Cosine similarity, for the fake index only.

    Production code no longer computes similarity anywhere: cosine is the S3
    Vectors index's distance metric and the ranking happens inside it. The fake
    needs an implementation to stand in for that, over a handful of vectors.
    """
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    return dot / (na * nb) if na and nb else 0.0


def _matches(metadata, node):
    """Evaluate an S3 Vectors metadata filter document."""
    if node is None:
        return True
    for key, condition in node.items():
        if key == "$and":
            if not all(_matches(metadata, c) for c in condition):
                return False
            continue
        if key == "$or":
            if not any(_matches(metadata, c) for c in condition):
                return False
            continue
        value = metadata.get(key)
        if not isinstance(condition, dict):
            condition = {"$eq": condition}
        # A list-valued field matches the way S3 Vectors does (measured, O6):
        # `$eq`/`$in` mean "any element matches", `$ne`/`$nin` the exact
        # complement, "no element matches". What a clause does to an entry that
        # LACKS the key is unmeasured (O7), so nothing here encodes an answer
        # for it - a test must not depend on one either way.
        values = value if isinstance(value, list) else [value]
        for op, operand in condition.items():
            if op == "$eq" and not any(v == operand for v in values):
                return False
            if op == "$ne" and any(v == operand for v in values):
                return False
            if op == "$in" and not any(v in operand for v in values):
                return False
            if op == "$nin" and any(v in operand for v in values):
                return False
            if op == "$exists" and (key in metadata) != operand:
                return False
    return True


class FakeS3VectorsAPI:
    """In-process stand-in for the boto3 ``s3vectors`` client.

    Deliberately mimics the *AWS API*, not Lorekeeper's wrapper, so the wrapper's
    own filter construction, batching and distance-to-similarity conversion stay
    the code under test.

    ``examined`` counts only the vectors whose distance was actually computed.
    Filters are evaluated *before* the distance, the way S3 Vectors evaluates
    "search and filter in tandem" - so the counter is what a test uses to prove a
    filter was pushed into the index rather than applied to a full scan's output.
    """

    def __init__(self):
        self.vectors = {}
        self.queries = []
        self.puts = []
        #: Every key put, in order and with repeats - `puts` counts a batch, and
        #: an incremental run's whole property is *which* keys it re-published.
        #: The stored value cannot answer that: a chunk re-embedded from text
        #: that did not change is byte-identical to the entry already there, so
        #: only the write itself distinguishes "re-embedded" from "left alone".
        self.put_keys = []
        self.deleted = []
        #: Created indexes, keyed by name - so a repeated create conflicts, the
        #: way the service's does, and `get_index` has something to answer from.
        self.indexes = {}
        self.index_gets = []
        self.examined = 0
        self.lists = []

    # --- control plane ---
    def create_vector_bucket(self, **kwargs):
        return {}

    def create_index(self, **kwargs):
        name = kwargs["indexName"]
        if name in self.indexes:
            raise ClientError({"Error": {"Code": "ConflictException", "Message": "index exists"}}, "CreateIndex"
            )
        self.indexes[name] = kwargs
        return {}

    def get_index(self, *, vectorBucketName, indexName):
        self.index_gets.append(indexName)
        if indexName not in self.indexes:
            raise ClientError({"Error": {"Code": "NotFoundException", "Message": "missing"}}, "GetIndex"
            )
        created = self.indexes[indexName]
        return {
            "index": {
                "vectorBucketName": vectorBucketName,
                "indexName": indexName,
                "dataType": created.get("dataType"),
                "dimension": created.get("dimension"),
                "distanceMetric": created.get("distanceMetric"),
            }
        }

    # --- write path ---
    def put_vectors(self, *, vectorBucketName, indexName, vectors):
        self.puts.append(len(vectors))
        for v in vectors:
            self.vectors[v["key"]] = v
            self.put_keys.append(v["key"])
        return {}

    def delete_vectors(self, *, keys, **kwargs):
        self.deleted.extend(keys)
        for key in keys:
            self.vectors.pop(key, None)
        return {}

    def list_vectors(self, *, vectorBucketName, indexName, maxResults=500,
        nextToken=None, **kwargs,
    ):
        """Keys only, paged - and index-wide, since ListVectors takes no filter."""
        self.lists.append({"maxResults": maxResults, "nextToken": nextToken})
        keys = sorted(self.vectors)
        start = int(nextToken) if nextToken else 0
        page = keys[start:start + maxResults]
        response = {"vectors": [{"key": key} for key in page]}
        if start + maxResults < len(keys):
            response["nextToken"] = str(start + maxResults)
        return response

    # --- read path ---
    def query_vectors(self, **request):
        self.queries.append(request)
        query = request["queryVector"]["float32"]
        metadata_filter = request.get("filter")

        scored = []
        for key, entry in self.vectors.items():
            if not _matches(entry.get("metadata") or {}, metadata_filter):
                continue
            self.examined += 1
            distance = 1.0 - _cosine(query, entry["data"]["float32"])
            scored.append((distance, key, entry.get("metadata") or {}))

        scored.sort(key=lambda t: t[0])
        return {
            "vectors": [
                {"key": key, "distance": distance, "metadata": metadata}
                for distance, key, metadata in scored[: request["topK"]]
            ]
        }


@pytest.fixture
def fake_vectors():
    """A ``FakeS3VectorsAPI`` to inject into ``S3VectorsClient(client=...)``."""
    return FakeS3VectorsAPI()


@pytest.fixture
def fake_confluence():
    """A ``_FakeConfluenceAPI`` preloaded with ``tests/fixtures/confluence/``.

    Imported lazily so the class can live beside the connector's own tests, the
    way ``_FakeS3API`` lives beside the storage ones.
    """
    from tests.unit.test_confluence_connector import _FakeConfluenceAPI

    return _FakeConfluenceAPI.from_fixture()
