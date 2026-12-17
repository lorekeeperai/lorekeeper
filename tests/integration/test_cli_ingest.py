"""Integration tests for CLI ingestion."""

import pytest
import logging
import tempfile
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
from botocore.exceptions import ClientError
from click.testing import CliRunner

import lorekeeper.cli as cli_module
from lorekeeper.cli import cli
from lorekeeper.storage.embeddings import S3VectorsClient
from lorekeeper.storage.s3_storage import (DECLARATION_PREFIX_BYTES,
    declarations_from_prefix,
)
from tests.conftest import FakeS3VectorsAPI
from lorekeeper.models.schema import (
    Hyperspace,
    IngestionStatus,
    KnowledgeBase,
    SpaceOverview,
)


@pytest.fixture
def sample_repo():
    """Create a temporary sample repository."""
    with tempfile.TemporaryDirectory() as tmpdir:
        repo_path = Path(tmpdir)

        # Create a simple Python file
        (repo_path / "calculator.py").write_text("""
def add(a, b):
    '''Add two numbers.'''
    return a + b

def multiply(a, b):
    '''Multiply two numbers.'''
    return a * b

def calculate(x, y):
    '''Calculate using add and multiply.'''
    sum_val = add(x, y)
    product = multiply(sum_val, 2)
    return product
""")

        yield repo_path


def test_ingest_local_repository(sample_repo):
    """Test ingesting a local repository."""
    runner = CliRunner()

    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        output_path = f.name

    try:
        result = runner.invoke(cli, [
            'ingest',
            str(sample_repo),
            '--hyperspace', 'shop',
            '--local-only',
            '--no-embeddings',
            '-o', output_path
        ])

        assert result.exit_code == 0
        assert 'Ingestion complete' in result.output

        # Check output file exists and contains valid JSON
        kb_data = json.loads(Path(output_path).read_text())

        assert 'components' in kb_data
        assert 'call_graph' in kb_data
        assert len(kb_data['components']) >= 3  # add, multiply, calculate

        # Check call graph
        assert len(kb_data['call_graph']) >= 1  # calculate should call add and multiply

    finally:
        Path(output_path).unlink(missing_ok=True)


def test_ingest_with_space_id(sample_repo):
    """Test ingesting with custom space ID."""
    runner = CliRunner()

    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        output_path = f.name

    try:
        result = runner.invoke(cli, [
            'ingest',
            str(sample_repo),
            '--space-id', 'test-space',
            '--hyperspace', 'shop',
            '--local-only',
            '--no-embeddings',
            '-o', output_path
        ])

        assert result.exit_code == 0

        kb_data = json.loads(Path(output_path).read_text())
        assert kb_data['space_id'] == 'test-space'

    finally:
        Path(output_path).unlink(missing_ok=True)


def test_ingest_with_exclusions(sample_repo):
    """Test ingestion with file exclusions."""
    # Create a file that should be excluded
    (sample_repo / "test_calculator.py").write_text("""
def test_add():
    assert add(1, 2) == 3
""")

    runner = CliRunner()

    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        output_path = f.name

    try:
        result = runner.invoke(cli, [
            'ingest',
            str(sample_repo),
            '--exclude', 'test_*',
            '--hyperspace', 'shop',
            '--local-only',
            '--no-embeddings',
            '-o', output_path
        ])

        assert result.exit_code == 0

        kb_data = json.loads(Path(output_path).read_text())

        # Check that test file components are not included
        file_paths = {c['file_path'] for c in kb_data['components']}
        assert 'test_calculator.py' not in file_paths

    finally:
        Path(output_path).unlink(missing_ok=True)


def test_ingest_nonexistent_repo(tmp_path):
    """Test ingesting a non-existent repository."""
    runner = CliRunner()

    result = runner.invoke(cli, [
        'ingest',
        '/nonexistent/path',
        '--hyperspace', 'shop',
        '--local-only',
        '-o', str(tmp_path / 'test.json')
    ])

    assert result.exit_code != 0
    assert 'Error' in result.output or not (tmp_path / 'test.json').exists()


def test_call_graph_detection(sample_repo):
    """Test that call graph is correctly detected."""
    runner = CliRunner()

    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        output_path = f.name

    try:
        result = runner.invoke(cli, [
            'ingest',
            str(sample_repo),
            '--hyperspace', 'shop',
            '--local-only',
            '--no-embeddings',
            '-o', output_path
        ])

        assert result.exit_code == 0

        kb_data = json.loads(Path(output_path).read_text())

        # Check that call graph has entries
        assert len(kb_data['call_graph']) > 0

        # Check that calculate calls add and multiply
        calculate_id = None
        for component in kb_data['components']:
            if component['name'] == 'calculate':
                calculate_id = component['id']
                break

        assert calculate_id is not None
        assert calculate_id in kb_data['call_graph']

        callees = kb_data['call_graph'][calculate_id]
        assert len(callees) >= 2  # Should call both add and multiply

    finally:
        Path(output_path).unlink(missing_ok=True)


# --- space_id derivation ------------------------------------------------

# ``space_id`` prefixes every component ID and every S3 key for the space, so a
# corrupted one silently merges two repos and the full-replace write destroys the
# first. The old derivation used ``rstrip('.git')`` - a character *set* strip -
# which truncated any name ending in '.', 'g', 'i' or 't'. The third column is
# the exact value that bug produced.
@pytest.mark.parametrize('repo_url,expected,old_bug', [
    ('https://github.com/FudanSELab/train-ticket', 'train-ticket', 'train-ticke'),
    ('https://github.com/FudanSELab/train-ticket.git', 'train-ticket', 'train-ticke'),
    ('https://github.com/acme/payment', 'payment', 'paymen'),
    ('https://github.com/acme/payment.git', 'payment', 'paymen'),
    ('https://github.com/acme/ts-config', 'ts-config', 'ts-conf'),
    ('https://github.com/acme/ts-config.git', 'ts-config', 'ts-conf'),
    ('https://github.com/acme/spring-boot-config', 'spring-boot-config',
     'spring-boot-conf'),
    ('https://github.com/acme/spring-boot-config.git', 'spring-boot-config',
     'spring-boot-conf'),
    # Trailing slash, ssh/scp remotes and local paths must all agree.
    ('https://github.com/acme/train-ticket/', 'train-ticket', None),
    ('http://internal.example/acme/ts-config.git', 'ts-config', None),
    ('git@github.com:acme/train-ticket.git', 'train-ticket', None),
    ('ssh://git@github.com/acme/payment.git', 'payment', None),
    ('/path/to/train-ticket', 'train-ticket', None),
    ('/path/to/train-ticket/', 'train-ticket', None),
    ('/path/to/ts-config.git', 'ts-config', None),
])
def test_derive_space_id_returns_the_exact_repo_name(repo_url, expected, old_bug):
    from lorekeeper.cli import _derive_space_id

    derived = _derive_space_id(repo_url, 'main')
    assert derived == f'{expected}@main'
    if old_bug is not None:
        assert derived != f'{old_bug}@main'


def test_derive_space_id_puts_the_branch_in_the_address():
    """Two branches of one repo are two spaces, so they cannot share an address.

    Sharing one meant dedup on `space_id:commit_sha` saw differing SHAs and the
    full-replace write silently overwrote whichever branch was ingested first.
    """
    from lorekeeper.cli import _derive_space_id

    url = 'https://github.com/acme/payment.git'
    assert _derive_space_id(url, 'main') == 'payment@main'
    assert _derive_space_id(url, 'release-2') == 'payment@release-2'


def test_derive_space_id_uses_the_connectors_source_name_when_one_is_derived():
    """D2: `ENG@confluence` - the source system fills the branch slot."""
    from lorekeeper.cli import _derive_space_id

    derived = _derive_space_id('https://acme.atlassian.net/wiki', 'confluence',
        source_name='ENG', require_source_name=True,
    )
    assert derived == 'ENG@confluence'


def test_derive_space_id_fails_closed_when_the_url_names_a_site():
    """The unconditional URL fallback would derive `wiki@confluence` for EVERY
    doc corpus on one site - and a shared storage address is a full replacement,
    not a conflict. The refusal names --space-id, like every other rejection."""
    import click
    from lorekeeper.cli import _derive_space_id

    with pytest.raises(click.BadParameter, match='--space-id'):
        _derive_space_id('https://acme.atlassian.net/wiki', 'confluence',
            require_source_name=True,
        )


def test_a_confluence_ingest_without_a_derivable_name_exits_naming_space_id():
    """The fail-closed path through the real CLI head, before any fetch."""
    result = CliRunner().invoke(cli,
        ['ingest', 'https://acme.atlassian.net/wiki',
         '--hyperspace', 'shop', '--local-only'],
    )

    assert result.exit_code != 0
    assert '--space-id' in result.output


def test_derive_space_id_refuses_a_branch_it_cannot_address():
    """A branch containing '/' has no derived ID, since '/' is a key separator.

    Refused rather than rewritten: a sanitisation would map two distinct branches
    onto one address, which is the collision this addressing removes. `--space-id`
    remains the way to name such a space.
    """
    import click
    from lorekeeper.cli import _derive_space_id

    with pytest.raises(click.BadParameter):
        _derive_space_id('https://github.com/acme/payment.git', 'feat/space-ids')


@pytest.mark.parametrize('repo_url', [
    'https://github.com/FudanSELab/train-ticket.git',
    'git@github.com:acme/ts-config.git',
    '/path/to/payment/',
])
def test_derive_space_id_is_a_fixed_point(repo_url):
    """Re-deriving from the result's repo half must return it unchanged."""
    from lorekeeper.cli import _derive_space_id
    from lorekeeper.ingestion.service_identity import repo_name_of

    once = _derive_space_id(repo_url, 'main')
    assert _derive_space_id(repo_name_of(once), 'main') == once


@pytest.mark.parametrize('bad_space_id', [
    '',
    '.',
    '..',
    'a/b',
    'a\\b',
    'has space',
    'ns::name',
])
def test_validate_space_id_rejects_unusable_ids(bad_space_id):
    """An unsafe space_id must fail loudly, not address the wrong S3 object."""
    import click
    from lorekeeper.cli import _validate_space_id

    with pytest.raises(click.BadParameter):
        _validate_space_id(bad_space_id, 'https://example/repo')


def test_ingest_rejects_an_unsafe_explicit_space_id(sample_repo):
    """An explicit --space-id gets the same validation as a derived one."""
    runner = CliRunner()
    result = runner.invoke(
        cli, ['ingest', sample_repo, '--hyperspace', 'shop', '--local-only',
              '--space-id', 'a/b']
    )
    assert result.exit_code != 0


# --- prose layer through the real CLI ---------------------------------------
# The S3 path is where overview.md actually lands, so these drive `ingest`
# without --local-only against an in-memory store and a stubbed model. No
# Bedrock, no network, no bucket.


def _dump(model) -> object:
    """Doubles store either raw JSON or the model; match what the class already does."""
    return model


def _load(cls, raw):
    if raw is None:
        return None
    if isinstance(raw, str):
        return cls.model_validate_json(raw)
    return raw


class MemoryStorage:
    """In-memory stand-in for ``S3Storage``, recording the keys written.

    Objects live in a class-level store keyed by bucket, so two instances of the
    same bucket see each other's writes - which is what a bucket does, and what a
    re-ingest needs in order to read the component set it is about to replace.
    ``keys`` stays per-instance, so a test can still ask what one run wrote.
    """

    instances: List["MemoryStorage"] = []
    store: Dict[str, Dict[str, Any]] = {}
    #: Every status written, in order - status.json is a lifecycle, not one value.
    status_writes: List[IngestionStatus] = []

    def __init__(self, bucket_name: str, region: str = "us-east-1",
        profile: Optional[str] = None,
    ):
        self.bucket_name = bucket_name
        self.profile = profile
        self.keys: List[str] = []
        MemoryStorage.instances.append(self)

    @property
    def objects(self) -> Dict[str, Any]:
        return MemoryStorage.store.setdefault(self.bucket_name, {})

    def _put(self, key: str, value: Any) -> str:
        self.objects[key] = value
        self.keys.append(key)
        return key

    def write_knowledge_base(self, kb: KnowledgeBase) -> str:
        return self._put(f"spaces/{kb.space_id}/knowledge_base.json", kb)

    def read_knowledge_base(self, space_id: str) -> Optional[KnowledgeBase]:
        return self.objects.get(f"spaces/{space_id}/knowledge_base.json")

    def write_overview(self, overview: SpaceOverview) -> str:
        # Stored as the rendered markdown, like S3, so the front matter is exercised.
        return self._put(f"spaces/{overview.space_id}/overview.md", overview.to_markdown())

    def read_overview(self, space_id: str) -> Optional[SpaceOverview]:
        raw = self.objects.get(f"spaces/{space_id}/overview.md")
        return SpaceOverview.from_markdown(raw, space_id=space_id) if raw else None

    # The space's configuration rows, stored as the bytes S3 would hold.
    def write_configuration(self, configuration) -> str:
        return self._put(
            f"spaces/{configuration.space_id}/configuration.json",
            configuration.model_dump_json(indent=2, exclude_none=True),
        )

    def read_configuration(self, space_id: str):
        from lorekeeper.models.schema import SpaceConfiguration

        return _load(SpaceConfiguration, self.objects.get(f"spaces/{space_id}/configuration.json"))

    # The space's environment contracts, stored as the bytes S3 would hold.
    def write_env_contracts(self, contracts) -> str:
        return self._put(
            f"spaces/{contracts.space_id}/env_contracts.json",
            contracts.model_dump_json(indent=2, exclude_none=True),
        )

    def read_env_contracts(self, space_id: str):
        from lorekeeper.models.schema import SpaceEnvContracts

        return _load(SpaceEnvContracts, self.objects.get(f"spaces/{space_id}/env_contracts.json"))

    def write_status(self, status: IngestionStatus) -> str:
        MemoryStorage.status_writes.append(status)
        return self._put(f"spaces/{status.space_id}/status.json", status)

    def read_status(self, space_id: str) -> Optional[IngestionStatus]:
        return self.objects.get(f"spaces/{space_id}/status.json")

    # MERGE NOTE: the shard is per space. This double put every space's
    # edges at one bucket-root key - the old shared object - so two spaces in
    # one test read each other's shard.
    def write_cross_repo_edges(self, edges) -> str:
        return self._put(f"spaces/{edges.space_id}/cross_repo_edges.json", edges)

    # --- reverse index + inbound fragments ---
    # MERGE NOTE: these doubles predate the reverse artifacts, so `ingest`
    # raised AttributeError partway through. They are what make a reverse
    # cross-repo query answerable under lazy reads, so the doubles have to model
    # them rather than the tests skipping the writes.
    def write_reverse_index(self, index) -> str:
        return self._put(
            f"spaces/{index.space_id}/reverse_index.json", _dump(index)
        )

    def read_reverse_index(self, space_id: str):
        from lorekeeper.models.schema import ReverseIndex

        raw = self.objects.get(f"spaces/{space_id}/reverse_index.json")
        return _load(ReverseIndex, raw)

    def write_inbound_edges(self, fragment) -> str:
        return self._put(
            f"inbound/{fragment.callee_space}/from_{fragment.caller_space}.json",
            _dump(fragment),
        )

    def read_inbound_edges(self, callee_space: str, caller_space: str):
        from lorekeeper.models.schema import InboundEdges

        raw = self.objects.get(f"inbound/{callee_space}/from_{caller_space}.json")
        return _load(InboundEdges, raw)

    def list_inbound_callers(self, callee_space: str):
        prefix = f"inbound/{callee_space}/from_"
        return sorted(
            k[len(prefix):-len(".json")]
            for k in self.objects
            if k.startswith(prefix) and k.endswith(".json")
        )

    def list_inbound_fragments(self):
        out = []
        for key in self.objects:
            parts = key.split("/")
            if len(parts) == 3 and parts[0] == "inbound" and parts[2].startswith("from_"):
                out.append((parts[1], parts[2][len("from_"):-len(".json")]))
        return sorted(out)

    def delete_inbound_edges(self, callee_space: str, caller_space: str) -> None:
        self.objects.pop(f"inbound/{callee_space}/from_{caller_space}.json", None)

    # --- doc-space objects ---
    # MERGE NOTE: same lesson as the reverse-index doubles above - a double the store
    # grows and this class does not costs `ingest` an AttributeError partway
    # through, after objects were already written.
    def write_source(self, space_id: str, source: Dict[str, Any]) -> str:
        return self._put(f"spaces/{space_id}/source.json", source)

    def read_source(self, space_id: str) -> Optional[Dict[str, Any]]:
        return self.objects.get(f"spaces/{space_id}/source.json")

    def write_document(self, page) -> str:
        # Stored rendered, like S3, so front matter and chunk markers are exercised.
        return self._put(f"spaces/{page.space_id}/documents/{page.page_id}.md",
            page.to_markdown(),
        )

    def read_document(self, space_id: str, page_id: str):
        from lorekeeper.models.schema import DocumentPage

        raw = self.objects.get(f"spaces/{space_id}/documents/{page_id}.md")
        if raw is None:
            return None
        return DocumentPage.from_markdown(raw, space_id=space_id, page_id=page_id)

    def list_document_keys(self, space_id: str) -> List[str]:
        prefix = f"spaces/{space_id}/documents/"
        return sorted(k[len(prefix):-len(".md")]
            for k in self.objects
            if k.startswith(prefix) and k.endswith(".md")
        )

    def delete_document(self, space_id: str, page_id: str) -> None:
        key = f"spaces/{space_id}/documents/{page_id}.md"
        self.objects.pop(key, None)
        # Deletions are part of the write order the status-last invariant
        # covers, so they are recorded in `keys` too, distinguishably.
        self.keys.append(f"delete:{key}")

    def write_doc_config(self, config) -> str:
        return self._put(f"hyperspaces/{config.hyperspace_id}/doc_config.json", config)

    def read_doc_config(self, hyperspace_id: str):
        return self.objects.get(f"hyperspaces/{hyperspace_id}/doc_config.json")

    # --- declarations + alias proposals ---
    # MERGE NOTE: same lesson a third time. `read_declarations` is what the link
    # step asks "code space or doc space?" with, so a double without it costs
    # `ingest` an AttributeError at the link step - and because linking is
    # non-fatal, silently stops covering it. The real backends parse this out of
    # a ranged read of the KB's front; in memory the whole object is in hand, so
    # the declared half is taken off it directly.
    def read_declarations(self, space_id: str):
        from lorekeeper.models.schema import SpaceDeclarations

        kb = self.read_knowledge_base(space_id)
        return SpaceDeclarations.of(kb) if kb is not None else None

    def write_alias_proposals(self, hyperspace_id: str, proposals: Dict[str, Any]) -> str:
        return self._put(f"hyperspaces/{hyperspace_id}/alias_proposals.json", proposals)

    def read_alias_proposals(self, hyperspace_id: str) -> Optional[Dict[str, Any]]:
        return self.objects.get(f"hyperspaces/{hyperspace_id}/alias_proposals.json")

    # The link step reads the hyperspace's optional alias table once per
    # pass; a double without it fails linking the same way read_declarations did.
    def read_link_config(self, hyperspace_id: str, *, strict: bool = False):
        return self.objects.get(f"hyperspaces/{hyperspace_id}/link_config.json")

    # --- ingest lease ---
    # MERGE NOTE: this double predates the conditional-write
    # lease, so `ingest` raised AttributeError before doing any work. Mirrors
    # FakeStore in test_hyperspace.py: one holder at a time, released on exit.
    # Edges are a per-space shard, so the reader takes a space_id.
    def read_cross_repo_edges(self, space_id=None):
        return self.objects.get(f"spaces/{space_id}/cross_repo_edges.json")

    # MERGE NOTE: this double predates
    # hyperspaces, so `ingest`'s link step hit AttributeError. Linking is
    # non-fatal, so it did not fail these tests - it silently made them stop
    # covering the link step. Empty list = "in no hyperspace", which is the
    # correct default: no cross-repo edges for an unaffiliated space.
    def list_hyperspaces(self) -> List[str]:
        # Top-level `<id>.json` only: `hyperspaces/<id>/doc_config.json` is not
        # a hyperspace (the same rule the real backends apply).
        return sorted(
            k[len("hyperspaces/"):-len(".json")]
            for k in self.objects
            if k.startswith("hyperspaces/") and k.endswith(".json")
            and "/" not in k[len("hyperspaces/"):]
        )

    def read_hyperspace(self, hyperspace_id: str):
        return self.objects.get(f"hyperspaces/{hyperspace_id}.json")

    def write_hyperspace(self, hyperspace) -> str:
        return self._put(f"hyperspaces/{hyperspace.id}.json", hyperspace)

    def list_spaces(self) -> List[str]:
        return sorted(
            {k.split("/")[1] for k in self.objects if k.startswith("spaces/")}
        )


@pytest.fixture
def stubbed_pipeline(monkeypatch):
    """Wire `ingest`'s S3 + Bedrock collaborators to in-process stubs.

    Returns the ``MemoryStorage`` list plus a counter of model calls, so a test
    can assert both what was persisted and what it cost. The vector index is a
    real ``S3VectorsClient`` over ``FakeS3VectorsAPI``, so the batching and
    metadata the ingest actually sends are exercised.
    """
    MemoryStorage.instances = []
    MemoryStorage.store = {}
    MemoryStorage.status_writes = []
    # Ingestion joins a hyperspace but never creates one, so it must pre-exist.
    MemoryStorage("test-bucket").write_hyperspace(Hyperspace(id="shop", name="Shop"))
    MemoryStorage.instances = []
    counters = {"converse": 0, "embed": 0}
    vectors = FakeS3VectorsAPI()
    # The index is a resource of the `lorekeeper` stack, created by `init`, so an
    # ingest finds it already there - at the stub model's width, cosine.
    vectors.indexes["components"] = {"vectorBucketName": "test-vectors", "indexName": "components",
        "dataType": "float32", "dimension": 2, "distanceMetric": "cosine"}
    counters["vectors"] = vectors

    class _StubBedrock:
        def converse(self, **kwargs):
            counters["converse"] += 1
            return {
                "output": {"message": {"content": [{"text": "# svc\n\nPROSE."}]}},
                "usage": {"inputTokens": 1, "outputTokens": 1},
            }

    real_prose_cls = cli_module.ProseGenerator

    # **kwargs so a new per-role setting (a budget, a profile) reaches the real
    # collaborator instead of failing the stub.
    def _prose(overview_model_id, summary_model_id, client=None, profile=None, **kwargs):
        gen = real_prose_cls(overview_model_id=overview_model_id,
            summary_model_id=summary_model_id, client=_StubBedrock(), **kwargs,
        )
        counters["prose_gen"] = gen
        return gen

    real_embed_cls = cli_module.EmbeddingGenerator

    def _embed(model_id, region="us-east-1", profile=None, batch_size=96,
        concurrency=4, **kwargs,
    ):
        # Recorded, not just accepted: a hardcoded literal in `cli.py` would
        # otherwise satisfy every test in the suite.
        counters["embed_kwargs"] = {"batch_size": batch_size, "concurrency": concurrency}
        gen = real_embed_cls.__new__(real_embed_cls)
        gen.model_id = model_id
        gen.region = region
        gen.bedrock_runtime = None
        gen.batch_size = batch_size
        gen.concurrency = concurrency
        gen.dimensions = 0
        gen.requests_made = 0

        # `counters["embed"]` counts components embedded, not requests issued, so
        # it stays comparable across batch sizes.
        def _vectors(texts, input_type="search_document"):
            gen.requests_made += 1
            counters["embed"] += len(texts)
            # The exact input, so a test can read what search will match.
            counters.setdefault("embedded_texts", []).extend(texts)
            return [[1.0, 0.0] for _ in texts]

        gen.generate_embeddings = _vectors
        gen.generate_embedding = lambda text, input_type="search_document": _vectors([text])[0]
        return gen

    def _vector_index(vector_bucket, index_name="components", region="us-east-1",
        dimension=None, client=None, profile=None,
    ):
        return S3VectorsClient(
            vector_bucket=vector_bucket, index_name=index_name, region=region,
            dimension=dimension, client=vectors,
        )

    monkeypatch.setenv("LOREKEEPER_AWS_REGION", "us-east-1")
    monkeypatch.setenv("LOREKEEPER_S3_KB_BUCKET", "test-bucket")
    monkeypatch.setenv("LOREKEEPER_S3_VECTOR_BUCKET", "test-vectors")
    monkeypatch.setattr(cli_module, "S3Storage", MemoryStorage)
    monkeypatch.setattr(cli_module, "S3VectorsClient", _vector_index)
    monkeypatch.setattr(cli_module, "ProseGenerator", _prose)
    monkeypatch.setattr(cli_module, "EmbeddingGenerator", _embed)
    return counters


def _ingest(sample_repo, *extra):
    result = CliRunner().invoke(
        cli,
        ["ingest", str(sample_repo), "--space-id", "svc",
         "--hyperspace", "shop", *extra],
    )
    assert result.exit_code == 0, result.output
    return result


# --- the embedding pin, enforced before the first model call ---------------


def test_ingest_refuses_a_pinned_hyperspace_that_disagrees(sample_repo, stubbed_pipeline):
    """The same-width swap - the case a dimension check would miss - is refused
    before any Bedrock call, naming both models."""
    from lorekeeper.models.config import LorekeeperConfig

    storage = MemoryStorage("test-bucket")
    record = storage.read_hyperspace("shop")
    record.embedding_model_id = "test.other-model:0"
    record.embedding_dimension = LorekeeperConfig().models.embedding.dimension
    storage.write_hyperspace(record)

    result = CliRunner().invoke(cli,
        ["ingest", str(sample_repo), "--space-id", "svc", "--hyperspace", "shop"])

    assert result.exit_code != 0
    assert "test.other-model:0" in result.output
    assert LorekeeperConfig().models.embedding.id in result.output
    # Before the first Bedrock call: nothing embedded, no prose generated.
    assert stubbed_pipeline["embed"] == 0
    assert stubbed_pipeline["converse"] == 0


def test_ingest_warns_and_proceeds_on_an_unpinned_hyperspace(
    sample_repo, stubbed_pipeline, caplog
):
    """The stated legacy rule: a record that predates the pin enforces nothing,
    loudly - never a refusal, never an implicit backfill."""
    _ingest(sample_repo)  # the fixture's "shop" is unpinned; exit 0 is proceed
    assert any("predates the embedding pin" in r.message for r in caplog.records)


def test_no_embeddings_skips_the_pin_gate(sample_repo, stubbed_pipeline):
    """A run that cannot write vectors cannot corrupt the index, so a
    mismatched pin does not block it."""
    storage = MemoryStorage("test-bucket")
    record = storage.read_hyperspace("shop")
    record.embedding_model_id = "test.other-model:0"
    record.embedding_dimension = 9999
    storage.write_hyperspace(record)

    result = CliRunner().invoke(cli,
        ["ingest", str(sample_repo), "--space-id", "svc", "--hyperspace", "shop",
         "--no-embeddings"])
    assert result.exit_code == 0, result.output


def _storage() -> MemoryStorage:
    """The storage instance the upload step wrote through."""
    written = [s for s in MemoryStorage.instances if s.keys]
    assert written, "ingest wrote nothing"
    return written[-1]


def _run(sample_repo, *extra, space_id="svc"):
    """`_ingest` without the exit-code assertion - for the runs meant to fail."""
    return CliRunner().invoke(cli,
        ["ingest", str(sample_repo), "--space-id", space_id,
         "--hyperspace", "shop", *extra],
    )


def test_ingest_writes_a_required_overview_and_overview_vector(
    sample_repo, stubbed_pipeline
):
    """Every space written by ingest has overview.md + its vector."""
    _ingest(sample_repo)
    storage = _storage()

    assert "spaces/svc/overview.md" in storage.keys

    overview = storage.read_overview("svc")
    assert overview.content.strip()
    assert overview.provenance.source == "llm"
    assert overview.provenance.commit_sha  # stamped with the commit it came from

    # The overview vector lands in the S3 Vectors index, keyed and tagged.
    indexed = stubbed_pipeline["vectors"].vectors
    assert "svc::overview" in indexed
    assert indexed["svc::overview"]["metadata"]["kind"] == "overview"
    assert indexed["svc::overview"]["metadata"]["type"] == "overview"
    assert indexed["svc::overview"]["data"]["float32"]

    # One overview call, and one embedding per component plus one for the overview.
    kb = storage.read_knowledge_base("svc")
    assert stubbed_pipeline["converse"] == 1
    assert stubbed_pipeline["embed"] == len(kb.components) + 1


def test_owner_is_a_declared_identity_that_round_trips_through_the_prefix(
    sample_repo, stubbed_pipeline
):
    """`--owner` on a code space lands ahead of `components`, in the 4 KB prefix.

    Driven through the real CLI and asserted through the real prefix parser over
    the real serialized bytes, so the whole authoring path is what is proven -
    a field with no populator could only ever be [].
    """
    _ingest(sample_repo, "--owner", "alice@example.com", "--owner", "platform-team")

    kb = _storage().read_knowledge_base("svc")
    assert kb.owners == ["alice@example.com", "platform-team"]
    assert kb.kind == "code"

    raw = kb.model_dump_json(indent=2, exclude_none=True)
    assert raw.index('"owners"') < raw.index('"components"') < DECLARATION_PREFIX_BYTES
    declared = declarations_from_prefix("svc", raw[:DECLARATION_PREFIX_BYTES])
    assert declared is not None
    assert declared.owners == ["alice@example.com", "platform-team"]
    assert declared.kind == "code"


def test_owners_are_re_derived_each_ingest_not_carried_forward(
    sample_repo, stubbed_pipeline
):
    """Stop passing --owner and the next ingest honestly reads as unowned."""
    _ingest(sample_repo, "--owner", "platform-team")
    _ingest(sample_repo, "--force")

    assert _storage().read_knowledge_base("svc").owners == []


def test_enrich_populates_summaries(sample_repo, stubbed_pipeline):
    """--enrich measurably writes Component.summary, stamped with the commit."""
    _ingest(sample_repo, "--enrich")
    kb = _storage().read_knowledge_base("svc")

    assert kb.components
    assert all(c.summary == "# svc\n\nPROSE." for c in kb.components)
    assert all(c.summary_provenance.source == "llm" for c in kb.components)
    assert all(
        c.summary_provenance.commit_sha == kb.commit_sha for c in kb.components
    )
    # One overview call plus one per component - the cost asymmetry, made visible.
    assert stubbed_pipeline["converse"] == 1 + len(kb.components)
    assert _storage().read_status("svc").stats["components_with_summary"] == len(
        kb.components
    )


def test_omitting_enrich_leaves_the_space_fully_represented(
    sample_repo, stubbed_pipeline
):
    """Skipping the optional half degrades ranking, not representation."""
    _ingest(sample_repo)
    storage = _storage()
    kb = storage.read_knowledge_base("svc")

    assert all(c.summary is None for c in kb.components)
    # ...yet nothing else is missing.
    assert len(kb.components) >= 3
    assert kb.call_graph
    assert storage.read_overview("svc").content.strip()
    indexed = stubbed_pipeline["vectors"].vectors
    component_keys = {k for k, v in indexed.items() if v["metadata"]["kind"] == "component"}
    assert component_keys == {c.id for c in kb.components}
    assert "svc::overview" in indexed
    assert storage.read_status("svc").stats["components_with_summary"] == 0


@pytest.fixture
def git_repo(sample_repo):
    """``sample_repo`` as a real git repo with one commit.

    A plain directory resolves to commit_sha="unknown", which cannot demonstrate
    a *changed* stamp - so the re-ingest test needs genuine commits.
    """
    import subprocess

    def git(*args):
        subprocess.run(
            ["git", *args], cwd=sample_repo, check=True, capture_output=True
        )

    git("init", "-q")
    git("config", "user.email", "test@example.com")
    git("config", "user.name", "test")
    git("add", "-A")
    git("commit", "-qm", "first")
    return sample_repo, git


def test_reingest_at_a_new_commit_restamps_the_prose(git_repo, stubbed_pipeline):
    """A re-ingest at a new SHA regenerates prose with a changed stamp.

    The stamp is the staleness signal, so it must track the commit the prose was
    generated from - not the first commit it was ever generated from.
    """
    repo, git = git_repo

    _ingest(repo, "--enrich")
    first_storage = _storage()
    first_overview = first_storage.read_overview("svc")
    first_summary_sha = first_storage.read_knowledge_base(
        "svc"
    ).components[0].summary_provenance.commit_sha
    assert first_summary_sha == first_overview.provenance.commit_sha != "unknown"

    # A real second commit.
    (repo / "extra.py").write_text("def added():\n    return 1\n")
    git("add", "-A")
    git("commit", "-qm", "second")

    MemoryStorage.instances = []
    _ingest(repo, "--enrich")
    second_storage = _storage()
    second_overview = second_storage.read_overview("svc")
    second_summary_sha = second_storage.read_knowledge_base(
        "svc"
    ).components[0].summary_provenance.commit_sha

    assert first_overview.provenance.commit_sha != second_overview.provenance.commit_sha
    assert second_overview.provenance.source == "llm"
    assert second_summary_sha == second_overview.provenance.commit_sha
    assert second_summary_sha != first_summary_sha


def test_reingest_retracts_vectors_for_components_that_went_away(
    git_repo, stubbed_pipeline
):
    """A deleted function must not keep offering itself as a search seed.

    Keys are deterministic so an upsert overwrites, but it cannot delete. The
    retraction is driven from the space's *previous* component set - the same
    "full replacement from the prior view" rule that applies to edge shards
    and reverse fragments.
    """
    repo, git = git_repo
    index = stubbed_pipeline["vectors"]

    (repo / "doomed.py").write_text("def gone():\n    return 1\n")
    git("add", "-A")
    git("commit", "-qm", "add doomed.py")

    _ingest(repo)
    # MERGE NOTE: this asserted the literal key "svc::doomed.gone".
    # A signature discriminator was appended to callable IDs, so the real key is
    # "svc::doomed.gone#0". Vector keys *are* component IDs, so the expectation is
    # now read off the KB rather than spelled out: the property under test is
    # retraction, and hardcoding the ID format is what broke here.
    doomed_id = next(
        c.id
        for c in _storage().read_knowledge_base("svc").components
        if c.name == "gone"
    )
    assert doomed_id in index.vectors

    (repo / "doomed.py").unlink()
    git("add", "-A")
    git("commit", "-qm", "drop doomed.py")

    MemoryStorage.instances = []
    _ingest(repo)

    assert doomed_id in index.deleted
    assert doomed_id not in index.vectors
    # ...and the surviving components are still indexed.
    kb = _storage().read_knowledge_base("svc")
    assert {c.id for c in kb.components} <= set(index.vectors)


def test_no_embeddings_still_writes_an_overview_stamped_heuristic(
    sample_repo, stubbed_pipeline
):
    """An offline run must still produce the required artifact - honestly labelled."""
    _ingest(sample_repo, "--no-embeddings", "--enrich")
    storage = _storage()

    overview = storage.read_overview("svc")
    assert overview.content.strip()
    assert overview.provenance.source == "heuristic", (
        "non-LLM text must never be stamped llm"
    )
    assert stubbed_pipeline["converse"] == 0, "--no-embeddings means no Bedrock at all"
    # The JSON vector blob is gone from the keyspace entirely: a vector
    # lives only in S3 Vectors, and this run wrote none.
    assert not any(k.endswith("embeddings.json") for k in storage.keys)
    assert stubbed_pipeline["vectors"].vectors == {}


def test_missing_bucket_fails_before_spending_anything(sample_repo, monkeypatch):
    """The bucket check must precede the paid steps, not follow them.

    Embeddings and prose are serial Bedrock calls; running them and *then*
    exiting would burn the whole spend and discard the result.
    """
    monkeypatch.delenv("LOREKEEPER_S3_KB_BUCKET", raising=False)
    monkeypatch.setattr(cli_module.LorekeeperConfig, "model_config", {"env_prefix": "LOREKEEPER_"})

    calls = {"n": 0}

    def _boom(*args, **kwargs):
        calls["n"] += 1
        raise AssertionError("a paid collaborator was constructed before the guard")

    monkeypatch.setattr(cli_module, "ProseGenerator", _boom)
    monkeypatch.setattr(cli_module, "EmbeddingGenerator", _boom)

    result = CliRunner().invoke(cli, ["ingest", str(sample_repo), "--space-id", "svc",
          "--hyperspace", "shop"])

    assert result.exit_code == 1
    assert "S3 bucket not configured" in result.output
    assert calls["n"] == 0


# --- the run's status must describe the run ---------------------------------
# status.json is the commit marker. Its sole writer hardcoded status="completed",
# so a run whose linking failed, whose every file failed to parse, or that crashed
# outright still recorded success at the new SHA - which then satisfied the
# skip-if-equal freshness check and broke freshness for that space permanently.


def _statuses(space_id="svc"):
    return [s for s in MemoryStorage.status_writes if s.space_id == space_id]


def test_status_brackets_the_run_in_progress_first_then_terminal_last(
    sample_repo, stubbed_pipeline
):
    """The marker opens before the objects it summarises and closes after them."""
    _ingest(sample_repo)
    storage = _storage()

    assert [s.status for s in _statuses()] == ["in_progress", "completed"]

    order = storage.keys
    first_status = order.index("spaces/svc/status.json")
    last_status = len(order) - 1 - order[::-1].index("spaces/svc/status.json")
    assert first_status < order.index("spaces/svc/knowledge_base.json"), (
        "in_progress must precede the writes it covers, or a crash is invisible"
    )
    assert last_status > order.index("spaces/svc/cross_repo_edges.json"), (
        "the terminal marker must follow linking - it is what reports its outcome"
    )
    # The opening marker claims no commit: nothing is in place at that point yet.
    assert _statuses()[0].last_commit_sha is None


def test_a_failed_link_is_recorded_failed_and_does_not_claim_the_commit(
    git_repo, stubbed_pipeline, monkeypatch
):
    """A link failure leaves the space incomplete, so the run did not succeed.

    The edge shard is a full replacement; if it was not written, the space is not
    at this commit, and `last_commit_sha` must not say it is.
    """
    repo, _git = git_repo

    def _boom(*args, **kwargs):
        raise RuntimeError("hyperspace unreachable")

    monkeypatch.setattr(cli_module, "_link_for_space", _boom)
    result = _run(repo)

    assert result.exit_code == 1, result.output
    status = _storage().read_status("svc")
    assert status.status == "failed"
    assert "hyperspace unreachable" in status.error_message
    assert status.last_commit_sha is None, (
        "a run that did not complete must not advance the commit marker"
    )
    assert status.stats["cross_repo_link"] == "failed"


def test_a_space_left_failed_is_re_ingested_rather_than_skipped(
    git_repo, stubbed_pipeline, monkeypatch
):
    """Freshness must not skip a space whose last run failed.

    This is the consequence that made the hardcoded `completed` unrecoverable: a
    `completed` marker at the old SHA satisfies skip-if-equal, so the space is never
    rebuilt and its knowledge base stays permanently stale.
    """
    repo, _git = git_repo
    real_link = cli_module._link_for_space
    fail_once = [True]

    def _link(*args, **kwargs):
        if fail_once.pop() if fail_once else False:
            raise RuntimeError("nope")
        return real_link(*args, **kwargs)

    monkeypatch.setattr(cli_module, "_link_for_space", _link)
    assert _run(repo).exit_code == 1

    MemoryStorage.instances = []
    second = _run(repo)

    assert second.exit_code == 0, second.output
    assert "Already ingested" not in second.output
    assert "spaces/svc/knowledge_base.json" in _storage().keys
    assert _storage().read_status("svc").status == "completed"


def test_a_crash_mid_run_leaves_failed_not_in_progress(
    sample_repo, stubbed_pipeline, monkeypatch
):
    """The exception path writes the terminal status too.

    Without it a crashed ingest left `in_progress` behind forever, with no record of
    what went wrong - the space simply looked mid-run for the rest of time.
    """
    def _boom(self, index):
        raise RuntimeError("bucket went away")

    monkeypatch.setattr(MemoryStorage, "write_reverse_index", _boom)
    result = _run(sample_repo)

    assert result.exit_code == 1
    status = _storage().read_status("svc")
    assert status.status == "failed"
    assert "bucket went away" in status.error_message
    assert [s.status for s in _statuses()] == ["in_progress", "failed"]


def test_a_repo_whose_every_file_fails_to_parse_is_not_completed(
    sample_repo, stubbed_pipeline, monkeypatch
):
    """Parse failures are counted, and a build of nothing is not a success.

    `file_count` was the *discovered* file count, so a knowledge base in which every
    file failed still reported 400 files, 0 components and `completed`.
    """
    from lorekeeper.ingestion.languages.base import ExtractionResult

    monkeypatch.setattr(cli_module.KnowledgeBaseBuilder, "_language_of",
        classmethod(lambda cls, path: "python" if path.suffix == ".py" else None),
    )
    monkeypatch.setattr("lorekeeper.ingestion.ast_extractor.ASTExtractor.extract_all",
        lambda self, *a, **k: ExtractionResult(parse_failed=True),
    )
    result = _run(sample_repo)

    assert result.exit_code == 1
    status = _storage().read_status("svc")
    assert status.status == "failed"
    assert status.stats["parsed_files"] == 0
    assert status.stats["parse_failures"] == status.stats["discovered_files"] > 0
    assert "failed to parse" in status.error_message


def test_one_unparseable_file_is_counted_without_failing_the_run(
    sample_repo, stubbed_pipeline, monkeypatch
):
    """A file this extractor cannot read is a count, not a failed ingest.

    The line between the two matters: treating any parse failure as a failed run
    would leave every real repo permanently un-fresh.
    """
    from lorekeeper.ingestion.languages.base import ExtractionResult

    (sample_repo / "broken.py").write_text("def (:\n")
    real = cli_module.KnowledgeBaseBuilder._process_language_files

    def _one_bad(self, language, files, repo_root):
        from lorekeeper.ingestion import ast_extractor

        original = ast_extractor.ASTExtractor.extract_all

        def patched(inner, file_path, *a, **k):
            if file_path.endswith("broken.py"):
                return ExtractionResult(parse_failed=True)
            return original(inner, file_path, *a, **k)

        ast_extractor.ASTExtractor.extract_all = patched
        try:
            return real(self, language, files, repo_root)
        finally:
            ast_extractor.ASTExtractor.extract_all = original

    monkeypatch.setattr(cli_module.KnowledgeBaseBuilder, "_process_language_files", _one_bad)
    _ingest(sample_repo)

    stats = _storage().read_status("svc").stats
    assert stats["parse_failures"] == 1
    assert stats["parsed_files"] == stats["discovered_files"] - 1 > 0


def test_every_embedding_failing_writes_no_vector_index(
    sample_repo, stubbed_pipeline, monkeypatch
):
    """A mostly-empty index marked complete is worse than a failed run.

    With every call throttled, `dimensions` stayed 0 and the index was created at a
    substituted dimension holding nothing - the space was silently unsearchable and
    `status.json` said `completed`.
    """
    # The real class, not `cli_module.EmbeddingGenerator` - `stubbed_pipeline` has
    # already replaced that attribute with its own factory function.
    from lorekeeper.storage.embeddings import EmbeddingGenerator

    def _throttled(model_id, region="us-east-1", **kwargs):
        gen = EmbeddingGenerator.__new__(EmbeddingGenerator)
        gen.model_id, gen.region, gen.bedrock_runtime = model_id, region, None
        gen.batch_size, gen.concurrency = kwargs.get("batch_size", 96), 1
        gen.dimensions, gen.requests_made = 0, 0

        def _boom(texts, input_type="search_document"):
            raise RuntimeError("ThrottlingException")

        gen.generate_embeddings = _boom
        gen.generate_embedding = _boom
        return gen

    monkeypatch.setattr(cli_module, "EmbeddingGenerator", _throttled)
    result = _run(sample_repo)

    assert result.exit_code == 1
    index = stubbed_pipeline["vectors"]
    assert index.vectors == {}
    # The pre-existing index is exactly as the stack left it: nothing here creates one.
    assert list(index.indexes) == ["components"] and index.indexes["components"]["dimension"] == 2
    assert _storage().read_status("svc").status == "failed"


def test_expired_credentials_fail_the_space_once_rather_than_per_component(
    sample_repo, stubbed_pipeline, monkeypatch, caplog
):
    """The verdict is unchanged - the cost of reaching it is not.

    Per-component retries turned one unusable client into a warning per component,
    each at the full adaptive retry budget, before the run failed anyway.
    """
    from lorekeeper.storage.embeddings import EmbeddingGenerator

    calls = {"n": 0}

    def _expired(model_id, region="us-east-1", **kwargs):
        gen = EmbeddingGenerator.__new__(EmbeddingGenerator)
        gen.model_id, gen.region, gen.bedrock_runtime = model_id, region, None
        gen.batch_size, gen.concurrency = 96, 1
        gen.dimensions, gen.requests_made = 0, 0

        def _boom(texts, input_type="search_document"):
            calls["n"] += 1
            raise ClientError(
                {"Error": {"Code": "ExpiredTokenException", "Message": "gone"}},
                "InvokeModel",
            )

        gen.generate_embeddings = _boom
        gen.generate_embedding = _boom
        return gen

    monkeypatch.setattr(cli_module, "EmbeddingGenerator", _expired)
    with caplog.at_level(logging.WARNING):
        result = _run(sample_repo)

    assert result.exit_code == 1
    assert _storage().read_status("svc").status == "failed"
    assert calls["n"] == 1, "the unusable client was retried per component"
    assert not [r for r in caplog.records
                if "Failed to embed component" in r.getMessage()]


def test_batch_size_and_concurrency_reach_the_model_clients_from_config(
    sample_repo, stubbed_pipeline, monkeypatch
):
    """Configured, not hardcoded: literals in `cli.py` would pass every other test.

    Deliberately non-default values, so a `cli.py` that stopped forwarding them
    would show up as the stub's own defaults rather than as a pass.
    """
    monkeypatch.setenv("LOREKEEPER_MODELS__EMBEDDING__BATCH_SIZE", "32")
    monkeypatch.setenv("LOREKEEPER_MODELS__EMBEDDING__CONCURRENCY", "2")
    monkeypatch.setenv("LOREKEEPER_MODELS__COMPONENT_SUMMARY__CONCURRENCY", "3")

    _ingest(sample_repo, "--enrich")

    assert stubbed_pipeline["embed_kwargs"] == {"batch_size": 32, "concurrency": 2}
    # On the generator, not merely passed as a keyword - that is what sizes the pool.
    assert stubbed_pipeline["prose_gen"].summary_concurrency == 3


def test_one_component_failing_to_embed_is_counted_not_silently_dropped(
    sample_repo, stubbed_pipeline, monkeypatch
):
    """A batch that fails must report how many components it cost.

    `embedding_failures` is the number that has to stay honest under batching: an
    index missing an entry is only detectable if the count says one is missing.
    """
    from lorekeeper.storage.embeddings import EmbeddingGenerator

    def _poisons_one(model_id, region="us-east-1", **kwargs):
        gen = EmbeddingGenerator.__new__(EmbeddingGenerator)
        gen.model_id, gen.region, gen.bedrock_runtime = model_id, region, None
        gen.batch_size, gen.concurrency = 96, 1
        gen.dimensions, gen.requests_made = 0, 0

        def _vectors(texts, input_type="search_document"):
            if any("calculator.multiply" in t for t in texts):
                raise RuntimeError("ValidationException: bad input")
            return [[1.0, 0.0] for _ in texts]

        gen.generate_embeddings = _vectors
        gen.generate_embedding = lambda text, input_type="search_document": _vectors([text])[0]
        return gen

    monkeypatch.setattr(cli_module, "EmbeddingGenerator", _poisons_one)
    _ingest(sample_repo)

    assert _storage().read_status("svc").stats["embedding_failures"] == 1
    indexed = stubbed_pipeline["vectors"].vectors
    assert not any(k.endswith("calculator.multiply") for k in indexed)
    # The rest of the batch still landed - one bad text cost only itself.
    assert len(indexed) > 1


def test_ingest_writes_the_configuration_after_the_kb_and_before_completion(
    sample_repo, stubbed_pipeline
):
    """One more object per space, inside the window status.json brackets."""
    resources = sample_repo / "src" / "main" / "resources"
    resources.mkdir(parents=True)
    (resources / "application.yml").write_text(
        "spring:\n  datasource:\n"
        "    url: jdbc:mysql://${DB_HOST:db}:${DB_PORT:3306}/svc\n"
        "    password: ${DB_PASSWORD:fixture-not-a-secret}\n"
    )
    _ingest(sample_repo)
    storage = _storage()

    order = storage.keys
    config_at = order.index("spaces/svc/configuration.json")
    assert order.index("spaces/svc/knowledge_base.json") < config_at
    assert config_at < len(order) - 1 - order[::-1].index("spaces/svc/status.json")

    configuration = storage.read_configuration("svc")
    url = next(r for r in configuration.rows if r.key == "spring.datasource.url")
    assert url.placeholders == ["DB_HOST", "DB_PORT"]
    assert configuration.secrets_denied == ["spring.datasource.password"]
    assert "fixture-not-a-secret" not in storage.objects["spaces/svc/configuration.json"]

    stats = storage.read_status("svc").stats
    assert (stats["config_rows"], stats["config_placeholders"], stats["config_secrets_denied"]) == (
        2,
        3,
        1,
    )


_ENV_TF = """
variable "db_password" {
  type      = string
  sensitive = true
}

variable "services" {
  type = set(string)
}

resource "kubernetes_secret" "db" {
  for_each = var.services
  metadata {
    name = "db-${each.key}"
  }
  data = {
    "${upper(each.key)}_DB_PORT"     = "3306"
    "${upper(each.key)}_DB_PASSWORD" = var.db_password
  }
}

resource "kubernetes_deployment" "api" {
  metadata {
    name = "api"
  }
  spec {
    template {
      spec {
        container {
          name = "api"
          env {
            name  = "MODE"
            value = "fixture-mode"
          }
          env_from {
            secret_ref {
              name = kubernetes_secret.db["order"].metadata[0].name
            }
          }
        }
      }
    }
  }
}
"""


def test_ingest_writes_the_env_contracts_after_the_configuration_and_before_completion(
    sample_repo, stubbed_pipeline
):
    """One more object per space, inside the window status.json brackets."""
    (sample_repo / "main.tf").write_text(_ENV_TF)
    _ingest(sample_repo)
    storage = _storage()

    order = storage.keys
    contracts_at = order.index("spaces/svc/env_contracts.json")
    assert order.index("spaces/svc/configuration.json") < contracts_at
    assert contracts_at < len(order) - 1 - order[::-1].index("spaces/svc/status.json")

    contracts = storage.read_env_contracts("svc")
    mode = next(r for r in contracts.rows if r.variable == "MODE")
    assert (mode.workload_id, mode.literal) == ("svc::kubernetes_deployment.api", "fixture-mode")
    # The Secret's for_each is a variable: without a plan its keys stay a pattern.
    assert sorted(r.pattern for r in contracts.rows if r.kind == "data") == [
        "*_DB_PASSWORD",
        "*_DB_PORT",
    ]

    stats = storage.read_status("svc").stats
    assert (stats["env_contracts"], stats["env_contracts_denied"]) == (
        len(contracts.rows),
        sum(1 for r in contracts.rows if r.denied),
    )
    assert stats["env_sources_unresolved"] == contracts.unresolved_chains


def test_a_plan_supplies_the_instances_the_source_cannot(sample_repo, stubbed_pipeline):
    """`Component.evaluated.instances` is the third place an instance
    comes from, stamped `source: tool` - and the overlay lands after the build, so the
    contracts are re-resolved once it has."""
    import json

    (sample_repo / "main.tf").write_text(_ENV_TF)
    plan = sample_repo.parent / "plan.json"
    resources = [
        {
            "address": f'kubernetes_secret.db["{key}"]',
            "mode": "managed",
            "type": "kubernetes_secret",
            "name": "db",
            "index": key,
            "values": {"metadata": [{"name": f"db-{key}"}]},
        }
        for key in ("order", "user")
    ]
    plan.write_text(json.dumps({"values": {"root_module": {"resources": resources}}}))

    _ingest(sample_repo, "--plan-json", str(plan))

    contracts = _storage().read_env_contracts("svc")
    data = sorted((r.instance, r.variable, r.source) for r in contracts.rows if r.kind == "data")
    assert data == [
        ("order", "ORDER_DB_PASSWORD", "tool"),
        ("order", "ORDER_DB_PORT", "tool"),
        ("user", "USER_DB_PASSWORD", "tool"),
        ("user", "USER_DB_PORT", "tool"),
    ]
    # The Deployment names its instance in source (`["order"]`), so its expansion is
    # inferred from that literal index; the plan only confirms the key exists. The
    # value lives in a Secret, so it is a name and a chain, never a literal (R29).
    port = next(r for r in contracts.rows if r.variable == "ORDER_DB_PORT" and r.kind == "env")
    assert (port.literal, port.denied, port.source, port.chain) == (
        None,
        True,
        "inferred",
        ['kubernetes_secret.db["order"]'],
    )


def test_the_names_a_plan_supplies_reach_the_stored_components(sample_repo, stubbed_pipeline):
    """The overlay re-resolves the contracts after the KB is built,
    and the KB holds its own component list - so the names the plan's instance keys
    produce (`USER_DB_PASSWORD` exists only through the plan) must be folded onto the
    KB's components too, or search would read the pre-overlay names."""
    import json

    (sample_repo / "main.tf").write_text(_ENV_TF)
    plan = sample_repo.parent / "plan.json"
    resources = [
        {
            "address": f'kubernetes_secret.db["{key}"]',
            "mode": "managed",
            "type": "kubernetes_secret",
            "name": "db",
            "index": key,
            "values": {"metadata": [{"name": f"db-{key}"}]},
        }
        for key in ("order", "user")
    ]
    plan.write_text(json.dumps({"values": {"root_module": {"resources": resources}}}))

    _ingest(sample_repo, "--plan-json", str(plan))

    kb = _storage().read_knowledge_base("svc")
    secret = next(c for c in kb.components if c.id == "svc::kubernetes_secret.db")
    assert secret.variables == [
        "ORDER_DB_PASSWORD",
        "ORDER_DB_PORT",
        "USER_DB_PASSWORD",
        "USER_DB_PORT",
    ]


_ORDER_TF = """
resource "kubernetes_deployment" "ts_order_service" {
  metadata {
    name = "ts-order-service"
  }
  spec {
    template {
      spec {
        container {
          name = "ts-order-service"
          env {
            name  = "ORDER_MYSQL_HOST"
            value = "mysql"
          }
        }
      }
    }
  }
}
"""


def test_the_deployment_is_embedded_with_the_name_it_declares(sample_repo, stubbed_pipeline):
    """Semantic mode, hermetic: the text the ingest sends the embedder for
    the Deployment carries the hyphenated name it declares and the variable its
    contract names - never the value the variable is set to."""
    (sample_repo / "main.tf").write_text(_ORDER_TF)
    _ingest(sample_repo)

    (text,) = [
        t
        for t in stubbed_pipeline["embedded_texts"]
        if "kubernetes_deployment.ts_order_service" in t
    ]
    assert "declares service: ts-order-service" in text.split("\n")
    assert "uses variables: ORDER_MYSQL_HOST" in text.split("\n")
    assert "mysql" not in text.replace("MYSQL", "")


def test_status_records_matched_and_unmatched_seam_counts(
    sample_repo, stubbed_pipeline
):
    """Match statistics were logged at INFO and then lost with the process.

    An unmatched call - a URL naming no service at all - is not the same as a
    pending one whose service resolved but whose route is not in scope, and
    collapsing them hides which calls the linker could not even attempt.
    """
    (sample_repo / "client.py").write_text("import requests\n\n"
        "def named():\n"
        "    return requests.get('http://users/api/check').json()\n\n"
        "def hostless():\n"
        "    return requests.get('/api/local').json()\n"
    )
    _ingest(sample_repo)

    stats = _storage().read_status("svc").stats
    assert stats["cross_repo_calls"] == 2
    assert stats["cross_repo_unmatched_calls"] == 1, (
        "'/api/local' names no service, so nothing could be matched against it"
    )
    # Neither resolves here (no sibling space serves them), so both are pending -
    # but only one of them was even attemptable. The shard is the space's whole
    # outbound view, so the pending `import requests` symbol edge sits
    # beside the two calls: three pending edges, two of them calls.
    assert stats["cross_repo_edges"] == 0
    assert stats["cross_repo_pending_edges"] == 3


def test_call_edges_counts_edges_not_callers(sample_repo, stubbed_pipeline):
    """`len(call_graph)` is the number of callers, which understated every count.

    `calculate` calls both `add` and `multiply`: one caller, two edges.
    """
    _ingest(sample_repo)
    storage = _storage()
    kb = storage.read_knowledge_base("svc")

    expected = sum(len(callees) for callees in kb.call_graph.values())
    assert expected > len(kb.call_graph), "fixture must have a multi-callee caller"
    assert storage.read_status("svc").stats["call_edges"] == expected
    assert kb.metadata["total_edges"] == expected


# --- incremental must cost less than a full build ---------------------------
# `generate_for_knowledge_base(kb)` was called unconditionally with the full
# *merged* knowledge base, one serial Bedrock call per component - so a one-file
# commit re-embedded the whole corpus and cost the same as the full build it was
# meant to avoid, plus the diff work. And the link step re-read the previous
# build's calls off the stale shard, resurrecting edges the commit had deleted.


def test_incremental_embeds_only_the_components_that_changed(
    git_repo, stubbed_pipeline
):
    """The cost assertion: calls proportional to the delta, not to the corpus."""
    repo, git = git_repo

    _ingest(repo)
    full_calls = stubbed_pipeline["embed"]
    corpus = len(_storage().read_knowledge_base("svc").components)
    assert full_calls == corpus + 1  # every component, plus the overview

    (repo / "extra.py").write_text("def added():\n    return 1\n")
    git("add", "-A")
    git("commit", "-qm", "one new file")

    MemoryStorage.instances = []
    stubbed_pipeline["embed"] = 0
    _ingest(repo, "--incremental")

    kb = _storage().read_knowledge_base("svc")
    # A new file is its module node plus its members - two components here.
    assert len(kb.components) == corpus + 2, "the merged KB still holds everything"
    # The new components plus the overview, NOT one call per merged component.
    assert stubbed_pipeline["embed"] == 3, (
        f"incremental issued {stubbed_pipeline['embed']} embedding call(s) for one "
        f"changed component; a full re-embed would be {len(kb.components) + 1}"
    )
    # ...and the components it did not re-embed still have their vectors.
    indexed = stubbed_pipeline["vectors"].vectors
    assert {c.id for c in kb.components} <= set(indexed), (
        "retaining a vector must not mean losing it"
    )


# --- a vector that is missing, and a vector that was never taken -------------
# Two ways the index ends up holding fewer vectors than the knowledge base lists
# components, with the run marked `completed` and nothing to detect it.


def test_incremental_re_embeds_a_component_whose_vector_never_landed(
    git_repo, stubbed_pipeline
):
    """A lost write is retried, even though both knowledge bases agree.

    `completed` advances `last_commit_sha`, so the freshness gate stops every
    later run at that commit before the embedding step. Unless the absent key is
    itself a reason to embed, the component is unsearchable forever.
    """
    repo, git = git_repo

    _ingest(repo)
    index = stubbed_pipeline["vectors"]
    corpus = len(_storage().read_knowledge_base("svc").components)

    # A throttled batch that exhausted its retries: the vector is not there and
    # the run recorded `completed` anyway.
    lost = sorted(k for k in index.vectors if k != "svc::overview")[0]
    del index.vectors[lost]

    (repo / "extra.py").write_text("def added():\n    return 1\n")
    git("add", "-A")
    git("commit", "-qm", "one unrelated file")

    MemoryStorage.instances = []
    stubbed_pipeline["embed"] = 0
    _ingest(repo, "--incremental")

    assert lost in index.vectors, (
        f"{lost} is in the knowledge base and has no vector; nothing changed about "
        f"it, so only the index can say it needs one"
    )
    # The new file's two components (function + module node), the one whose
    # vector was missing, and the overview - the repair must not cost what a full
    # re-embed does.
    assert stubbed_pipeline["embed"] == 4, (
        f"incremental issued {stubbed_pipeline['embed']} embedding call(s); a full "
        f"re-embed would be {corpus + 2}"
    )
    # One listing for the space, not one lookup per component.
    assert len(index.lists) == 1


def test_two_components_sharing_an_id_are_reported_as_a_vector_the_index_refused(
    git_repo, stubbed_pipeline
):
    """Every call succeeded, and the corpus is still short a vector.

    `put` collapses colliding keys because PutVectors rejects a request holding a
    duplicate, so the second component keeps its place in the knowledge base and
    has no vector at all. `embedding_failures` is 0 and truthful; without a count
    of its own an operator reading every persisted artifact cannot tell.
    """
    repo, git = git_repo
    # The vendored-bundle shape: one name declared twice at the same arity.
    (repo / "bundle.js").write_text("function helper(x) {\n  return x;\n}\n"
        "if (true) {\n  function helper(x) {\n    return x + 1;\n  }\n}\n"
    )
    git("add", "-A")
    git("commit", "-qm", "a vendored bundle")

    _ingest(repo)

    kb = _storage().read_knowledge_base("svc")
    ids = [c.id for c in kb.components]
    assert len(ids) - len(set(ids)) == 1, "the fixture has to actually collide"

    stats = _storage().read_status("svc").stats
    assert stats["embedding_failures"] == 0, "no call failed, and that stays true"
    assert stats["index_key_collisions"] == 1

    # The two numbers an operator compares: components listed, vectors indexed.
    component_vectors = {k for k in stubbed_pipeline["vectors"].vectors
                         if k != "svc::overview"}
    assert len(component_vectors) == stats["components"] - stats["index_key_collisions"]


def test_a_run_with_no_colliding_ids_reports_none(sample_repo, stubbed_pipeline):
    """The count is written every run, so its absence cannot pass for zero."""
    _ingest(sample_repo)

    assert _storage().read_status("svc").stats["index_key_collisions"] == 0


def test_incremental_does_not_resurrect_a_call_the_commit_deleted(
    git_repo, stubbed_pipeline
):
    """Re-linking from the previous build's shard resurrected deleted seams.

    An earlier residual called re-linking "pending", i.e. not run. It ran - on stale
    inputs, which is strictly worse than not running.
    """
    repo, git = git_repo
    (repo / "client.py").write_text("import requests\n\n"
        "def fetch():\n"
        "    return requests.get('http://users/api/check').json()\n"
    )
    git("add", "-A")
    git("commit", "-qm", "add an outbound call")
    _ingest(repo)
    assert _storage().read_cross_repo_edges("svc").edges, "no seam to delete"

    (repo / "client.py").write_text("def fetch():\n    return None\n")
    git("add", "-A")
    git("commit", "-qm", "drop the outbound call")

    MemoryStorage.instances = []
    _ingest(repo, "--incremental")

    shard = _storage().read_cross_repo_edges("svc")
    assert shard.edges == [], (
        f"the shard is a full replacement of this space's outbound view, so a "
        f"deleted call must disappear from it; still holds {shard.edges}"
    )


def test_full_and_incremental_agree_on_the_component_set(git_repo, stubbed_pipeline):
    """The same commit and the same --exclude must yield one component set.

    The incremental path matched excludes by substring while the full path used
    fnmatch, so `--exclude 'test_*'` was honoured on a full ingest and silently
    ignored on an incremental one.
    """
    repo, git = git_repo

    _ingest(repo, "--exclude", "test_*")
    (repo / "test_calculator.py").write_text("def test_add():\n    assert True\n")
    (repo / "extra.py").write_text("def added():\n    return 1\n")
    git("add", "-A")
    git("commit", "-qm", "a test file and a real one")

    MemoryStorage.instances = []
    _ingest(repo, "--incremental", "--exclude", "test_*")
    incremental = _storage().read_knowledge_base("svc")

    MemoryStorage.instances = []
    _ingest(repo, "--space-id", "svc2", "--exclude", "test_*")
    full = _storage().read_knowledge_base("svc2")

    def shape(kb):
        return {(c.type, c.qualified_name, c.file_path) for c in kb.components}

    assert shape(incremental) == shape(full)
    assert not any(c.file_path == "test_calculator.py" for c in incremental.components)


def test_exclude_is_added_to_the_defaults(sample_repo, stubbed_pipeline):
    """One `--exclude` must not re-admit node_modules.

    Click applies a `multiple=True` default only when the option is absent, so
    passing one pattern replaced all seven safety defaults - and a Node repo was
    then parsed *and embedded* in full.
    """
    vendored = sample_repo / "node_modules" / "pkg"
    vendored.mkdir(parents=True)
    (vendored / "index.py").write_text("def vendored():\n    return 1\n")
    (sample_repo / "test_calculator.py").write_text("def test_add():\n    assert True\n")

    _ingest(sample_repo, "--exclude", "test_*")
    paths = {c.file_path for c in _storage().read_knowledge_base("svc").components}

    assert not any("node_modules" in p for p in paths), (
        "the defaults must survive an explicit --exclude"
    )
    assert "test_calculator.py" not in paths


def test_no_default_excludes_is_the_way_to_drop_them(sample_repo, stubbed_pipeline):
    """The escape hatch is explicit, so dropping the defaults is a decision."""
    vendored = sample_repo / "node_modules" / "pkg"
    vendored.mkdir(parents=True)
    (vendored / "index.py").write_text("def vendored():\n    return 1\n")

    _ingest(sample_repo, "--no-default-excludes")
    paths = {c.file_path for c in _storage().read_knowledge_base("svc").components}

    assert any("node_modules" in p for p in paths)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])


# --- the evaluated overlay through the CLI -----------------------------------


def test_plan_json_attaches_evaluated_values_and_creates_no_node(sample_repo, stubbed_pipeline):
    """`--plan-json` is an operator-supplied artefact: values land on the Terraform
    components as an overlay stamped source=tool, the graph gains nothing, and the
    status carries the overlay counts."""
    import json

    (sample_repo / "main.tf").write_text(
        'resource "aws_sqs_queue" "orders" {\n  name = "${var.env}-orders"\n}\n'
        'variable "env" {\n  type = string\n}\n'
    )
    plan = sample_repo.parent / "plan.json"
    plan.write_text(json.dumps({"values": {"root_module": {"resources": [
        {"address": "aws_sqs_queue.orders", "mode": "managed", "type": "aws_sqs_queue",
         "name": "orders", "values": {"name": "prod-orders", "arn": "arn:aws:sqs:eu-west-1:1:prod-orders"}},
        {"address": "aws_sqs_queue.ghost", "mode": "managed", "type": "aws_sqs_queue",
         "name": "ghost", "values": {"name": "ghost"}},
    ]}}}))

    _ingest(sample_repo, "--plan-json", str(plan))

    kb = _storage().read_knowledge_base("svc")
    queue = next(c for c in kb.components if c.qualified_name == "aws_sqs_queue.orders")
    assert queue.evaluated is not None
    assert queue.evaluated.values == {"name": "prod-orders", "arn": "arn:aws:sqs:eu-west-1:1:prod-orders"}
    assert queue.evaluated.provenance.source == "tool"
    assert queue.declares == {"topic": ["prod-orders"]} and kb.topics == ["prod-orders"]
    assert not any(c.qualified_name.endswith("ghost") for c in kb.components)
    stats = _storage().read_status("svc").stats
    assert (stats["plan_overlay_matched"], stats["plan_overlay_unmatched"]) == (1, 1)


def test_ingest_reads_the_configuration_once_and_declares_its_datasource(
    sample_repo, stubbed_pipeline, monkeypatch
):
    """The builder folds the rows `_run_ingest` read; one read per ingest."""
    resources = sample_repo / "src" / "main" / "resources"
    resources.mkdir(parents=True)
    (resources / "application.yml").write_text(
        "spring:\n  datasource:\n"
        "    url: jdbc:mysql://${DB_HOST:10.0.0.9}:${DB_PORT:3306}/svc\n"
    )
    reads: list[str] = []
    real = cli_module.read_configuration

    def _counting(*args, **kwargs):
        reads.append(kwargs.get("space_id", ""))
        return real(*args, **kwargs)

    monkeypatch.setattr(cli_module, "read_configuration", _counting)
    monkeypatch.setattr(
        "lorekeeper.ingestion.configuration.read_configuration",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("builder re-read")),
    )
    _ingest(sample_repo)

    assert reads == ["svc"]
    declared = _storage().read_declarations("svc")
    assert declared is not None
    assert [(u.engine, u.host, u.host_var, u.database) for u in declared.databases] == [
        ("mysql", None, "DB_HOST", "svc")
    ]
# --- the inferred overlay in the ingest pipeline --------------------------------------


def test_ingest_folds_the_configuration_layer_before_the_plan(sample_repo, stubbed_pipeline):
    """The inferred overlay runs in `_run_ingest` before the plan overlay: without a plan
    the folded name stands (`source: inferred`) and is declared; with one, the plan's
    `tool` value replaces it and the inferred identity is retracted."""
    import json

    (sample_repo / "main.tf").write_text(
        'variable "env" {\n  default = "dev"\n}\n'
        'resource "aws_sqs_queue" "orders" {\n  name = "${var.env}-orders"\n}\n'
    )
    _ingest(sample_repo)
    kb = _storage().read_knowledge_base("svc")
    queue = next(c for c in kb.components if c.qualified_name == "aws_sqs_queue.orders")
    assert queue.evaluated is not None
    assert (queue.evaluated.provenance.source, queue.evaluated.values) == (
        "inferred",
        {"name": "dev-orders"},
    )
    assert queue.declares == {"topic": ["dev-orders"]} and kb.topics == ["dev-orders"]
    stats = _storage().read_status("svc").stats
    assert (stats["inferred_overlay_values"], stats["inferred_overlay_identities"]) == (1, 1)

    plan = sample_repo.parent / "plan.json"
    plan.write_text(json.dumps({"values": {"root_module": {"resources": [
        {"address": "aws_sqs_queue.orders", "mode": "managed", "type": "aws_sqs_queue",
         "name": "orders", "values": {"name": "prod-orders"}},
    ]}}}))
    _ingest(sample_repo, "--plan-json", str(plan))
    kb = _storage().read_knowledge_base("svc")
    queue = next(c for c in kb.components if c.qualified_name == "aws_sqs_queue.orders")
    assert queue.evaluated is not None and queue.evaluated.provenance.source == "tool"
    assert queue.declares == {"topic": ["prod-orders"]} and kb.topics == ["prod-orders"]
