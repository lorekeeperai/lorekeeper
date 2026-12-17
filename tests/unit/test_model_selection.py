"""The three model roles are configuration, not code.

Embeddings, the per-space ``overview.md`` and per-component summaries each read
their own config table, so a model can be swapped by config file or environment
variable alone.
Two things make that claim falsifiable and are asserted here: the *wire format*
differs between embedding models (Cohere and Titan disagree on request keys,
response shape and output dimension), and the index's dimension has to come from
the model's own response rather than a constant.

No Bedrock. Every client is injected.
"""

import asyncio
import json
import logging
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import boto3
import pytest
from botocore.exceptions import ClientError, NoCredentialsError
from click.testing import CliRunner
from pydantic import ValidationError

from lorekeeper.ingestion.summarizer import ProseGenerator, deterministic_overview
from lorekeeper.mcp_server.server import LorekeeperMCPServer, build_backend
from lorekeeper.models.config import LorekeeperConfig
from lorekeeper.models.schema import Component, Hyperspace, KnowledgeBase
from lorekeeper.storage.embeddings import (
    EmbeddingGenerator,
    S3VectorsClient,
    embedding_text,
)
from lorekeeper.storage.local_storage import LocalStorage

COHERE = "cohere.embed-v4:0"
TITAN = "amazon.titan-embed-text-v2:0"


class _Body:
    """The streaming body ``invoke_model`` returns."""

    def __init__(self, payload: Dict[str, Any]):
        self._raw = json.dumps(payload).encode()

    def read(self) -> bytes:
        return self._raw


class FakeBedrockEmbeddings:
    """Records invoke_model calls and replies in the shape the model would.

    Keyed off the model ID it is asked for, so one fake covers both wire formats
    and a test cannot accidentally assert against a shape nothing produces.
    """

    def __init__(self, dimension: int = 1536):
        self.dimension = dimension
        self.requests: List[Dict[str, Any]] = []

    def invoke_model(self, **kwargs: Any) -> Dict[str, Any]:
        self.requests.append(kwargs)
        vector = [0.1] * self.dimension
        if "cohere" in kwargs["modelId"]:
            # One vector per input text, as the real model does.
            sent = json.loads(kwargs["body"])["texts"]
            payload = {"embeddings": {"float": [vector for _ in sent]},
                       "response_type": "embeddings_by_type"}
        else:
            payload = {"embedding": vector, "inputTextTokenCount": 7}
        return {"body": _Body(payload)}

    @property
    def bodies(self) -> List[Dict[str, Any]]:
        return [json.loads(r["body"]) for r in self.requests]

    @property
    def model_ids(self) -> List[str]:
        return [r["modelId"] for r in self.requests]


class FakeBedrockConverse:
    """Records Converse calls, replying with canned text."""

    def __init__(self, reply: str = "# svc\n\nProse."):
        self.reply = reply
        self.requests: List[Dict[str, Any]] = []

    def converse(self, **kwargs: Any) -> Dict[str, Any]:
        self.requests.append(kwargs)
        return {
            "output": {"message": {"role": "assistant", "content": [{"text": self.reply}]}},
            "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
        }

    @property
    def model_ids(self) -> List[str]:
        return [r["modelId"] for r in self.requests]


def _component(name: str = "alpha", space_id: str = "svc") -> Component:
    return Component(id=f"{space_id}::mod.{name}",
        type="function",
        name=name,
        qualified_name=f"mod.{name}",
        file_path="mod.py",
        start_line=1,
        language="python",
        space_id=space_id,
    )


def _kb(components: Optional[List[Component]] = None) -> KnowledgeBase:
    comps = components if components is not None else [_component()]
    return KnowledgeBase(space_id="svc",
        repo_url="https://example.com/svc.git",
        commit_sha="abc1234",
        components=comps,
    )


# --- one env var per role --------------------------------------------------


def test_each_of_the_three_roles_reads_its_own_config_field(monkeypatch):
    """One knob cannot express 47 overview calls against 2,227 component calls."""
    monkeypatch.setenv("LOREKEEPER_MODELS__EMBEDDING__ID", "cohere-embed-from-env")
    monkeypatch.setenv("LOREKEEPER_MODELS__OVERVIEW__ID", "overview-from-env")
    monkeypatch.setenv("LOREKEEPER_MODELS__COMPONENT_SUMMARY__ID", "summary-from-env")

    config = LorekeeperConfig()

    assert config.models.embedding.id == "cohere-embed-from-env"
    assert config.models.overview.id == "overview-from-env"
    assert config.models.component_summary.id == "summary-from-env"


def test_the_three_defaults_are_the_chosen_models():
    """Defaults, not just the ability to override, are the shipped decision."""
    config = LorekeeperConfig()

    assert config.models.embedding.id == "global.cohere.embed-v4:0"
    assert config.models.overview.id == "global.anthropic.claude-sonnet-5"
    assert (config.models.component_summary.id
        == "global.anthropic.claude-haiku-4-5-20251001-v1:0")


def test_every_default_model_is_a_global_inference_profile():
    """Bare Claude IDs are refused for on-demand throughput, so the prefix is load
    bearing rather than cosmetic - and all three models have a global profile."""
    config = LorekeeperConfig()

    assert config.models.embedding.id.startswith("global.")
    assert config.models.overview.id.startswith("global.")
    assert config.models.component_summary.id.startswith("global.")


def test_each_role_carries_its_own_output_budget():
    """A per-space overview can afford output that thousands of summaries cannot."""
    config = LorekeeperConfig()

    assert config.models.overview.max_tokens > config.models.component_summary.max_tokens


def test_the_overview_and_summary_halves_call_two_different_models():
    """The 47-vs-2,227 split is only real if each half sends its own model ID."""
    fake = FakeBedrockConverse()
    gen = ProseGenerator("overview-model", "summary-model", client=fake)
    kb = _kb()

    overview = gen.generate_space_overview(kb)
    gen.summarize_knowledge_base(kb)

    assert fake.model_ids == ["overview-model", "summary-model"]
    assert overview.provenance.model_id == "overview-model"
    assert kb.components[0].summary_provenance.model_id == "summary-model"


def test_ingest_sends_the_two_prose_roles_the_models_their_env_vars_name(monkeypatch, tmp_path):
    """The claim under test: swapping either prose model needs no code change.

    Only the two prose roles: `--local-only` disables embedding, whose own wiring
    is asserted on the query path below.
    """
    from lorekeeper import cli as cli_module

    monkeypatch.setenv("LOREKEEPER_MODELS__OVERVIEW__ID", "global.overview-from-env")
    monkeypatch.setenv("LOREKEEPER_MODELS__COMPONENT_SUMMARY__ID", "global.summary-from-env")

    (tmp_path / "calculator.py").write_text("def add(a, b):\n    '''Add.'''\n    return a + b\n")
    seen: Dict[str, Any] = {}
    converse = FakeBedrockConverse()
    real_prose = cli_module.ProseGenerator

    def _prose(overview_model_id, summary_model_id, **kwargs):
        seen["overview"] = overview_model_id
        seen["summary"] = summary_model_id
        kwargs.pop("client", None)
        kwargs.pop("profile", None)
        return real_prose(overview_model_id, summary_model_id, client=converse, **kwargs)

    monkeypatch.setattr(cli_module, "ProseGenerator", _prose)

    result = CliRunner().invoke(cli_module.cli,
        ["ingest", str(tmp_path), "--space-id", "svc", "--hyperspace", "shop",
         "--local-only", "--enrich", "-o", str(tmp_path / "kb.json")],
    )

    assert result.exit_code == 0, result.output
    assert seen == {"overview": "global.overview-from-env", "summary": "global.summary-from-env"}
    # The overview really came from the overview model, the summaries from the other.
    assert converse.model_ids[0] == "global.overview-from-env"
    assert set(converse.model_ids[1:]) == {"global.summary-from-env"}


class _RefusesTemperature:
    """Rejects any Converse call carrying `temperature`, as Sonnet 5 does."""

    def __init__(self):
        self.requests: List[Dict[str, Any]] = []

    def converse(self, **kwargs: Any) -> Dict[str, Any]:
        self.requests.append(kwargs)
        if "temperature" in kwargs["inferenceConfig"]:
            raise ClientError(
                {"Error": {"Code": "ValidationException",
                           "Message": "The model returned the following errors: "
                                      "`temperature` is deprecated for this model."}},
                "Converse",
            )
        return {
            "output": {"message": {"role": "assistant", "content": [{"text": "# svc\n\nReal."}]}},
            "usage": {"inputTokens": 1, "outputTokens": 1},
        }


def test_temperature_is_not_sent_so_a_model_that_rejects_it_needs_no_retry():
    """Sonnet 5 and Opus 5 reject `temperature`; sending it by default guaranteed a
    failed first call per generator, and the overview's fallback swallowed it."""
    client = _RefusesTemperature()
    gen = ProseGenerator("refuses-temperature", "refuses-temperature", client=client)

    overview = gen.generate_space_overview(_kb())

    assert overview.provenance.source == "llm", "not the deterministic fallback"
    assert overview.content.strip().endswith("Real.")
    assert len(client.requests) == 1, "no refusal to retry"
    assert "temperature" not in client.requests[0]["inferenceConfig"]


def test_no_summary_call_carries_temperature_unless_it_is_configured():
    """Per component, so a default that fails costs one wasted call per component."""
    client = _RefusesTemperature()
    gen = ProseGenerator("refuses-temperature", "refuses-temperature", client=client)
    kb = _kb([_component("alpha"), _component("beta"), _component("gamma")])

    gen.summarize_knowledge_base(kb)

    assert len(client.requests) == 3, "one call per component, none wasted"
    assert not any("temperature" in r["inferenceConfig"] for r in client.requests)
    assert all(c.summary for c in kb.components)


def test_a_configured_temperature_is_sent():
    """Configuration, not a hardcoded absence - a model that accepts it can have it."""
    client = FakeBedrockConverse()
    gen = ProseGenerator("m", "m", client=client, overview_temperature=0.7)

    gen.generate_space_overview(_kb())

    assert client.requests[0]["inferenceConfig"]["temperature"] == 0.7


def test_a_failure_that_is_not_about_temperature_is_not_retried():
    """Throttling must not be silently doubled into two calls."""
    class _Throttled:
        def __init__(self):
            self.calls = 0

        def converse(self, **kwargs: Any) -> Dict[str, Any]:
            self.calls += 1
            raise ClientError(
                {"Error": {"Code": "ThrottlingException", "Message": "Too many requests"}},
                "Converse",
            )

    client = _Throttled()
    overview = ProseGenerator("m", "m", client=client).generate_space_overview(_kb())

    assert client.calls == 1
    assert overview.provenance.source == "heuristic"


def test_the_query_path_embeds_with_the_configured_embedding_model():
    """The model a query is embedded with must be the one the corpus used."""
    store = LocalStorage(Path(tempfile.mkdtemp()))
    store.write_knowledge_base(_kb())
    config = LorekeeperConfig(s3_kb_bucket=None, models={"embedding": {"id": "cohere-embed-from-config"}})
    server = LorekeeperMCPServer(config, storage=store)
    fake = FakeBedrockEmbeddings()
    server._embedder = EmbeddingGenerator(model_id=config.models.embedding.id, client=fake)

    server._embed_query("who handles payments?")

    assert fake.model_ids == ["cohere-embed-from-config"]


# --- serve refuses a corpus pinned to a different model ---------------------


def test_serve_refuses_a_pinned_hyperspace_that_disagrees(tmp_path):
    """`serve` fails at boot rather than answering with query vectors from a
    different model than the corpus - the mismatch is silent at query time
    (rankings are garbage, no error anywhere), so boot is the last honest
    place to refuse."""
    LocalStorage(tmp_path).write_hyperspace(Hyperspace(id="hs", name="hs",
        embedding_model_id="test.other-model:0", embedding_dimension=1536,
    ))
    config = LorekeeperConfig(s3_kb_bucket=None)

    with pytest.raises(ValueError) as err:
        asyncio.run(build_backend(config=config, local_dir=tmp_path))

    assert "test.other-model:0" in str(err.value)
    assert config.models.embedding.id in str(err.value)


def test_serve_warns_and_starts_on_an_unpinned_hyperspace(tmp_path, caplog):
    """The stated legacy rule, on the query side: a pre-pin record starts,
    loudly."""
    LocalStorage(tmp_path).write_hyperspace(Hyperspace(id="hs", name="hs"))
    config = LorekeeperConfig(s3_kb_bucket=None)

    with caplog.at_level(logging.WARNING):
        backend = asyncio.run(build_backend(config=config, local_dir=tmp_path))

    assert backend is not None
    assert any("predates the embedding pin" in r.message for r in caplog.records)


def test_serve_starts_silently_on_a_matching_pin(tmp_path, caplog):
    embedding = LorekeeperConfig().models.embedding
    LocalStorage(tmp_path).write_hyperspace(Hyperspace(id="hs", name="hs",
        embedding_model_id=embedding.id, embedding_dimension=embedding.dimension,
    ))
    config = LorekeeperConfig(s3_kb_bucket=None)

    with caplog.at_level(logging.WARNING):
        backend = asyncio.run(build_backend(config=config, local_dir=tmp_path))

    assert backend is not None
    assert not any("embedding pin" in r.message for r in caplog.records)


# --- both embedding wire formats -------------------------------------------


def test_a_cohere_shaped_response_is_parsed_from_its_embeddings_by_type_map():
    """Cohere returns vectors keyed by embedding type, not one bare vector."""
    fake = FakeBedrockEmbeddings(dimension=1536)
    gen = EmbeddingGenerator(model_id=COHERE, client=fake)

    vector = gen.generate_embedding("some text")

    assert len(vector) == 1536
    body = fake.bodies[0]
    assert body["texts"] == ["some text"]
    assert body["embedding_types"] == ["float"]
    assert "inputText" not in body, "the Titan key must not be sent to Cohere"


def test_a_titan_shaped_response_is_parsed_from_its_single_embedding_key():
    """Switching back to Titan is configuration only, so its format still works."""
    fake = FakeBedrockEmbeddings(dimension=1024)
    gen = EmbeddingGenerator(model_id=TITAN, client=fake)

    vector = gen.generate_embedding("some text")

    assert len(vector) == 1024
    body = fake.bodies[0]
    assert body["inputText"] == "some text"
    assert body["normalize"] is True
    assert "texts" not in body, "the Cohere key must not be sent to Titan"
    assert "dimensions" not in body, "the dimension is the model's, not ours to pin"


class _CohereShapedRegardlessOfModel:
    """Answers in Cohere's shape no matter which model is asked for."""

    def invoke_model(self, **kwargs: Any) -> Dict[str, Any]:
        return {"body": _Body({"embeddings": {"float": [[0.1, 0.2]]}})}


def test_the_wire_format_is_chosen_by_model_id_not_by_response_shape():
    """A misconfigured model fails loudly instead of parsing whichever key it finds."""
    gen = EmbeddingGenerator(model_id=TITAN, client=_CohereShapedRegardlessOfModel())

    with pytest.raises(KeyError):
        gen.generate_embedding("x")


# --- asymmetric input_type -------------------------------------------------


def test_components_are_embedded_as_search_document():
    """The corpus side of Cohere's asymmetry."""
    fake = FakeBedrockEmbeddings()
    gen = EmbeddingGenerator(model_id=COHERE, client=fake)

    gen.generate_component_embedding(_component())

    assert fake.bodies[0]["input_type"] == "search_document"


def test_a_space_overview_is_embedded_as_search_document():
    """An overview is corpus text too, not a query."""
    fake = FakeBedrockEmbeddings()
    gen = EmbeddingGenerator(model_id=COHERE, client=fake)

    gen.generate_overview_embedding(deterministic_overview(_kb()))

    assert fake.bodies[0]["input_type"] == "search_document"


def test_a_query_is_embedded_as_search_query():
    """The query side. Embedding a query as a document is the quality bug this
    asymmetry exists to prevent."""
    store = LocalStorage(Path(tempfile.mkdtemp()))
    store.write_knowledge_base(_kb())
    config = LorekeeperConfig(s3_kb_bucket=None, models={"embedding": {"id": COHERE}})
    server = LorekeeperMCPServer(config, storage=store)
    fake = FakeBedrockEmbeddings()
    server._embedder = EmbeddingGenerator(model_id=COHERE, client=fake)

    server._embed_query("who handles payments?")

    assert fake.bodies[0]["input_type"] == "search_query"
    assert fake.bodies[0]["texts"] == ["who handles payments?"]


def test_ingest_and_query_ask_the_same_model_for_two_different_input_types():
    """One model, two roles - asserted together so neither drifts alone."""
    store = LocalStorage(Path(tempfile.mkdtemp()))
    store.write_knowledge_base(_kb())
    config = LorekeeperConfig(s3_kb_bucket=None, models={"embedding": {"id": COHERE}})
    server = LorekeeperMCPServer(config, storage=store)
    fake = FakeBedrockEmbeddings()
    gen = EmbeddingGenerator(model_id=COHERE, client=fake)
    server._embedder = gen

    gen.generate_component_embedding(_component())
    server._embed_query("anything")

    assert [b["input_type"] for b in fake.bodies] == ["search_document", "search_query"]
    assert fake.model_ids == [COHERE, COHERE]


def test_titan_ignores_input_type_rather_than_sending_a_key_it_rejects():
    """Titan has no asymmetry; asking for one must not corrupt its request."""
    fake = FakeBedrockEmbeddings(dimension=1024)
    gen = EmbeddingGenerator(model_id=TITAN, client=fake)

    gen.generate_embedding("q", input_type="search_query")

    assert "input_type" not in fake.bodies[0]


# --- the dimension comes from the model ------------------------------------


def test_the_generator_reports_the_dimension_the_model_returned():
    """1536, not the 1024 the previous model happened to produce."""
    gen = EmbeddingGenerator(model_id=COHERE, client=FakeBedrockEmbeddings(dimension=1536))
    assert gen.dimensions == 0, "nothing is known before a call"

    gen.generate_embedding("text")

    assert gen.dimensions == 1536


def test_the_index_dimension_follows_the_model_across_a_model_change():
    """A model swap must move the index's dimension with it, not silently keep 1024."""
    kb = _kb([_component("alpha"), _component("beta")])

    cohere = EmbeddingGenerator(model_id=COHERE, client=FakeBedrockEmbeddings(dimension=1536))
    titan = EmbeddingGenerator(model_id=TITAN, client=FakeBedrockEmbeddings(dimension=1024))

    assert cohere.generate_for_knowledge_base(kb).dimensions == 1536
    assert titan.generate_for_knowledge_base(kb).dimensions == 1024


def test_creating_an_index_without_a_model_derived_dimension_is_refused(fake_vectors):
    """A guessed dimension builds an index that rejects the vectors it is for."""
    with pytest.raises(ValueError, match="dimension"):
        S3VectorsClient(vector_bucket="vb", client=fake_vectors).ensure_index()

    assert fake_vectors.indexes == {}


def test_the_index_is_verified_at_the_dimension_the_embeddings_carry(fake_vectors):
    """The whole chain: model response -> EmbeddingIndex -> the index it is checked against."""
    fake_vectors.indexes["components"] = {"vectorBucketName": "vb", "indexName": "components",
        "dataType": "float32", "dimension": 1536, "distanceMetric": "cosine"}
    gen = EmbeddingGenerator(model_id=COHERE, client=FakeBedrockEmbeddings(dimension=1536))
    index = gen.generate_for_knowledge_base(_kb())

    S3VectorsClient(vector_bucket="vb", dimension=index.dimensions, client=fake_vectors
    ).ensure_index()

    assert fake_vectors.index_gets == ["components"]
    assert fake_vectors.indexes["components"]["dimension"] == 1536


# --- batch size and concurrency -------------------------------------------


def _kb_of(n: int) -> KnowledgeBase:
    return _kb([_component(f"c{i}") for i in range(n)])


def test_a_provider_that_cannot_batch_declares_one_and_behaves_as_before():
    """Titan takes a single `inputText`, so batch_size=1 must stay a valid config."""
    fake = FakeBedrockEmbeddings(dimension=1024)
    gen = EmbeddingGenerator(model_id=TITAN, client=fake, batch_size=1)

    index = gen.generate_for_knowledge_base(_kb_of(5))

    assert len(index.of_kind("component")) == 5
    assert len(fake.requests) == 5, "one request per component"
    assert all("inputText" in b for b in fake.bodies)


def test_a_configured_batch_size_collapses_many_components_into_one_request():
    fake = FakeBedrockEmbeddings()
    gen = EmbeddingGenerator(model_id=COHERE, client=fake, batch_size=96)

    index = gen.generate_for_knowledge_base(_kb_of(50))

    assert len(index.of_kind("component")) == 50
    assert len(fake.requests) == 1
    assert len(fake.bodies[0]["texts"]) == 50


def test_the_batch_size_is_a_ceiling_not_a_target():
    fake = FakeBedrockEmbeddings()
    gen = EmbeddingGenerator(model_id=COHERE, client=fake, batch_size=20, concurrency=1)

    gen.generate_for_knowledge_base(_kb_of(50))

    assert [len(b["texts"]) for b in fake.bodies] == [20, 20, 10]


def test_a_model_that_cannot_batch_refuses_a_batch_rather_than_truncating_it():
    """Titan silently embedding only the first text would lose 95 components."""
    gen = EmbeddingGenerator(model_id=TITAN, client=FakeBedrockEmbeddings(), batch_size=96)

    with pytest.raises(ValueError, match="one text per request"):
        gen.generate_embeddings(["a", "b"])


def test_more_texts_than_the_configured_batch_size_is_refused():
    gen = EmbeddingGenerator(model_id=COHERE, client=FakeBedrockEmbeddings(), batch_size=1)

    with pytest.raises(ValueError, match="exceeds batch_size"):
        gen.generate_embeddings(["a", "b"])


def test_a_short_response_is_an_error_not_a_misalignment():
    """Fewer vectors than texts would pair component N with component N+1's vector."""
    class _ShortsTheBatch(FakeBedrockEmbeddings):
        def invoke_model(self, **kwargs: Any) -> Dict[str, Any]:
            self.requests.append(kwargs)
            return {"body": _Body({"embeddings": {"float": [[0.1] * self.dimension]}})}

    gen = EmbeddingGenerator(model_id=COHERE, client=_ShortsTheBatch(), batch_size=96)

    with pytest.raises(ValueError, match="2 texts"):
        gen.generate_embeddings(["a", "b"])


def test_one_poisoned_text_costs_only_itself_and_is_named(caplog):
    """A batch of 96 failing must not drop 96 components."""
    class _RefusesOne(FakeBedrockEmbeddings):
        def invoke_model(self, **kwargs: Any) -> Dict[str, Any]:
            texts = json.loads(kwargs["body"])["texts"]
            if any("mod.poison" in t for t in texts):
                raise ClientError(
                    {"Error": {"Code": "ValidationException", "Message": "bad input"}},
                    "InvokeModel",
                )
            return super().invoke_model(**kwargs)

    kb = _kb([_component(f"c{i}") for i in range(95)] + [_component("poison")])
    fake = _RefusesOne()
    gen = EmbeddingGenerator(model_id=COHERE, client=fake, batch_size=96, concurrency=1)

    with caplog.at_level(logging.WARNING):
        index = gen.generate_for_knowledge_base(kb)

    embedded = {e.component_id for e in index.of_kind("component")}
    assert len(embedded) == 95, "only the poisoned component is lost"
    assert "svc::mod.poison" not in embedded
    # Attribution is the guarantee: a component nobody can name is a silent drop.
    assert any("svc::mod.poison" in r.getMessage() for r in caplog.records), (
        f"the failing component was never named: {caplog.text}"
    )


def test_concurrency_puts_more_than_one_request_in_flight():
    """Serial is the defect; the knob has to actually overlap requests."""
    import threading

    class _Concurrent(FakeBedrockEmbeddings):
        def __init__(self) -> None:
            super().__init__()
            self.lock = threading.Lock()
            self.in_flight = 0
            self.peak = 0

        def invoke_model(self, **kwargs: Any) -> Dict[str, Any]:
            with self.lock:
                self.in_flight += 1
                self.peak = max(self.peak, self.in_flight)
            try:
                import time
                time.sleep(0.05)
                return super().invoke_model(**kwargs)
            finally:
                with self.lock:
                    self.in_flight -= 1

    fake = _Concurrent()
    gen = EmbeddingGenerator(model_id=COHERE, client=fake, batch_size=1, concurrency=4)

    gen.generate_for_knowledge_base(_kb_of(8))

    assert fake.peak > 1, "requests never overlapped"
    assert fake.peak <= 4, "the configured ceiling was exceeded"
    # `requests_made` is incremented from every worker, so it has to be counted
    # under a lock to mean what its name says.
    assert gen.requests_made == len(fake.requests) == 8


def test_summary_concurrency_puts_more_than_one_converse_in_flight():
    """The per-component half is the ~6,215-call one; Converse cannot batch, so
    threading is the only lever and it has to actually overlap."""
    import threading
    import time

    class _Concurrent:
        def __init__(self) -> None:
            self.lock = threading.Lock()
            self.in_flight = 0
            self.peak = 0

        def converse(self, **kwargs: Any) -> Dict[str, Any]:
            with self.lock:
                self.in_flight += 1
                self.peak = max(self.peak, self.in_flight)
            try:
                time.sleep(0.05)
                return {"output": {"message": {"content": [{"text": "does a thing."}]}}}
            finally:
                with self.lock:
                    self.in_flight -= 1

    fake = _Concurrent()
    gen = ProseGenerator(overview_model_id="o", summary_model_id="s", client=fake,
        summary_concurrency=4,
    )
    kb = _kb([_component(f"c{i}") for i in range(8)])

    assert gen.summarize_knowledge_base(kb) == 8
    assert fake.peak > 1, "summary calls never overlapped"
    assert fake.peak <= 4, "the configured ceiling was exceeded"


@pytest.mark.parametrize("role, overrides, refusal", [
    # Titan at the default 96 was accepted, then degraded every batch to individual
    # calls at runtime - 65 warnings and a batching win of exactly zero.
    ("embedding", {"id": TITAN, "dimension": 1024}, "one text per request"),
    ("embedding", {"batch_size": 5000}, "less than or equal to 96"),
    ("embedding", {"concurrency": 100000}, "less than or equal to 64"),
    ("component_summary", {"concurrency": 100000}, "less than or equal to 64"),
])
def test_a_batch_or_concurrency_setting_that_cannot_work_is_refused_at_startup(
    role, overrides, refusal
):
    """A config typo must break before the run, not deep inside it."""
    with pytest.raises(ValidationError, match=refusal):
        LorekeeperConfig(models={role: overrides})


def test_a_model_that_cannot_batch_stays_configurable_at_a_batch_size_of_one():
    """The refusal is of the mismatch, not of Titan - declaring 1 must still work."""
    config = LorekeeperConfig(models={
        "embedding": {"id": TITAN, "dimension": 1024, "batch_size": 1}
    })

    assert config.models.embedding.batch_size == 1


@pytest.mark.parametrize("boom", [
    NoCredentialsError(),
    ClientError({"Error": {"Code": "ExpiredTokenException", "Message": "gone"}},
        "InvokeModel"),
])
def test_a_client_that_cannot_reach_bedrock_at_all_fails_once_not_per_component(boom):
    """Expired credentials are not a bad text. Retrying them per component turned one
    broken run into thousands of attributed failures, each at the full retry budget."""
    class _Unusable(FakeBedrockEmbeddings):
        def invoke_model(self, **kwargs: Any) -> Dict[str, Any]:
            self.requests.append(kwargs)
            raise boom

    fake = _Unusable()
    gen = EmbeddingGenerator(model_id=COHERE, client=fake, batch_size=5, concurrency=1)

    with pytest.raises(type(boom)):
        gen.generate_for_knowledge_base(_kb_of(5))

    assert len(fake.requests) == 1, "the whole-run failure was retried per component"


def test_the_prose_client_retries_with_backoff_and_pools_for_its_concurrency(monkeypatch):
    """The summary half is the many-call one and runs 8-wide by default, so legacy
    retry and a 10-connection pool are not something an operator should have to fix."""
    seen: Dict[str, Any] = {}

    def _client(service: str, region_name: Optional[str] = None, config: Any = None) -> Any:
        seen["service"], seen["config"] = service, config
        return FakeBedrockConverse()

    monkeypatch.setattr(boto3, "client", _client)
    gen = ProseGenerator(overview_model_id="o", summary_model_id="s", summary_concurrency=8)

    assert gen.client is not None

    assert seen["service"] == "bedrock-runtime"
    assert seen["config"].retries == {"max_attempts": 10, "mode": "adaptive"}
    assert seen["config"].max_pool_connections == 16, "pool sized from the concurrency"


def test_the_embedding_text_leads_with_meaning_and_keeps_every_persisted_field():
    """The design enumerates the fields; their *order* is what a vector notices."""
    c = _component("alpha")
    c.signature = "def alpha(x: int) -> str"
    c.docstring = "Turns a number into a label."
    c.summary = "Formats an identifier for display."

    text = embedding_text(c)
    lines = text.splitlines()

    assert lines[0] == "Formats an identifier for display."
    assert lines[1] == "Turns a number into a label."
    assert "Type:" not in text and "File:" not in text and "Language:" not in text
    # Every field the design lists is still present, so a re-embed is reproducible.
    for value in (c.type, c.language, c.file_path, c.signature, c.qualified_name,
                  c.docstring, c.summary):
        assert value in text
    assert lines[-1] == f"{c.type} in {c.language} at {c.file_path}"


def test_a_component_without_prose_still_embeds_its_declaration():
    text = embedding_text(_component("bare"))

    assert text.splitlines()[0] == "mod.bare"
