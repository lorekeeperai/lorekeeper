"""`lorekeeper init` deploys the one `lorekeeper` stack and writes the config.

Every AWS resource lives in that stack and only `init` creates or updates it. The
Lambda's zip cannot be uploaded before the bucket exists, so the discriminating
case is the first install: a CREATE change set with ``HasCode=false``, the
upload, then an UPDATE with ``HasCode=true``. Every later run is one UPDATE, and
a change set that reports no changes is success. Any failure between the
embedding call and the stack outputs exits 1 and writes nothing.

Everything runs against :mod:`tests.unit.fake_deploy`. No AWS.
"""

from __future__ import annotations

import os
import sys
import tomllib
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner

from lorekeeper import cli as cli_module
from lorekeeper import deploy
from lorekeeper.models.config import CONFIG_PATH_ENV, DEFAULT_CONFIG_FILE
from tests.unit.fake_deploy import (QUEUE_URL,
    ZIP_SHA,
    FakeCloudFormation,
    FakeEmbedder,
    FakeS3,
    FakeSqs,
    stub_init_deploy,
)

# bucket, vector bucket, region, profile, queue? Y, save? Y
FIRST_INSTALL = "my-kb\nmy-kb-vectors\neu-west-1\nlorekeeper-dev\ny\ny\n"
FIRST_INSTALL_NO_QUEUE = "my-kb\nmy-kb-vectors\neu-west-1\nlorekeeper-dev\nn\ny\n"
EXPECTED_KEY = f"_deploy/{ZIP_SHA}.zip"


@pytest.fixture
def runner(monkeypatch):
    runner = CliRunner()
    with runner.isolated_filesystem() as sandbox:
        monkeypatch.delenv(CONFIG_PATH_ENV, raising=False)
        runner.sandbox = Path(sandbox)
        yield runner


def _init(runner, input_text: str):
    return runner.invoke(cli_module.cli, ["init"], input=input_text)


def _written(runner) -> dict:
    return tomllib.loads((runner.sandbox / DEFAULT_CONFIG_FILE).read_text())


# --- the first install ------------------------------------------------------


def test_a_first_install_creates_without_code_uploads_then_updates_with_code(runner, monkeypatch):
    cfn, s3 = stub_init_deploy(monkeypatch)

    result = _init(runner, FIRST_INSTALL)

    assert result.exit_code == 0, result.output
    assert [c["type"] for c in cfn.change_sets] == ["CREATE", "UPDATE"]
    create, update = cfn.change_sets
    assert create["parameters"]["HasCode"] == "false" and create["parameters"]["CodeKey"] == ""
    assert update["parameters"]["HasCode"] == "true" and update["parameters"]["CodeKey"] == EXPECTED_KEY
    assert create["parameters"]["WithQueue"] == "true" and update["parameters"]["WithQueue"] == "true"
    assert s3.puts == [f"my-kb/{EXPECTED_KEY}"]
    assert len(cfn.executed) == 2
    # The upload happened between the two stack operations: the CREATE had to run
    # first for the bucket to exist, and the UPDATE needs the key in place.
    assert s3.heads == [f"my-kb/{EXPECTED_KEY}"]


def test_every_parameter_is_passed_explicitly_with_import_and_iam_capability(runner, monkeypatch):
    cfn, _ = stub_init_deploy(monkeypatch, dimension=1024)

    assert _init(runner, FIRST_INSTALL).exit_code == 0
    template = yaml.safe_load(open(deploy.template_path()).read().replace("!", ""))
    declared = set(template["Parameters"])
    for change_set in cfn.change_sets:
        assert set(change_set["parameters"]) == declared
        assert change_set["parameters"]["VectorDimension"] == "1024"
        assert change_set["parameters"]["KnowledgeBaseBucket"] == "my-kb"
        assert change_set["parameters"]["VectorBucket"] == "my-kb-vectors"
        assert change_set["parameters"]["VectorIndexName"] == "components"
        assert change_set["import"] is True
        assert change_set["capabilities"] == ["CAPABILITY_IAM"]


def test_the_submitted_template_names_the_storage_as_literals_for_auto_import(runner, monkeypatch):
    """Auto-import rejects a `!Ref`/`!Sub` name, so the storage names go literal before submit."""
    cfn, _ = stub_init_deploy(monkeypatch)

    assert _init(runner, FIRST_INSTALL).exit_code == 0
    body = cfn.change_sets[0]["template"]
    assert 'BucketName: "my-kb"' in body
    assert 'BucketName: "my-kb-logs"' in body
    assert 'VectorBucketName: "my-kb-vectors"' in body
    assert 'IndexName: "components"' in body
    # Line-anchored: the DestinationBucketName lines stay a `!Ref`/`!Sub`, and
    # they are no resource names for auto-import to match on.
    lines = [line.strip() for line in body.splitlines()]
    named_by_ref = ("BucketName: !Ref", "BucketName: !Sub", "VectorBucketName: !Ref",
        "IndexName: !Ref")
    assert not [line for line in lines if line.startswith(named_by_ref)]
    assert 'DestinationBucketName: !Sub "${KnowledgeBaseBucket}-logs"' in lines
    # ...and the parameters are still declared, since they are still passed.
    assert "KnowledgeBaseBucket:\n    Type: String" in body


def test_the_dimension_comes_from_one_call_to_the_configured_model(runner, monkeypatch):
    stub_init_deploy(monkeypatch)

    assert _init(runner, FIRST_INSTALL).exit_code == 0
    assert len(FakeEmbedder.calls) == 1
    assert FakeEmbedder.calls[0]["model_id"] == "global.cohere.embed-v4:0"
    assert FakeEmbedder.calls[0]["region"] == "eu-west-1"
    assert FakeEmbedder.calls[0]["profile"] == "lorekeeper-dev"


def test_the_queue_url_output_lands_in_the_toml(runner, monkeypatch):
    stub_init_deploy(monkeypatch)

    assert _init(runner, FIRST_INSTALL).exit_code == 0
    written = _written(runner)
    assert written["reconcile_queue_url"] == QUEUE_URL
    assert written["s3_kb_bucket"] == "my-kb"
    assert written["s3_vector_bucket"] == "my-kb-vectors"
    assert written["aws_region"] == "eu-west-1"
    assert written["aws_profile"] == "lorekeeper-dev"


# --- a later run ------------------------------------------------------------


def test_an_existing_stack_gets_one_update_after_the_upload(runner, monkeypatch):
    cfn, s3 = stub_init_deploy(monkeypatch, cfn=FakeCloudFormation(exists=True))

    assert _init(runner, FIRST_INSTALL).exit_code == 0
    assert [c["type"] for c in cfn.change_sets] == ["UPDATE"]
    assert cfn.change_sets[0]["parameters"]["HasCode"] == "true"
    assert cfn.change_sets[0]["parameters"]["CodeKey"] == EXPECTED_KEY
    assert s3.puts == [f"my-kb/{EXPECTED_KEY}"]


def test_a_zip_already_in_the_bucket_is_not_uploaded_again(runner, monkeypatch):
    s3 = FakeS3()
    s3.objects[f"my-kb/{EXPECTED_KEY}"] = b"there"
    cfn, s3 = stub_init_deploy(monkeypatch, cfn=FakeCloudFormation(exists=True), s3=s3)

    result = _init(runner, FIRST_INSTALL)

    assert result.exit_code == 0, result.output
    assert s3.puts == []
    assert "already in my-kb" in result.output


def test_a_change_set_with_no_changes_is_success(runner, monkeypatch):
    cfn, _ = stub_init_deploy(monkeypatch, cfn=FakeCloudFormation(exists=True, no_changes=True))

    result = _init(runner, FIRST_INSTALL)

    assert result.exit_code == 0, result.output
    assert cfn.executed == []
    assert len(cfn.deleted) == 1
    assert _written(runner)["reconcile_queue_url"] == QUEUE_URL


def test_a_re_run_offers_the_existing_values_as_defaults_and_keeps_unprompted_keys(runner, monkeypatch):
    stub_init_deploy(monkeypatch)
    (runner.sandbox / DEFAULT_CONFIG_FILE).write_text(
        'aws_region = "ap-south-1"\n'
        'aws_profile = "old-profile"\n'
        's3_kb_bucket = "old-kb"\n'
        's3_vector_bucket = "old-vec"\n'
        'vector_index_name = "graph"\n'
        'enable_llm_enrichment = true\n'
        'max_traverse_depth = 9\n'
        '[models.embedding]\nid = "amazon.titan-embed-text-v2:0"\ndimension = 1024\nbatch_size = 1\n'
    )

    # Accept every default, then save.
    result = _init(runner, "\n\n\n\n\ny\n")

    assert result.exit_code == 0, result.output
    assert "[old-kb]" in result.output
    assert "[old-vec]" in result.output
    assert "[ap-south-1]" in result.output
    assert "[old-profile]" in result.output
    written = _written(runner)
    assert written["s3_kb_bucket"] == "old-kb"
    assert written["aws_profile"] == "old-profile"
    # Unprompted keys survive the rewrite.
    assert written["vector_index_name"] == "graph"
    assert written["enable_llm_enrichment"] is True
    assert written["max_traverse_depth"] == 9
    assert written["models"]["embedding"]["id"] == "amazon.titan-embed-text-v2:0"
    assert written["models"]["embedding"]["batch_size"] == 1
    # The loaded model is the one asked for its dimension, and the loaded index name
    # is the one the stack gets.
    assert FakeEmbedder.calls[0]["model_id"] == "amazon.titan-embed-text-v2:0"


def test_a_re_run_lets_a_prompted_value_be_changed(runner, monkeypatch):
    cfn, _ = stub_init_deploy(monkeypatch)
    (runner.sandbox / DEFAULT_CONFIG_FILE).write_text(
        'aws_region = "ap-south-1"\ns3_kb_bucket = "old-kb"\ns3_vector_bucket = "old-vec"\n'
    )

    result = _init(runner, "new-kb\n\neu-west-1\n\n\ny\n")

    assert result.exit_code == 0, result.output
    written = _written(runner)
    assert written["s3_kb_bucket"] == "new-kb"
    assert written["s3_vector_bucket"] == "old-vec"
    assert written["aws_region"] == "eu-west-1"
    assert "aws_profile" not in written  # blank stays unset, not ""
    assert cfn.change_sets[0]["parameters"]["KnowledgeBaseBucket"] == "new-kb"


# --- the queue is optional ---------------------------------------------------


def test_declining_the_queue_on_a_fresh_install_is_one_create_with_no_build_or_upload(runner, monkeypatch):
    built = []
    cfn, s3 = stub_init_deploy(monkeypatch,
        build=lambda *a, **k: built.append(1) or (_ for _ in ()).throw(AssertionError("built")))

    result = _init(runner, FIRST_INSTALL_NO_QUEUE)

    assert result.exit_code == 0, result.output
    assert [c["type"] for c in cfn.change_sets] == ["CREATE"]
    params = cfn.change_sets[0]["parameters"]
    assert params["WithQueue"] == "false" and params["HasCode"] == "false" and params["CodeKey"] == ""
    assert params["VectorDimension"] == "1536"  # the index still needs its dimension
    assert built == [] and s3.puts == [] and s3.heads == []
    assert "without a queue" in result.output and "in-process" in result.output
    # Unset, not "": TOML has no null, so the key is written commented out.
    assert "reconcile_queue_url" not in _written(runner)
    assert "# reconcile_queue_url =" in (runner.sandbox / DEFAULT_CONFIG_FILE).read_text()


def test_adding_the_queue_to_a_queue_less_stack_is_build_upload_and_one_update(runner, monkeypatch):
    cfn, s3 = stub_init_deploy(monkeypatch, cfn=FakeCloudFormation(exists=True, has_queue=False))
    (runner.sandbox / DEFAULT_CONFIG_FILE).write_text(
        'aws_region = "eu-west-1"\ns3_kb_bucket = "my-kb"\ns3_vector_bucket = "my-kb-vectors"\n'
    )

    result = _init(runner, "\n\n\n\ny\ny\n")

    assert result.exit_code == 0, result.output
    assert [c["type"] for c in cfn.change_sets] == ["UPDATE"]
    params = cfn.change_sets[0]["parameters"]
    assert params["WithQueue"] == "true" and params["HasCode"] == "true" and params["CodeKey"] == EXPECTED_KEY
    assert s3.puts == [f"my-kb/{EXPECTED_KEY}"]
    assert _written(runner)["reconcile_queue_url"] == QUEUE_URL


def test_removing_an_empty_queue_is_one_update_and_clears_the_url(runner, monkeypatch):
    sqs = FakeSqs(visible=0, in_flight=0)
    cfn, s3 = stub_init_deploy(monkeypatch, cfn=FakeCloudFormation(exists=True, has_queue=True), sqs=sqs)
    (runner.sandbox / DEFAULT_CONFIG_FILE).write_text(
        'aws_region = "eu-west-1"\ns3_kb_bucket = "my-kb"\ns3_vector_bucket = "my-kb-vectors"\n'
        f'reconcile_queue_url = "{QUEUE_URL}"\n'
    )

    result = _init(runner, "\n\n\n\nn\ny\n")

    assert result.exit_code == 0, result.output
    assert "(currently deployed)" in result.output
    assert sqs.asked == [QUEUE_URL]
    assert [c["type"] for c in cfn.change_sets] == ["UPDATE"]
    params = cfn.change_sets[0]["parameters"]
    assert params["WithQueue"] == "false" and params["HasCode"] == "false"
    assert s3.puts == [] and s3.heads == []
    assert "reconcile_queue_url" not in _written(runner)


@pytest.mark.parametrize("visible,in_flight", [(3, 0), (0, 2)])
def test_removing_a_queue_that_still_holds_messages_is_refused(runner, monkeypatch, visible, in_flight):
    """A queued message is a link step some member is owed; deleting the queue loses it."""
    sqs = FakeSqs(visible=visible, in_flight=in_flight)
    cfn, _ = stub_init_deploy(monkeypatch, cfn=FakeCloudFormation(exists=True, has_queue=True), sqs=sqs)
    before = ('aws_region = "eu-west-1"\ns3_kb_bucket = "my-kb"\ns3_vector_bucket = "my-kb-vectors"\n'
        f'reconcile_queue_url = "{QUEUE_URL}"\n')
    (runner.sandbox / DEFAULT_CONFIG_FILE).write_text(before)

    result = _init(runner, "\n\n\n\nn\ny\n")

    assert result.exit_code == 1, result.output
    assert f"still holds {visible + in_flight} message(s)" in result.output
    assert "re-run with Y" in result.output
    assert cfn.change_sets == []
    assert (runner.sandbox / DEFAULT_CONFIG_FILE).read_text() == before


def test_declining_the_queue_on_a_stack_that_has_none_asks_sqs_nothing(runner, monkeypatch):
    sqs = FakeSqs(visible=99)  # would refuse if consulted
    cfn, _ = stub_init_deploy(monkeypatch, cfn=FakeCloudFormation(exists=True, has_queue=False), sqs=sqs)

    result = _init(runner, FIRST_INSTALL_NO_QUEUE)

    assert result.exit_code == 0, result.output
    assert sqs.asked == []
    assert [c["type"] for c in cfn.change_sets] == ["UPDATE"]
    assert cfn.change_sets[0]["parameters"]["WithQueue"] == "false"


def test_the_queue_prompt_defaults_to_yes_either_way(runner, monkeypatch):
    stub_init_deploy(monkeypatch)

    result = _init(runner, FIRST_INSTALL)

    assert "Deploy the reconcile queue for parallel ingests? [Y/n]" in result.output
    assert "(currently deployed)" not in result.output


# --- save ---------------------------------------------------------------------


def test_the_save_question_is_asked_before_anything_touches_aws(runner, monkeypatch):
    """SAM's order: every question first, then the work; the file is still written last."""
    order = []
    cfn, s3 = stub_init_deploy(monkeypatch)
    real_confirm = cli_module.click.confirm

    def recording_confirm(text, *args, **kwargs):
        order.append(("prompt", text.split("?")[0]))
        return real_confirm(text, *args, **kwargs)

    monkeypatch.setattr(cli_module.click, "confirm", recording_confirm)
    real_embed = FakeEmbedder.generate_embedding
    monkeypatch.setattr(FakeEmbedder, "generate_embedding",
        lambda self, *a, **k: order.append(("embed", None)) or real_embed(self, *a, **k))
    real_create = cfn.create_change_set
    monkeypatch.setattr(cfn, "create_change_set",
        lambda **kw: order.append(("change_set", kw["ChangeSetType"])) or real_create(**kw))
    real_put = s3.put_object
    monkeypatch.setattr(s3, "put_object", lambda **kw: order.append(("upload", None)) or real_put(**kw))
    real_write = Path.write_text
    monkeypatch.setattr(Path, "write_text",
        lambda self, *a, **k: order.append(("write", self.name)) or real_write(self, *a, **k))

    result = _init(runner, FIRST_INSTALL)

    assert result.exit_code == 0, result.output
    assert order == [
        ("prompt", "Deploy the reconcile queue for parallel ingests"),
        ("prompt", "Save to lorekeeper.toml"),
        ("embed", None),
        ("change_set", "CREATE"),
        ("upload", None),
        ("change_set", "UPDATE"),
        ("write", DEFAULT_CONFIG_FILE),
    ]
    # The written file carries what only the deploy could tell it.
    assert _written(runner)["reconcile_queue_url"] == QUEUE_URL


def test_next_steps_are_exactly_review_and_ingest(runner, monkeypatch):
    stub_init_deploy(monkeypatch)

    result = _init(runner, FIRST_INSTALL)

    steps = [line.strip() for line in result.output.splitlines() if line.strip()[:2] in ("1.", "2.", "3.")]
    assert len(steps) == 2
    assert steps[0].startswith("1. Review lorekeeper.toml")
    assert steps[1] == "2. Run: lorekeeper ingest <repo-url>"
    assert "credentials" not in result.output


def test_declining_the_save_still_deploys_and_writes_nothing(runner, monkeypatch):
    """n is asked up front but honoured at the end: the stack is wanted, the file is not."""
    cfn, s3 = stub_init_deploy(monkeypatch)

    result = _init(runner, "my-kb\nmy-kb-vectors\neu-west-1\n\n\nn\n")

    assert result.exit_code == 0, result.output
    assert not (runner.sandbox / DEFAULT_CONFIG_FILE).exists()
    assert [c["type"] for c in cfn.change_sets] == ["CREATE", "UPDATE"]  # the deploy still happened
    assert s3.puts == [f"my-kb/{EXPECTED_KEY}"]
    assert result.output.rstrip().endswith("Not saved.")


def test_declining_the_save_leaves_an_existing_file_untouched(runner, monkeypatch):
    stub_init_deploy(monkeypatch)
    before = 'aws_region = "ap-south-1"\ns3_kb_bucket = "old-kb"\ns3_vector_bucket = "old-vec"\n'
    (runner.sandbox / DEFAULT_CONFIG_FILE).write_text(before)

    assert _init(runner, "\n\n\n\n\nn\n").exit_code == 0
    assert (runner.sandbox / DEFAULT_CONFIG_FILE).read_text() == before


# --- failures: exit 1, nothing written --------------------------------------


def _assert_failed_without_writing(runner, result, needle: str):
    assert result.exit_code == 1, result.output
    assert needle in result.output
    assert not (runner.sandbox / DEFAULT_CONFIG_FILE).exists()


def test_an_embedding_failure_stops_before_any_build_or_stack_call(runner, monkeypatch):
    cfn, s3 = stub_init_deploy(monkeypatch, embed_fail="model access denied")
    built = []
    monkeypatch.setattr(deploy, "build_lambda_zip", lambda *a, **k: built.append(1))

    result = _init(runner, FIRST_INSTALL)

    _assert_failed_without_writing(runner, result, "model access denied")
    assert built == [] and cfn.change_sets == [] and s3.puts == []


def test_a_pip_failure_stops_before_any_stack_call(runner, monkeypatch):
    def failing_build(root, workdir, python="python"):
        raise deploy.DeployError("pip failed building the Lambda package (exit 1):\nNo matching distribution")

    cfn, _ = stub_init_deploy(monkeypatch, build=failing_build)

    result = _init(runner, FIRST_INSTALL)

    _assert_failed_without_writing(runner, result, "pip failed")
    assert cfn.change_sets == []


def test_a_failed_change_set_is_fatal(runner, monkeypatch):
    stub_init_deploy(monkeypatch, cfn=FakeCloudFormation(change_set_fails="Template format error: bad"))

    result = _init(runner, FIRST_INSTALL)

    _assert_failed_without_writing(runner, result, "change set init-")


def test_a_stack_that_rolls_back_is_fatal(runner, monkeypatch):
    stub_init_deploy(monkeypatch, cfn=FakeCloudFormation(stack_fails="ROLLBACK_COMPLETE"))

    result = _init(runner, FIRST_INSTALL)

    _assert_failed_without_writing(runner, result, "ROLLBACK_COMPLETE")


def test_a_failed_upload_is_fatal_and_no_update_follows(runner, monkeypatch):
    cfn, _ = stub_init_deploy(monkeypatch, s3=FakeS3(put_fails=True))

    result = _init(runner, FIRST_INSTALL)

    _assert_failed_without_writing(runner, result, "AccessDenied")
    assert [c["type"] for c in cfn.change_sets] == ["CREATE"]


def test_a_stack_without_a_queue_url_output_is_fatal(runner, monkeypatch):
    stub_init_deploy(monkeypatch, cfn=FakeCloudFormation(outputs={"VectorBucket": "x"}))

    result = _init(runner, FIRST_INSTALL)

    _assert_failed_without_writing(runner, result, "QueueUrl")


def test_a_failure_on_a_re_run_leaves_the_existing_file_untouched(runner, monkeypatch):
    stub_init_deploy(monkeypatch, embed_fail="throttled")
    before = 'aws_region = "ap-south-1"\ns3_kb_bucket = "old-kb"\ns3_vector_bucket = "old-vec"\n'
    (runner.sandbox / DEFAULT_CONFIG_FILE).write_text(before)

    result = _init(runner, "\n\n\n\n\n\n")

    assert result.exit_code == 1
    assert (runner.sandbox / DEFAULT_CONFIG_FILE).read_text() == before


# --- the deploy module on its own --------------------------------------------


def test_render_template_refuses_a_template_it_no_longer_recognises():
    with pytest.raises(deploy.DeployError, match="render_template"):
        deploy.render_template("Resources: {}", kb_bucket="a", vector_bucket="b", index_name="c")


def test_the_rendered_template_is_still_the_template_with_only_the_names_changed():
    """The vector bucket's name appears on the bucket and again on its index; both go literal.

    The access-log bucket's own name goes literal too; its DestinationBucketName
    does not.
    """
    body = deploy.template_path().read_text()
    rendered = deploy.render_template(body, kb_bucket="kb", vector_bucket="vec", index_name="idx")

    changed = [(a, b) for a, b in zip(body.splitlines(), rendered.splitlines()) if a != b]
    assert len(body.splitlines()) == len(rendered.splitlines())
    assert [b.strip() for _, b in changed] == ['BucketName: "kb"', 'BucketName: "kb-logs"',
        'VectorBucketName: "vec"', 'VectorBucketName: "vec"', 'IndexName: "idx"']


def test_fixed_parameters_match_the_template_defaults():
    """`init` passes every parameter explicitly, so these must track the template."""
    template = yaml.safe_load(deploy.template_path().read_text().replace("!", ""))
    for name, value in deploy.FIXED_PARAMETERS.items():
        assert str(template["Parameters"][name]["Default"]) == value


def test_build_lambda_zip_refuses_a_root_without_a_pyproject(tmp_path):
    with pytest.raises(deploy.DeployError, match="pyproject"):
        deploy.build_lambda_zip(tmp_path, tmp_path)


def test_build_lambda_zip_zips_the_installed_tree_flat_without_pycache(tmp_path, monkeypatch):
    """pip is stubbed to lay out a site dir; the zip has to carry it at the root, byte-stable."""
    import subprocess
    import zipfile

    root = tmp_path / "root"
    root.mkdir()
    (root / "pyproject.toml").write_text("[project]\nname='x'\n")

    def fake_run(command, capture_output, text, env):
        # A literal argv[0], resolved through PATH with this interpreter's directory first.
        assert command[:3] == ["python3", "-m", "pip"]
        first = env["PATH"].split(os.pathsep)[0]
        assert first == str(Path(sys.executable).absolute().parent)
        site = Path(command[command.index("--target") + 1])
        (site / "lorekeeper").mkdir(parents=True)
        (site / "lorekeeper" / "__init__.py").write_text("")
        (site / "lorekeeper" / "__pycache__").mkdir()
        (site / "lorekeeper" / "__pycache__" / "x.pyc").write_bytes(b"\x00")
        (site / "boto3").mkdir()
        (site / "boto3" / "__init__.py").write_text("")
        (site / "bin").mkdir()
        (site / "bin" / "lorekeeper").write_text("#!")
        assert "--platform" in command and "manylinux2014_x86_64" in command
        assert "--only-binary=:all:" in command and "3.14" in command
        return subprocess.CompletedProcess(["<fake>"], 0, "", "")

    monkeypatch.setattr(subprocess, "run", fake_run)
    zip_path, sha = deploy.build_lambda_zip(root, tmp_path / "w1")
    _, sha_again = deploy.build_lambda_zip(root, tmp_path / "w2")

    names = zipfile.ZipFile(zip_path).namelist()
    assert set(names) == {"lorekeeper/__init__.py", "boto3/__init__.py"}
    assert sha == sha_again
    assert deploy.code_key(sha) == f"_deploy/{sha}.zip"


def test_build_lambda_zip_reports_pip_failure(tmp_path, monkeypatch):
    import subprocess

    root = tmp_path / "root"
    root.mkdir()
    (root / "pyproject.toml").write_text("")
    monkeypatch.setattr(subprocess, "run",
        lambda command, capture_output, text, env: subprocess.CompletedProcess(["<fake>"], 1, "",
            "ERROR: no wheel for 3.14"))

    with pytest.raises(deploy.DeployError, match="no wheel for 3.14"):
        deploy.build_lambda_zip(root, tmp_path / "w")


def test_build_lambda_zip_needs_a_python3_beside_the_interpreter(tmp_path, monkeypatch):
    import subprocess

    root = tmp_path / "root"
    root.mkdir()
    (root / "pyproject.toml").write_text("")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "python3.14").write_text("")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("pip must not run"))

    with pytest.raises(deploy.DeployError, match=f"no python3 in {bin_dir}"):
        deploy.build_lambda_zip(root, tmp_path / "w", python=str(bin_dir / "python3.14"))
