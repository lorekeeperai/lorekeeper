"""Terraform / OpenTofu's own configuration layer.

The layer an infra repository is configured through, read with Terraform's
documented precedence: a variable's literal ``default`` (0) < the environment,
``TF_VAR_*`` (1) < ``terraform.tfvars`` (2) < ``terraform.tfvars.json`` (3) <
``*.auto.tfvars`` / ``*.auto.tfvars.json`` in lexical order (4) < a ``-var-file`` (5).
(Corrected 2026-10-09: ``TF_VAR_*`` was ranked strongest here;
Terraform loads the environment FIRST and every definitions file overrides it.)

* Which ``-var-file`` a run passed is not in the repository, so every ``*.tfvars``
  that Terraform does not load by itself is a **profile alternative** named after
  its file (``all.tfvars`` -> ``all``), recorded and never picked (D5). The plan is
  what settles it.
* A committed ``*.tfvars.example`` is a template: its literals count, its
  stand-ins (``<password>``, ``changeme``) are holes with no literal. It is an
  alternative too (``profile="example"``) - nothing loads it as it stands.
* ``locals`` are read only when literal; a reference or a template is the plan's.
* ``sensitive = true`` is the deny list the author already wrote, and it denies the
  variable **wherever** its value is written - a default, a tfvars, an example or a
  ``TF_VAR_`` in a ``.env`` - which is why it is applied in ``finish``, over every
  reader's rows, rather than per file. A sensitive variable gets a denied row of its
  own even without a default, so its name is on record. Denial is by key across the
  space, so a sensitive variable in one module also denies a same-named variable in
  another: over-denying costs a value, under-denying leaks one.

The HCL is parsed with the tree-sitter-hcl grammar the Terraform tier uses, but
not through its walk - that walk builds components; this one reads values.
"""

from __future__ import annotations

from pathlib import PurePosixPath
from typing import Any

from lorekeeper.ingestion.configuration import _values
from lorekeeper.ingestion.configuration.base import (ConfigurationReader,
    is_template_marker,
    register_configuration_reader,
)
from lorekeeper.ingestion.configuration.secrets import is_secret_key
from lorekeeper.models.schema import ConfigRow

PRECEDENCE_DEFAULT = 0
PRECEDENCE_TF_VAR = 1
PRECEDENCE_TFVARS = 2
PRECEDENCE_TFVARS_JSON = 3
PRECEDENCE_AUTO = 4
PRECEDENCE_VAR_FILE = 5

_TF_VAR = "TF_VAR_"
_EXAMPLE = ".example"


def _var_file(name: str) -> tuple[int, str | None, bool, bool] | None:
    """``(precedence, profile, is_json, is_template)`` for a variable-definitions file."""
    template = name.endswith(_EXAMPLE)
    if template:
        name = name[: -len(_EXAMPLE)]
    is_json = name.endswith(".tfvars.json")
    if is_json:
        stem = name[: -len(".tfvars.json")]
    elif name.endswith(".tfvars"):
        stem = name[: -len(".tfvars")]
    else:
        return None
    if stem == "terraform":
        precedence = PRECEDENCE_TFVARS_JSON if is_json else PRECEDENCE_TFVARS
        profile = None
    elif stem.endswith(".auto"):
        precedence, profile = PRECEDENCE_AUTO, None
    else:
        precedence, profile = PRECEDENCE_VAR_FILE, stem
    if template:
        profile = "example" if profile is None else f"{profile}.example"
    return precedence, profile, is_json, template


@register_configuration_reader
class TerraformVarsReader(ConfigurationReader):
    """``variable`` defaults, literal ``locals``, tfvars files and ``TF_VAR_*``."""

    name = "terraform-vars"

    def matches(self, rel_path: str, tree: frozenset[str]) -> bool:
        name = PurePosixPath(rel_path).name
        return name.endswith((".tf", ".tofu")) or _var_file(name) is not None

    def read(self, rel_path: str, data: bytes) -> list[ConfigRow]:
        name = PurePosixPath(rel_path).name
        spec = _var_file(name)
        if spec is None:
            return self._read_module(rel_path, data)
        precedence, profile, is_json, template = spec
        if is_json:
            return self._read_json_tfvars(rel_path, data, precedence, profile, template)
        return self._read_hcl_tfvars(rel_path, data, precedence, profile, template)

    def _value_row(
        self,
        key: str,
        value: Any,
        rel_path: str,
        line: int,
        precedence: int,
        profile: str | None,
        template: bool = False,
    ) -> ConfigRow | None:
        if value is None:
            return None  # a null is Terraform's "unset", not a value
        scalar = not _values.is_collection(value)
        redacted = False
        if not scalar:
            # The key rule sees `var.db`; a member `password` inside the map would
            # otherwise be rendered into `raw` in full. A map that is nothing but
            # secrets is the secret: denied whole.
            value, redacted = _values.redact(
                value, lambda member: is_secret_key(member, self.deny_extra)
            )
            if (
                redacted
                and isinstance(value, dict)
                and all(v is _values.REDACTED for v in value.values())
            ):
                return self.row(
                    key=key,
                    raw=None,
                    file=rel_path,
                    line=line,
                    precedence=precedence,
                    profile=profile,
                    literal_ok=False,
                    denied=True,
                )
        marker = template and isinstance(value, str) and is_template_marker(value)
        row = self.row(
            key=key,
            raw=_values.render(value),
            file=rel_path,
            line=line,
            precedence=precedence,
            profile=profile,
            literal_ok=scalar and not marker,
        )
        return row.model_copy(update={"scrubbed": True}) if redacted else row

    def _read_module(self, rel_path: str, data: bytes) -> list[ConfigRow]:
        root = _values.parse("hcl", data)
        body = next((c for c in root.children if c.type == "body"), None)
        rows: list[ConfigRow] = []
        for block_type, labels, block, inner in _values.hcl_blocks(body):
            if block_type == "variable" and len(labels) == 1:
                rows.extend(self._variable(rel_path, labels[0], block, inner))
            elif block_type == "locals":
                for local, attribute, expr in _values.hcl_attributes(inner):
                    try:
                        value = _values.hcl_value(expr)
                    except _values.NotLiteral:
                        continue
                    row = self._value_row(
                        f"local.{local}",
                        value,
                        rel_path,
                        _values.line_of(attribute),
                        PRECEDENCE_DEFAULT,
                        None,
                    )
                    if row is not None:
                        rows.append(row)
        return rows

    def _variable(self, rel_path: str, variable: str, block: Any, body: Any) -> list[ConfigRow]:
        attributes = {name: expr for name, _, expr in _values.hcl_attributes(body)}
        sensitive = False
        if "sensitive" in attributes:
            try:
                sensitive = _values.hcl_value(attributes["sensitive"]) is True
            except _values.NotLiteral:
                # A computed `sensitive` cannot be read; treat it as set - the safe
                # reading of a flag whose only job is to withhold a value.
                sensitive = True
        key = f"var.{variable}"
        line = _values.line_of(block)
        if sensitive:
            return [
                self.row(key=key, raw=None, file=rel_path, line=line, literal_ok=False, denied=True)
            ]
        if "default" not in attributes:
            return []
        try:
            value = _values.hcl_value(attributes["default"])
        except _values.NotLiteral:
            return []
        row = self._value_row(key, value, rel_path, line, PRECEDENCE_DEFAULT, None)
        return [row] if row is not None else []

    def _read_hcl_tfvars(
        self,
        rel_path: str,
        data: bytes,
        precedence: int,
        profile: str | None,
        template: bool,
    ) -> list[ConfigRow]:
        root = _values.parse("hcl", data)
        body = next((c for c in root.children if c.type == "body"), None)
        rows: list[ConfigRow] = []
        for variable, attribute, expr in _values.hcl_attributes(body):
            try:
                value = _values.hcl_value(expr)
            except _values.NotLiteral:
                self.skip()  # a tfvars value must be literal; this one is not
                continue
            row = self._value_row(
                f"var.{variable}",
                value,
                rel_path,
                _values.line_of(attribute),
                precedence,
                profile,
                template,
            )
            if row is not None:
                rows.append(row)
        return rows

    def _read_json_tfvars(
        self,
        rel_path: str,
        data: bytes,
        precedence: int,
        profile: str | None,
        template: bool,
    ) -> list[ConfigRow]:
        obj = _values.json_root_object(_values.parse("json", data))
        if obj is None:
            raise ValueError("a .tfvars.json file is one JSON object")
        rows: list[ConfigRow] = []
        for variable, pair, value_node in _values.json_pairs(obj):
            row = self._value_row(
                f"var.{variable}",
                _values.json_value(value_node),
                rel_path,
                _values.line_of(pair),
                precedence,
                profile,
                template,
            )
            if row is not None:
                rows.append(row)
        return rows

    def finish(self, rows: list[ConfigRow]) -> list[ConfigRow]:
        """Read ``TF_VAR_*`` as Terraform inputs, then spread ``sensitive``.

        A ``TF_VAR_<name>`` set by a ``.env``, a compose service or a manifest is
        kept as the environment row it is, and also read as ``var.<name>`` at the
        environment's rank - above a default, below every definitions file - with the
        same file, line and profile as its source.
        """
        derived: list[ConfigRow] = []
        for row in rows:
            variable = _tf_var_name(row.key)
            if variable is not None:
                derived.append(
                    row.model_copy(
                        update={
                            "key": f"var.{variable}",
                            "format": self.name,
                            "precedence": PRECEDENCE_TF_VAR,
                        }
                    )
                )
        everything = [*rows, *derived]
        sensitive: set[str] = {
            row.key[len("var.") :]
            for row in everything
            if row.denied and row.format == self.name and row.key.startswith("var.")
        }
        if not sensitive:
            return everything
        out: list[ConfigRow] = []
        for row in everything:
            variable = (
                row.key[len("var.") :] if row.key.startswith("var.") else _tf_var_name(row.key)
            )
            out.append(row.model_copy(update={"denied": True}) if variable in sensitive else row)
        return out


def _tf_var_name(key: str) -> str | None:
    """``x`` for ``TF_VAR_x`` / ``env.TF_VAR_x``; None otherwise."""
    bare = key.removeprefix("env.")
    if bare.startswith(_TF_VAR) and len(bare) > len(_TF_VAR):
        return bare[len(_TF_VAR) :]
    return None
