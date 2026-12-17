"""Prisma schemas: the ``datasource`` block of a ``*.prisma`` file.

A Node service using Prisma declares its database in the schema, not in code::

    datasource db {
      provider = "postgresql"
      url      = env("DATABASE_URL")
    }

so the declaration is read as configuration - a file reader beside the others,
whose rows go through the tier's secret rule like every row does - rather than off
an AST. Only ``datasource`` blocks are read (a ``generator`` block names a client
library, not a store), and only their ``key = value`` lines whose value is a string
or an ``env("X")`` call: the env call is a structural hole naming ``X``, the way
``os.getenv("X")`` is in a settings module. Any other line inside the block is
counted (``unparsed["prisma-schema"]``), never guessed at.
"""

from __future__ import annotations

import json
import re
from pathlib import PurePosixPath

from lorekeeper.ingestion.configuration.base import (ConfigurationReader,
    register_configuration_reader,
)
from lorekeeper.models.schema import ConfigRow

_BLOCK = re.compile(r"^\s*datasource\s+([A-Za-z_]\w*)\s*\{\s*$")
_ASSIGNMENT = re.compile(r"^\s*([A-Za-z_]\w*)\s*=\s*(.+?)\s*$")
_ENV = re.compile(r'^env\(\s*"([^"]+)"\s*\)$')


def _strip_comment(line: str) -> str:
    quote = False
    for index, ch in enumerate(line):
        if ch == '"' and (index == 0 or line[index - 1] != "\\"):
            quote = not quote
        elif not quote and line.startswith("//", index):
            return line[:index]
    return line


@register_configuration_reader
class PrismaSchemaReader(ConfigurationReader):
    """``*.prisma``: ``datasource.<name>.<key>`` rows."""

    name = "prisma-schema"

    def matches(self, rel_path: str, tree: frozenset[str]) -> bool:
        return PurePosixPath(rel_path).suffix == ".prisma"

    def read(self, rel_path: str, data: bytes) -> list[ConfigRow]:
        rows: list[ConfigRow] = []
        block: str | None = None
        for number, line in enumerate(self.text(data).splitlines(), start=1):
            text = _strip_comment(line).strip()
            if block is None:
                match = _BLOCK.match(text)
                if match is not None:
                    block = match.group(1)
                continue
            if text == "}":
                block = None
                continue
            if not text:
                continue
            assignment = _ASSIGNMENT.match(text)
            if assignment is None:
                self.skip()
                continue
            key, value = f"datasource.{block}.{assignment.group(1)}", assignment.group(2)
            env = _ENV.match(value)
            if env is not None:
                rows.append(
                    self.row(
                        key=key,
                        raw=value,
                        file=rel_path,
                        line=number,
                        literal_ok=False,
                        placeholders=[env.group(1)],
                    )
                )
            elif value.startswith('"') and value.endswith('"') and len(value) >= 2:
                try:
                    literal = json.loads(value)
                except ValueError:
                    self.skip()
                    continue
                rows.append(self.row(key=key, raw=literal, file=rel_path, line=number))
            else:
                self.skip()
        return rows
