# Contributing to Lorekeeper

Issues and pull requests are welcome. Run the test suite before opening one:

```sh
.venv/bin/python -m pytest -q
```

That suite is hermetic and offline.

New language support goes through the extractor registry, and new graph edges must be emitted by
the AST tier rather than inferred at query time.

## Licensing

Contributions are accepted under the Apache License 2.0 - the same license as the project (see
[LICENSE](LICENSE)). By submitting a pull request you agree to license your contribution under it.
