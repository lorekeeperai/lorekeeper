"""The probe ``test_seams_providers`` runs in a spawned interpreter.

Kept free of heavy imports, so that the child imports only this module before
the providers package, and whatever cloud SDK it then finds loaded came from
``lorekeeper.seams.providers``.
"""

import sys

CLOUD_SDKS = ("boto3", "botocore", "hvac", "azure", "google.cloud", "kubernetes", "consul",
    "nacos", "requests", "httpx")


def loaded_sdks() -> list:
    return [name for name in CLOUD_SDKS if name in sys.modules]


def probe(queue) -> None:
    """Put ``("tainted", sdks)`` if an SDK was loaded before the import, else ``("ok", sdks)``."""
    already = loaded_sdks()
    if already:
        queue.put(("tainted", already))
        return
    import lorekeeper.seams.providers  # noqa: F401

    queue.put(("ok", loaded_sdks()))
