"""
Pluggable, grammar-driven language extractors.

Public API:
    get_extractor(language)     -> LanguageExtractor for a language name (or None)
    language_extensions()       -> {language: [extensions]} for file discovery
    language_of_path(path)      -> language name owning a file's suffix (or None)
    registered_languages()      -> registered extractor classes
    LanguageExtractor, ExtractedEntity, ExtractedEdge, ExtractionResult

Service seams (routes + outbound client calls) are extracted by this same tier
via ``LanguageExtractor.extract_all``, so a seam's endpoint names come
from the same code that names components.

Languages: Java, Kotlin, PHP, Python + JavaScript, TypeScript / Node.js
+ Terraform / OpenTofu in HCL and JSON syntax. Go remains de-scoped. Adding a language = subclass LanguageExtractor,
decorate @register_language, and import it below so it registers.
"""

from lorekeeper.ingestion.languages.base import (
    ExtractedEdge,
    ExtractedEntity,
    ExtractionResult,
    LanguageExtractor,
    SELF_RECEIVERS,
    SeamSymbols,
    get_extractor,
    language_extensions,
    language_of_path,
    register_language,
    registered_languages,
)
from lorekeeper.ingestion.languages.seams import ClientCallSpec, RouteSpec

# Importing each module runs its @register_language decorator.
from lorekeeper.ingestion.languages.python import PythonExtractor
from lorekeeper.ingestion.languages.java import JavaExtractor
from lorekeeper.ingestion.languages.kotlin import KotlinExtractor
from lorekeeper.ingestion.languages.php import PhpExtractor
from lorekeeper.ingestion.languages.node import JavaScriptExtractor, TypeScriptExtractor
from lorekeeper.ingestion.languages.terraform import (TerraformExtractor,
    TerraformJsonExtractor,
)

#: Required-language set (registration order).
SUPPORTED_LANGUAGES = [cls.name for cls in registered_languages()]

__all__ = [
    "LanguageExtractor",
    "ExtractedEntity",
    "ExtractedEdge",
    "ExtractionResult",
    "SeamSymbols",
    "SELF_RECEIVERS",
    "RouteSpec",
    "ClientCallSpec",
    "get_extractor",
    "language_extensions",
    "language_of_path",
    "registered_languages",
    "register_language",
    "SUPPORTED_LANGUAGES",
    "PythonExtractor",
    "JavaExtractor",
    "KotlinExtractor",
    "PhpExtractor",
    "JavaScriptExtractor",
    "TypeScriptExtractor",
    "TerraformExtractor",
    "TerraformJsonExtractor",
]
