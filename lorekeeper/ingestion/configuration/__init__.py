"""Configuration value tier - the ``languages/`` sibling for config files.

Reads a repository's configuration into ``ConfigRow`` rows - key, value or
placeholder, file, line, precedence - and nothing more: it resolves no hole and
joins nothing. Importing this package registers every reader.
"""

from lorekeeper.ingestion.configuration.base import (ConfigurationReader,
    configuration_stats,
    read_configuration,
    register_configuration_reader,
    registered_configuration_readers,
    scan_holes,
)

# Importing each module runs its @register_configuration_reader decorators.
from lorekeeper.ingestion.configuration.code_settings import PhpConfigReader, PythonSettingsReader
from lorekeeper.ingestion.configuration.containers import (ComposeReader,
    DockerfileReader,
    HelmValuesReader,
    KubernetesManifestReader,
)
from lorekeeper.ingestion.configuration.dotenv import DotenvReader
from lorekeeper.ingestion.configuration.files import (JsonConfigReader,
    TomlConfigReader,
    YamlConfigReader,
)
from lorekeeper.ingestion.configuration.hocon import HoconReader
from lorekeeper.ingestion.configuration.prisma import PrismaSchemaReader
from lorekeeper.ingestion.configuration.spring import SpringPropertiesReader, SpringYamlReader
from lorekeeper.ingestion.configuration.terraform_vars import TerraformVarsReader

__all__ = [
    "ComposeReader",
    "ConfigurationReader",
    "DockerfileReader",
    "DotenvReader",
    "HelmValuesReader",
    "HoconReader",
    "JsonConfigReader",
    "KubernetesManifestReader",
    "PhpConfigReader",
    "PrismaSchemaReader",
    "PythonSettingsReader",
    "SpringPropertiesReader",
    "SpringYamlReader",
    "TerraformVarsReader",
    "TomlConfigReader",
    "YamlConfigReader",
    "configuration_stats",
    "read_configuration",
    "register_configuration_reader",
    "registered_configuration_readers",
    "scan_holes",
]
