"""Value providers. Importing this package registers every provider.

``toml`` is registered first and is the only real provider; the
twelve others are contract-tested stubs. Registration order is the order
``registered_value_providers()`` lists them in, not the resolution order - that
is ``[seams] providers``.
"""

from lorekeeper.seams.providers.base import (ProviderUnavailable,
    Resolution,
    UnconfiguredProvider,
    ValueProvider,
    ValueResolver,
    credential_in_value,
    get_value_provider,
    register_value_provider,
    registered_value_providers,
)

# Importing each module runs its @register_value_provider decorator.
from lorekeeper.seams.providers.toml import TomlValueProvider
from lorekeeper.seams.providers.ssm import SsmParameterProvider
from lorekeeper.seams.providers.secretsmanager import SecretsManagerProvider
from lorekeeper.seams.providers.vault import VaultProvider
from lorekeeper.seams.providers.azure_keyvault import AzureKeyVaultProvider
from lorekeeper.seams.providers.gcp_secretmanager import GcpSecretManagerProvider
from lorekeeper.seams.providers.nacos import NacosProvider
from lorekeeper.seams.providers.spring_cloud_config import SpringCloudConfigProvider
from lorekeeper.seams.providers.consul import ConsulProvider
from lorekeeper.seams.providers.kubernetes import KubernetesProvider
from lorekeeper.seams.providers.route53 import Route53Provider
from lorekeeper.seams.providers.terraform_outputs import TerraformOutputsProvider
from lorekeeper.seams.providers.ci_variables import CiVariablesProvider

__all__ = [
    "AzureKeyVaultProvider",
    "CiVariablesProvider",
    "ConsulProvider",
    "GcpSecretManagerProvider",
    "KubernetesProvider",
    "NacosProvider",
    "ProviderUnavailable",
    "Resolution",
    "Route53Provider",
    "SecretsManagerProvider",
    "SpringCloudConfigProvider",
    "SsmParameterProvider",
    "TerraformOutputsProvider",
    "TomlValueProvider",
    "UnconfiguredProvider",
    "ValueProvider",
    "ValueResolver",
    "VaultProvider",
    "credential_in_value",
    "get_value_provider",
    "register_value_provider",
    "registered_value_providers",
]
