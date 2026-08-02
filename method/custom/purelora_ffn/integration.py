from method.custom.purelora.integration import PureloraIntegration
from method.factory import CLMethodFactory


@CLMethodFactory.register("purelora_ffn")
class PureloraFfnIntegration(PureloraIntegration):
    """PureLoRA expert pool trained on FFN modules only."""

    pass


# ``core.load_model`` currently derives the integration class name with
# ``method_name.capitalize()``, so method names containing underscores need
# this compatibility alias.
Purelora_ffnIntegration = PureloraFfnIntegration
