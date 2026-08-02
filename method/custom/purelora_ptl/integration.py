from method.custom.purelora.integration import (
    PureloraIntegration,
    ensure_peft_extension_registered,
)
from method.factory import CLMethodFactory


@CLMethodFactory.register("purelora_ptl")
class Purelora_ptlIntegration(PureloraIntegration):
    """PureLoRA experts routed by PTL (VAE Task Locator) stage-1 module."""

    pass


PureloraPtlIntegration = Purelora_ptlIntegration
