from method.custom.purelora.integration import (
    PureloraIntegration,
    ensure_peft_extension_registered,
)
from method.factory import CLMethodFactory


@CLMethodFactory.register("purelora_ddas")
class Purelora_ddasIntegration(PureloraIntegration):
    """PureLoRA experts routed by DDAS autoencoders."""

    pass


PureloraDdasIntegration = Purelora_ddasIntegration
