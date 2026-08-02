from method.custom.purelora.integration import (
    PureloraIntegration,
    ensure_peft_extension_registered,
)
from method.factory import CLMethodFactory


@CLMethodFactory.register("purelora_pras")
class Purelora_prasIntegration(PureloraIntegration):
    """PureLoRA experts routed by PRAS stage-1 module."""

    pass


PureloraPrasIntegration = Purelora_prasIntegration
