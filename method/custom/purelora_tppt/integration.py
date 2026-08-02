from method.custom.purelora.integration import (
    PureloraIntegration,
    ensure_peft_extension_registered,
)
from method.factory import CLMethodFactory


@CLMethodFactory.register("purelora_tppt")
class Purelora_tpptIntegration(PureloraIntegration):
    """PureLoRA experts routed by TPPT stage-1 module."""

    pass


PureloraTpptIntegration = Purelora_tpptIntegration
