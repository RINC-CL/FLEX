from method.custom.purelora.integration import (
    PureloraIntegration,
    ensure_peft_extension_registered,
)
from method.factory import CLMethodFactory


@CLMethodFactory.register("purelora_hc")
class Purelora_hcIntegration(PureloraIntegration):
    """PureLoRA with multiple clustered prototypes per task."""

    pass
