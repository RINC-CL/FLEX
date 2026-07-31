from method.custom.purelora.integration import (
    PureloraIntegration,
    ensure_peft_extension_registered,
)
from method.factory import CLMethodFactory


@CLMethodFactory.register("purelora_ranpac")
class Purelora_ranpacIntegration(PureloraIntegration):
    """PureLoRA expert pool routed by dual-modality RanPAC classifiers."""

    pass


PureloraRanpacIntegration = Purelora_ranpacIntegration
