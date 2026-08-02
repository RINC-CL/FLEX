from method.custom.disco.integration import (
    DiscoIntegration,
    ensure_peft_extension_registered,
)
from method.factory import CLMethodFactory


@CLMethodFactory.register("disco_purelora_stage1")
class Disco_purelora_stage1Integration(DiscoIntegration):
    """Retain DISCO experts while reusing PureLoRA's base router exactly."""

    pass
