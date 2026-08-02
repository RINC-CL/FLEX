from __future__ import annotations

from method.custom.disco.integration import DiscoIntegration, ensure_peft_extension_registered
from method.factory import CLMethodFactory


@CLMethodFactory.register("disco_ddas")
class Disco_ddasIntegration(DiscoIntegration):
    """DISCO LoRA experts routed by a migrated PureLoRA DDAS soft mask_signal."""

    pass
