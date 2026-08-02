from __future__ import annotations

from method.custom.disco.integration import DiscoIntegration, ensure_peft_extension_registered
from method.factory import CLMethodFactory


@CLMethodFactory.register("disco_ranpac")
class Disco_ranpacIntegration(DiscoIntegration):
    """DISCO LoRA experts routed by a text-only RanPAC classifier."""

    pass
