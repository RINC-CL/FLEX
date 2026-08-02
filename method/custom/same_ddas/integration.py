from __future__ import annotations

from method.custom.same.integration import SameIntegration, ensure_peft_extension_registered
from method.factory import CLMethodFactory


@CLMethodFactory.register("same_ddas")
class Same_ddasIntegration(SameIntegration):
    """SAME LoRA experts routed by a migrated PureLoRA DDAS soft mixture."""

    pass
