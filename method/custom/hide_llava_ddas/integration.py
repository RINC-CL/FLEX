from __future__ import annotations

from method.custom.hide_llava.integration import (
    Hide_llavaIntegration,
    ensure_peft_extension_registered,
)
from method.factory import CLMethodFactory


@CLMethodFactory.register("hide_llava_ddas", "hide_ddas")
class Hide_llava_ddasIntegration(Hide_llavaIntegration):
    """HiDe LoRA experts hard-routed by argmax(DDAS logits)."""

    pass
