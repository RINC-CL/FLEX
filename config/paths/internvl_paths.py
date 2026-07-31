"""Central path configuration for the legacy LLaVA-style InternVL backbone."""
from .common import CHECKPOINT_DIR, DEEPSPEED_CONFIG, LOG_DIR, PROJECT_ROOT, RESULT_DIR

# Official Hugging Face snapshots used by the second-backbone experiment.
# The chat checkpoint contains the actual InternViT weights.  The lightweight
# ``-config`` directory only supplies InternViT's architecture and processor
# metadata while ``LOAD_VISION_TOWER_SEPARATELY`` remains False.
_INTERNVL_MODEL_ROOT = "/path/to/models/InternVL2"
BASE_MODEL_PATH = f"{_INTERNVL_MODEL_ROOT}/InternVL-Chat-ViT-6B-Vicuna-7B"
VISION_TOWER_PATH = f"{_INTERNVL_MODEL_ROOT}/InternViT-6B-224px-config"

# PureLoRA routing uses an independent CLIP image/text encoder, as for LLaVA.
ROUTING_VISION_TOWER_PATH = (
    "/path/to/models/LLaVA/clip-vit-large-patch14-336"
)
CLIP_PATH = ROUTING_VISION_TOWER_PATH

PRETRAIN_MM_PROJECTOR = f"{BASE_MODEL_PATH}/mm_projector.bin"

# If False: MLLM vision weights come from BASE_MODEL_PATH (InternVL-Chat checkpoint) at load time.
# If True: build vision tower from VISION_TOWER_PATH via load_model() (extra ~12GB load).
# VISION_TOWER_PATH is still used for InternViT config (architecture) when False.
#
# Zeroshot / eval baseline: use False — InternVL-Chat mm_projector expects 336px / 576 patches.
# Separate 224px InternViT (256 patches) causes severe VQA degradation (answers like "." / "Ъ").
# CL training may set True when the method intentionally swaps in a separate ViT.
LOAD_VISION_TOWER_SEPARATELY = False

# InternVL-Chat merged checkpoint uses 336px InternViT (576 patches + CLS).
# Applies only when LOAD_VISION_TOWER_SEPARATELY is False (ViT weights from BASE_MODEL_PATH).
# When True, infer/train load ViT from VISION_TOWER_PATH (e.g. 224px InternViT-6B-224px).
EMBEDDED_VISION_IMAGE_SIZE = 336

