"""Central path configuration for LLaVA backbone (edit paths before running)."""
from .common import CHECKPOINT_DIR, DEEPSPEED_CONFIG, LOG_DIR, PROJECT_ROOT, RESULT_DIR

# Edit these placeholders to your local checkpoint layout.
BASE_MODEL_PATH = "/path/to/models/LLaVA/llava-v1.5-7b-vicuna"
CLIP_PATH = "/path/to/models/LLaVA/clip-vit-large-patch14-336"
VISION_TOWER_PATH = CLIP_PATH
ROUTING_VISION_TOWER_PATH = CLIP_PATH

PRETRAIN_MM_PROJECTOR = f"{BASE_MODEL_PATH}/mm_projector.bin"
