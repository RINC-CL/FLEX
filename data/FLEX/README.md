# FLEX instructions (Hugging Face dataset)

This folder documents the **text-only** FLEX release.

| File | Purpose |
| :--- | :--- |
| [`manifest.json`](manifest.json) | Task order, sample counts, env vars, HF URLs |
| [`IMAGE_SOURCES.md`](IMAGE_SOURCES.md) | Where to get images + per-task path examples |
| [`FLEX_instructions.sha256`](FLEX_instructions.sha256) | Checksum for `FLEX_instructions.zip` |

**Download the zip from Hugging Face (not from this git tree):**

- https://huggingface.co/datasets/yhyet/FLEX  
- https://huggingface.co/datasets/yhyet/FLEX/resolve/main/FLEX_instructions.zip  

After unzip:

```bash
export FLEX_ROOT=/path/to/datasets/FLEX
export FLEX_INSTRUCTION_ROOT=$FLEX_ROOT/instructions
```

Then follow [`IMAGE_SOURCES.md`](IMAGE_SOURCES.md) for images and the repository root [`README.md`](../../README.md) for training.
