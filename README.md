# FGAA Vision Data (`Heptagon196/FGAA-vision-data`)

Dedicated release distribution repository for **[FGA-Advanced (FGAA)](https://github.com/Heptagon196/FGAA)** visual embedding FP16 indices.

Keeping automated index releases in this dedicated data repository keeps the main `Heptagon196/FGAA` repository's Releases page exclusively for application installers and binaries.

## How It Works

1. Every 6 hours (or via manual `workflow_dispatch`), GitHub Actions runs `.github/workflows/update-avatar-index.yml`.
2. It checks upstream `chaldea-data` (`version.json`, `servants.*.json`, `craftEssences.*.json`) for any newly added servants, ascensions, costumes, Craft Essences, battle portraits, or command cards.
3. When changes are detected, it restores the pinned ONNX encoder from [`heptagon196/fgaa-models`](https://huggingface.co/heptagon196/fgaa-models), builds & sanity-checks the 5-partition FP16 index (~3.9 MB), and updates the rolling **`avatar-vision-v2`** Release here.

## Endpoints

- **OTA Manifest**: `https://github.com/Heptagon196/FGAA-vision-data/releases/download/avatar-vision-v2/avatar-vision-manifest.json`
- **Pinned ONNX Model**: [`heptagon196/fgaa-models`](https://huggingface.co/heptagon196/fgaa-models) (`icon-embed-v2.0.0`)
- **Builder Source**: [`Heptagon196/FGAA/tools/avatar-model/`](https://github.com/Heptagon196/FGAA/tree/master/tools/avatar-model)

> **Asset Notice**: Releases contain numeric FP16 embedding matrices and metadata manifests only. No raw game artwork or PNG icons are distributed.
