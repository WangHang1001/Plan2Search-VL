# Dataset Release

Model weights, training checkpoints, caches, logs, and online-evaluation outputs are not stored in this Git repository.

The reproducibility data is published in the `data-v1` GitHub Release as split tar+zstd assets. Each part is smaller than 2 GiB and is listed with its byte size and SHA-256 digest in `manifest.json`.

## Components

- `sft_source_data`: the original seven-subset SFT data under `SFT/data`.
- `sft_generated_data`: every `SFT/data*` directory except `SFT/data`, plus every `SFT/plan_action_*_sample` directory. This includes parsed actions, generated plans, smoke outputs, worker shards, aligned 5k/10k Plan-Action samples, and aligned original-trajectory baselines.
- `evaluation_data`: VDR and BrowseComp-VL benchmarks together with existing evaluation outputs.

Model weights, checkpoints, caches, and logs are excluded. Dataset smoke outputs, per-worker generation shards, and generated evaluation trajectories are included so the published data snapshot matches the working project.

## Restore

Download all `*.tar.zst.part-*` assets and `manifest.json` from the `data-v1` Release into one directory, verify their SHA-256 digests, then run:

```bash
bash scripts/restore_public_data_release.sh /path/to/release-assets /path/to/Plan2Search-VL
```

The archives contain project-relative paths and restore the original `SFT/...` and `opensearch_vl/benchmarks/...` layout.
