# External Third-Party Baselines (Not Redistributed)

Third-party Mortal checkpoints used as evaluation opponents or league baselines are **not** bundled in this repository or redistributed in our Hugging Face repository. Download them directly from their official upstream sources and verify SHA-256 digests before use.

| Name | Paper Alias | Expected Local Path | Architecture | SHA-256 | Official Source | Upstream License | Role |
|---|---|---|---|---|---|---|---|
| `mortal_582500` | `M-DQN` | `models/baselines/mortal_community/mortal_582500.pth` | Mortal v4 (192 ch × 40 blocks) | `738e0d6e3c0ce9671629554ad39abd147d2ffbac676e80b194c83f2acc0fea20` | [HF: Yuchen1457/mortal-582500](https://huggingface.co/Yuchen1457/mortal-582500) | AGPL-3.0-or-later | Stage-1 eval baseline; Stage-2 league opponent |
| `mortal_s42` | `Mortal-S42` | `models/baselines/mortal_s42/s42-inference.pth` | Mortal v4 (192 ch × 40 blocks, offline CQL) | `e5f6955b6f19007fd65315e53291b36994493046bc118b991b959e9dc596d660` | [HF: haor/Mortal-S42](https://huggingface.co/haor/Mortal-S42) | Apache-2.0 (weights) | Stage-1 opponent; held-out (`eval_only`) in Stage-2 & analysis |
| `mortal_local` | `M-Deep` | `models/baselines/m_deep/model_bestpoint_danny.pth` | Mortal v4 (256 ch × 54 blocks; community `model_v4_20240308_best_min.pth`) | `0a88ddad649804d085491b5397d895f596b0e55f30632c549ea145bb44786563` | Community Mortal v4 release (SHA-256 indexed in [haor/Mortal-S42](https://huggingface.co/haor/Mortal-S42)) | AGPL-3.0-or-later | League opponent & discard-rule benchmark (`M-Deep`) |
| `mortal_298k` | `Mortal-298k` | `models/baselines/mortal_298k/mortal_298k.pth` | Mortal v4 (192 ch × 40 blocks) | `bfb3a6c072aa0bfd...` | [HF: VoidShine/mortal-298k](https://huggingface.co/VoidShine/mortal-298k) | AGPL-3.0-or-later | Zero-contact held-out external generalization baseline |

## Notes

- `mortal_s42/model-identity.json` and `mortal_community/model-manifest.json` are included as lightweight JSON metadata so the loader can read architecture parameters (`s42-inference.pth` stores raw state dicts without embedded architecture metadata).
- Always load external `.pth` files with `torch.load(..., weights_only=True)` to prevent arbitrary code execution during deserialization.
