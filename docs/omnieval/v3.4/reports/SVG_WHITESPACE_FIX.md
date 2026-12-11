# SVG Trailing-Whitespace Fix

- Date: 2026-12-11
- Trigger: `git diff --cached --check` reported Matplotlib-generated SVG lines
  ending in spaces in the V3.3 commit.
- Scope: V3.4 copies only. The published V3.3 commit/archive is **not modified**.

## Finding

All six V3.3 chart SVGs contained trailing-space lines. The V3.4 workflow now
runs `normalize_svg.py` after chart generation:

1. strip `[ \t]+$` from every line;
2. write the file;
3. parse it with `xml.etree.ElementTree` to verify valid XML.

No chart data, labels, geometry, or colors were changed; only line endings/
trailing spaces were normalized.

| SVG | V3.3 trailing lines | V3.4 trailing lines | V3.3 SHA256 | V3.4 normalized SHA256 |
|---|---:|---:|---|---|
| general_capability.svg | 971 | 0 | `2dc22bb33199ee0195619c08528c195ed2218160d6dc2ebec228dd3616cd3845` | `70aed3ce7bd0ef4ce2192d4348bd69d9968045c92c691a0f49ed36ece16d11ee` |
| generation_anomaly.svg | 1208 | 0 | `2287f983545267d6e1da35eeb0192a98352dbf10ef9b8b119ca6d860ac924608` | `5d4f79be4aee7d8fe753b1c12e38edbb2ad716195907e62c5396e1a9671a2841` |
| gpu_telemetry.svg | 1439 | 0 | `fa72c2e60bd9969d9fdab5a53712a1cf3d8fb92f16be78853148d8e6a37a57ea` | `e10b8cd89487c7dc4b38932c4db3fea3c0ee27f3a7aeacd9e421e87dfed48cfe` |
| model_capability.svg | 1103 | 0 | `29da6400a82a76cc7abab1747e4d0d80145f99ede80805052348a38cd01fc0d9` | `6274f3640af29ffa501063edf5cfa46ed6b367e35921d73ef58324303c4d71b7` |
| personality_state.svg | 1155 | 0 | `8c3e389eb54b4f1d782d0f6d158290839160bd0845a4a7b806f372afdda0ba9b` | `186b559d62cd82e5f3486bd45540ef5b04de17bdc18c6fdda319099e44716470` |
| ttft_compare.svg | 1255 | 0 | `d8ebbff3be1fea867323d861e44758b0d33e3bac869ab4ea14447c7453025279` | `b8f5da58cb213ede2ea0b356ca0f780cdcbde545a895d1187ed301dea7cd044e` |

Total stripped: **7,131 trailing-space lines**.

## Policy

- Do not silently replace V3.3 files.
- V3.4 ships normalized copies and this evidence file.
- A future V3.3 revision, if requested, must be a new commit with new checksums,
  not a history rewrite.
- Do not disable Git whitespace checks to hide the issue.
