# Licence texts and notices for shipped artifacts

Every container image and every raw disk image carries the licence texts
and one notice file for what is inside it. `scripts/dist/licenses.sh ROW
FORM OUTDIR` assembles them from this directory for one row of
`scripts/dist/models.tsv`; the container build copies the result to
`/licenses`, the raw image gets it as `\LICENSES` on its FAT partition.

| File here | Shipped as | Covers |
|---|---|---|
| `MIT-llm.asm.txt` | `MIT-LLMASM.TXT` | the engine, the bare-metal platform, the server: a copy of the repository's `LICENSE` |
| `Apache-2.0.txt` | `APACHE-2.0.TXT` | Qwen3 and Qwen3.5 weights, Gemma 4 weights, gpt-oss weights, Kev adapters and heads: the Apache License 2.0 text as Debian ships it in `/usr/share/common-licenses` |
| `NVIDIA-Nemotron-Open-Model-License.txt` | not shipped (no image row) | Nemotron 3 Nano weights: the licence text as NVIDIA's page has it (v. December 15, 2025) |
| `BSD-3-Clause-Go.txt` | `GO-LICENSE.TXT` | the Go runtime and standard library linked into `/server`: the `LICENSE` file of the Go distribution |
| `notices/*.txt` | parts of `NOTICE.TXT` | one fragment per work, with `@FIELDS@` filled in by the script |

What the fragments state, and where it was read:

- Qwen3 (`Qwen/Qwen3-0.6B`, `-1.7B`, `-4B` on Hugging Face): each
  repository has a `LICENSE` file, the Apache License 2.0 with the
  appendix line "Copyright 2024 Alibaba Cloud", and no `NOTICE` file.
- Qwen3.5 (`Qwen/Qwen3.5-2B`, `Qwen/Qwen3.5-0.8B-Base`,
  `Qwen/Qwen3.5-4B-Base`): the same with
  "Copyright 2026 Alibaba Cloud"; no `NOTICE` file.
- Unsloth's GGUF repositories (`unsloth/Qwen3-1.7B-GGUF`,
  `unsloth/Qwen3.5-2B-GGUF`): the card says `license: apache-2.0` and links
  to Qwen's `LICENSE`. There is no licence file and no statement about the
  conversion itself.
- Kev (`jaredpalmer/kev` on GitHub): `LICENSE` is the Apache License 2.0
  with "Copyright 2026 Jared Palmer"; no `NOTICE` file. The Hugging Face
  repository `jaredpalmer/kev-0.8b` has no licence file, only
  `license: apache-2.0` in its card.
- Kev's training data (`notices/kev-data.txt`): the datasets of Kev's
  model card with the licence or terms of each at its source, the
  attributions of the CC BY 4.0 ones, and the statement that no training
  or evaluation data is in the image. Nothing from Kev's `evals/` is
  shipped.
- Gemma 4 (`google/gemma-4-12B-it`, GGUF file from
  `ggml-org/gemma-4-12B-it-GGUF`; the 31B is under the same terms):
  `general.license` in the GGUF file is `apache-2.0` with a link to
  Google's Gemma 4 licence page, and Google released Gemma 4 under Apache
  2.0. The model pages themselves were not read here.
  Gemma 3 and older are under the Gemma Terms of Use (use restrictions
  passed on to recipients); they are not supported and not shipped.
- gpt-oss (`openai/gpt-oss-20b`, GGUF file from `ggml-org/gpt-oss-20b-GGUF`;
  `gpt-oss-120b` is under the same terms): `general.license` in the GGUF
  file is `apache-2.0`, and OpenAI released both models under Apache 2.0
  with a usage policy (the model repository's `USAGE_POLICY`: use the
  models safely and responsibly and comply with all applicable law),
  which the notice passes on. The `USAGE_POLICY` file was read through a
  summarising fetch; the model card itself was not read here.
- Granite 4.0-H, 4.1 and 4.2 (`ibm-granite/granite-4.0-h-micro-GGUF` and
  the other `ibm-granite/granite-4.*-GGUF` repositories): `license:
  apache-2.0` in the cards and `general.license` `apache-2.0` in the GGUF
  files; no `LICENSE` or `NOTICE` file was read here.
  `notices/model-granite-4.0-h-micro.txt` is the fragment for an image of
  it (no image row yet).
- Nemotron 3 Nano (`nvidia/NVIDIA-Nemotron-3-Nano-4B-GGUF`,
  `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16`): the cards say `license:
  other`, `license_name: nvidia-nemotron-open-model-license`, linking the
  NVIDIA Nemotron Open Model License (last modified December 15, 2025;
  `NVIDIA-Nemotron-Open-Model-License.txt` is its text, taken from the
  page's HTML with the markup removed). It is permissive: perpetual, worldwide,
  royalty-free, irrevocable, commercial use and derivatives allowed, NVIDIA
  claims no outputs. Redistribution must give recipients a copy of the
  licence, keep existing notices, and, where the work has a NOTICE file,
  carry the line "Licensed by NVIDIA Corporation under the NVIDIA Nemotron
  Model License." The grant ends for anyone who sues claiming the model or
  its output infringes; NVIDIA's names and marks only to describe the
  origin; export and sanctions law applies. The 4B GGUF repository's
  `LICENSE` file is empty (0 bytes) and has no `NOTICE` file; some
  third-party 30B-A3B GGUF files carry the older `nvidia-open-model-license`
  in `general.license` (the NVIDIA Open Model License, which adds a
  guardrail clause and NVIDIA's Trustworthy AI terms). No image of these
  models is built or shipped; `notices/model-nemotron-3-nano-4b.txt` is the
  fragment for one.
- llm.asm upstream: MIT, the `LICENSE` at the root of this repository.

The licence files were read through a summarising fetch, not compared byte
for byte with the Apache text here. Open questions are listed in
[docs/DISTRIBUTION.md](../docs/DISTRIBUTION.md#licences-of-what-is-shipped).
