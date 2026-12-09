# Build your own model

`scripts/tie build` turns a GGUF file of your own (a fine-tune of a model TIE supports) into the same artifacts we ship: a multi-arch container image, and on request raw bare-metal images and a private AWS AMI. It runs where you run it, on your machine, in your CI or in your AWS account, so your weights never leave your hands. Our own releases are built with the same command.

```bash
scripts/tie build my-model-Q4_K_M.gguf --name my-model --base Qwen/Qwen3-14B@40c0698 \
    --license LICENSE-weights.txt
```

It does four things, in order:

1. **Checks** the file against the engine's load-time rules and stops with one line per problem ([What is checked](#what-is-checked)).
2. **Runs it once in exact mode** with the engine that goes into the image, and records the answer.
3. **Writes a build manifest**: the model file's sha256, where it came from, its licence, the build recipe and that reference answer.
4. **Builds the images** with the release scripts (`scripts/dist/build-push.sh`, `raw-image.sh`, `publish-aws.sh`), with the manifest inside every one of them.

## Before you start

- A clone of this repository at a release tag (the engine version is taken from the tag).
- Docker with buildx. Both platforms build on either kind of host without emulation.
- Python 3. `jinja2` only if your chat template is not one the engine knows ([Chat templates](#chat-templates)).
- For `--raw`: `mtools`, `dosfstools`, `gdisk`. For `--ami`: the AWS CLI and an S3 bucket (`BUCKET`), as in [DISTRIBUTION.md](DISTRIBUTION.md#your-own-ami).

## From a fine-tune to a GGUF file

The usual path, with Hugging Face tools and llama.cpp:

```bash
# merge the LoRA adapter into the base and save safetensors (PEFT); a grown
# vocabulary is carried by the adapter, so the base grows to match first
python3 - <<'EOF'
from peft import PeftConfig, PeftModel
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer
base = AutoModelForCausalLM.from_pretrained(PeftConfig.from_pretrained("adapter-dir").base_model_name_or_path)
with safe_open("adapter-dir/adapter_model.safetensors", "pt") as f:
    rows = [f.get_slice(k).get_shape()[0] for k in f.keys() if k.endswith("embed_tokens.weight")]
if rows:
    base.resize_token_embeddings(rows[0])
PeftModel.from_pretrained(base, "adapter-dir").merge_and_unload().save_pretrained("merged")
AutoTokenizer.from_pretrained("adapter-dir").save_pretrained("merged")
EOF
# convert and quantize (llama.cpp; our benchmarks pin tag b12855)
python3 llama.cpp/convert_hf_to_gguf.py merged --outtype bf16 --outfile my-model-BF16.gguf
llama.cpp/build/bin/llama-quantize my-model-BF16.gguf my-model-Q4_K_M.gguf Q4_K_M
```

Q4_K_M or Q8_0 are the types to pick. Others load, see [Weight types](#weight-types).

## Building

```bash
scripts/tie build FILE.gguf --name NAME --base REPO[@COMMIT] --license FILE [options]
```

| Option | |
|---|---|
| `FILE.gguf` or a URL | the model; a URL needs `--sha256` |
| `--name` | lower case; names the image tags and files |
| `--base REPO@COMMIT` | the Hugging Face repository (and commit) of the base model, recorded |
| `--license FILE` | the licence of the weights; goes into every image as `/licenses/WEIGHTS-LICENSE.TXT` |
| `--notice FILE` | your own notice, as `MODEL-NOTICE.TXT` |
| `--sha256 HEX` | the file must have this sha256 |
| `--platforms` | default `linux/arm64,linux/amd64` |
| `--eval` | also the `eval` image (engine and model, no server) |
| `--raw arm64,amd64` | raw bare-metal images (model under 4 GiB) |
| `--ami` | a private AMI of each raw image in your account (`AWS_PROFILE`, `AWS_REGION`, `BUCKET`) |
| `--push REGISTRY/OWNER/NAME` | push to your registry; without it the images are written as OCI archives under `build/tie/NAME/` |
| `--attest` | the server image can attest on an AMD SEV-SNP confidential VM, with the TLS key bound to it ([ATTESTATION.md](ATTESTATION.md)); without it the image has no attestation code and `TIE_ATTEST=1` stops the server at start |
| `--template-as qwen3` | see [Chat templates](#chat-templates) |
| `--llama-cpp COMMIT` | recorded in the manifest |
| `--emulated-check` | see [What is checked](#what-is-checked) |

Without `--push`, load and run the server image:

```bash
docker load -i build/tie/NAME/NAME-server.oci.tar     # needs Docker's containerd image store
docker run --rm -p 8080:8080 <the tag it printed>
```

Signing is the release scripts' too: `COSIGN_KEY=... sh scripts/dist/sign.sh NAME server` with your own key, or keyless from your CI.

## What is checked

The checks are the engine's own rules ([MODELS.md](MODELS.md#limits-checked-at-load)), written out so a problem is named before any build. The engine then loads the file for the reference answer and checks again; it is the authority. `--emulated-check` also loads it with the other platform's engine under emulation (one token); Docker Desktop's x86 emulation on Apple silicon cannot run the x86 engine, so leave it off there.

| Check | Refused when |
|---|---|
| Container | not GGUF version 3 |
| Architecture | `general.architecture` is not one of `qwen3`, `qwen35`, `qwen35moe`, `llama`, `qwen2`, `granite`, `phi3`, `gemma4` |
| Shapes | dims not multiples of 32, head dim not a multiple of 32, query heads not a multiple of KV heads, more than 255 layers, a matrix row over 32,768 values |
| Weight types | a type the engine has no conversion for (Q4_0, Q5_0, IQ formats, ...), or a K type on rows that are not multiples of 256 |
| Tokenizer | a Qwen file whose tokenizer is not byte-level BPE (`gpt2`); 2^20 tokens or more; an embedding with fewer rows than the vocabulary; a Qwen3 file without the nine chat-template tokens at the ids the engine has built in |
| Chat template | see below |
| Bare-metal size | with `--raw`: a file of 4 GiB or more (FAT32 holds none) |

`scripts/tie check FILE.gguf` runs the checks alone.

## Chat templates

The engine never runs a chat template. It has the Qwen templates built in and renders those itself, and it refuses a file whose `tokenizer.chat_template` is not one it knows, by hash. That keeps template code, which is a small program, out of the engine and out of the image.

Fine-tuning tools often save a template of their own: reformatted, a comment added, a tool-call branch rewritten. `tie build` handles that like this:

1. **Known by hash**: kept.
2. **Not known, but renders the same**: the file's template and each known one are rendered on 78 conversations (system, user and assistant turns, with and without the generation prompt, thinking on, off and unset). If one known template gives the same text in every case, the file gets that template's exact text (the header is rewritten; the tensor data is copied unchanged), and the manifest records the original's sha256 and `"action": "replaced-equivalent"`.
3. **Renders differently**: refused, with the first difference. If your model was trained on the engine's format anyway, `--template-as qwen3` (or `qwen35`) replaces it and records `"action": "replaced-approved"` with that first difference. Otherwise the model needs a format the engine has.

Why this is safe: the rendering in step 2 happens once, at build time, on your machine, with your own file, in jinja2's sandbox (the template can read the test conversations and nothing else). Nothing in the image ever interprets a template, and the only templates an image can carry are ones whose hash the engine lists. An arbitrary template never runs where requests arrive. The cost is that a model trained on a genuinely different format cannot be served until the engine learns that format.

## Added tokens and grown vocabularies

The vocabulary is read from the file, so tokens a fine-tune adds load like any other. `tie check` lists the control and user-defined tokens that are not Qwen's own. Two things to know:

- The model can write an added token, and the engine prints its text, control tokens included (the proof fine-tune below answers `<|tie_ok|> Try to go to bed at the same time every night.`). Only the end-of-turn tokens stop the answer.
- Text in a prompt is not split into special tokens: `<|my_token|>` typed into a message is read as ordinary text, not as the token's id ([MODELS.md](MODELS.md#tokenizer)).

A resized embedding (more rows than the base model) loads if the GGUF's vocabulary has the same number of entries; llama.cpp's converter pads the vocabulary to the embedding's size, so this holds for its files.

## Weight types

| Type | |
|---|---|
| Q8_0, Q4_K (and the Q4_K tensors of Q4_K_M) | run as they are |
| Q6_K, Q5_K, Q3_K, Q2_K, F16, BF16, F32 | load, but become Q8_0 at load: Q8_0's memory and speed |
| Q4_0 | refused. Quantize to Q4_K_M instead (about the same size, closer to the original); for Qwen3 checkpoints `scripts/export_weights.py --quant q4_0` writes the engine's own Q4_0 file |
| anything else | refused |

GGUF Q4_0 is refused rather than converted: the engine's Q4_0 rows have another block layout, so reading them means a repacking loader in both assembly engines and the bare-metal image for a type Q4_K_M does better.

## The build manifest

`BUILD.JSON`, one per artifact, in:

- the container images at `/licenses/BUILD.JSON`, served by the server at `GET /v1/build` (behind the token, if one is set), and its sha256 in the label `<namespace>.build.manifest.sha256`;
- the raw images at `\LICENSES\BUILD.JSON` on the boot partition, its sha256 in the image's `.img.json`;
- `build/tie/NAME/BUILD-*.json` beside the build.

| Field | |
|---|---|
| `model` | file, bytes, sha256, format, quant, architecture, base model and revision |
| `input` | the file you gave and its sha256 (they differ from `model` only where the template was replaced) |
| `check` | what the checks read: shapes, tensor types, vocabulary, added tokens, `template` (sha256 before and after, `action`) |
| `engine` | TIE version, commit, source |
| `reference` | the exact-mode answers: `raw` (prompt, generated token ids, logits md5, stdout sha256) and `chat` (one user message, the text), the platform it was recorded on and the engine binary's sha256 |
| `build` | the command, platforms, raw images, llama.cpp commit |
| `attest` | server manifest only: whether the image's server was built with attestation (`--attest`; also the label `…build.attest`) |

Exact mode gives the same bytes on every chip and thread count ([VERIFICATION.md](VERIFICATION.md#what-exact-means)), so the reference answer is a fingerprint of the weights and the engine together: any deployment of the image, ARM or x86, must reproduce it. This is the groundwork for attested deployments ([ATTESTATION.md](ATTESTATION.md)).

## Verifying

```bash
# a running server: its manifest, and its chat answer against the reference
docker run -d -p 8080:8080 -e TIE_EXACT=1 IMAGE
scripts/tie verify --url http://localhost:8080
# an image: the model file and engine inside it, the label, and the reference re-run with its own engine
scripts/tie verify --image IMAGE --platform linux/arm64 --rerun
# a model file against a manifest
scripts/tie verify --model my-model-Q4_K_M.gguf --manifest BUILD.JSON
```

`TIE_EXACT=1`: the server otherwise picks faster modes on some CPUs (ARM, AMX and AVX-512 x86), which are not exact.

### Fidelity against the Hugging Face model

The reference answer says the image runs your file. Whether your file is still your model is the other question:

```bash
scripts/tie_fidelity.py --hf merged/ --gguf my-model-Q4_K_M.gguf --json fidelity.json
```

It feeds the same token ids to the merged Hugging Face model (float32, CPU) and to the engine (exact mode) and compares next-token distributions on the texts in `scripts/eval_texts/` and a chat turn: how often the most likely token agrees (top-1), the mean KL divergence, and the perplexity under each. It also checks that the engine's tokenizer gives Hugging Face's ids. Bounds per type:

| Type | top-1 at least | mean KL at most |
|---|---:|---:|
| Q8_0, F16, BF16 | 0.93 | 0.03 |
| Q6_K | 0.91 | 0.06 |
| Q5_K_M | 0.90 | 0.08 |
| Q4_K_M | 0.80 | 0.30 |

They start from Qwen3-1.7B's measured figures ([MODELS.md](MODELS.md#quality): Q8_0 96.7% and 0.0099, Q4_K 85.8% and 0.233) with room for other models and texts. Larger models lose less to quantization. Needs `torch` and `transformers`.

## How our releases use it

The release workflow builds every published image with `scripts/tie build --row ROW --form server|eval|raw` (a row of [models.tsv](../scripts/dist/models.tsv)): the same checks, reference answer and manifest, then the same scripts. A dry run (`workflow_dispatch` with `dry_run`) builds and tests all of it without pushing, signing or publishing; with `compare_ref` it also builds each artifact the way that ref did and lists what differs, file by file ([DISTRIBUTION.md](DISTRIBUTION.md#scripts)).

## Tested and not tested

Tested: see [VERIFICATION.md](VERIFICATION.md#build-your-own-model-scriptstie).

Not tested: `--attest` for a model of your own (the same build for one of our rows, `--row ... --attest`, ran and verified on confidential VMs on Azure, AWS and Google Cloud, [ATTESTATION.md](ATTESTATION.md#tested)); `--ami` end to end from `tie build`; `--push` to a registry other than a local one; signing a user build with a user key; a fine-tune of Qwen3.5, Llama, Granite or Phi; the bare-metal image serving `GET /v1/build` (it does not: the manifest is on its boot partition only).
