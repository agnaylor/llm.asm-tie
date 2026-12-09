# Distribution

How the appliance reaches users, and the tooling for it in
`scripts/dist/`. `.github/workflows/release.yml` runs the scripts on every
tag `v*`; what has and has not been run is under
[Tested and not tested](#tested-and-not-tested).

No script or tracked file holds the project name, the owner account or a
registry: the workflow takes them from repository variables, a run by hand
from the environment or from `scripts/dist/config.local.sh`, which git
ignores. The examples below write `OWNER`, `PROJECT` and so on for them;
the values chosen are under [Decisions](#decisions-for-the-owner).

Two forms ship:

- **Container images**: the engine behind the Go server (`server`), or the
  engine alone (`eval`), with the weights inside. One image per model row
  and kind, for linux/amd64 and linux/arm64 where both engines can read the
  model file.
- **A raw disk image**: the no-OS ARM64 UEFI image with the engine and one
  model on a FAT partition. The release workflow attaches it, gzipped and
  signed, to the GitHub release of the tag; the AMI, the Azure gallery image
  and the Google Compute Engine image are made from it.

Contents: [Settings](#settings) · [Model matrix](#model-matrix) ·
[Registries](#registries-one-canonical-two-mirrors) · [Tags](#tags) ·
[Signing](#signing-and-attestations) · [Verifying](#what-a-user-runs-to-verify) ·
[Per cloud](#using-the-containers-on-each-cloud) · [Raw image](#the-raw-image) ·
[Licences](#licences-of-what-is-shipped) · [Secrets and size](#what-is-in-an-image-and-what-is-not) ·
[The bearer token](#the-bearer-token) · [Scripts](#scripts) ·
[Tested and not tested](#tested-and-not-tested) · [Decisions](#decisions-for-the-owner)

## Settings

| Variable | Meaning | Default |
|---|---|---|
| `PROJECT` | project name: image names, file names, cloud resource names | none, required |
| `OWNER` | account or organisation on the canonical registry | none, required |
| `REGISTRY` | canonical registry host | `ghcr.io` |
| `IMAGE_NAME` | repository name on the registry | `$PROJECT` |
| `SOURCE_URL` | source repository; also fixes the signer a user verifies | `https://github.com/$OWNER/$PROJECT` |
| `VERSION` | engine version, `MAJOR.MINOR.PATCH`, no `v` | the tag `v*` on `HEAD` |
| `MIRRORS` | mirror repositories, space separated | empty |
| `COPYRIGHT_NOTICE` | copyright line of this project's own code in the notices | none, required |
| `LABEL_NS` | prefix of the model labels | `io.github.$OWNER.$PROJECT` |
| `WEIGHTS` | the model file of the row being built | none |
| `COSIGN_KEY`, `COSIGN_PUBKEY` | signing with a key instead of keyless | empty |

The cloud wrappers add `AWS_PROFILE`, `AWS_REGION`, `BUCKET`,
`PUBLISH_REGIONS`; `SUBSCRIPTION`, `LOCATION`, `RG`, `GALLERY`,
`PUBLISHER_EMAIL`, `EULA_URL`; `GCP_PROJECT`, `GCP_LOCATION`. Each script's
header lists its own. Every script takes `--dry-run` as its first argument
and then prints the commands that would change something.

## Model matrix

`scripts/dist/models.tsv` is the list the scripts read. A row is one model
file: a model, a weight type and where the file comes from. `ship` in that
file is `yes` for the rows whose container images exist and were run today,
`hold` for rows that need a decision or a first real run, `no` for rows
that cannot be built.

Four kinds of file:

- **export**: this project's own `.asmbin`, made by
  `scripts/export_weights.py` from the Hugging Face checkpoint. Both
  engines read it.
- **gguf**: a stock GGUF file of another publisher, shipped as it is, pinned
  by `scripts/dist/pins/ROW.tsv` (repository, commit, file, sha256, size).
  Both engines read GGUF; `arch` is the engine build (`qwen35` for Qwen3.5
  files on x86-64, `qwen3`, the default build, for Qwen3, Llama, Qwen2,
  Mistral, Granite and Phi-4-mini files).
- **fetch**: a GGUF file too large for an image. The server image carries
  no model, only the pinned URL, size and sha256 of its pin file, and
  downloads and checks the file into `/models` on first start
  ([Fetch rows](#fetch-rows)).
- **kev**: an export with a Kev adapter merged in, plus the head file.
  Server image only: the `eval` image and the raw image have no
  `/v1/systemone`.

"Q4_K_M" in the request for this plan and "Q4_K" here are not the same
file. A Q4_K_M file is llama.cpp's mix (Q4_K with some Q6_K tensors) and
exists only as GGUF, and the Q6_K tensors run as Q8_0 (on x86, every
tensor of a projection group that holds one). The
project's own 4-bit export is Q4_K (`--quant q4_k`), an `.asmbin` both
engines read. Both are listed; which of them ships is open.

What was verified is taken from [VERIFICATION.md](VERIFICATION.md),
[MODELS.md](MODELS.md) and [BAREMETAL.md](BAREMETAL.md), not re-run.
"Published" means the image pushed by hand under today's tags.

| Row | File | Platforms | Container images | Raw image | Engine with these real weights |
|---|---|---|---|---|---|
| `qwen3-0.6b-q8_0` | export, 643 MB | amd64, arm64 | published; arm64 run on an Apple M5, amd64 on an EPYC, output hashes of the native binaries | booted on AWS c7g.xlarge and c7g.16xlarge, Azure Standard_D2pls_v5, Google c4a-standard-4; answer equal to the Linux binary's | Graviton2-5, M5, EPYC |
| `qwen3-1.7b-q8_0` | export, 1.8 GB | amd64, arm64 | published; run as above (the arm64 and amd64 server images answered a chat completion) | not booted | Graviton2-5, M5, EPYC |
| `qwen3-4b-q8_0` | export, 4.3 GB | amd64, arm64 | published; run as above | none: BAREMETAL.md says the file does not fit FAT32, though the v2 export (4,284,422,336 B) is under 4 GiB; not tried | Graviton2-5, M5, EPYC |
| `qwen3-0.6b-q4_k` | export, 423 MB | amd64, arm64 | never built | booted on c7g.xlarge, answer equal to the Linux binary's | Graviton2-5 (ARM). x86 Q4 kernels: development host only |
| `qwen3-1.7b-q4_k` | export, 1.1 GB | amd64, arm64 | never built | not booted | Graviton2-5, M5; perplexity measured ([MODELS.md](MODELS.md#quality)). x86: development host only |
| `qwen3-4b-q4_k` | export, 2.5 GB | amd64, arm64 | never built | not booted; over GitHub's 2 GiB per asset, uploaded in parts | Graviton2-5. x86: development host only |
| `qwen3-0.6b-q4_k_m` | gguf | arm64 | never built | no run recorded | Graviton3: perplexity within 0.2% of llama.cpp's on the same file ([VERIFICATION.md](VERIFICATION.md#quality-against-llamacpp)) |
| `qwen3-1.7b-q4_k_m` | gguf (Unsloth), 1.1 GB | arm64 | never built | the stock file booted on c7g.xlarge, answer equal to the Linux binary's, 40.6 tokens/s | Graviton3: perplexity within 0.4% of llama.cpp's on the same file ([VERIFICATION.md](VERIFICATION.md#quality-against-llamacpp)) |
| `qwen3-4b-q4_k_m` | gguf | arm64 | never built | no run recorded | no run recorded |
| `qwen3.5-2b-q8_0` | gguf (Unsloth), 2.0 GB | amd64, arm64 | server image from 0.6.0, Qwen3.5 build of the x86 engine | none | Graviton2-5, M5, EPYC: golden token ids of the Hugging Face reference; the GGUF on the x86 Qwen3.5 build gives the export's image byte for byte ([MODELS.md](MODELS.md#on-the-x86-64-engine)) |
| `qwen3.5-2b-q4_k_m` | gguf (Unsloth) | arm64 | never built | no run recorded | Graviton3: perplexity within 0.1% of llama.cpp's on the same file ([VERIFICATION.md](VERIFICATION.md#quality-against-llamacpp)). Its Q4_K matrices run as Q4_K; the Q5_K and Q6_K ones become Q8_0 |
| `kev-0.8b-q8_0` | kev export, 814 MB + 2 MB head | amd64, arm64 | server image only; never built. Pinned (`pins/kev-0.8b-q8_0.tsv`), `ship` still `hold` | none (no `/v1/systemone` in the image) | development host only: x86-64 natively, ARM64 under qemu. Not on ARM or server hardware |
| `kev-4b-q8_0` | kev export, 4.5 GB + 5 MB head | amd64, arm64 | server image only; ships: pinned in `pins/kev-4b-q8_0.tsv` ([Kev rows](#kev-rows)), built once `DIST_ROWS` names it | none: no `/v1/systemone` in the bare-metal image, and the model file (4,494,217,152 B) is over FAT32's 4 GiB | Graviton3: the server on the real weights, `transfer-v4` accuracy 0.840 against Kev's 0.838 (MODELS.md). x86 engine on c7a and c7i: 0.838 and 0.837, median 4.7 s and 5.2 s per request |
| `qwen3-embedding-0.6b-q8_0` | export, 643 MB | amd64, arm64 | server image only; ships from 0.5.7, pinned in `pins/qwen3-embedding-0.6b-q8_0.tsv`. Built on c7i and c7g from the pinned export; `smoke.sh` passed on both (`/v1/embeddings`, the same numbers on both) | none (chat only in the bare-metal image) | Graviton3, Graviton4, c7i, c7a: cosine 0.9985 or more against Hugging Face ([VERIFICATION.md](VERIFICATION.md#embeddings-and-reranking-point-score-v1embeddings-v1rerank)) |
| `qwen3-reranker-0.6b-q8_0` | export, 643 MB | amd64, arm64 | server image only; ships from 0.5.7, pinned in `pins/qwen3-reranker-0.6b-q8_0.tsv`. Built on c7i and c7g; `smoke.sh` passed on both (`/v1/rerank`, the same scores on both) | none | Graviton3, Graviton4, c7i, c7a: scores within 0.048 of Hugging Face, the same order ([VERIFICATION.md](VERIFICATION.md#embeddings-and-reranking-point-score-v1embeddings-v1rerank)) |
| `qwen2.5-0.5b-instruct-q8_0` | gguf (Qwen), 676 MB | amd64, arm64 | server image from 0.6.0 | none | Graviton4, EPYC Genoa, Sapphire Rapids: output matches an independent reference ([MODELS.md](MODELS.md#llama-3x-and-qwen25-gguf)) |
| `mistral-7b-instruct-v0.3-q8_0` | gguf (bartowski), 7.7 GB | amd64, arm64 | server image from 0.6.0 | none | Graviton4, c7i, c7a: output matches an independent reference ([MODELS.md](MODELS.md#mistral-v03-gguf)) |
| `phi-4-mini-instruct-q8_0` | gguf (bartowski), 4.1 GB | amd64, arm64 | server image from 0.6.0 | none | Graviton4, c7i, c7a: output matches an independent reference ([MODELS.md](MODELS.md#phi-4-mini-gguf)) |
| `granite-3.1-2b-instruct-q8_0` | gguf (bartowski), 2.7 GB | amd64, arm64 | server image from 0.6.0 | none | Graviton4, c7i, c7a: output matches an independent reference ([MODELS.md](MODELS.md#smollm2-and-granite-3x-gguf)) |
| `qwen3.6-35b-a3b-ud-q4_k_m` | fetch (Unsloth), 22.1 GB, downloaded on first start | amd64, arm64 | server image from 0.6.0 (no model inside); no smoke run in the release (a hosted runner has neither the disk nor the 25 GiB of memory) | none | M5 Max (ARM engine): correct answers, 24.4 GiB peak; x86 engine reads the same file ([MODELS.md](MODELS.md#qwen36-35b-a3b-mixture-of-experts-gguf-arm-and-x86-engines)) |
| `gemma-4-12b-it-q4_k_m` | gguf (Unsloth), 7.1 GB | amd64, arm64 | server image from 0.6.2; baked in like Mistral's 7.7 GB file (under GHCR's 10 GB per layer) | none: the file (7,121,861,440 B) is over FAT32's 4 GiB | M5 Max, Graviton4, c7i, c7a and GitHub's runners: one md5 of the exact-mode logits on every machine; 6 of 8 greedy answers equal llama.cpp's on the same file ([VERIFICATION.md](VERIFICATION.md#gemma-4-real-files)) |

Reading it:

- Only the three Qwen3 Q8_0 rows are in the state "built, pushed, pulled
  and run on hardware", and only the 0.6B Q8_0 raw image has run on all
  three clouds.
- The stock GGUF rows assume Unsloth's repositories. `unsloth/Qwen3-1.7B-GGUF`
  and `unsloth/Qwen3.5-2B-GGUF` were looked at; the 0.6B and 4B names in
  `models.tsv` follow the pattern and were not checked. Qwen's own
  `Qwen/Qwen3-0.6B-GGUF` holds a Q8_0 file only.
- Kev-4B runs on both engines (Graviton3; c7a and c7i on x86); its server
  image is the first built with the Qwen3.5 build of the x86 engine.
- Revisions: `models.tsv` pins the Hugging Face commit for Qwen3-0.6B and
  1.7B (the ones `scripts/ci_fetch_model.sh` uses) and the bases of the two
  Kev rows, whose pin files hold every revision and checksum; the pin file
  of a gguf or fetch row holds its file's commit, sha256 and size. A row
  without either must have them recorded before it ships.

The Dockerfile was extended for the rows that were impossible before
(none of this was built, there is no Docker daemon on the development
host):

- `--build-arg MODEL_ARCH=qwen35` builds the Qwen3.5 x86 engine for the
  amd64 image (`make inference MODEL_ARCH=qwen35` itself was run and
  builds);
- the weights directory may hold one stock `.gguf` instead of an `.asmbin`
  (`docker/export_weights.sh`, run by hand on the three cases);
- a Kev head `NAME.asmbin.kev` beside the `.asmbin` goes to
  `/model/model.asmbin.kev`, and `--build-arg KEV_HEAD=` sets the server's
  `KEV_HEAD`;
- `--build-context licenses=DIR` puts the licence files into `/licenses`.

### Fetch rows

A fetch row's image is the Dockerfile's `server-fetch` target: engine,
server, Debian's CA list for HTTPS, an empty `/models` (a volume, owned by
the server's user) and `MODEL_URL`, `MODEL_SHA256`, `MODEL_SIZE`,
`MODEL_PATH=/models/FILE` from the pin file. On first start the server
downloads the file, continues a cut transfer, checks size and sha256 and
only then serves ([server/README.md](../server/README.md#model-file-downloaded-at-start)):

    docker run --rm -p 8080:8080 -v tie-models:/models ghcr.io/jpr5/tie:server-qwen3.6-35b-a3b-ud-q4_k_m

The signed image pins the file by its sha256, so the signature covers the
weights as it does for a baked image. The volume serves every later
release that pins the same file. Without network access to Hugging Face,
put the file into the volume first; it is checked the same way.

Why Qwen3.6-35B-A3B is not baked in: ghcr.io takes at most 10 GB per layer
and allows 10 minutes per layer upload, so the 22.1 GB file would have to
be split across layers, and the engines map one model file. A baked image
needs a loader that maps a file split into parts at consecutive addresses
(both engines), and a release step that streams the parts into
deterministic, uncompressed layers without holding the file several times
on a runner's disk; then each part's digest is the same in every release,
nothing is pushed again, and users upgrading pull only the engine layers.

### Kev rows

A Kev row is built from the Qwen3.5 base and the Kev checkpoint, both at
pinned commits, by `scripts/export_weights.py --kev` inside the release job
(`fetch-weights.sh`). The pins are in `scripts/dist/pins/ROW.tsv`, one line
per file, tab-separated:

    Qwen/Qwen3.5-4B-Base  1001bb4d...  config.json                                   -
    Qwen/Qwen3.5-4B-Base  1001bb4d...  model.safetensors-00001-of-00002.safetensors  df547074...
    ...
    jaredpalmer/kev-4b    6cfce5c2...  head.pt                                       dd633435...
    export                -            kev-4b-q8_0.asmbin                            4953166a...
    export                -            kev-4b-q8_0.asmbin.kev                        d2049279...

A repository must be the row's `upstream` or `extra_upstream`, each with
one commit; where `models.tsv` pins the upstream revision the pin file must
agree. The sha256 of a file is the LFS checksum Hugging Face reports. A
file stored without one (`config.json`, the index, `tokenizer_config.json`,
`adapter_config.json`) has `-` and is pinned by its commit alone, which is
allowed only when the export is pinned too: every byte that goes into the
export is then checked through the export's checksum. Every line is checked
before the first download, every download against its sha256, and the
exported `.asmbin` and `.kev` against the `export` lines. The two commits go
into the image labels, the model attestation and the notice.

The exports pinned are the files that were validated: for Kev-4B the export
run on Graviton (accuracy 0.840 on `transfer-v4`, [MODELS.md](MODELS.md#kev-decision-models)),
for Kev-0.8B the one MODELS.md names. A release job whose export differs
fails before anything is pushed. Kev-4B is pinned to the Hugging Face
`main` of `jaredpalmer/kev-4b` (`6cfce5c2`); Kev's card names Kev 1.0 as
`139fdd94`, and the adapter and head are the bytes that were validated (the
`.kev` header holds their checksums).

Sizes: the image layer holding the model is 4.5 GB: under ECR Public's
10,000 MiB per layer [2] and Cloud Run's 9.9 GB [5], and close to the
4.3 GB layer of `qwen3-4b-q8_0` that GHCR already holds. The release
job downloads the base weights in bfloat16 (about 8.5 GB), writes the
4.5 GB export, deletes the downloads, and builds, on a runner whose disk it
has freed first. A raw image is out of reach twice over: the bare-metal
image has no `/v1/systemone`, and FAT32 holds no file of 4 GiB or more. The
smallest way there is `/v1/systemone` in the bare-metal server plus a Q4_K
export of Kev-4B (about 2.6 GB; its accuracy is unmeasured).

## Registries: one canonical, two mirrors

| | Role | Why |
|---|---|---|
| GitHub Container Registry (`ghcr.io`) | canonical: images are built into it and signed there first | beside the source and the release workflow; the workflow's own token can push; storage and bandwidth for the Container registry are free at present [1] |
| Amazon ECR Public (`public.ecr.aws`) | mirror | pulls from inside AWS without Docker Hub's limits; 50 GB of storage per month free, anonymous pulls up to 500 GB per month, 5 TB with an AWS account [2] |
| Docker Hub (`docker.io`) | mirror | the default registry of most tools; Cloud Run takes it directly [5]. Its pull limits and storage terms were not checked here |

A mirror holds **the same digest**, not a rebuild. `scripts/dist/mirror.sh`
copies the manifest list from the canonical repository by digest, under the
same version tag, and fails unless the mirror then reports the canonical
digest.

Which tool copies: `crane copy` by default.

- It copies a manifest list with every platform image and the buildx
  attestation manifests byte for byte, so the digest cannot change; it
  needs no Docker daemon and is one static binary; `crane digest` gives the
  check.
- `COPY_TOOL=skopeo` (`skopeo copy --all --preserve-digests`) does the same
  where skopeo is already installed.
- `COPY_TOOL=imagetools` (`docker buildx imagetools create -t DST SRC@DIGEST`)
  needs nothing beyond Docker. It is meant for assembling lists, so the
  script's digest check matters most there.

None of the three was run (`crane` and `skopeo` are not installed on the
development host and the Go module proxy is not reachable from it).

Signatures are not copied. `sign.sh` runs after `mirror.sh` and signs the
digest in every repository, so each registry holds the signature beside the
image and `cosign verify` works against any of them.

Sizes to plan with: an image is its weights plus about 8 MB. The published
Qwen3 Q8_0 images are 615 MB, 1.8 GB and 4.3 GB per platform. Both
platforms and both kinds of a row hold the same model file, so a registry
should store that layer once; whether the layer digest is in fact the same
across platforms, kinds and rebuilds was not checked. The largest layer
(4.3 GB) is under ECR Public's 10,000 MiB per layer [2] and under Cloud
Run's 9.9 GB for images from Docker Hub or a remote repository [5].

## Tags

One repository, `REGISTRY/OWNER/IMAGE_NAME`, as today. A tag names the
kind, the row and the engine version:

| Tag | Example | Moves? |
|---|---|---|
| `KIND-ROW-vVERSION` | `server-qwen3-0.6b-q8_0-v0.1.0` | never. `build-push.sh` and `mirror.sh` refuse to write over one (`build-push.sh` takes up one that is this release's own, for a job run again: [below](#running-a-failed-release-job-again)) |
| `KIND-ROW` | `server-qwen3-0.6b-q8_0` | follows the newest release of that row |
| `KIND-MODEL` | `server-qwen3-0.6b` | follows the newest release of the model's Q8_0 row. These are today's tags (`server-qwen3-0.6b`, `eval-qwen3-1.7b`), so existing commands keep working |

- `ROW` is model, then weight type: `qwen3-1.7b-q4_k`, `qwen3.5-2b-q8_0`.
- A decision model is a row like any other, named by the model:
  `server-kev-0.8b-q8_0-v0.1.0`, moving tags `server-kev-0.8b-q8_0` and
  `server-kev-0.8b`. There is no `eval-kev-*` image.
- There is no `latest`: an image without a model in its tag does not exist.
- The moving tags are set by `promote.sh` only after the digest verifies.
- A version is the engine's. New weights for an old engine version (a
  re-export, another upstream revision) need a new version; the version
  tag is not reused.
- Production pins `@sha256:...`; the version tag is for people.

Open: one repository per kind or per model would give each its own pull
count and its own page on Docker Hub and the ECR Public gallery. The
single repository was kept because today's tags live in one.

### The list on the site

`https://trustedinference.ai/images` is a plain-text list of the published
images: per model row and kind, the reference (the moving tag `KIND-ROW`,
else the newest version tag), what it is, the other tags and versions, and
for a server image its `docker run` line; then the mirrors and the package
page. `images.sh` builds it from the registry's tags (`crane ls`, without
the `sha256-*` signature and attestation tags) matched against
`models.tsv`, so a row's description comes from the same file the release
builds from; a tag that matches no row is listed as it is. The list holds
no date and changes only when the tags do.

The release workflow's `site` job runs after the image jobs, also when some
of them failed, and `site-images.sh` commits the list as `images` at the
top of the `gh-pages` branch: only that file, only when it changed, as
`github-actions[bot]`, on top of the branch as fetched. A push refused
because the branch moved is tried again on the new tip, three times; nothing
is force-pushed, so a squash of `gh-pages` by hand stays as it is. One such
job runs at a time across releases (concurrency group `gh-pages-images`).
Its permissions: `contents: write` and `packages: read`.

## Signing and attestations

**Keyless in CI (the plan).** `.github/workflows/release.yml` signs with
cosign and the OIDC identity of its own run: Fulcio issues a short-lived
certificate that names the workflow file and the ref, the signature goes to
the public transparency log, and there is no key to keep. A user verifies
"signed by the release workflow of `SOURCE_URL` at a tag `v*`". Cost: the
signer's identity is the repository path, so renaming or moving the
repository changes what users must type, and the log entry is public.

**A key instead.** `COSIGN_KEY` (a file or a KMS URI) makes `sign.sh` and
`raw-image.sh` sign with it; users verify with `COSIGN_PUBKEY`. This works
from a workstation and survives a repository move, and somebody must hold,
rotate and publish the key. `sign.sh` refuses keyless signing outside a
GitHub Actions run unless `KEYLESS_INTERACTIVE=1`, because the certificate
would then name a person's account.

What gets signed and attached:

| | By | Where |
|---|---|---|
| Signature over the image index digest | `cosign sign`, in every repository | registry |
| Model attestation: row, model, weight type, sha256 and size of the weights, upstream and its revision, licences, version, commit | `cosign attest --type SOURCE_URL/attestations/model/v1` | registry |
| Provenance (`--provenance=mode=max`) and SBOM (`--sbom=true`) | buildx, at build time | inside the image index; not signed by themselves, covered by the signature over the index |
| The same facts as OCI labels (`org.opencontainers.image.source`, `.revision`, `.version`, `.licenses`, `LABEL_NS.model.name`, `.quant`, `.sha256`, `.bytes`, `.format`, `.upstream`) | `build-push.sh` | image config |
| Raw image: `cosign sign-blob` bundles (`.sigstore.json`) of the `.img.gz` and the `.img`, their `.sha256`, the `.json` | `raw-image.sh`, keyless in the release workflow | GitHub release |

The SBOM of a `FROM scratch` image with an assembly binary will be nearly
empty; what a scanner can find is the Go build information inside
`/server`. `mode=max` provenance records the build arguments and the build
definition. None of the arguments is a secret, but the first real
attestation should be read before anything is made public
(`docker buildx imagetools inspect IMAGE --format '{{ json .Provenance }}'`).

## What a user runs to verify

    cosign verify REGISTRY/OWNER/IMAGE_NAME:server-qwen3-0.6b \
      --certificate-identity-regexp '^https://github\.com/OWNER/PROJECT/\.github/workflows/release\.yml@refs/tags/v' \
      --certificate-oidc-issuer https://token.actions.githubusercontent.com

or, from a checkout, the same plus the model attestation and the list of
buildx attestations:

    PROJECT=... OWNER=... sh scripts/dist/verify.sh REGISTRY/OWNER/IMAGE_NAME:server-qwen3-0.6b
    PROJECT=... OWNER=... sh scripts/dist/verify.sh --raw PROJECT-qwen3-0.6b-q8_0-v0.5.1-arm64.img.gz
    gunzip -k PROJECT-qwen3-0.6b-q8_0-v0.5.1-arm64.img.gz
    PROJECT=... OWNER=... sh scripts/dist/verify.sh --raw PROJECT-qwen3-0.6b-q8_0-v0.5.1-arm64.img

`--raw` checks the file against the `.sha256` beside it and, if the
`.sigstore.json` bundle is there, its signature. Without a checkout:

    cosign verify-blob --bundle FILE.sigstore.json FILE \
      --certificate-identity-regexp '^https://github\.com/OWNER/PROJECT/\.github/workflows/release\.yml@refs/tags/v' \
      --certificate-oidc-issuer https://token.actions.githubusercontent.com

The weights inside an image can be checked against the attested sha256:

    docker create --name m IMAGE && docker cp m:/model/model.asmbin - | tar -xO | sha256sum

(that last line was not run here).

### Right after a release: registries that lag

A registry that has only just received a signature or an attestation can
answer "not there" for a while. In the 0.5.0 release the job for
`eval-qwen3-1.7b-q8_0` failed its verification on the ECR Public mirror:
the signature was found, the model attestation was not ("no model
attestation by the expected signer"), and minutes later the `.att` manifest
with the `model/v1` predicate was there. `cosign attest` reads the `.att`
tag before it writes it, so a cached "not found" for that tag is the likely
cause; that was not confirmed.

`verify.sh` therefore takes `VERIFY_WAIT=SECONDS` (the release workflow
sets 300 for its verify and promote steps; a user's run defaults to 0). It
repeats a check, after 5, 10, 20 and then every 30 seconds, until that much
time was spent waiting, but only while cosign reports that nothing is there
yet:

| cosign 2.x says | means | `verify.sh` |
|---|---|---|
| `no signatures found` | no `.sig` manifest for the digest | waits |
| `no matching attestations: ` with nothing after it | no `.att` manifest (cosign reads a missing one as an empty list) | waits |
| `image tag not found`, `MANIFEST_UNKNOWN` | the registry does not know the digest | waits |
| HTTP 429 or 5xx, a timeout, a reset connection | the registry is busy | waits |
| `no matching signatures: ...` | a signature is there and does not verify (another signer, a bad signature) | fails at once |
| `no matching attestations: <reason>` | an attestation is there and does not verify | fails at once |
| `none of the attestations matched the predicate type` | attestations of another type only | fails at once |
| anything else | | fails at once |

The messages were read in cosign's source (v2.5.2, the version
`cosign-installer` v3 installs by default), not observed from a registry.

### Running a failed release job again

A job that fails after its push (mirror, sign, verify, promote) can be run
again from the Actions page ("Re-run failed jobs") without deleting
anything. `build-push.sh` finds the version tag and, instead of refusing,
takes it up: it builds nothing, writes the digest behind the tag to
`build/dist/ROW/KIND.digest` with the model attestation's predicate, and the
later steps go on with that digest. `mirror.sh` already skips a mirror that
holds it. The rule:

1. every platform image behind the tag has this build's labels:
   `org.opencontainers.image.revision` (the commit), `.version`, and
   `LABEL_NS.model.sha256` (the weights just fetched), **and**
2. either it was pushed by an earlier attempt of the same workflow run:
   `build-push.sh` labels every image it pushes in GitHub Actions with
   `LABEL_NS.build.run`, the run's URL
   (`https://github.com/OWNER/REPO/actions/runs/RUN_ID`), and a re-run keeps
   the run id; or its digest carries a valid cosign signature by this
   ref's release workflow (the workflow passes
   `CERT_IDENTITY_REGEXP` for exactly `release.yml@<this ref>`).

Any other existing version tag is refused as before; `FORCE_TAG=1` still
builds over it. Both checks read only what is in the registry:
`docker buildx imagetools inspect` for the labels, `cosign verify` for the
signature. The label can be written by anyone who can push to the
repository, as can the image itself; the signature can only be made by the
workflow. A re-run signs and attests the digest once more, so a digest
taken up after its signing step carries two signatures and two model
attestations from the same identity.

The 0.5.0 release predates this: the images it pushed have no
`build.run` label, and a re-run of its jobs runs the scripts as they were at
`v0.5.0`. Its `eval-qwen3-1.7b-q8_0` image was signed, so it is finished by
hand with `promote.sh` (which verifies first), from a checkout with logins
on both registries:

    PROJECT=tie OWNER=jpr5 SOURCE_URL=https://github.com/jpr5/llm.asm VERSION=0.5.0 \
    MIRRORS=public.ecr.aws/l8v8o8l0/tie DIGEST=sha256:<the digest of the job> \
    CERT_IDENTITY_REGEXP='^https://github\.com/jpr5/llm\.asm/\.github/workflows/release\.yml@refs/tags/v0\.5\.0$' \
    VERIFY_WAIT=300 sh scripts/dist/promote.sh qwen3-1.7b-q8_0 eval

## Using the containers on each cloud

| Service | Pulls from | Note |
|---|---|---|
| AWS ECS, EKS | any registry the node or task can reach: GHCR, ECR Public, Docker Hub | ECR Public keeps the pull inside AWS. A private ECR repository is not required |
| AWS Lambda | a private ECR repository in the function's own region only [3] | and a Lambda image needs the Lambda runtime interface; the server image is a plain HTTP server. Not a target |
| Google Cloud Run | Artifact Registry or Docker Hub directly; other registries through an Artifact Registry remote repository [5] | Google's page also says public GHCR images deploy directly and are cached for up to an hour; that is recent, check it before relying on it |
| Google GKE | any registry | |
| Azure AKS, Container Apps | public registries, GHCR among them | not checked here |

So: GHCR alone serves Azure and Kubernetes anywhere; the ECR Public mirror
is for AWS; the Docker Hub mirror is for Cloud Run and for tools that
assume Docker Hub. A user who needs Lambda-style or private-registry
deployment copies the image by digest into their own registry
(`crane copy`), and the signature still verifies against the canonical
one.

On Kubernetes the Helm chart in `deploy/helm/tie` runs any server image
([kubernetes.md](kubernetes.md)). Once a release is published, the
workflow's `chart` job packages it with the release number as version and
appVersion (so its images default to that release's version tags), pushes
it to `oci://REGISTRY/OWNER/charts/tie` and signs it keylessly like the
images. A new ghcr.io package starts private; make it public once.

## The raw image

The canonical artifact is the raw disk image file, one per row with a
`raw` form. The GitHub release of a tag carries, per row:

    PROJECT-ROW-vVERSION-ARCH.img.gz                the image, gzip -9n
    PROJECT-ROW-vVERSION-ARCH.img.gz.sha256         sha256sum format
    PROJECT-ROW-vVERSION-ARCH.img.gz.sigstore.json  cosign bundle
    PROJECT-ROW-vVERSION-ARCH.img.sha256            of the unpacked image
    PROJECT-ROW-vVERSION-ARCH.img.sigstore.json     cosign bundle of the unpacked image
    PROJECT-ROW-vVERSION-ARCH.img.json              what is inside: arch, model, sha256 sums, commit

ARCH is `arm64` and, for a row whose platforms include `linux/amd64`,
`amd64` too (from 0.5.7; `RAW_ARCH=amd64` for `raw-image.sh` and the
`publish-*.sh`). The image is GPT with one FAT32 EFI system partition:
`\EFI\BOOT\BOOTAA64.EFI` (arm64, `make baremetal-a64`, both engine modes in
one file) or `\EFI\BOOT\BOOTX64.EFI` (amd64, `make baremetal-x86`: the AVX2
engine, which turns on its AVX-512 kernels at run time where the CPU has
them; [BAREMETAL-X86.md](BAREMETAL-X86.md)), `\LLM.CFG`, `\MODEL.BIN`,
`\LICENSES\`. `LLM.CFG` has `mode`, `model`, `port`, `name` and `engine`
only: no token, and the token lookup in the instance metadata left on
(`metadata=auto`, the default). `engine=--fast` on arm64, as the server
picks there; `engine=--exact` on amd64, which runs on any x86-64 CPU with
AVX2 (`--fast` needs AVX-512 VNNI, and on a Q8_0 file every mode gives the
same bytes). `set-config.sh IMG engine=--fast-prompt` changes it in a copy. Every cloud image is made
from the unpacked file, so what runs on a cloud is what was checksummed and
signed. The file is not reproducible bit for bit: `mkfs.fat` picks a volume
id and writes timestamps.

The release workflow's `raw` job runs, for each row of the release with a
`raw` form and each of its two architectures, `fetch-weights.sh` and then `raw-image.sh` with
`STEPS="build pack"`; on a tag also `sign`, `verify.sh --raw` on both files
with exactly this ref's identity, and `upload`. The upload step refuses an
image whose `LLM.CFG` has `token=`, `metadata=off` or `metadata_addr=`
(`cfg_gate` in `config.sh`, the check of `publish-*.sh`), and a `.img.gz`
that does not unpack to the checked `.img`. A `draft` job creates the
release as a draft beforehand if the tag has none. Nothing is public
until the `publish` job runs: it needs every image and raw job to pass and,
with `DIST_AMI_ROLE_ARN`, the `boot` job, which launches the new us-west-2
AMI of `qwen3-0.6b-q8_0` (or the first raw row) for each architecture, on a
c7g.large (arm64) and a c7i.large (amd64), with a token in the user data and
port 8080 open to the runner only, waits up to 10 minutes for a chat
completion (`smoke.sh`), and always terminates the instance and deletes its
security group. It also needs the `smoke` job: each server image of the
run, on each platform, pulled by its version tag on a runner of that
architecture (`ubuntu-latest`, `ubuntu-24.04-arm`; no emulation), started,
and asked what its model answers by `smoke.sh ROW URL`: three texts to
`/v1/embeddings` for an embedding model (unit vectors, the query nearer the
passage that answers it), a query and three documents to `/v1/rerank` for a
reranker (the answering document first, above 0.5), `/v1/models` for a Kev
row, a chat completion for every other row. A draft whose notes are still a placeholder
gets GitHub's generated notes; the release is marked latest. Any failure
leaves the draft for a re-run. A job run again replaces its files on a
draft; on a published release it refuses any file name that is there
already. Run from the Actions tab on a branch, the job builds and packs
only. Its permissions: `contents: write` (the upload) and `id-token: write`
(keyless signing); the checkout keeps no token and only the upload step
gets one.

GitHub allows a release asset just under 2 GiB, any number of them up to
1000, with no limit on the total or on bandwidth [4]. A `.img.gz` of 2 GiB
or more is uploaded in parts (`split`, `.img.gz.part-aa` ...), put
together again with `cat`; the Q8_0 rows released so far are under it.

Then, per cloud, a wrapper that refuses to run without `PUBLISH=yes` and
first prints what it would create:

| | AWS | Azure | Google Cloud |
|---|---|---|---|
| Wrapper | `publish-aws.sh` | `publish-azure.sh` | `publish-gcp.sh` |
| Public form | a public AMI per region | an image version in a Compute Gallery shared as a community gallery | an image in a family, in a project, with `roles/compute.imageUser` for `allAuthenticatedUsers` |
| How the file gets in | S3, then `aws ec2 import-snapshot` (RAW), then `register-image` with the rig's parameters | `azure/vhd.py` (fixed VHD), page blob, `az sig image-version create` | `gcp/pack.py` (`disk.raw` in a tar.gz), Cloud Storage, `gcloud compute images create` |
| Recurring cost | EBS snapshot storage per GB-month, in every region that has a copy | gallery image versions are charged as snapshot storage, per replica and per region [7] | custom image storage per GB-month |
| One-time cost | S3 upload, inter-region copy | blob storage during the upload | Cloud Storage during the upload |
| Who pays for use | whoever launches | whoever deploys | whoever creates instances |

What the clouds' documents say:

- **AWS.** An AMI is regional: to offer it in another region it is copied
  there and shared there. An AMI with encrypted volumes cannot be public.
  "Block public access for AMIs" is on by default for new accounts and for
  accounts without public AMIs, per region, and must be turned off in each
  region before an AMI there can be made public; a change takes up to 10
  minutes; turning it on again later leaves the AMIs that are public public;
  under an Organizations declarative policy it cannot be changed in the
  account [6]. Public AMIs get a deprecation date two years after creation,
  and AWS removes the public sharing of an AMI from which no instance was
  launched for six months or more [6]. An account may hold only so many
  public AMIs per region, deprecated ones included: the Service Quotas
  quota `ec2` `L-0E3CBAB9` ("Public AMIs"), 5 by default; the total of
  public and private AMIs is 50,000 [6].
  `publish-aws.sh` checks every region first (read-only): it stops if EBS
  encryption by default is on (the imported or copied snapshot would be
  encrypted) and, unless `UNBLOCK_PUBLIC_AMIS=yes`, if sharing is blocked.
  With `UNBLOCK_PUBLIC_AMIS=yes` it runs `aws ec2
  disable-image-block-public-access` in the blocked regions and waits for
  `unblocked`. It registers the AMI with `--imds-support v2.0` (the image
  asks for its token with an IMDSv2 session; `IMDS_SUPPORT=none` leaves it
  out), puts the raw image's sha256 into the AMI's description, which any
  account can read with `describe-images`, and writes the AMI ids with the
  owner account to `IMG.aws.txt` for the release. `AMI_ID=ami-...` copies
  and publishes an AMI made before with `VISIBILITY=private`, so the
  private AMI can be booted and tried first.
  Before anything is created it also reads the account's public AMI quota
  in every region (5 if it cannot be read) and counts the account's public
  AMIs there, deprecated ones included; if one more does not fit in a
  region it stops, names the region, the count and the quota, and creates
  nothing. Each AMI gets a deprecation time `DEPRECATE_AFTER_DAYS` days
  out (default 365; 0 leaves AWS's two years). A deprecated AMI drops out
  of default listings but still launches by its id, so an id someone wrote
  down keeps working; the release's `IMG.aws.txt` lists the ids per
  version.

  From 0.5.7 a raw row has an x86-64 AMI too (`--architecture x86_64`,
  named `...-amd64`, booted by the release on a c7i.large). The `public` job
  makes AMIs public in one pass (`public-amis.sh`): every arm64 row first,
  then the amd64 rows, each in `models.tsv` order. With AWS's default quota
  of 5 per region and the two AMIs of each of the two previous releases
  public, that leaves room for one: the arm64 Qwen3-0.6B AMI. The arm64
  1.7B and both x86 AMIs stay private with a warning, and the import image
  (`--arch amd64` for x86) makes them in a user's own account. Once the
  quota is raised (500 requested), the same order makes the arm64 0.6B and
  1.7B public before any x86 one.

  The release makes its AMIs in us-west-2 only (`DIST_AMI_REGIONS`; every
  extra region adds its own snapshots to the storage bill). Once the
  `boot` job passed, the `prune` job (`prune-amis.sh`) keeps the AMIs of
  the two newest release versions of each row and architecture, the
  release's own, and the newest public AMI of each row and architecture
  in each region (so a region keeps a public AMI when the quota left the
  newer ones private), and deregisters the others and deletes their
  snapshots, in us-west-2 and in us-east-1 and eu-west-1, where releases up
  to 0.6.0 also had copies. To launch a public AMI in another region, a
  user copies it into their own account there:

  ```bash
  aws ec2 copy-image --source-region us-west-2 --source-image-id ami-... --region eu-central-1 --name tie-qwen3-0.6b-q8_0-arm64
  ```

<!-- public-amis:limited -->
  To launch the newest released AMI of a model without an id, look it up
  by owner and name (the owner is `tie-release`, 035136508051). End the
  name with the architecture: from 0.5.7 `tie-<row>-v*` alone also matches
  the x86 AMI.

  ```bash
  AMI=$(aws ec2 describe-images --region us-west-2 --owners 035136508051 \
    --filters 'Name=name,Values=tie-qwen3-0.6b-q8_0-v*-arm64' \
    --query 'sort_by(Images,&CreationDate)[-1].ImageId' --output text)
  aws ec2 run-instances --region us-west-2 --image-id "$AMI" --instance-type c7g.xlarge \
    --metadata-options HttpTokens=required --user-data 'TIE_TOKEN=<token>'
  ```

  The name filter is `tie-<row>-v*-arm64` (or `-amd64`, with a c7i or c7a
  instance type); adding `--include-deprecated` also
  finds AMIs past their deprecation time.

  While AWS holds the account to its default public AMI quota, only recent
  releases are public; any release can be made into an AMI in the user's own
  account: [Your own AMI](#your-own-ami).
<!-- /public-amis:limited -->
<!-- public-amis:open (switched off)
  To launch the newest released AMI of a model without an id, look it up
  by owner and name (the owner is `tie-release`, 035136508051). End the
  name with the architecture: from 0.5.7 `tie-<row>-v*` alone also matches
  the x86 AMI.

  ```bash
  AMI=$(aws ec2 describe-images --region us-west-2 --owners 035136508051 \
    --filters 'Name=name,Values=tie-qwen3-0.6b-q8_0-v*-arm64' \
    --query 'sort_by(Images,&CreationDate)[-1].ImageId' --output text)
  aws ec2 run-instances --region us-west-2 --image-id "$AMI" --instance-type c7g.xlarge \
    --metadata-options HttpTokens=required --user-data 'TIE_TOKEN=<token>'
  ```

  The name filter is `tie-<row>-v*-arm64` (or `-amd64`, with a c7i or c7a
  instance type); adding `--include-deprecated` also
  finds AMIs past their deprecation time.
/public-amis:open -->
- **Azure.** A community gallery is public to every Azure user, and its
  prefix, support address, publisher URL and legal agreement URL are shown
  to them. Microsoft gives no support for community images. The gallery,
  the definition and the version must be created in the same region for
  sharing. Limits per subscription and region: 100 galleries, 1000
  definitions; 100 replicas per version [7]. The x86 image
  (`RAW_ARCH=amd64`) gets its own image definition, `<project>-<row>-amd64`
  (an image definition has one architecture); for the NVMe-only v6 and v7
  sizes, `IMAGE_FEATURES=DiskControllerTypes=SCSI,NVMe`.
- **Google Cloud.** A custom image is shared with everyone by granting
  `allAuthenticatedUsers` the Compute Image User role on it; an instance
  can then be created from the family in the image's project, which gives
  the newest image that is not deprecated [8]. The x86 image has no gVNIC
  driver yet, so it is made without the `GVNIC` feature and runs on the
  machine types whose card is virtio-net (N1, N2, N2D, E2, C2), not on C3
  and later.

To be checked before the first publication, because no document was found
or read for it here:

- prices per GB-month (gallery versions, Google images). EBS snapshots in the standard tier are $0.05 per
  GB-month (the rate AWS's archive pricing page quotes), billed per
  region that holds a copy;
- that `import-snapshot` takes this RAW file as it is (AWS lists raw among
  its formats; this file was never imported). It needs the `vmimport`
  service role: trusted by `vmie.amazonaws.com` with `sts:Externalid` =
  `vmimport`, allowed `s3:GetBucketLocation`, `s3:GetObject`,
  `s3:ListBucket` on the upload bucket and `ec2:ModifySnapshotAttribute`,
  `ec2:CopySnapshot`, `ec2:RegisterImage`, `ec2:Describe*`; the caller needs
  `iam:PassRole` on it;
- whether another account can copy a public AMI whose snapshot is not
  shared: AWS documents that copying an AMI *shared with* an account needs
  read access to its snapshot, and says nothing of public AMIs. The script
  shares only the AMI; anyone can launch it in us-west-2. The `copy-image`
  line above depends on the answer; the import image does not;
- Azure: that an image version made straight from a VHD in a storage
  account may be deleted from that account afterwards, as the script does;
  the right `--features` for the NVMe-only v6 sizes and for security type
  Standard (the test rig patches the managed disk for NVMe; the gallery
  path has no equivalent yet);
- Google: the storage location to use (`us` is the script's default; the
  rig used a region), and organisation policies that forbid
  `allAuthenticatedUsers`;
- names: a Google image name has no dots or underscores, so the scripts
  write `qwen3-0-6b-q8-0-v0-1-0`; an Azure image version must be three
  numbers, so a version with a suffix cannot be published there.

The test rigs (`scripts/baremetal/`, `azure/`, `gcp/`) are not the
publication path. They build an image with a random token and `trace=1`
in `LLM.CFG` for one test run (with `TOKEN_FROM=metadata` the token is
left out of `LLM.CFG` and passed as user data at launch). `publish-*.sh` reuse their pieces (`vhd.py`,
`pack.py`, the `register-image` and `images create` parameters) on the
released file instead.

## Your own AMI

Any release's bare-metal image can be made into a private AMI in the user's
own AWS account, in any region, without our public AMIs. Two ways.

**With the import image** (`ghcr.io/jpr5/tie:import-vVERSION`, also on the
mirrors; linux/amd64 and linux/arm64; built, signed and verified by the
release workflow like the other images; one tag per release, nothing moves):

```bash
V=$(basename "$(curl -sLo /dev/null -w '%{url_effective}' https://github.com/jpr5/llm.asm/releases/latest)")
AMI=$(docker run --rm -v ~/.aws:/root/.aws:ro -e AWS_PROFILE \
  ghcr.io/jpr5/tie:import-$V qwen3-0.6b-q8_0 --region us-west-2)
```

`docker/import/tie-import` runs inside it:

1. checks the credentials (`sts get-caller-identity`) and the region, and
   refuses if the account has an AMI of that name there already;
2. downloads `PROJECT-ROW-vV-arm64.img.gz`, its bundle, the bundle of the
   unpacked image and its `.sha256` from the GitHub release `vV`;
3. `cosign verify-blob` on the `.img.gz` and, unpacked, on the `.img`, with
   the certificate identity `https://github.com/jpr5/llm.asm/.github/workflows/release.yml@refs/tags/vV`
   exactly and the GitHub Actions issuer, and compares the sha256;
4. `coldsnap upload --wait` (EBS direct APIs) makes the snapshot: no S3
   bucket, no `vmimport` role;
5. `aws ec2 register-image` with the settings of `publish-aws.sh` (arm64,
   UEFI, ENA, HVM, `--imds-support v2.0`, `/dev/xvda`, gp3, delete on
   termination), the raw image's sha256 in the description; tags the
   snapshot and the AMI (`tie:version`, `tie:row`, `tie:sha256`);
6. prints the AMI id on stdout, and on stderr a launch command and the two
   commands that remove the AMI and its snapshot.

Options: `--region`, `--version` (another release), `--kms-key-id` (an
encrypted snapshot; the key must be in that region), `--name`,
`--keep-files`. Run without a row it lists the release's rows. The
credentials need `ebs:StartSnapshot`, `ebs:PutSnapshotBlock`,
`ebs:CompleteSnapshot`, `ec2:DescribeSnapshots`, `ec2:RegisterImage`,
`ec2:DescribeImages` and `ec2:CreateTags`
(with a KMS key also `kms:GenerateDataKeyWithoutPlaintext`,
`kms:CreateGrant` and `kms:Decrypt` on it). An AWS SSO login is read from the
mounted `~/.aws` but cannot be renewed in the container: `aws sso login`
first. Keys work as `-e AWS_ACCESS_KEY_ID -e AWS_SECRET_ACCESS_KEY -e
AWS_SESSION_TOKEN`. On an EC2 instance using its role, the container is one
network hop further from the instance metadata than the instance: set its
hop limit to 2 (`aws ec2 modify-instance-metadata-options
--http-put-response-hop-limit 2`).

Tested on 2026-12-03 in our development account, with an image built from
this Dockerfile for v0.5.4: on a c7g.xlarge (arm64) with the instance role's
credentials passed as `-e` variables (qwen3-0.6b-q8_0, 30 s), and on a
c7i.xlarge (amd64) with the instance role reached from the container at hop
limit 2 (qwen3-1.7b-q8_0, 87 s); at hop limit 1 without variables it stops
with the hop limit message. On a Mac with an AWS SSO profile it got as far
as the upload (that account lacked the EBS permissions; the message listed
them). Each AMI booted on a c7g.large, answered a chat with its token and
answered 401 without it. Not tested: an account or region with EBS encryption
by default, `--kms-key-id`, `--network host`.

To check the import image before running it, with Docker alone (Sigstore's
own cosign image):

```bash
docker run --rm ghcr.io/sigstore/cosign/cosign:v3.1.6 verify ghcr.io/jpr5/tie:import-$V \
  --certificate-identity-regexp '^https://github\.com/jpr5/llm\.asm/\.github/workflows/release\.yml@refs/tags/v' \
  --certificate-oidc-issuer https://token.actions.githubusercontent.com
```

Its build pins Debian and Rust by digest, coldsnap by version (built from
crates.io with `--locked`), and the cosign and AWS CLI downloads by sha256
(`docker/import/Dockerfile`).

**By hand, without Docker** (AWS CLI and cosign; the route `publish-aws.sh`
takes):

```bash
V=v0.6.0; F=tie-qwen3-0.6b-q8_0-$V-arm64.img; R=https://github.com/jpr5/llm.asm/releases/download/$V
curl -LO $R/$F.gz -LO $R/$F.gz.sigstore.json
cosign verify-blob --bundle $F.gz.sigstore.json $F.gz \
  --certificate-identity https://github.com/jpr5/llm.asm/.github/workflows/release.yml@refs/tags/$V \
  --certificate-oidc-issuer https://token.actions.githubusercontent.com
gunzip $F.gz
aws s3 cp $F s3://BUCKET/$F            # a bucket in the AMI's region
T=$(aws ec2 import-snapshot --disk-container "Format=RAW,UserBucket={S3Bucket=BUCKET,S3Key=$F}" \
  --query ImportTaskId --output text)
aws ec2 describe-import-snapshot-tasks --import-task-ids $T \
  --query 'ImportSnapshotTasks[0].SnapshotTaskDetail.[Status,SnapshotId]' --output text   # until completed
aws ec2 register-image --name tie-qwen3-0.6b-q8_0-$V-arm64 --architecture arm64 --boot-mode uefi \
  --ena-support --virtualization-type hvm --imds-support v2.0 --root-device-name /dev/xvda \
  --block-device-mappings "DeviceName=/dev/xvda,Ebs={SnapshotId=snap-...,VolumeType=gp3,DeleteOnTermination=true}"
aws s3 rm s3://BUCKET/$F
```

`import-snapshot` needs the `vmimport` service role in the account, once:
trusted by `vmie.amazonaws.com` with `sts:Externalid` = `vmimport`, allowed
`s3:GetBucketLocation`, `s3:GetObject` and `s3:ListBucket` on the bucket and
`ec2:ModifySnapshotAttribute`, `ec2:CopySnapshot`, `ec2:RegisterImage` and
`ec2:Describe*`; the caller needs `iam:PassRole` on it. That role is the
step most accounts trip on, which is why the import image uses coldsnap
instead.

## Public AMIs: the limit and the switch

An account may make only so many AMIs public per region (Service Quotas,
`ec2` `L-0E3CBAB9`, 5 by default, deprecated ones counted). The release
account asked for 500 in us-west-2, us-east-1 and eu-west-1 on 2026-12-03;
releases now publish in us-west-2 only. Until AWS raises it, a release makes as many of its AMIs public as fit and
leaves the rest private (the release workflow's `public` job runs
`scripts/dist/public-amis.sh` once, after the raw jobs made every AMI with
`publish-aws.sh DEFER_PUBLIC=yes`; rows go public in `models.tsv` order, a
row is public in all its regions or none, and a full quota is a warning,
not a failure; `boot` then boots the AMI by name, public or not), and everything a user
reads says so and offers the import image.

One switch covers all of it: `public_amis:` in
`scripts/site/families/release.yml`, `limited` now, `open` once the raise
is approved:

```bash
python3 scripts/site/public-amis.py open      # or limited; status prints the current one
```

It sets that line (the model pages and `/images` read it) and switches the
marked blocks in `README.md` and this file between their two texts; the
inactive one is kept in an HTML comment beside the active one. Then
regenerate the site (`ruby scripts/site/models.rb <gh-pages checkout>`; the
next release, or `scripts/dist/site-images.sh`, rewrites `/images`). The
text from before the limit is also kept verbatim in
[archive/public-amis-open.md](archive/public-amis-open.md).

## Licences of what is shipped

Mechanism: [`licenses/`](../licenses/README.md) holds the licence texts and
one notice fragment per work. `scripts/dist/licenses.sh ROW FORM OUTDIR`
writes, for one artifact, `NOTICE.TXT` (what is inside, whose it is, what
was changed) and the licence texts it refers to. `build-push.sh` passes
that directory to the build as `/licenses`; `raw-image.sh` passes it to
`mkimage.sh` as `\LICENSES`. The notice is generated at build time because
it names the row, the upstream revision and the project's own copyright
line, none of which is fixed yet.

| Work | Licence | Notice | Read where |
|---|---|---|---|
| llm.asm upstream (x86 engine, format, exporter) | MIT | "Copyright (c) 2026 Alexey Fateev (alesha-pro)" | `LICENSE` of this repository |
| ARM64 engine, bare-metal platform, server | MIT | `COPYRIGHT_NOTICE`, to be decided | - |
| Go runtime and standard library in `/server` | BSD-3-Clause | "Copyright 2009 The Go Authors." | `LICENSE` of the Go distribution |
| go-tpm, go-sev-guest, go-configfs-tsm, google/logger (Apache-2.0); google/uuid, golang.org/x/sys, x/crypto, google.golang.org/protobuf (BSD-3-Clause); go.uber.org/multierr (MIT) in `/server`, images built with `--attest` only | Apache-2.0; BSD-3-Clause; MIT | "Copyright (c) 2018, Google LLC"; "Copyright 2022 Google LLC"; "Copyright 2023 Google LLC"; "Copyright 2016 Google Inc."; "Copyright (c) 2009,2014 Google Inc."; "Copyright 2009 The Go Authors."; "Copyright (c) 2017-2021 Uber Technologies, Inc." | `LICENSE` of each module |
| Qwen3-0.6B, 1.7B, 4B | Apache-2.0 | "Copyright 2024 Alibaba Cloud"; no NOTICE file | `LICENSE` of each Hugging Face repository |
| Qwen3.5-2B, Qwen3.5-0.8B-Base, Qwen3.5-4B-Base | Apache-2.0 | "Copyright 2026 Alibaba Cloud"; no NOTICE file | `LICENSE` of each Hugging Face repository |
| Unsloth GGUF conversions | card: `license: apache-2.0`, linking to Qwen's LICENSE | none stated | the cards of `unsloth/Qwen3-1.7B-GGUF` and `unsloth/Qwen3.5-2B-GGUF` |
| Kev adapter and head | Apache-2.0 | "Copyright 2026 Jared Palmer"; no NOTICE file | `LICENSE` of `jaredpalmer/kev` on GitHub |
| Kev's training data | each dataset its own (`licenses/notices/kev-data.txt`) | CC BY 4.0 credits for Banking77, CodeReviewer, FlakeFlagger, Aegis 2.0 | Kev's model card; the sources' own pages |

An exported `.asmbin` is a modified form of the weights, so the notice
carries a statement of the changes (Apache-2.0, section 4(b)): quantized,
rewritten in the `.asmbin` layout; for Kev also "adapter merged into the
base weights", "head repackaged", and that neither Alibaba Cloud nor Jared
Palmer endorses the image. A stock GGUF is shipped unmodified and the notice says whose
file it is.

Unclear, to be decided by the owner before any weights ship:

1. **This project's own copyright line.** Settled: `Copyright (c) 2026
   Jordan Ritter`, in `LICENSE` beside upstream's line and in
   `COPYRIGHT_NOTICE`.
2. **The licence texts, compared word for word.** The
   `LICENSE` files of Qwen3-0.6B, 1.7B and 4B, Qwen3.5-2B and
   Qwen3.5-4B-Base on Hugging Face and of `jaredpalmer/kev` on GitHub are
   the Apache License 2.0 text from apache.org, word for word, with only
   the appendix's copyright line filled in: "2024 Alibaba Cloud" (Qwen3),
   "2026 Alibaba Cloud" (Qwen3.5), "2026 Jared Palmer" (Kev). The notices
   in `licenses/notices/` carry those lines.
3. **Unsloth's conversions carry no licence of their own.** Settled: the
   project ships only its own conversions, made from Qwen's weights; stock
   GGUF files from other publishers stay something a user loads, not
   something we ship.
4. **Kev's training data.** Settled: Kev ships with the Apache-2.0
   notices and a training-data notice. Kev's card lists thirteen Hugging
   Face datasets plus CodeReviewer, FlakeFlagger and data Kev's code
   generates. The notice (`licenses/notices/kev-data.txt`) lists them with
   the licence or terms of each at its source, says that each keeps its own
   and that no training or evaluation data is in the image, and carries the
   CC BY 4.0 credits for Banking77, CodeReviewer, FlakeFlagger and Aegis
   2.0. The terms of three sources limit commercial use of the data: the
   Yelp dataset agreement, the Amazon Multilingual Reviews Corpus
   (academic research only) and AG's corpus; the notice says so and that
   whether such terms reach the weights is not settled. Nothing from Kev's
   `evals/` folder is shipped (it holds Yelp and Amazon text). Kev's card
   also says: no use for consequential decisions about people without
   human review.
5. **The Hugging Face repository `jaredpalmer/kev-0.8b` has no licence
   file**, only `license: apache-2.0` in its card; the text and the
   copyright line come from the GitHub repository. Whether
   `jaredpalmer/kev-4b` has one was not checked; the image carries the
   GitHub repository's text and line either way.
6. **Upstream pull request #64 (the Q4 format and x86 kernels)** was not
   merged upstream when its code was taken. It was offered to an MIT
   project; its author has not stated a licence beyond that.
7. **Trademarks.** Settled: the project's name, TIE, does not use "Qwen"
   or "Kev"; they appear only in tags and labels that say which model is
   inside.
8. **Usage terms beyond the licence.** The Qwen cards were not read for
   acceptable-use text; Apache-2.0 has none.

## What is in an image, and what is not

Container images, read from the `Dockerfile` (no image was built here):

- The final stages are `FROM scratch` and receive only `/asm-llm`,
  `/model/model.asmbin`, for a Kev row `/model/model.asmbin.kev`, in the
  server image `/server`, and `/licenses`. No shell, no package lists, no
  Go cache, no sources: those stay in the `tools`, `weights`, `engine` and
  `frontend` stages, which are not pushed.
- The main build context is an allow list (`.dockerignore`: `Makefile`,
  the engine sources, `server/`, the exporter, `docker/export_weights.sh`).
  `scripts/baremetal/` and with it every `config.local.sh`, `.state/` and
  `out/` is outside it; `config.local.sh` and `.env` are excluded by name
  as well. The weights and the licences come in as named contexts that
  hold exactly those files.
- Both engines have the same three modes (`--exact`, the default; `--fast`;
  `--fast-prompt`). They differ for Q4_K matrices in prompt chunks
  ([VERIFICATION.md](VERIFICATION.md#what-exact-means)) and in the KV
  cache, 16-bit floats in fast mode
  ([VERIFICATION.md](VERIFICATION.md#16-bit-kv-cache)); the released
  images, which hold Q8_0 weights, give exact output in fast mode with
  `--kv f32`, and the same bytes on every machine in both modes. The
  server image starts the engine with `--fast` on arm64 and `--fast-prompt`
  on x86-64 CPUs with AMX-INT8 or AVX-512 VNNI; `TIE_EXACT=1` keeps exact
  mode ([server/README.md](../server/README.md#engine-mode)). The AMIs and
  the raw images start the engine with `engine=--fast` from their LLM.CFG.
- No build argument is a secret. The optional download in the weights
  stage is anonymous. A Hugging Face token must not be added as a build
  argument (arguments end up in the image history and in the provenance);
  it would have to be a BuildKit secret mount.
- The server binary is built with `-trimpath -ldflags="-s -w"`. Built that
  way on the development host it is 7.4 MB and holds no path of the build
  machine; the bare-metal EFI binary and the x86 Qwen3.5 engine hold none
  either (`strings`, searched for home directories, account names and
  token patterns).
- Size: the weights, plus the engine (about 95 KB on arm64, 45 KB on amd64), the server and about
  25 KB of licence files.

To confirm on the first real build:

    make image-server-multi ... OCI_OUT=build/server.oci.tar    # or build-push.sh with OCI_OUT=
    crane export IMAGE - | tar -tv                               # every file of the final image
    docker history --no-trunc IMAGE                              # no token in any ARG or ENV

Raw image:

- `raw-image.sh` writes `LLM.CFG` with `mode`, `model`, `port`, `name` and
  nothing else: no `trace`, **no `token`**. A token goes in only with
  `BAKE_TOKEN=yes TOKEN_FILE=file`, and the image's `.json` then says
  `"token_baked":true`.
- The upload step of `raw-image.sh` and `publish-*.sh` read `LLM.CFG` out
  of the image (`cfg_gate`) and refuse a `token=` line, `metadata=off`
  without a token and `metadata_addr=`. A carriage return counts as a line
  end, as in the image's own parser, and an image whose `LLM.CFG` cannot be
  read is refused.
- The test rigs bake a random token and `trace=1` (with
  `TOKEN_FROM=metadata`: `trace=1` only, the token goes into the user data
  at launch), keep the token in `.state/token` (ignored by git) and, on
  AWS, upload the `LLM.CFG` to the rig's bucket. An AMI, VHD or image made
  by a rig must never be shared.
- Consequence: a released raw image carries no secret, and on a cloud it
  takes its token from `TIE_TOKEN` in the instance's user data at boot
  ([BAREMETAL.md](BAREMETAL.md#token-from-the-instance-metadata)). An
  instance launched without one refuses every `/v1/` request (`/healthz`
  and `/readyz` stay open). Under QEMU, where there is no metadata service,
  the image without `token=` is open as before. [SECURITY.md](SECURITY.md)
  still requires a private network with only the load balancer admitted:
  the token crosses it in clear text.

## The bearer token

Containers: `API_KEY`, or `API_KEY_FILE` with a mounted file
([server/README.md](../server/README.md#bearer-token)). Per platform that
is the platform's own secret mechanism (an ECS task `secrets` entry from
Secrets Manager or Parameter Store, a Kubernetes Secret as a volume or
variable, a Cloud Run or Container Apps secret). The ECS template in
`deploy/aws/` sets none. The image itself never contains one.

Raw image: on a cloud it asks the instance metadata service for the
user data right after DHCP and takes the token from a line
`TIE_TOKEN=<token>` (AWS user data through IMDSv2, Azure `userData`,
Google's `user-data` attribute); otherwise it uses `token=` of `LLM.CFG`;
with neither it refuses every `/v1/` request
([BAREMETAL.md](BAREMETAL.md#token-from-the-instance-metadata)).

| Option | What it means |
|---|---|
| Public image, token in the user data | one released image for everyone: `TIE_TOKEN=...` in a user-data file at launch (`aws ec2 run-instances --user-data file://ud.txt`, `az vm create --user-data ud.txt`, `gcloud compute instances create --metadata-from-file user-data=ud.txt`). A new token is a new instance (or a restart after the user data is changed), not a new image. User data is not a secret store: anyone allowed to read the instance's attributes can read it ([SECURITY.md](SECURITY.md)) |
| Public image, no user data | `/v1/` refused; only `/healthz` and `/readyz` answer |
| Private copy with a token | download the released file, verify it, `set-config.sh my.img --token-file FILE`, import it into your own account (`VISIBILITY=private PUBLISH=yes publish-*.sh`, or the cloud's own import). Used when the user data has no `TIE_TOKEN`. The token is in the image: whoever can read the image or its snapshot has it |
| Build your own image | `BAKE_TOKEN=yes TOKEN_FILE=file raw-image.sh ROW`; the same properties |
| Open on purpose | a private copy with `metadata=off` and no `token=` (`set-config.sh my.img --no-token metadata=off`): anyone inside the allowed network can use it |

Not built: a secret manager (it would need TLS and request signing inside
the image; the load balancer or a sidecar would have to do it), and
`LLM.CFG` from a second small volume attached at launch.

## Scripts

Every artifact is built through `scripts/tie build` ([build-your-own.md](build-your-own.md)): `--row ROW --form server|eval|raw` for a row of `models.tsv`, a GGUF file for a model of a user's own. It checks the model file, records its reference answer in exact mode with the engine of the image, writes the build manifest (`BUILD.JSON`: `/licenses/BUILD.JSON` in the images, `\LICENSES\BUILD.JSON` on the raw image's boot partition, served at `GET /v1/build`), then runs `build-push.sh` or `raw-image.sh` below with `BUILD_MANIFEST` set. Those scripts are unchanged otherwise and still run alone.

All in `scripts/dist/`; each has its usage in its header.

| Script | Does |
|---|---|
| `config.sh` | sourced by the others: settings, `--dry-run`, the model rows |
| `models.tsv` | the model rows |
| `licenses.sh ROW FORM DIR` | notice and licence texts for one artifact |
| `fetch-weights.sh ROW` | the model file from pinned sources: Qwen3-0.6B and 1.7B Q8_0 through `scripts/ci_fetch_model.sh`; a GGUF row with a pinned commit and sha256; a Kev row from its pin file ([Kev rows](#kev-rows)) |
| `build-push.sh ROW KIND` | wraps `make image-KIND-multi`: licences, labels, provenance and SBOM, pushes the version tag, records the digest; takes up the tag of this release on a re-run |
| `mirror.sh ROW KIND` | copies that digest to every mirror and checks it |
| `sign.sh ROW KIND` | cosign signature and model attestation, in every repository |
| `verify.sh IMAGE`, `verify.sh --raw FILE` | what a user runs; `VERIFY_WAIT=` waits for a registry that lags |
| `promote.sh ROW KIND` | moves the moving tags to the verified digest |
| `images.sh` | the plain-text list of published images (`TAGS_FILE=` instead of `crane ls`) |
| `site-images.sh DIR` | writes that list as `images` into a `gh-pages` checkout, commits and pushes it if it changed |
| `raw-image.sh ROW` | the raw image: `STEPS="build pack sign upload"` builds, gzips, signs and attaches it |
| `set-config.sh IMG ...` | edits `LLM.CFG` inside a private copy |
| `publish-aws.sh`, `publish-azure.sh`, `publish-gcp.sh` | the raw image as a cloud image; nothing without `PUBLISH=yes`; `RAW_ARCH=amd64` for the x86 image: an `x86_64` AMI, an `x64` gallery image definition `<project>-<row>-amd64`, an `X86_64` Compute Engine image without the gVNIC feature (virtio-net machine types), named and in a family ending in `-amd64` |
| `public-amis.sh ROW[:ARCH]...` | makes a release's AMIs public in the order given, as many as the quota allows |
| `prune-amis.sh REGION...` | keeps the AMIs of the newest `KEEP` (2) release versions of each row and architecture, of `VERSION`, and the newest public one of each row and architecture per region; deregisters the older ones and deletes their snapshots; nothing without `PUBLISH=yes` |
| `smoke.sh ROW URL` | one request a running image of the row must answer: embeddings, rerank, the model list of a Kev row, or a chat completion |
| `image-diff.py A B`, `image-diff.py --raw A.img B.img` | two builds of an image compared file by file (sha256), with their labels and config; `--expect-same` files must be identical (the dry run's comparison) |
| `test.sh` | the scripts against stand-ins for `cosign`, `docker`, `make`, `aws`, `gh`, `curl` (`make test-dist`, also in CI) |

One row by hand, in order:

    export PROJECT=... OWNER=... COPYRIGHT_NOTICE='Copyright (c) ...' VERSION=0.1.0
    export MIRRORS="public.ecr.aws/ALIAS/NAME docker.io/ACCOUNT/NAME"
    export WEIGHTS=models/qwen3-0.6b-q8_0.asmbin
    python3 scripts/tie build --row qwen3-0.6b-q8_0 --form server   # check, reference, manifest, build-push.sh
    sh scripts/dist/mirror.sh     qwen3-0.6b-q8_0 server
    sh scripts/dist/sign.sh       qwen3-0.6b-q8_0 server      # COSIGN_KEY=... outside CI
    sh scripts/dist/promote.sh    qwen3-0.6b-q8_0 server      # verifies first
    STEPS="build pack" python3 scripts/tie build --row qwen3-0.6b-q8_0 --form raw
    STEPS="sign upload" sh scripts/dist/raw-image.sh qwen3-0.6b-q8_0
    PUBLISH=yes sh scripts/dist/publish-aws.sh qwen3-0.6b-q8_0

`.github/workflows/release.yml` does the container part (build matrix,
push, mirror, sign with OIDC, verify, promote on a tag) and the raw images
([The raw image](#the-raw-image)); on a tag, with `DIST_AMI_ROLE_ARN` set,
the raw job also runs `publish-aws.sh` through that role into
`DIST_AMI_REGIONS` and attaches `IMG.aws.txt`. It starts only from the Actions tab or
from a tag `v*`, and every job is skipped unless the repository variables
`DIST_PROJECT`, `DIST_OWNER`, `DIST_REGISTRY` and `DIST_COPYRIGHT_NOTICE`
are set, so a fork does nothing. On a tag it builds the rows of `DIST_ROWS`
in every form they have (`server`, `eval`, `raw`); from the Actions tab the
rows and kinds are inputs. It builds only rows `fetch-weights.sh` can
fetch. The cloud images are not in the workflow: publication needs cloud
credentials the owner has not decided to give a workflow.

A dry run (from the Actions tab, `dry_run` on a branch; refused on a tag)
builds and tests what a release would, and publishes nothing: no push to a
registry (each job pushes to `registry:2` on its own runner), no mirror,
signature, promotion, site update, release asset or AMI. Each smoke job
builds its own architecture's image with `scripts/tie build`, so its
reference answer is recorded natively, serves it, runs `smoke.sh`, then
restarts it with `TIE_EXACT=1` and checks the served manifest and chat
answer (`scripts/tie verify --url`). With `compare_ref` (a branch or tag)
each image and raw image is also built by that ref's `build-push.sh` /
`raw-image.sh`, and `image-diff.py` lists what differs (the engine and the
model file must not), and the reference answer is re-run with that build's
engine and model. The last job, `dry-report`, checks that every row's
reference answers from amd64 and arm64 are the same bytes.

## Tested and not tested

Run on the development host (x86-64):

| | How |
|---|---|
| `licenses.sh` | every kind of row; refusals (no copyright line, unknown row, a form the row lacks) |
| `docker/export_weights.sh` | by hand: one `.gguf`; an `.asmbin` with a `.kev`; two model files (refused) |
| `make inference MODEL_ARCH=qwen35` | builds `build/asm-llm-qwen35` (the command the Dockerfile now runs for amd64 Qwen3.5 images) |
| `mkimage.sh` with `LICENSES_DIR` | image of the model-free engine: `sgdisk -v` clean, `mdir` shows `\LICENSES` with the three files |
| `build-push.sh` | `--dry-run`; and for real through `make` with a stand-in `docker` that records its arguments: labels with spaces arrive as single arguments, the digest is read from the metadata file |
| `mirror.sh`, `sign.sh`, `promote.sh`, `verify.sh` | `--dry-run`; with stand-ins for `crane`, `cosign`, `docker`: a tag with another digest is refused, keyless outside CI is refused, tags are not moved when verification fails; the attestation printer on a made-up cosign answer |
| `raw-image.sh` | `--dry-run` of all four steps for `qwen3-0.6b-q8_0`; a real build with the real `BOOTAA64.EFI` and a stand-in model file; the rest in `test.sh` |
| `raw-image.sh` with the real Qwen3-0.6B Q8_0 export | the 664 MB image (model 643,469,504 B, `\LICENSES`, `LLM.CFG` of four lines) booted under `qemu-system-aarch64` (2 cores, 3 GB): listening 1.1 s after entry, `GET /v1/models` 200 without any token, `POST /v1/internal/poweroff` 403. No completion was requested |
| `set-config.sh` | on that image: token from a file, keys replaced and added, token removed, token on the command line refused |
| `publish-*.sh` | without `PUBLISH=yes`: plan printed, exit status 2, no call made; `--dry-run`; `PUBLISH=yes` with stand-ins for `aws`, `az`, `gcloud` (`vhd.py` and `pack.py` really ran on the small image); blocked public sharing stops before anything is created; an image with a token is refused |
| `test.sh` (`make test-dist`) | `verify.sh`: a signature or attestation that comes late is waited for (5, 10, 20 s ...), never longer than `VERIFY_WAIT`; another signer, another predicate type and an attestation that does not verify fail without waiting. `build-push.sh`: a tag of an earlier attempt of the run, or signed by this ref, is taken up without a build; one of another commit, another run unsigned, or signed by someone else is refused. `publish-aws.sh`: unblocking only the blocked region and only with `UNBLOCK_PUBLIC_AMIS=yes`, waiting for `unblocked` before the upload; encryption by default and an encrypted snapshot stop it; `metadata=off` without a token and `token=` are refused; `AMI_ID` copies and publishes without an import; the home AMI is available before it is copied; the public AMI quota (one more than the quota in any region stops it before anything is created; a raised quota; an unreadable quota counts as 5; no check for private AMIs) and a deprecation time on every AMI (`DEPRECATE_AFTER_DAYS=0` turns it off). `raw-image.sh`: build and pack (the `.gz` unpacks to the image, no token, metadata lookup on, licences on the volume), keyless signing of both files, what the upload attaches, a new draft, `--clobber` on a draft, refusal on a published release that has the file, refusal of a token, of `metadata=off`, of a `.gz` that is not the image; `cfg_gate` with a token after a carriage return and with no readable `LLM.CFG`. `fetch-weights.sh`: a Kev row from its pin file, and the refusals (wrong sha256, a third repository, short commit, a path, two commits, a base commit other than `models.tsv`'s, an export that differs). `build-push.sh`: a Kev row's labels, attestation and notice name both commits. `images.sh` on a stand-in tag list: header, no `sha256-*` tags, references, versions in version order, `docker run` for server images only, unpublished rows left out, unknown tags kept, mirrors, footer, the same output for the tags in another order. `site-images.sh` against a local bare `gh-pages` that refuses non-fast-forward pushes: one commit with only `images`, none when unchanged, a refused push tried again on top of a commit made meanwhile, a checkout with changes refused. The x86 image: `raw-image.sh` with `RAW_ARCH=amd64` (`make baremetal-x86`, `BOOTX64.EFI`, `engine=--exact`, the manifest's `arch`), `publish-aws.sh` registers `x86_64`, Azure and Google refuse it. `public-amis.sh`: arm64 rows take the free places before amd64 ones, a row without `:ARCH` is arm64, a list file only for a public row. `smoke.sh`: chat, embeddings, rerank and Kev requests, wrong answers fail, the retries and `WAIT` |
| `prune-amis.sh` | in `test.sh`: the newest two versions per row and architecture kept (0.5.10 above 0.5.9), the release's own kept though older, the newest public AMI of a row and architecture kept below the newest two (unless one of those is public), architectures and regions counted apart; an AMI not `available`, of another owner, or named with a version suffix left alone; a snapshot another AMI uses or the account does not own kept; a failed deregistration keeps its snapshots and fails the run; `KEEP=1`; nothing without `PUBLISH=yes`. `--dry-run` against the release account on 2026-12-07 (describe calls only) |
| `release.yml` | `actionlint` 1.7.12 with shellcheck: clean |
| `scripts/check_tree.sh`, `shellcheck` | pass; shellcheck's remaining notes are style |

Not run, anywhere:

- any `docker build` with the changed `Dockerfile` (no Docker daemon on
  the host): the `licenses` context, `MODEL_ARCH`, `KEV_HEAD`, a GGUF as
  weights, `--provenance` and `--sbom` together with `--metadata-file`;
- `crane`, `skopeo`, `cosign`: not installed, and their
  flags in the scripts are from their documentation as remembered. In
  particular `cosign attest --type <URI>` with a custom predicate, the
  bundle format of `cosign sign-blob`, and the output format `verify.sh`
  parses need a first real run;
- the workflow's `draft`, `raw` and `site` jobs on GitHub, and with them
  `cosign sign-blob` and `verify-blob` with a real bundle, `gh release
  view` of a draft, and the raw build on a hosted runner;
- a Kev row's export in the release job, and so whether it gives the
  pinned bytes;
- any registry, any release upload, any cloud call;
- a container of any row other than the three published Qwen3 Q8_0 ones
  and the embedding and reranker rows (built with `make image-server` and
  run through `smoke.sh` on c7i and c7g, not through the workflow);
- the workflow's `prune` job, and `prune-amis.sh` with `PUBLISH=yes`
  against AWS (no AMI has been removed by it yet);
- the workflow's `smoke` job, the x86 rows of the `raw`, `public` and
  `boot` jobs, and the import image's `--arch amd64`, before their first
  tag.

## Decisions for the owner

Settled:

1. **Name and account**: the project is TIE (Trusted Inference Engine).
   `PROJECT=tie`, `OWNER=jpr5`; the source stays `github.com/jpr5/llm.asm`,
   so signatures name that repository's release workflow (`verify.sh` with
   `SOURCE_URL=https://github.com/jpr5/llm.asm`).
2. **Registries**: `ghcr.io/jpr5/tie` canonical, one repository with a tag
   per model and kind; ECR Public mirror `public.ecr.aws/l8v8o8l0/tie`
   (the default alias; the alias `jpr5` is requested and waits for AWS's
   approval). No Docker Hub for now.
3. **Signing identity**: keyless, through the release workflow.
4. **Licences**: see questions 1 to 4 and 7 above.
5. **Cloud images**: AWS us-west-2 (until 0.6.0 also us-east-1 and eu-west-1), from the
   account `tie-release` (035136508051), a member of the Darkridge
   organization that holds nothing but the AMIs. It exists because EBS
   encryption by default is on in the Darkridge account in us-west-2:
   there, import and copy make encrypted snapshots, and an AMI with an
   encrypted snapshot cannot be public. In `tie-release` encryption by
   default stays off and the block on public AMIs is lifted in the three
   regions. On a tag the release workflow makes the AMIs there through the
   role `tie-release-ami` (OIDC; tags `v*` of `jpr5/llm.asm` only), with
   the repository variables `DIST_AMI_ROLE_ARN`, `DIST_AMI_BUCKET`
   (`tie-release-import-035136508051-usw2`, objects expire after 7 days)
   and `DIST_AMI_REGIONS` (`us-west-2`; it was `us-west-2 us-east-1
   eu-west-1` up to 0.6.0), attaches `IMG.aws.txt` to the release, and
   prunes AMIs older than the two newest releases in us-west-2, us-east-1
   and eu-west-1. The role's inline policy `ami` allows the import, the
   registration, the copy, `ec2:ModifyImageAttribute`,
   `ec2:EnableImageDeprecation`, `ec2:DescribeImages`,
   `ec2:DescribeSnapshots` and the read-only checks in those three
   regions, `servicequotas:GetServiceQuota` on
   `ec2/L-0E3CBAB9` only (added 2026-12-03 for the quota check), the bucket's
   `dist/` prefix, and `iam:PassRole` on `vmimport`. The `prune` job uses
   this statement in `ami` (applied 2026-12-07):

   ```json
   {
     "Sid": "Prune",
     "Effect": "Allow",
     "Action": ["ec2:DeregisterImage", "ec2:DeleteSnapshot"],
     "Resource": ["arn:aws:ec2:*::image/*", "arn:aws:ec2:*::snapshot/*"],
     "Condition": {"StringEquals": {"aws:RequestedRegion": ["us-west-2", "us-east-1", "eu-west-1"]}}
   }
   ```

   The account's public
   AMI quota is AWS's default of 5 per region; a raise to 500 was requested
   on 2026-12-03 in us-west-2, us-east-1 and eu-west-1 and is in AWS's
   review. The Darkridge Google project and Azure
   subscription for the other clouds.
6. **Versioning**: the first release is 0.5.0; a re-export of weights bumps
   the patch version.

Still open:

1. **Which rows ship**: the release workflow builds only rows it can
   fetch from pinned sources: Qwen3-0.6B and 1.7B Q8_0, and the Kev rows.
   Kev-4B ships; Kev-0.8B is pinned and held. The 1.7B raw image has not
   been booted.
2. **The token for public raw images**: the image now reads `TIE_TOKEN`
   from the user data at boot and refuses `/v1/` without a token on a
   cloud. Left to decide: whether that is enough to publish, once it has
   been seen working on each cloud (so far only against stand-in metadata
   services under QEMU).
3. **The licence of upstream pull request #64's code** (question 6 above).

## Sources

1. GitHub, billing for GitHub Packages: https://docs.github.com/en/billing/concepts/product-billing/github-packages
2. Amazon ECR pricing: https://aws.amazon.com/ecr/pricing/ and ECR Public service quotas: https://docs.aws.amazon.com/AmazonECR/latest/public/public-service-quotas.html
3. AWS Lambda, container images: https://docs.aws.amazon.com/lambda/latest/dg/images-create.html
4. GitHub, about releases: https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases
5. Cloud Run, deploying container images: https://docs.cloud.google.com/run/docs/deploying
6. Amazon EC2, public AMIs and block public access: https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/sharingamis-intro.html and https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/block-public-access-to-amis.html
7. Azure Compute Gallery and community galleries: https://learn.microsoft.com/azure/virtual-machines/azure-compute-gallery and https://learn.microsoft.com/azure/virtual-machines/share-gallery-community
8. Compute Engine, access to custom images: https://docs.cloud.google.com/compute/docs/images/managing-access-custom-images and https://docs.cloud.google.com/compute/docs/instances/create-vm-from-shared-image
