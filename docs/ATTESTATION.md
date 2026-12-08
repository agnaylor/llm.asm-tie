# Attestation: proof of which engine and model a server runs

A TIE server started with `TIE_ATTEST=1` on a confidential VM can prove to a
client, with evidence rooted in the CPU vendor's signature chain, which
engine binary, server binary, build manifest and model file it runs. With
`TIE_RECEIPTS=1` every answer carries a receipt that ties the request and
the answer to that evidence. `scripts/tie verify --attest URL` checks both.

Not in the default images: the server links the TPM code only when built
with `-tags attest` ([Building](#building-an-image-that-attests)). The
published images, and anything built without `--attest`, have none; there
`TIE_ATTEST=1` or `TIE_RECEIPTS=1` stops the server at start ("this image
was built without attestation; build with tie build --attest") and
`GET /v1/attestation` answers 404. Off at run time too until asked for;
exact mode, the API and every other behaviour are unchanged when it is off.
Built and run for the container (`server/`) on Azure confidential VMs with
AMD SEV-SNP; the bare-metal image does not attest yet
([below](#the-bare-metal-image)).

[What it proves](#what-it-proves) · [Building](#building-an-image-that-attests) · [Running it](#running-it) ·
[Verifying](#verifying) · [The evidence](#the-evidence) ·
[Receipts](#receipts) · [Libraries](#libraries-and-what-each-does) ·
[Clouds](#clouds) · [Limits](#limits-and-unknowns) ·
[Bare metal](#the-bare-metal-image) · [Tested](#tested)

## What it proves

```
AMD root key (ARK) ─► ASK ─► VCEK (this chip, this firmware TCB)
                              │ signs
                              ▼
SEV-SNP report  (launch measurement of Azure's paravisor, VMPL0, debug off,
                 REPORT_DATA = SHA-256(runtime data))
                              │ covers
                              ▼
runtime data    (JSON from the paravisor: the vTPM's attestation key HCLAkPub,
                 VM configuration, user data = SHA-256(nonce))
                              │ names
                              ▼
vTPM attestation key ─ signs ─► TPM quote over SHA-256(nonce):
                              │   PCRs 0-7 (boot chain) and PCR 15
                              │
                              ├─ PCR 15 = base ⊕ engine ⊕ server ⊕ manifest ⊕ model
                              │          (each ⊕ is a TPM extend: SHA-256(PCR || sha256 of the file))
                              │
                              └─ certifies ─► receipt key (made in the vTPM, usable only
                                              while PCR 15 holds that value)
                                                   │ signs
                                                   ▼
                                       receipt: model sha256, PCR value, key name,
                                       SHA-256(request bytes), SHA-256(answer text), ...
```

A verifier that accepts the chain knows: the report came from a genuine AMD
SEV-SNP chip running Azure's paravisor (if the launch measurement is
pinned); the quote came from that VM's vTPM, now (the nonce); the server
extended the vTPM's PCR 15 with exactly these four digests and nothing has
extended it since; the measured model is the one the build manifest names;
and each receipt was signed by a key that exists only in that vTPM and only
works while PCR 15 holds those measurements. A different model file fails
the check, even when it answers the same (see [Tested](#tested)).

What it rests on, besides AMD and Azure's paravisor: **the guest OS**. In
the container path the server measures the files itself, so the guarantee
is as good as the Linux image, its kernel and whoever can log in: root on
the VM can run another server that extends PCR 15 with the right digests
and uses the same vTPM. PCRs 0-7 in the quote record the boot chain
(firmware, boot loaders, secure boot state), so a
verifier can pin a known OS image with `--pcr N=HEX`, but a stock
distribution image with SSH access is not a sealed one. The bare-metal
image, where nothing else runs, removes this layer
([below](#the-bare-metal-image)).

## Building an image that attests

```bash
scripts/tie build FILE.gguf --name NAME ... --attest          # a model of your own
scripts/tie build --row ROW --form server --attest            # a row of models.tsv
make image-server ATTEST=1 ...                                # the Dockerfile directly
make build/server/server-attest-linux-amd64                   # the server binary alone
```

`--attest` sets the Dockerfile's build argument `ATTEST=1`, which builds the
front end with `go build -tags attest` (still static, `CGO_ENABLED=0`). The
server image's build manifest records it (`"attest": true` in
`/licenses/BUILD.JSON`, measured into the PCR with the rest) and so does the
label `io.github.jpr5.tie.build.attest`. Without the tag (`attest_off.go`)
the binary is standard library only: no go-tpm, no `server/internal/attest`.

We publish no attesting images: an attested deployment should pin the
digests of an image its owner built (`--manifest`), and the default image
stays free of code it does not use. `-attest` variants of the published
server images are a possible later addition if there is demand.

## Running it

On an Azure confidential VM (DCasv5/DCadsv5, DCasv6/ECasv6; Linux with a
vTPM, e.g. `Canonical:ubuntu-24_04-lts:cvm:latest`, security type
`ConfidentialVM`, vTPM on):

```bash
docker run -d -p 8080:8080 --read-only \
  --device /dev/tpmrm0 --group-add "$(getent group tss | cut -d: -f3)" \
  -e TIE_ATTEST=1 -e TIE_RECEIPTS=1 -e TIE_EXACT=1 -e API_KEY_FILE=/run/secrets/token ... \
  IMAGE       # built with --attest
```

At start, before the engine reads the model, the server hashes
`ENGINE_PATH`, its own binary, `BUILD_MANIFEST` (absent is recorded as
absent) and `MODEL_PATH` (and `DRAFT_MODEL_PATH`, `KEV_HEAD` when set),
extends `ATTEST_PCR` (default 15) with each, reads the PCR back and checks
it equals the replay, creates the receipt key, and logs every digest. Any
failure stops the server: a server asked to attest does not run
unattested. Hashing costs about one second per GB of model at start.

| setting | env | default | |
|---|---|---|---|
| `-attest` | `TIE_ATTEST` | off | measure and serve `GET /v1/attestation` |
| `-receipts` | `TIE_RECEIPTS` | off | sign every chat answer (needs `-attest`) |
| `-attest-tpm` | `ATTEST_TPM` | `/dev/tpmrm0` | the TPM (through the kernel's resource manager) |
| `-attest-pcr` | `ATTEST_PCR` | 15 | 8..15: PCRs software cannot reset |

`GET /v1/attestation?nonce=HEX` (16 to 64 bytes, behind the bearer token
like every `/v1/` route) answers with [the evidence](#the-evidence). Each
call runs a dozen vTPM commands, serialised with receipt signing.

## Verifying

```bash
make tie-attest                       # or TIE_ATTEST_BIN=..., or go on PATH
scripts/tie verify --attest http://HOST:8080 --token "$TOKEN" \
    --manifest BUILD.JSON --receipt \
    --snp-measurement 6587d41e46995d71808f7d92d859e0ed093bea3c55a342c866a20cd1a213ae4e20241bdbc44d5255222da65cce1c7f48
```

`tie verify --attest` runs `tie-attest verify` (`server/cmd/tie-attest`):
a fresh 32-byte nonce, `GET /v1/attestation`, then every check below, one
line each, exit status 0 only if none failed. `--receipt` also sends the
reference chat message ("Say hello.", greedy) and checks its receipt;
`--save DIR` keeps the evidence, nonce, request and answer, which
`tie-attest offline --evidence FILE --nonce HEX [--receipt ANSWER.json
--request REQ.json]` checks again later, offline.

| check | how |
|---|---|
| the SNP report is AMD's | go-sev-guest: VCEK signature (ECDSA P-384) over the report, VCEK ← ASK ← ARK against AMD's root certificates embedded in go-sev-guest, TCB fields of the certificate against the report; the VCEK and chain come with the evidence (served by the Azure host), or from AMD's KDS with `--fetch-certs` |
| guest policy | debug off; report from VMPL0 (the paravisor) |
| launch measurement | equals one given with `--snp-measurement`; otherwise a warning (it identifies Azure's paravisor build, which Microsoft does not publish; the value above is the one observed on DC2as_v5 in westus, December 2026) |
| runtime data | SHA-256 equals the first 32 bytes of REPORT_DATA; its `HCLAkPub` (RSA) is the key that signed the quote; its `user-data` is SHA-256(nonce), so the report was made for this request |
| the quote | TPM_GENERATED, type quote, extraData = SHA-256(nonce), RSASSA-SHA256 signature by the attestation key (crypto/rsa), the PCR values given hash to the quoted digest |
| the measurements | the events, replayed from the recorded base value, give the quoted PCR 15 (so they were the last extends); names in the fixed order |
| the receipt key | certified by the attestation key over SHA-256(nonce); its name is the certified name; attributes: fixedTPM, fixedParent, sensitiveDataOrigin, sign, not restricted, userWithAuth clear; authPolicy = TPM2_PolicyPCR(PCR 15 = the quoted value), computed with go-tpm's policy calculator |
| what runs | the measured manifest is byte for byte the one given (`--manifest`; default the served one, which checks only consistency); the measured model sha256 is the manifest's; the measured engine is the one the manifest's reference answer was recorded with (when the platform matches); `--engine-sha256`, `--server-sha256`, `--pcr N=HEX` pin more |
| a receipt | ECDSA P-256 signature by the certified receipt key (crypto/ecdsa); it names the attested key, PCR value and model; it covers the bytes of the request sent and the text of the answer received |

Informational lines: the Azure AK certificate's issuer (Azure's vTPM CA;
the chain to Microsoft's root is not checked), the VM configuration the
paravisor reports (`console-enabled`, `secure-boot`, ...), every measured
digest.

## The evidence

`GET /v1/attestation` returns JSON (`tie.attestation/v1`); byte fields are
base64, digests hex:

| field | |
|---|---|
| `nonce`, `arch`, `mode` | the nonce as given; `runtime.GOARCH`; the engine's prompt mode |
| `pcr`, `pcr_base`, `events` | the measurement PCR, its value before the server's first extend (on Ubuntu, systemd has already measured the machine id into PCR 15; a restarted container finds its previous run's value), and `{name, path, sha256, absent}` per file |
| `pcrs` | the quoted SHA-256 PCR values (0-7 and the measurement PCR) |
| `quote` | `attest` (TPMS_ATTEST) and `signature` (TPMT_SIGNATURE), TPM wire format |
| `ak` | the attestation key's TPMT_PUBLIC, its handle (`0x81000003`), Azure's certificate for it (NV `0x01C101D0`) |
| `receipt_key` | its TPMT_PUBLIC and the attestation key's TPM2_Certify of it |
| `platform` | `azure-sev-snp`: the HCL report (NV `0x01400001`), the VCEK and ASK/ARK (PEM, from the Azure host's `THIM` endpoint at start), the user data written to NV `0x01400002` before the read |
| `build` | the build manifest's bytes as measured |

## Receipts

With `TIE_RECEIPTS=1`, a chat answer has `tie_receipt: {body, signature}`
(streamed: one `chat.completion.chunk` with empty `choices` and
`tie_receipt`, just before `[DONE]`). `body` is the exact JSON that was
signed (`tie.receipt/v1`): answer id, created, model name, model sha256,
PCR and its value, receipt key name, SHA-256 of the request body as
received, SHA-256 of the answer text as sent, finish reason, token counts,
prompt mode. `signature` is the vTPM's TPMT_SIGNATURE (ECDSA P-256 over
SHA-256(body)). The vTPM signs only inside a TPM2_PolicyPCR session that
matches the measured PCR value: if anything extends the PCR after start,
signing fails and the answer is an error (500, or an error event in a
stream), never an unsigned answer. A receipt verifies against the evidence
of the same server run (the key is made at each start).

Receipts state the mode. Exact mode (`TIE_EXACT=1`) answers are
reproducible byte for byte on any machine; a receipt from a fast mode is
still signed but not replayable across CPUs. Replay (`tie verify --replay`)
is not built yet.

## Libraries and what each does

No cryptography is implemented in TIE. Keys stay in the vTPM, which makes
every signature; the server only marshals TPM commands. The verifier uses:

| library | used for |
|---|---|
| Go standard library | SHA-256 (measurements, nonce, replay), crypto/rsa (quote and certify signatures, PKCS#1 v1.5), crypto/ecdsa (receipt signatures), crypto/x509 and encoding/asn1 (certificates), crypto/rand (nonce) |
| [go-tpm](https://github.com/google/go-tpm) `tpm2` (Google, Apache-2.0) | TPM 2.0 command and structure marshalling on the server (`/dev/tpmrm0`) and parsing in the verifier; TPM Names; the PolicyPCR digest |
| [go-sev-guest](https://github.com/google/go-sev-guest) `abi`, `verify` (Google, Apache-2.0) | parsing the SNP report, checking its signature and the VCEK/ASK/ARK chain against AMD's embedded roots (verifier only; not linked into the server) |
| [go-tpm-tools](https://github.com/google/go-tpm-tools) `simulator` (tests only) | the TCG reference TPM (Microsoft's ms-tpm-20-ref, C, cgo) for `make test-attest` |

Only a server built with `-tags attest` links go-tpm (and still builds
static, `CGO_ENABLED=0`); the default server links no module outside the
standard library. The verifier is its own binary.

## Clouds

Confidential VMs are x86-64 only on all three clouds.

| cloud | hardware | vTPM inside the trust boundary | status |
|---|---|---|---|
| Azure | SEV-SNP: DCasv5/ECasv5, DCadsv5, DCasv6/ECasv6 | yes: the paravisor at VMPL0 hosts it and the SNP report names its attestation key | **built and run** (DC2as_v5, westus) |
| Azure | TDX: DCesv6/ECesv6 | yes (paravisor in the L1 VM) | not built: the HCL report holds a TD report, which needs Azure's quote service to become verifiable; **Unknown** route |
| AWS | SEV-SNP: c6a, m6a, r6a, us-east-2 and eu-west-1; reports signed by a VLEK (AMD issues it to AWS) | no evidence it is: NitroTPM is provided by the Nitro hypervisor, outside SNP's boundary (**Unknown**: AWS does not say) | not built; see below |
| Google | SEV-SNP: N2D; TDX: C3 (GA), C4 (preview) | no: a Google-managed software vTPM; Google's docs place it outside the TCB for TDX | not built; see below |

On AWS and Google the vTPM path does not hold: the measurements would have
to go into the SNP report's REPORT_DATA (or the TDX quote's) directly,
through the guest kernel's `configfs-tsm` interface, which any root process
can call; and a receipt key would have to live in guest memory (a software
key in Go's crypto/ecdsa), not in a TPM. Both are a decision for later; the
launch measurement there covers only the cloud's firmware (Google signs its
values; AWS publishes its OVMF build).

## Limits and unknowns

- **Guest OS in the trust base** (container path), as above. Pin PCRs 0-7
  to a known image and keep shell access off for anything stronger.
- **Launch measurement**: Microsoft does not publish the paravisor's
  measurements; pin observed values, and expect them to change when Azure
  updates the paravisor. Microsoft Azure Attestation (MAA) appraises them
  on Microsoft's side; using its token instead is not built.
- **`console-enabled: true`** on Azure CVMs: the serial console reaches the
  guest OS, another path for whoever manages the VM.
- **PCR 15 is shared with systemd** on recent distributions (machine id at
  boot, file systems at mount): fine before the server starts, but anything
  that extends it later breaks verification and receipts until a restart.
  `ATTEST_PCR` picks another of 8..15.
- **Model file between hash and load**: the server hashes the file, then
  the engine opens it; mount it read-only (the image is read-only already).
- **Receipts are per run**: a restart makes a new key; old receipts verify
  only against evidence saved from their run.
- **AK certificate chain** (Azure's vTPM CA to Microsoft's root): reported,
  not checked.
- **TPM object slots**: Azure's vTPM has three; the server keeps one (the
  receipt key) loaded.

## The bare metal image

Not built; feasible, a project of several weeks. What the Azure CVM gives
an image with no OS (from the run above and the Linux kernel's Hyper-V
documentation):

- Azure CVMs run the guest at VMPL2 under the paravisor in vTOM mode, with
  #VC exceptions routed to the paravisor: CPUID, MSRs, port I/O and MMIO
  from an unenlightened guest are handled for it, and guest memory below
  vTOM is already validated. This removes most of the SEV-SNP work listed
  in the Notion spec (#VC handler, PVALIDATE).
- The vTPM is a TPM 2.0 CRB device at the standard MMIO address
  (ACPI `TPM2` table, start method 7, `MSFT1001`), emulated by the
  paravisor. A polled CRB driver (locality, command buffer, start bit) plus
  marshalling of a dozen TPM commands (PCR_Extend, NV_Read, NV_Write,
  NV_DefineSpace, Quote, Certify, CreatePrimary, Create, Load,
  StartAuthSession, PolicyPCR, Sign) needs no cryptography: password
  sessions with empty auth and an unsalted policy session.
- Measuring without a hash in the image: before ExitBootServices the
  firmware's EFI_TCG2_PROTOCOL `HashLogExtendEvent` hashes a buffer and
  extends a PCR (with a TCG event log entry); the firmware already measures
  the EFI binary into PCR 4. The model would be measured in chunks as it
  streams in (the verifier recomputes the same chunk chain from the file).
- Networking: SR-IOV is not offered to isolated VMs, so netvsc on VMBus
  (built, phase 8) is the card, but its ring buffers and GPADLs must be
  host-visible: allocated above vTOM and announced with Hyper-V's
  host-visibility hypercall. **Unknown**: how hypercalls and the SynIC
  behave for an unenlightened guest under the paravisor.
- **Unknown**: starting the other cores (INIT-SIPI through the paravisor,
  or Hyper-V's start-VP hypercall); uploading a custom image as a
  CVM-capable gallery image and whether secure boot can stay off.
- The endpoint and receipts then match the container's evidence format,
  with the EFI binary's PCR 4 digest in place of the engine and server
  events, so `tie verify --attest` serves both.

Order if it goes ahead: boot the existing x86 image on a DCasv5 with
attestation off (cores, netvsc host visibility), then the CRB driver and
TCG2 measurements, then the endpoint.

## Tested

- `make test-attest` (CI job `attest`): measurement, quote, receipt key and
  receipts against the TCG reference TPM: the round trip; a different model
  than the manifest's; a nonce not ours; no platform report; a forged event
  or PCR value; the PCR extended after start (evidence fails, the receipt
  key refuses to sign); a restart on the same TPM; an absent manifest; the
  Azure user-data index defined on first use; the HTTP path, plain and
  streamed receipts (the server with `-tags tpmsim,attest`). The verifier against evidence recorded on Azure
  (`server/internal/attest/verify/testdata`): it verifies, and a flipped
  byte in the SNP report, changed runtime data, another nonce, another
  launch measurement, another manifest and a missing VCEK each fail.
- Azure, Standard_DC2as_v5 (2 vCPU, AMD EPYC 9V74, SEV-SNP), westus,
  Ubuntu 24.04 CVM image, the published `server-qwen3-0.6b` image (0.6.1)
  with the attestation server binary: `tie verify --attest --receipt` from
  a Mac passed every check, with the launch measurement pinned; the
  receipted answer was the manifest's exact-mode reference ("Hello! How
  can I assist you today?"). A streamed answer's receipt verified offline;
  with one changed word of answer text it failed. A container restart
  verified (non-zero base); the first run's receipt failed against the
  second run's evidence. The same image with one bit flipped in the model
  file (400 MB in) gave the same reference answer and failed exactly one
  check: the measured model is not the manifest's. The tampered evidence
  with the genuine digest written in failed the replay. With attestation
  off: `/v1/attestation` 404, answers without `tie_receipt`.
- The default build (CI job `attest`): no go-tpm or `internal/attest`
  symbols (`go tool nm`), no module dependency (`go version -m`), static on
  amd64 and arm64; `TIE_ATTEST=1` and `TIE_RECEIPTS=1` refused at start,
  `/v1/attestation` 404. It is 0.6 MB smaller (linux/amd64 7.7 MB against
  8.4 MB stripped).
- Not tested: an image built with `scripts/tie build --attest` on a
  confidential VM (the Azure run above used the same server code built
  before the build tag existed); TDX; Azure DCasv6 and other sizes or regions (other
  launch measurements); `ATTEST_PCR` other than 15 on Azure; draft and Kev
  events on a real vTPM; `--fetch-certs` against AMD's KDS; the arm64
  server (no confidential VMs exist for it).
