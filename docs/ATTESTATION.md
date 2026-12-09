# Attestation: proof of which engine and model a server runs

A TIE server started with `TIE_ATTEST=1` on a confidential VM can prove to a
client, with evidence rooted in the CPU vendor's signature chain, which
engine binary, server binary, build manifest and model file it runs, and,
when it serves HTTPS, that the client's TLS connection ends in that server.
The measurements are made once per start; every request for evidence gets
a fresh quote or report over the client's nonce. `scripts/tie verify --attest URL`
checks it.

Not in the default images: the server links the TPM and SEV-SNP code only
when built with `-tags attest` ([Building](#building-an-image-that-attests)). The
published images, and anything built without `--attest`, have none; there
`TIE_ATTEST=1` stops the server at start ("this image
was built without attestation; build with tie build --attest") and
`GET /v1/attestation` answers 404. Off at run time too until asked for;
exact mode, the API and every other behaviour are unchanged when it is off.
Built for the container (`server/`) on AMD SEV-SNP confidential VMs and
run and verified on Azure, AWS and Google Cloud (on the last two the SNP
report itself carries the measurements; [Clouds](#clouds)). The x86 bare-metal
image attests on Azure confidential VMs ([below](#the-bare-metal-image)).

[What it proves](#what-it-proves) · [Building](#building-an-image-that-attests) · [Running it](#running-it) ·
[Verifying](#verifying) · [The evidence](#the-evidence) ·
[The TLS key](#the-tls-key) · [Libraries](#libraries-and-what-each-does) ·
[Clouds](#clouds) · [Limits](#limits-and-unknowns) ·
[Bare metal](#the-bare-metal-image) · [Tested](#tested) · [Future](#future)

## What it proves

The claim is the same on every cloud: AMD's signature chain covers, for
this request's nonce, the digests of the engine, server, manifest, model
and TLS key that the server measured at start. How the measurements reach
the signed report differs.

**Azure** (platform `azure-sev-snp`): the vTPM sits inside SNP's trust
boundary (Azure's paravisor at VMPL0 hosts it), so the measurements go into
a vTPM PCR and the SNP report vouches for the key that quotes it:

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
                              └─ PCR 15 = base ⊕ engine ⊕ server ⊕ manifest ⊕ model ⊕ tls
                                         (each ⊕ is a TPM extend: SHA-256(PCR || sha256 of the file);
                                          tls: SHA-256 of the TLS certificate's public key)
```

**AWS and Google Cloud** (platform `sev-snp`): their vTPMs (NitroTPM,
Google's vTPM) are provided by the hypervisor, outside SNP's boundary, so
a quote from them proves nothing about the hardware. The guest asks the
AMD secure processor for the report itself (`/dev/sev-guest`) and puts the
nonce and the measurements in it:

```
AMD root key (ARK) ─► ASK  ─► VCEK (this chip; Google Cloud)
                  └─► ASVK ─► VLEK (AMD's key for the cloud; AWS)
                              │ signs
                              ▼
SEV-SNP report  (launch measurement of the cloud's guest firmware, VMPL0,
                 debug off,
                 REPORT_DATA = SHA-256(nonce) || M)
                              │
                              └─ M = 0 ⊕ engine ⊕ server ⊕ manifest ⊕ model ⊕ tls
                                     (the same chain of SHA-256 extends as PCR 15
                                      on Azure, started from 32 zero bytes)
```

A verifier that accepts the chain knows: the report came from a genuine AMD
SEV-SNP chip running Azure's paravisor, or the cloud's guest firmware on
AWS and Google Cloud (if the launch measurement is pinned); the quote came from that VM's vTPM, now (the nonce); the server
extended the vTPM's PCR 15 with exactly these digests and nothing has
extended it since (on AWS and Google Cloud: the server asked for this
report over exactly these digests); the measured model is the one the build manifest names;
and, over HTTPS, the key of the certificate its connection was made with is
the one the server measured, so the answers on that connection come from
the attested server and not from something in between. A different model
file fails the check, even when it answers the same (see [Tested](#tested)).

What it rests on, besides AMD and Azure's paravisor or the cloud's
firmware: **the guest OS**. In
the container path the server measures the files itself, so the guarantee
is as good as the Linux image, its kernel and whoever can log in: root on
the VM can run another server that extends PCR 15 with the right digests
and uses the same vTPM (on AWS and Google Cloud, that asks the secure
processor for a report with the right REPORT_DATA: the same exposure). PCRs 0-7 in the Azure quote record the boot chain
(firmware, boot loaders, secure boot state), so a
verifier can pin a known OS image with `--pcr N=HEX`, but a stock
distribution image with SSH access is not a sealed one. On AWS and Google
Cloud the launch measurement covers the firmware only; nothing in the
evidence records the kernel or OS image. The bare-metal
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
the binary is standard library only: no go-tpm, no go-sev-guest, no
`server/internal/attest`.

We publish no attesting images: an attested deployment should pin the
digests of an image its owner built (`--manifest`), and the default image
stays free of code it does not use. `-attest` variants of the published
server images are a possible later addition if there is demand.

## Running it

On an Azure confidential VM (DCasv5/DCadsv5, DCasv6/ECasv6; Linux with a
vTPM, e.g. `Canonical:ubuntu-24_04-lts:cvm:latest`, security type
`ConfidentialVM`, vTPM on):

```bash
docker run -d -p 8443:8443 --read-only -v /etc/tie:/etc/tie:ro \
  --device /dev/tpmrm0 --group-add "$(getent group tss | cut -d: -f3)" \
  -e TIE_ATTEST=1 -e TIE_EXACT=1 -e LISTEN=:8443 \
  -e TLS_CERT=/etc/tie/tls.crt -e TLS_KEY=/etc/tie/tls.key -e API_KEY_FILE=/etc/tie/token ... \
  IMAGE       # built with --attest
```

On AWS (SEV-SNP: m6a, c6a, r6a launched with `--cpu-options
AmdSevSnp=enabled`, in the regions AWS offers it) and Google Cloud (an N2D
Confidential VM, `--confidential-compute-type=SEV_SNP`), with Ubuntu 24.04
or another kernel with the `sev-guest` driver: the same, with the guest
device in place of the TPM. `/dev/sev-guest` is root's only; give the
server's user a group for it first:

```bash
sudo groupadd -f sevguest && sudo chgrp sevguest /dev/sev-guest && sudo chmod 0660 /dev/sev-guest
docker run -d -p 8443:8443 --read-only -v /etc/tie:/etc/tie:ro \
  --device /dev/sev-guest --group-add "$(getent group sevguest | cut -d: -f3)" \
  -e TIE_ATTEST=1 -e TIE_EXACT=1 -e LISTEN=:8443 \
  -e TLS_CERT=/etc/tie/tls.crt -e TLS_KEY=/etc/tie/tls.key -e API_KEY_FILE=/etc/tie/token ... \
  IMAGE       # built with --attest
```

The server picks the platform itself (`ATTEST_PLATFORM=auto`): `sev-snp`
when an SEV-SNP guest device answers (configfs-tsm or `/dev/sev-guest`),
otherwise the TPM. On Google Cloud the host returns no certificates with
the report, so the server fetches the chip's VCEK and its ASK/ARK from
AMD's KDS once at start (outbound HTTPS to `kdsintf.amd.com`; a VM without
an external IP needs Cloud NAT); without it the evidence has no VCEK and
the verifier needs `--fetch-certs`. On AWS the host returns the VLEK, and
only the VLEK, with every report; the verifier supplies the ASVK and ARK.

At start, before the engine reads the model, the server hashes
`ENGINE_PATH`, its own binary, `BUILD_MANIFEST` (absent is recorded as
absent) and `MODEL_PATH` (and `DRAFT_MODEL_PATH`, `KEV_HEAD` when set),
takes the SHA-256 of its TLS certificate's public key when `TLS_CERT` is
set ([The TLS key](#the-tls-key)), and logs every digest. On Azure it
extends `ATTEST_PCR` (default 15) with each, reads the PCR back and checks
it equals the replay; on `sev-snp` it keeps the replayed value for the
reports and asks for one report to check the device works. Any
failure stops the server: a server asked to attest does not run
unattested. Hashing costs about one second per GB of model at start.

| setting | env | default | |
|---|---|---|---|
| `-attest` | `TIE_ATTEST` | off | measure and serve `GET /v1/attestation` |
| `-attest-platform` | `ATTEST_PLATFORM` | `auto` | `azure` (the vTPM), `sev-snp` (`/dev/sev-guest`: AWS, Google Cloud), `auto`: `sev-snp` if a guest device answers, else `azure` |
| `-attest-tpm` | `ATTEST_TPM` | `/dev/tpmrm0` | the TPM (through the kernel's resource manager; Azure) |
| `-attest-pcr` | `ATTEST_PCR` | 15 | 8..15: PCRs software cannot reset (Azure) |

`TIE_RECEIPTS=1`, from builds before receipts were removed, stops the
server at start ([Future](#future)).

`GET /v1/attestation?nonce=HEX` (16 to 64 bytes, behind the bearer token
like every `/v1/` route) answers with [the evidence](#the-evidence). Each
call runs a dozen vTPM commands on Azure, one SNP report request on
`sev-snp`, one call at a time.

## Verifying

```bash
make tie-attest                       # or TIE_ATTEST_BIN=..., or go on PATH
scripts/tie verify --attest https://HOST:8443 --token "$TOKEN" \
    --manifest BUILD.JSON [--insecure-tls] \
    --snp-measurement 6587d41e46995d71808f7d92d859e0ed093bea3c55a342c866a20cd1a213ae4e20241bdbc44d5255222da65cce1c7f48
```

`tie verify --attest` runs `tie-attest verify` (`server/cmd/tie-attest`):
a fresh 32-byte nonce, `GET /v1/attestation`, then every check below, one
line each, exit status 0 only if none failed. Over https it also holds
the measured TLS key to the key of the connection the evidence came over;
`--insecure-tls` accepts a certificate no CA signed (self-signed, in a
VPC), whose key the attestation then vouches for (the token is sent before
that check). `--save DIR` keeps the evidence, the nonce and the
connection's TLS key, which `tie-attest offline --evidence FILE --nonce HEX
[--tls-key HEX]` checks again later, offline.

| check | how |
|---|---|
| the SNP report is AMD's | go-sev-guest: VCEK or VLEK signature (ECDSA P-384) over the report, VCEK ← ASK ← ARK or VLEK ← ASVK ← ARK against AMD's certificates embedded in go-sev-guest (the ASK and ARK served with the evidence are not trusted), TCB fields of the certificate against the report; the VCEK or VLEK comes with the evidence (Azure: from the host's THIM endpoint; AWS: from the host with each report; Google Cloud: fetched from AMD's KDS by the server at start), or from AMD's KDS with `--fetch-certs` (a VCEK only) |
| guest policy | debug off; report from VMPL0 (Azure: the paravisor; AWS, Google Cloud: the guest kernel) |
| launch measurement | equals one given with `--snp-measurement`; otherwise a warning (Azure: Azure's paravisor build, which Microsoft does not publish; the value above is the one observed on DC2as_v5 in westus, December 2026. AWS and Google Cloud: the cloud's guest firmware, and on AWS the vCPU count. Observed December 2026: AWS c6a.large, us-east-2, `7a89ccea…b1dc766`; Google n2d-standard-2, us-central1-a, `f6790085…eec4ea28`; the full values are in `server/internal/attest/verify/cloud_test.go`) |
| runtime data (Azure) | SHA-256 equals the first 32 bytes of REPORT_DATA; its `HCLAkPub` (RSA) is the key that signed the quote; its `user-data` is SHA-256(nonce), so the report was made for this request |
| the quote (Azure) | TPM_GENERATED, type quote, extraData = SHA-256(nonce), RSASSA-SHA256 signature by the attestation key (crypto/rsa), the PCR values given hash to the quoted digest |
| REPORT_DATA (`sev-snp`) | the first 32 bytes are SHA-256(nonce), so the report was made for this request; the last 32 are the events replayed from zero |
| the measurements | the events, replayed from the recorded base value (Azure) or from zero (`sev-snp`, where a base other than zero fails), give the quoted PCR 15 or REPORT_DATA's measurement value; names in the fixed order |
| the TLS key | over https: the `tls` event equals SHA-256 of the SubjectPublicKeyInfo of the certificate this connection was made with (every connection of the run must present the same key); over plain HTTP, a warning that nothing ties the connection to the server |
| what runs | the measured manifest is byte for byte the one given (`--manifest`; default the served one, which checks only consistency); the measured model sha256 is the manifest's; the measured engine is the one the manifest's reference answer was recorded with (when the platform matches); `--engine-sha256`, `--server-sha256`, `--pcr N=HEX` pin more |

Informational lines: the Azure AK certificate's issuer (Azure's vTPM CA;
the chain to Microsoft's root is not checked), the VM configuration the
paravisor reports (`console-enabled`, `secure-boot`, ...), on `sev-snp`
the product line, report version, reported TCB and policy, every measured
digest. `--pcr` on `sev-snp` evidence fails: there is no quote to pin.

## The evidence

`GET /v1/attestation` returns JSON (`tie.attestation/v1`); byte fields are
base64, digests hex:

| field | |
|---|---|
| `nonce`, `arch`, `mode` | the nonce as given; `runtime.GOARCH`; the engine's prompt mode |
| `pcr`, `pcr_base`, `events` | the measurement PCR (Azure; absent on `sev-snp`), its value before the server's first extend (on Ubuntu, systemd has already measured the machine id into PCR 15; a restarted container finds its previous run's value; zeros on `sev-snp`), and `{name, path, sha256, absent}` per measurement: `engine`, `server`, `manifest`, `model`, then `draft`, `kev`, `tls` where they apply |
| `pcrs` | the quoted SHA-256 PCR values (0-7 and the measurement PCR; Azure only) |
| `quote` | `attest` (TPMS_ATTEST) and `signature` (TPMT_SIGNATURE), TPM wire format (Azure only) |
| `ak` | the attestation key's TPMT_PUBLIC, its handle (`0x81000003`), Azure's certificate for it (NV `0x01C101D0`) (Azure only) |
| `platform` | `azure-sev-snp`: the HCL report (NV `0x01400001`), the VCEK and ASK/ARK (PEM, from the Azure host's `THIM` endpoint at start), the user data written to NV `0x01400002` before the read. `sev-snp`: the SNP report (`report`, 1184 bytes), the VCEK or VLEK (`vcek`, `vlek`, PEM) and the ASK or ASVK and ARK (`chain`) as the host returned them or AMD's KDS gave them at start |
| `build` | the build manifest's bytes as measured |

## The TLS key

With `TLS_CERT` and `TLS_KEY` set, the server measures one more event,
`tls`: SHA-256 of its certificate's SubjectPublicKeyInfo (the public key,
not the certificate, so a renewal for the same key keeps the digest; its
`path` is `TLS_CERT`). The quote then covers the key, and a client that
compares it with the key its own TLS connection was made with knows the
connection ends in the attested server: anything that terminates TLS in
between presents another key and fails the check. That is what ties the
answers on the connection to the evidence; there is no per-answer
signature ([Future](#future)).

The key is fixed for the run: a certificate reloaded from disk
(`TLS_RELOAD`) is taken only if it is for the same key; a new key is
refused, logged, and needs a restart (which measures again). Behind a load
balancer that terminates TLS the check fails, as it should: attest the
server directly, or let the load balancer pass TLS through.

## Libraries and what each does

No cryptography is implemented in TIE. The attestation key stays in the
vTPM and the report key in AMD's secure processor, which make every
signature; the server only marshals TPM commands or asks the kernel's
`sev-guest` driver for a report.
The verifier uses:

| library | used for |
|---|---|
| Go standard library | SHA-256 (measurements, nonce, replay, the TLS key), crypto/rsa (quote signatures, PKCS#1 v1.5), crypto/x509 and encoding/asn1 (certificates), crypto/tls (the connection's key), crypto/rand (nonce) |
| [go-tpm](https://github.com/google/go-tpm) `tpm2` (Google, Apache-2.0) | TPM 2.0 command and structure marshalling on the server (`/dev/tpmrm0`) and parsing in the verifier |
| [go-sev-guest](https://github.com/google/go-sev-guest) `abi`, `verify` (Google, Apache-2.0) | parsing the SNP report, checking its signature and the VCEK/VLEK chain against AMD's roots embedded in it (verifier); on the server, `client` asks for reports (`/dev/sev-guest` or configfs-tsm, with go-configfs-tsm) and `verify` fetches a missing VCEK from AMD's KDS |
| [go-tpm-tools](https://github.com/google/go-tpm-tools) `simulator` (tests only) | the TCG reference TPM (Microsoft's ms-tpm-20-ref, C, cgo) for `make test-attest` |
| go-sev-guest `testing` (tests only) | a test-only AMD signer (ARK, ASK, ASVK, VCEK, VLEK) that signs SNP reports for any REPORT_DATA |

Only a server built with `-tags attest` links go-tpm and go-sev-guest (with
go-configfs-tsm, google/logger, google/uuid, multierr, protobuf, x/crypto
and x/sys; still static, `CGO_ENABLED=0`); the default server links no
module outside the standard library. The verifier is its own binary.

## Clouds

Confidential VMs are x86-64 only on all three clouds.

| cloud | hardware | vTPM inside the trust boundary | evidence | status |
|---|---|---|---|---|
| Azure | SEV-SNP: DCasv5/ECasv5, DCadsv5, DCasv6/ECasv6 | yes: the paravisor at VMPL0 hosts it and the SNP report names its attestation key | `azure-sev-snp`: vTPM quote + HCL report | **built and run** (DC2as_v5, westus) |
| AWS | SEV-SNP: m6a, c6a, r6a with `AmdSevSnp=enabled` (us-east-2, eu-west-1); reports signed by a VLEK | no: NitroTPM is the Nitro hypervisor's | `sev-snp`: SNP report with the measurements in REPORT_DATA | **built and run** (c6a.large, us-east-2) |
| Google | SEV-SNP: N2D Confidential VM | no: a Google-managed software vTPM | `sev-snp`, as AWS, VCEK from AMD's KDS | **built and run** (n2d-standard-2, us-central1-a) |
| Azure | TDX: DCesv6/ECesv6 | yes (paravisor in the L1 VM) | | not built: the HCL report holds a TD report, which needs Azure's quote service to become verifiable |
| Google | TDX: C3, C4 | no | (a TDX quote with the measurements in REPORT_DATA; go-tdx-guest) | not built: SEV-SNP covers Google with the same code and verifier; TDX adds Intel's PCS collateral to the verifier |

Why the report and not the vTPM on AWS and Google: a quote from a vTPM the
hypervisor runs is signed by a key the cloud controls; Google's AK
certificate and AWS's NitroTPM attestation document root it in the
cloud's CA, not in the CPU vendor's. Putting the measurements in
REPORT_DATA keeps the claim the Azure path makes (AMD signs, for this
nonce, over these digests) with one report per request and no TPM at all.
The vTPMs still exist on those VMs; the server does not use them there.

Not chosen, for later: NitroTPM attestation documents (they need no
SEV-SNP, so they would cover Graviton, but their root is AWS's Nitro CA);
Google's launch endorsements (Google signs the expected launch
measurement of its firmware, which would replace pinning an observed one);
TDX on Google.

## Limits and unknowns

- **Guest OS in the trust base** (container path), as above. Pin PCRs 0-7
  to a known image and keep shell access off for anything stronger.
- **Launch measurement**: Microsoft does not publish the paravisor's
  measurements; pin observed values, and expect them to change when Azure
  updates the paravisor. On AWS it depends on AWS's OVMF build (published
  as source) and the vCPU count, so each instance size has its own; Google
  publishes signed endorsements of its firmware's values, not checked
  here. Pin observed values on both.
- **No boot chain on AWS and Google Cloud**: the `sev-snp` evidence has no
  PCRs; the kernel and OS image are not recorded anywhere a verifier can
  check.
- **`/dev/sev-guest` in the container**: whoever can use the device can
  ask for a report with any REPORT_DATA, as whoever can use the vTPM can
  extend and quote on Azure. Give it only to the server. Microsoft Azure Attestation (MAA) appraises them
  on Microsoft's side; using its token instead is not built.
- **`console-enabled: true`** on Azure CVMs: the serial console reaches the
  guest OS, another path for whoever manages the VM.
- **PCR 15 is shared with systemd** on recent distributions (machine id at
  boot, file systems at mount): fine before the server starts, but anything
  that extends it later breaks verification until a restart.
  `ATTEST_PCR` picks another of 8..15.
- **Model file between hash and load**: the server hashes the file, then
  the engine opens it; mount it read-only (the image is read-only already).
- **Per start, not per answer**: the evidence says what the server ran
  and that the connection ends in it, for as long as the connection is
  open; it is not a record a third party can check about one answer later
  ([Future](#future)).
- **AK certificate chain** (Azure's vTPM CA to Microsoft's root): reported,
  not checked.
- **TPM object slots**: Azure's vTPM has three; the server keeps none
  loaded (the attestation key is persistent).

## The bare metal image

The x86 confidential VM image (`make baremetal-image-x86-cvm`, Azure
DCasv5, AMD SEV-SNP with the paravisor) attests the same way as the
server, through the VM's vTPM, with no hashing or signing code of its own
(`x86/baremetal/platform/attest.asm`; default images do not contain it).

- **Measured at boot.** Before it leaves boot services, the image asks the
  firmware (`EFI_TCG2_PROTOCOL.HashLogExtendEvent`) to measure into PCR 15,
  in order: `LLM.CFG`, the build manifest `\LICENSES\BUILD.JSON`, and the
  model as loaded (the engine then runs on those bytes). Each is an
  `EV_IPL` event named `tie:config`, `tie:manifest`, `tie:model` whose
  SHA-256 is the file's, extended by the server's rule, so PCR 15 replays
  from zero. A missing file is measured as zero bytes and marked absent.
  The firmware itself measures the image (`BOOTX64.EFI`, its Authenticode
  digest) into PCR 4. The image keeps a copy of the TCG event log.
- **Cost.** About 7–8 s for a 643 MB model on DC2as_v5 (all three PCR banks
  are active; limiting the TPM to SHA-256 made no difference under OVMF).
  `LLM.CFG`, and with it the token it holds, is part of the measurement.
- **Evidence.** `GET /v1/attestation?nonce=HEX` (behind the token) answers
  the server's `tie.attestation/v1` with `"kind":"baremetal"`, events
  `config`, `manifest`, `model`, PCRs 0–7 and 15 quoted by the vTPM's
  attestation key, the HCL report refreshed with the nonce, the AK
  certificate, the manifest and the event log. The nonce is hashed by the
  vTPM (`TPM2_Hash`), giving the server's exact qualifying data and report
  data. The image does not fetch the VCEK; `tie-attest --fetch-certs` gets
  it from AMD.
- **Verifying.** `tie-attest verify --url URL --token T --fetch-certs
  --efi BOOTX64.EFI [--manifest BUILD.JSON] [--config LLM.CFG]`: the
  server's checks (AMD chain, HCL report bound to the AK, quote, nonce,
  manifest and model), plus the event log replayed to the quoted PCR 4 and
  PCR 15, PCR 15's events equal to the served measurements, and PCR 4's
  boot application equal to the Authenticode digest of the `BOOTX64.EFI`
  given (`--image-digest` takes the digest instead).
- **Not covered.** The token from the VM's user data (read after boot) and
  anything the host writes later are not measured; the launch measurement
  is the paravisor's, pinned with `--snp-measurement` as for the server.

## Tested

- `make test-attest` (CI job `attest`): measurement and quote against the
  TCG reference TPM: the round trip; a different model than the
  manifest's; a nonce not ours; no platform report; a forged event or PCR
  value; the PCR extended after start; a restart on the same TPM; an
  absent manifest; the Azure user-data index defined on first use; the
  `tls` event: verifies against its own key, fails against another key and
  when the server measured none. The HTTP path over TLS (the server with
  `-tags tpmsim,attest`): the evidence's `tls` event is the key the
  client's connection was made with, another key fails, answers carry no
  receipt. A reloaded certificate for the measured key is taken, one for
  another key refused. The verifier against evidence recorded on Azure
  (`server/internal/attest/verify/testdata`): it verifies, and a flipped
  byte in the SNP report, changed runtime data, another nonce, another
  launch measurement, another manifest, a missing VCEK and an expected TLS
  key the recording does not have each fail; the `tls` recordings below
  verify against their connection's key and fail against the
  terminator's. The VCEK in those recordings verifies against AMD's
  certificates embedded in go-sev-guest, not against the chain served
  with them.
- The `sev-snp` path (`go test -tags attest ./internal/...`), against
  go-sev-guest's test-only AMD signer (its own ARK, ASK, ASVK, VCEK and
  VLEK as roots), with `attest.OpenSNP` asking a fake guest for reports:
  the report asked for carries SHA-256(nonce) and the measurements; VCEK-
  and VLEK-signed evidence verifies, launch measurement pinned, TLS key
  matched, manifest given. Another nonce, a forged model digest, a flipped
  byte in the report, a non-zero base, another launch measurement and a
  pinned PCR each fail; another model fails exactly one check (the model)
  and a terminator's key exactly one (the TLS key); the same evidence
  against AMD's real roots fails the chain (the served chain is not
  trusted); a VLEK report without its certificate fails; a VCEK missing
  from the host's table is filled by the fetch at start.
- AWS, c6a.large (2 vCPU, AMD EPYC Milan, `AmdSevSnp=enabled`), us-east-2,
  and Google Cloud, n2d-standard-2 SEV_SNP Confidential VM (Milan),
  us-central1-a, both Ubuntu 24.04 (kernel 7.0), December 8, 2026: on each,
  an image built on the VM from this tree with `scripts/tie build --row
  qwen3-0.6b-q8_0 --form server --attest` (linux/amd64; the engine and
  server binaries came out byte for byte the same on both), run as above
  with `TIE_ATTEST=1`, `TIE_EXACT=1`, a self-signed `TLS_CERT` and the
  container's non-root user given `/dev/sev-guest` through a group. The
  server picked `sev-snp` by itself. `tie-attest verify --insecure-tls`
  from a Mac over https (Google: through an IAP TCP tunnel, the VM having
  no external IP; TLS end to end) passed every check, launch measurement
  pinned and manifest given: AWS's report signed by its VLEK, Google's by
  the chip's VCEK as fetched from AMD's KDS by the server at start, both
  chained to AMD's embedded roots; events `engine, server, manifest,
  model, tls`, the `tls` digest the key of the connection. The answer to
  the reference message was the manifest's exact-mode reference. Through
  a TLS terminator (socat with its own key) on the same VM exactly one
  check failed on each: the measured TLS key is not the connection's. The
  same image with one bit flipped in the model (400 MB in) gave the same
  reference answer and failed exactly one check, the model. AWS's reports
  set guest policy bit 25 (page-swap disable), which go-sev-guest before
  v0.15.0 rejects as reserved. Recordings: `testdata/aws-snp-*`,
  `testdata/gcp-snp-*`, checked by `TestCloudSNPEvidence`: each verifies;
  held to the terminator's key, through the terminator and with the
  tampered model exactly one check fails; the tampered evidence with the
  genuine model digest written in, another nonce, a flipped report byte,
  another launch measurement and a missing endorsement key each fail.
- Azure, Standard_DC2as_v5, westus, Ubuntu 24.04 CVM image, December 8,
  2026: an image built on the VM from this tree with `scripts/tie build
  --row qwen3-0.6b-q8_0 --form server --attest` (linux/amd64; the
  manifest says `"attest": true`, the label `build.attest` is 1, the
  notice names go-tpm), run with `TIE_ATTEST=1`, `TIE_EXACT=1` and a
  self-signed `TLS_CERT`. `tie-attest verify --insecure-tls` from a Mac
  over https passed every check, launch measurement pinned (the same value
  as before): events `engine, server, manifest, model, tls`, the `tls`
  digest equal to the key of the connection. The answer to the reference
  message was the manifest's exact-mode reference, with no `tie_receipt`.
  Through a TLS terminator (socat with its own key) on the same VM the
  evidence was genuine and exactly one check failed: the measured TLS key
  is not the connection's. Without `--insecure-tls` the self-signed
  certificate was refused, with the hint. A renewed certificate for the
  same key was taken on reload; one for another key was refused and
  logged, the measured certificate kept. `TIE_RECEIPTS=1` stopped the
  server at start. The same image with one bit flipped in the model (400
  MB in) gave the same reference answer and failed exactly one check, the
  model; it started from a non-zero base (a restart on the same vTPM), as
  did the clean model again after it, which verified. Recordings:
  `testdata/azure-snp-tls-*`, `-tls-tampered-*`, `-terminator-*`.
- Azure, Standard_DC2as_v5 (2 vCPU, AMD EPYC 9V74, SEV-SNP), westus,
  Ubuntu 24.04 CVM image, the published `server-qwen3-0.6b` image (0.6.1)
  with the attestation server binary of the time (with receipts): `tie
  verify --attest` from a Mac passed every check, with the launch
  measurement pinned. A container restart verified (non-zero base). The
  same image with one bit flipped in the model file (400 MB in) gave the
  same reference answer and failed exactly one check: the measured model
  is not the manifest's. The tampered evidence with the genuine digest
  written in failed the replay. Those recordings are the testdata above;
  the evidence format, quote and measurements are unchanged since.
- The default build (CI job `attest`): no go-tpm, go-sev-guest or
  `internal/attest` symbols (`go tool nm`), no module dependency (`go
  version -m`), static on amd64 and arm64; `TIE_ATTEST=1` refused at
  start, `/v1/attestation` 404. It is 2.1 MB smaller (linux/amd64 7.8 MB
  against 9.9 MB stripped). The attest build has no verifier code
  (`go-sev-guest/verify`, `internal/attest/verify`).
- Not tested: `scripts/tie build FILE.gguf --attest` for a model of your
  own (the row builds above ran); AWS eu-west-1, m6a/r6a and larger sizes
  (other launch measurements); Google zones other than us-central1-a;
  Genoa or Turin hosts; the arm64 attest image; a certificate
  signed by a CA (`tie-attest` without `--insecure-tls`); a load balancer
  passing TLS through; TDX; Azure DCasv6 and other sizes or regions (other
  launch measurements); `ATTEST_PCR` other than 15 on Azure; draft and Kev
  events on a real vTPM; `--fetch-certs` against AMD's KDS; the arm64
  server (no confidential VMs exist for it).

## Future

Receipts: a signed record per answer (request and answer digests, model,
measured state) that a third party can check after the fact, for audit and
compliance. Built once for the container and removed so the container and
the bare-metal image attest the same way (per start or boot, the TLS key
bound for the container). They return for both together, when a customer
asks; the code is at tag `archive/attest-receipts`.
