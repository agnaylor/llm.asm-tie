# Security

What the appliance defends against, what it does not, and how to deploy it
so that the second list does not matter. One review has been done (the
findings and fixes are listed below); it is not an audit by a third party.

## Threat model

Assumed of an attacker:

- a place inside the private network: arbitrary bytes to the HTTP port, with
  or without the bearer token, and arbitrary frames to the network card of
  the bare-metal image (malformed Ethernet, ARP, IPv4, TCP; fragments,
  options, floods, odd sequence numbers, resets);
- control of prompts: lengths, encodings, token ids near the limits, large
  `max_tokens`, many requests at once, clients that read or write slowly.

Trusted: the cloud host and hypervisor (and so the values the network
card's device side supplies), the cloud's instance metadata service (the
image takes its token from the user data it serves), the boot volume with
`LLM.CFG`, and the model file's integrity. A model file that is truncated or damaged must be refused
with an error line; it is not treated as an attacker's input beyond that.

Attestation (container, optional: an image built with `scripts/tie build
--attest`, run with `TIE_ATTEST=1` on an AMD SEV-SNP confidential VM:
verified on Azure, AWS and Google Cloud) takes the
host out of one question: which engine and model are
running. A client checks evidence rooted in AMD's signature chain (on
Azure a vTPM quote, elsewhere the SNP report itself) over the measured
engine, server, build manifest, model and TLS key, so
an HTTPS connection whose key matches ends in that server; the guest OS
stays trusted ([ATTESTATION.md](ATTESTATION.md#what-it-proves)).

## The two servers are not equally protected

| | bare-metal image | container (`server/` + engine) |
|---|---|---|
| transport | plain HTTP only | TLS 1.2+ (`-tls-cert`, `-tls-key`), optional client certificates |
| authentication | bearer token (`TIE_TOKEN` in the instance's user data, or `token=`), in clear text on the wire | bearer token (`API_KEY`), client certificates, or both |
| isolation | one address space, one privilege level; no page both writable and executable, a guard page below every stack | Go front end and engine are separate processes; the kernel's protections apply |
| a memory-safety bug in the request path means | the machine: model, token, every request | the front end is Go; the engine process sees frames the front end built |
| requests at once | up to `slots=` (default 4) where the engine has slots, otherwise one; `queue=` (default 16) waiting, then 503; 32 connections, 16 per client address (the TCP per-peer cap) | up to `SLOTS` per engine where it has slots, otherwise one; `QUEUE_SIZE` waiting, then 503 |

## What is defended

Bare-metal image (`aarch64/baremetal/platform/`):

- Frames: lengths of the Ethernet, ARP, IPv4, ICMP, UDP and TCP headers
  are checked against the frame before use; fragments and frames with a
  bad IP or TCP checksum are dropped; TCP data is copied only in sequence
  and only into the room left in the connection's 256 kB buffer; a reset
  is accepted only at the expected sequence number; TCP and ICMP echo are
  answered only when addressed to the image.
- HTTP: 16 kB of headers (431), a body that fits the buffer (413), no
  chunked bodies (400), methods of capital letters and paths of printable
  ASCII only (400), so nothing a client sends reaches the console
  unfiltered. The console never shows request content.
- JSON: parsed in place without recursion; strings never grow when
  unescaped; numbers, counts (256 messages) and `max_tokens` are bounded;
  the answer buffer is sized for the largest escaped completion.
- Token: compared without stopping at the first difference. `token=` with
  an empty value refuses every `/v1/` request. On a cloud the token comes
  from `TIE_TOKEN` in the instance's user data first, then from `token=`;
  with neither (no user data, no `TIE_TOKEN` in it, no answer from the
  metadata service) every `/v1/` request is refused, and so is an empty or
  malformed `TIE_TOKEN`: a token that failed to arrive never opens the
  API. Only `metadata=off` in `LLM.CFG`, or an instance without a cloud
  network card, serves `/v1/` without a token when none is set. The token
  is never printed, and the buffer the user data arrived in is cleared.
  `/healthz` and `/readyz` are open by design. The power routes
  (`POST /v1/internal/poweroff`, `/reboot`) answer 403 unless there is a
  token, and then need it.
- Metadata answers: read into a bounded buffer (an answer that does not
  fit fails the lookup), status line, header and chunk sizes checked
  against what arrived; only segments from the service's address to the
  client's port reach the client.
- SYN floods: when no connection record can be had, a SYN is answered with
  a SYN cookie (SipHash-2-4 under the boot secret, a 69 s time slot, the
  peer's MSS) and no record; a record is taken only when the ACK brings a
  valid cookie back. 32 records (was 8). One client address holds at most
  16 of them (the TCP per-peer cap), handshakes included; its next SYN is
  dropped until one ends, so one host cannot take every record.
  `TIE_TCP_PEER_CONNS=N` in the user data (or `tcp_peer_conns=N`) sizes
  the cap, 1 to 32; `TIE_ALLOW_UNPROTECTED_TCP=1` (or
  `allow_unprotected_tcp=1`) turns it off, with a console warning,
  `/readyz` saying `ready; tcp per-peer cap off` and
  `X-TIE-TCP-Peer-Cap: off`. Behind a load balancer that reaches the image
  from one address, raise or turn off the cap
  ([BAREMETAL.md](BAREMETAL.md#settings-from-the-user-data)).
- Slow clients: 30 s for a request to arrive, 10 s of a full send buffer
  per connection, 10 s for a closed connection to drain
  ([BAREMETAL.md](BAREMETAL.md#not-tested-and-limits)). Answers are written
  into a buffer of their own request (4 MiB) and go to TCP as the client
  takes them: the image never waits for one client, so a slow or stalled
  reader holds up nobody else, and a client that lets its buffer fill is
  reset.
- Many requests: up to `slots=` run together in the engine's slots (one
  batched step for all of them), later ones wait in arrival order, at most
  `queue=` of them; the next is answered 503 (`queue_full`, `Retry-After`),
  as by `server/`. `/healthz`, `/readyz` and every other route are answered
  between two engine steps (one token of the running requests, or one
  prompt chunk), never after a whole generation
  ([BAREMETAL.md](BAREMETAL.md#requests-at-once)).
- Numbers on the wire: TCP initial sequence numbers are a 4 us clock plus
  SipHash-2-4 of both addresses and ports under a boot secret (RFC 6528), so
  one connection tells nothing about another peer's; the DHCP transaction id
  and the metadata client's port and sequence number are drawn from the same
  secret. The secret comes from the CPU (`RNDR` on ARM where present,
  `RDSEED` / `RDRAND` on x86), otherwise from timer jitter and boot data,
  and the bearer token is hashed into it once known
  ([BAREMETAL.md](BAREMETAL.md#adding-a-network-card-or-cloud)).
- DHCP and ARP: a DHCP answer needs our transaction id, our address in
  `chaddr` and a server identifier, and an ACK or NAK must come from the
  server whose OFFER was taken. The image keeps no ARP cache; the metadata
  client's next hop is taken only from a reply to its outstanding request,
  from the address asked about and naming us as target, and is not
  replaced once resolved ([BAREMETAL.md](BAREMETAL.md#adding-a-network-card-or-cloud)).
- Memory: no page is both writable and executable. Code is read/execute,
  constants read-only, data, heap, stacks, model buffers and DMA rings
  read/write and never executable, device memory never executable (ARM:
  PXN / UXN / XN and AP bits, and `SCTLR.WXN`; x86: NX with `EFER.NXE`, and
  `CR0.WP`). Every stack has an unmapped page below it, and a fault is
  reported from a separate exception stack, so a stack overflow stops the
  machine instead of writing over other memory
  ([BAREMETAL.md](BAREMETAL.md#memory-protection)). Where that cannot be
  set up (no memory for the page tables; x86 without NX) the image refuses
  to serve. `TIE_ALLOW_UNPROTECTED_MEMORY=1` in the user data (or
  `allow_unprotected_memory=1` in `LLM.CFG`) overrides it: the console prints a
  warning and `/readyz` answers `ready; no memory protection: ...`.
- Tests: `make test-baremetal-sec-a64` (malformed frames and requests, the
  slow-client cases, a seeded fuzz pass), `make test-baremetal-tcp-a64`,
  `make test-baremetal-md-a64` (the token from stand-in metadata
  services), `make test-baremetal-wx-a64` / `-x86` (faults made on
  purpose: writes to code, execution of data, stack overflow; refusal
  without page tables or NX, and the override) and
  `make test-baremetal-net-a64` / `-x86` (SipHash vectors, ISNs, a SYN
  flood, spoofed DHCP and ARP answers).

Container (`server/`):

- Limits: 10 s for request headers, 60 s for the request, 64 kB of
  headers, `MAX_BODY_BYTES` (1 MB) of body, `MAX_MESSAGES`, `QUEUE_SIZE`
  waiting requests (503 beyond), `REQUEST_TIMEOUT` per request,
  `WRITE_TIMEOUT` per write to the client.
- Admission before decoding: bodies are read and parsed only by
  `MAX_PENDING` requests at once (503 beyond, body unread), and a body's
  nesting, number of objects, values and array elements are checked
  before anything is built from it, so many connections with small bodies
  that would decode into large structures cannot exhaust memory. The Go
  heap gets a soft limit from the container's memory limit unless
  `GOMEMLIMIT` is set. Test: `TestPreAdmissionMemoryBounded`.
- Token compared as SHA-256 digests in constant time, never logged; with
  `API_KEY` set everything but `GET /healthz` and `GET /readyz` needs it,
  `/metrics` included. Logs carry method, path, status, sizes and token
  counts, never prompt or completion text.
- The engine validates every request frame again (lengths, counts, token
  ids below the vocabulary size, sampling ranges) and answers a bad one
  with an error ([DESIGN.md](../aarch64/DESIGN.md), "Worker mode").
- The default server binary is standard library only: no module outside
  Go's standard library is linked (CI checks `go version -m` and the
  symbol table). The attestation code (go-tpm, go-sev-guest,
  `server/internal/attest`) is linked
  only into a server built with `-tags attest` (`scripts/tie build
  --attest`); the default build refuses `TIE_ATTEST` at start. The published images are default builds.
- Attestation (images built with `--attest`; `TIE_ATTEST=1`, off by default): the engine, the server,
  the build manifest, the model and, with TLS, the certificate's public key
  are hashed once, before the engine starts (on Azure, extended into a
  vTPM PCR); `GET /v1/attestation` (behind the token) gives, on Azure, a
  quote over the client's nonce and the SEV-SNP report that names the
  vTPM's key, and on AWS and Google Cloud an SEV-SNP report whose
  REPORT_DATA holds the nonce and the measurements. A
  client over HTTPS checks that the measured key is the one its connection
  was made with, so the channel ends in the attested server; a reloaded
  certificate must keep that key. No cryptography in TIE: the vTPM or AMD's secure processor signs, go-tpm
  and go-sev-guest marshal, the verifier uses Go's standard library and
  go-sev-guest, with AMD's embedded roots ([ATTESTATION.md](ATTESTATION.md)). Tests:
  `make test-attest` (TPM simulator, go-sev-guest's test signer, recorded Azure evidence).
- Tests: `make test-server`, the fuzz targets of `server/fuzz_test.go`,
  the frame fuzz pass of `make test-worker-a64` / `test-worker-x86`.

Model files: header fields, section offsets, sizes, the tokenizer's
offset table and the token ids inside its byte and merge tables are checked
against the file and the vocabulary before anything is read through them,
in `.asmbin` and GGUF files alike; a file that fails is refused with one
line and exit status 2 (`scripts/test_model_check.py`,
`make test-gguf-a64`).

Chat templates: neither engine nor server interprets one. The engine
renders its own built-in templates and refuses a Qwen file whose template
is not on its list of hashes. `scripts/tie build` may put a known
template's text into a user's file in place of an unknown one that renders
the same; that rendering runs once, at build time, on the builder's own
machine and file, in jinja2's sandbox, never in an image
([build-your-own.md](build-your-own.md#chat-templates)).

## What is not defended

- **No TLS in the image, by design.** TLS is terminated at the load
  balancer or a proxy in front of the instance, never in the image: the
  image carries no cryptography beyond the keyed hash above, and keeps
  none to maintain. Between that load balancer and the instance the token
  and every prompt and completion cross the network in clear text; anyone
  who can read that traffic has the token.
- **Little isolation in the image.** One address space and one privilege
  level: no address-space randomisation, no separation between the network
  code and the engine, and the page tables are writable memory, so a bug
  that can write anywhere can undo the memory protection. No stack canaries
  (see [BAREMETAL.md](BAREMETAL.md#memory-protection)).
- **Connection exhaustion in the image.** 32 connection records, at most
  16 per client address. A flood of SYNs holds none of them (SYN cookies),
  but two or more addresses that complete the handshake and open again
  every 30 s keep other clients out for as long as they do. Up to two connections may wait on
  `/v1/internal/power/event` indefinitely.
- **No per-client limit.** Both servers run at most `slots=` / `SLOTS`
  requests at once and queue a few more, oldest first, then answer 503;
  nothing stops one client from taking all of them. Where the engine has no
  slots (Qwen3.5, 4-bit weights, ARM without i8mm, the x86 AVX1 build) the
  image runs one request at a time and a long one delays those behind it
  (not the health routes).
- **The layer-2 segment.** An attacker on the same segment, which a cloud
  VPC does not give to other tenants, can still answer DHCP and ARP first
  when it sees the image's requests, and can forge the metadata service's
  answer to the image's connection; the checks above only stop answers
  that do not fit the image's own requests. On a CPU without a random
  number instruction (Graviton2) the network secret is only as
  unpredictable as the timer's jitter, unless a bearer token is set.
- **User data is not a secret store.** Anyone allowed to read the
  instance's attributes (AWS `ec2:DescribeInstanceAttribute`, Azure read
  access to the VM, Google `compute.instances.get`) can read `TIE_TOKEN`,
  and so can any code that reaches the metadata service from inside the
  instance (only the image runs there). Limit those permissions as for the
  token itself.
- **Prompt content.** Text in a message is tokenized as text: the
  tokenizer does not look for the template's special tokens in it, so a
  user message does not forge a system turn at the token level. What the model does with instructions
  inside the text is not something either server controls.
- **Weights of a damaged model file.** The loaders check structure, not
  content: a file whose weight bytes changed loads and answers wrongly.
  Check the file's checksum when it is copied. The build manifest
  (`GET /v1/build`, `/licenses/BUILD.JSON`) records the sha256 and an
  exact-mode reference answer for that check (`scripts/tie verify`); the
  engine does not hash the file at load, and the manifest is only as
  trustworthy as the image's signature. A container server built
  with `--attest` and run with `TIE_ATTEST=1` hashes it at start and proves the digest to clients
  ([ATTESTATION.md](ATTESTATION.md)); the bare-metal image does not.
- **Attestation's limits.** It proves what the server measured, so it is
  as good as the guest OS (root on the VM can measure the right files and
  run something else) and as current as the pinned launch measurement of
  Azure's paravisor; it says nothing about the host's view of prompts on
  the wire ([ATTESTATION.md](ATTESTATION.md#limits-and-unknowns)).
- **`/metrics`, `/v1/internal/boot`, `/v1/internal/power`** show counters,
  timings, memory sizes and a device address. Without a token they are
  open to the network.

## Deploying it

1. **Private network only.** No public address. A security group (AWS,
   Azure NSG, Google firewall rule) that admits the HTTP port from the
   load balancer's addresses and nothing else. This is what answers the
   connection-exhaustion and layer-2 items above.
2. **A load balancer that speaks HTTP in front** (ALB, Application
   Gateway, Google's application load balancer): it terminates TLS for
   clients, forwards only complete requests, and so absorbs slow and
   half-open connections. Health check: `GET /readyz`.
3. **Set the token**: for the image, `TIE_TOKEN=<token>` in the
   instance's user data at launch ([BAREMETAL.md](BAREMETAL.md#token-from-the-instance-metadata)),
   or `token=` in `LLM.CFG` of a private copy; `API_KEY_FILE` for the
   container. 32 random bytes or more, e.g. `openssl rand -hex 32`. With
   the image, treat the path between load balancer and instance as the
   only place the token may travel. An image instance on a cloud started
   without a token refuses every `/v1/` request.
4. **Container: use TLS to the server itself** when the network between
   load balancer and container is shared (`-tls-cert`, `-tls-key`,
   optionally `-tls-client-ca`): [server/README.md](../server/README.md#tls).
5. **Rotating the token.** Image: launch a new instance with the new
   `TIE_TOKEN` in its user data (or a new volume with a new `token=`) and
   replace the old one behind the load balancer once the new one is
   healthy; the user data is read once, at boot, so changing it on a
   running instance takes effect at its next restart. Container: the file is read once at start; replace the
   secret and restart, one replica at a time. Rotate after anyone with
   network visibility leaves, and on a schedule.
6. **Model files.** Take them from a source you trust, keep a checksum
   with the deployment and compare it after copying.
7. **Watch** `tcp_table_full`, `tcp_given_up` and `tcp_evicted` in the
   `nic` object of `/v1/internal/boot` and the `http: 503` lines on the
   console (image), and `asmllm_requests_total{code="503"}` (container):
   they rise when something is filling the connection table or the queue.

## Reporting a problem

Report anything exploitable privately, not in a public issue: use the
repository's "Report a vulnerability" form (GitHub, Security tab). Say
which server (image or container), the commit, and how to reproduce it; a
request, a packet capture or a model file that shows it is the most useful
thing to attach.

## Review record

The image's network path read line by line, the Go server, the loaders by
reading and by fuzzing.

| finding | where | status |
|---|---|---|
| `token=` with an empty value served everyone, announced "bearer token required" and let anyone power the machine off | `platform/http.s` | fixed |
| request method and path were printed on the console unfiltered (forged log lines, terminal escapes) | `platform/http.s` | fixed |
| a request sent a byte at a time kept its connection for ever; eight of them were all the image has | `platform/http.s` | fixed (30 s in all) |
| a client taking its answer a byte at a time stopped the server for everyone | `platform/tcp.s` | fixed (10 s per connection); since then answers are buffered per request and nobody waits for a slow reader |
| one request at a time: a long generation held every other client and the health routes | `platform/http.s`, `api.s` | fixed (engine slots, a queue with 503, health between engine steps) |
| a closed connection whose peer kept acknowledging a byte at a time kept its record | `platform/tcp.s` | fixed (10 s) |
| the MSS option of a SYN was read up to two bytes past a truncated header | `platform/tcp.s` | fixed |
| TCP resets and ICMP echo replies were sent for frames addressed to the broadcast address | `platform/net.s` | fixed |
| a client that stopped reading held the Go server's engine for as long as it kept the connection | `server/api.go` | fixed (`WRITE_TIMEOUT`) |
| connection table exhaustion by a SYN flood, no SYN cookies | `platform/tcp.s` | fixed (SYN cookies, 32 records) |
| connection table exhaustion by completed connections from one host | `platform/tcp.s`, `tcp.asm` | fixed (TCP per-peer cap, 16 per address, `TIE_TCP_PEER_CONNS`) |
| connection table exhaustion by completed connections from several hosts | `platform/tcp.s` | open: deployment (above) |
| no TLS, one address space | image | open: by design |
| memory readable, writable and executable everywhere; no guard pages | `platform/mmu.s`, `mmu.asm` | fixed (W^X, guard pages) |
| initial sequence numbers from a counter and the clock | `platform/tcp.s` | fixed (SipHash-2-4, RFC 6528) |
| DHCP answers taken by transaction id alone; any ARP reply for the next hop | `platform/net.s`, `metadata.s` | fixed (`chaddr`, server identifier, outstanding request) |
| a layer-2 neighbour answering first | image | open: layer-2 attacker only |
| a model file damaged inside its tokenizer tables loaded, then crashed the engine or hung it at the first prompt | `shared/transformer.asm`, `aarch64/loader.s` | fixed |
