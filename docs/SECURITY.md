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
card's device side supplies), the boot volume with `LLM.CFG`, and the model
file's integrity. A model file that is truncated or damaged must be refused
with an error line; it is not treated as an attacker's input beyond that.

## The two servers are not equally protected

| | bare-metal image | container (`server/` + engine) |
|---|---|---|
| transport | plain HTTP only | TLS 1.2+ (`-tls-cert`, `-tls-key`), optional client certificates |
| authentication | bearer token (`token=`), in clear text on the wire | bearer token (`API_KEY`), client certificates, or both |
| isolation | one address space, one privilege level, memory readable, writable and executable | Go front end and engine are separate processes; the kernel's protections apply |
| a memory-safety bug in the request path means | the machine: model, token, every request | the front end is Go; the engine process sees frames the front end built |
| requests at once | one; 8 connections | up to `SLOTS` per engine where it has slots, otherwise one; `QUEUE_SIZE` waiting, then 503 |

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
  an empty value refuses every `/v1/` request. `/healthz` and `/readyz`
  are open by design. The power routes (`POST /v1/internal/poweroff`,
  `/reboot`) answer 403 unless a token is configured, and then need it.
- Slow clients: 30 s for a request to arrive, 10 s of a full send buffer
  per connection, 10 s for a closed connection to drain
  ([BAREMETAL.md](BAREMETAL.md#not-tested-and-limits)).
- Tests: `make test-baremetal-sec-a64` (malformed frames and requests, the
  slow-client cases, a seeded fuzz pass) and `make test-baremetal-tcp-a64`.

Container (`server/`):

- Limits: 10 s for request headers, 60 s for the request, 64 kB of
  headers, `MAX_BODY_BYTES` (1 MB) of body, `MAX_MESSAGES`, `QUEUE_SIZE`
  waiting requests (503 beyond), `REQUEST_TIMEOUT` per request,
  `WRITE_TIMEOUT` per write to the client.
- Token compared as SHA-256 digests in constant time, never logged; with
  `API_KEY` set everything but `GET /healthz` and `GET /readyz` needs it,
  `/metrics` included. Logs carry method, path, status, sizes and token
  counts, never prompt or completion text.
- The engine validates every request frame again (lengths, counts, token
  ids below the vocabulary size, sampling ranges) and answers a bad one
  with an error ([DESIGN.md](../aarch64/DESIGN.md), "Worker mode").
- Tests: `make test-server`, the fuzz targets of `server/fuzz_test.go`,
  the frame fuzz pass of `make test-worker-a64` / `test-worker-x86`.

Model files: header fields, section offsets, sizes, the tokenizer's
offset table and the token ids inside its byte and merge tables are checked
against the file and the vocabulary before anything is read through them,
in `.asmbin` and GGUF files alike; a file that fails is refused with one
line and exit status 2 (`scripts/test_model_check.py`,
`make test-gguf-a64`).

## What is not defended

- **No TLS in the image.** The token and every prompt and completion cross
  the network in clear text. Anyone who can read that traffic has the
  token.
- **No isolation in the image.** No W^X, no guard pages, no address-space
  randomisation, no stack protection, no separation between the network
  code and the engine.
- **Connection exhaustion in the image.** Eight connection records and no
  SYN cookies: a flood of SYNs, or eight connections opened again every
  30 s, keeps other clients out for as long as it lasts. Up to two
  connections may wait on `/v1/internal/power/event` indefinitely.
- **One request at a time in the image, a few per engine in the container.**
  The image runs one request at a time, and an engine of the container at
  most `SLOTS` (one where it has no slots). A long generation delays everything behind
  it, the health routes of the image included (the image answers nothing
  while it sends an answer to a slow reader, for up to 10 s per
  connection). There is no per-client rate limit or fairness in either
  server.
- **Initial sequence numbers and DHCP.** The image's TCP sequence numbers
  come from a counter and the clock, not from a keyed hash; a DHCP answer
  is accepted by its transaction id alone. Both matter only to an attacker
  on the same layer-2 segment, which a cloud VPC does not give to other
  tenants.
- **Prompt content.** Text in a message is tokenized as text: the
  tokenizer does not look for the template's special tokens in it, so a
  user message does not forge a system turn at the token level. What the model does with instructions
  inside the text is not something either server controls.
- **Weights of a damaged model file.** The loaders check structure, not
  content: a file whose weight bytes changed loads and answers wrongly.
  Check the file's checksum when it is copied.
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
3. **Set the token** (`token=` in `LLM.CFG`; `API_KEY_FILE` for the
   container), 32 random bytes or more, e.g. `openssl rand -hex 32`. With
   the image, treat the path between load balancer and instance as the
   only place the token may travel.
4. **Container: use TLS to the server itself** when the network between
   load balancer and container is shared (`-tls-cert`, `-tls-key`,
   optionally `-tls-client-ca`): [server/README.md](../server/README.md#tls).
5. **Rotating the token.** Image: the token lives in `LLM.CFG` on the boot
   volume; write a new volume (or image) with the new value and replace
   the instance behind the load balancer, old instance out after the new
   one is healthy. Container: the file is read once at start; replace the
   secret and restart, one replica at a time. Rotate after anyone with
   network visibility leaves, and on a schedule.
6. **Model files.** Take them from a source you trust, keep a checksum
   with the deployment and compare it after copying.
7. **Watch** `tcp_table_full`, `tcp_given_up` and `tcp_evicted` in the
   `nic` object of `/v1/internal/boot` (image) and
   `asmllm_requests_total{code="503"}` (container): they rise when
   something is filling the connection table or the queue.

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
| a client taking its answer a byte at a time stopped the server for everyone | `platform/tcp.s` | fixed (10 s per connection) |
| a closed connection whose peer kept acknowledging a byte at a time kept its record | `platform/tcp.s` | fixed (10 s) |
| the MSS option of a SYN was read up to two bytes past a truncated header | `platform/tcp.s` | fixed |
| TCP resets and ICMP echo replies were sent for frames addressed to the broadcast address | `platform/net.s` | fixed |
| a client that stopped reading held the Go server's engine for as long as it kept the connection | `server/api.go` | fixed (`WRITE_TIMEOUT`) |
| connection table exhaustion, no SYN cookies | `platform/tcp.s` | open: deployment (above) |
| no TLS, one address space | image | open: by design |
| DHCP answers and initial sequence numbers | `platform/net.s`, `tcp.s` | open: layer-2 attacker only |
| a model file damaged inside its tokenizer tables loaded, then crashed the engine or hung it at the first prompt | `shared/transformer.asm`, `aarch64/loader.s` | fixed |
