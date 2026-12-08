# Structured output

`POST /v1/chat/completions` takes OpenAI's `response_format`. With a JSON
Schema the reply is a JSON value of that schema; with `json_object` it is a
JSON object. The Go front end and the bare-metal images (ARM64 and x86) both
serve it, with the same answers and the same errors.

```bash
curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Extract the invoice fields.\n\nACME Industrial Supply Co. ... INVOICE No. INV-20931  Date: 2026-03-14 ... TOTAL DUE (USD) 284.93 ... Payment received: no."}],
  "response_format": {"type": "json_schema", "json_schema": {"name": "invoice", "strict": true, "schema": {
    "type": "object",
    "properties": {
      "invoice_number": {"type": "string"},
      "date": {"type": "string", "format": "date"},
      "total": {"type": "number", "minimum": 0},
      "currency": {"enum": ["USD", "EUR", "GBP"]},
      "paid": {"type": "boolean"}},
    "required": ["invoice_number", "date", "total", "currency", "paid"],
    "additionalProperties": false}}}}'
```

Qwen3-0.6B (Q8_0, greedy; the full invoice text is in `scripts/test_structured.py`):

```json
{"choices": [{"finish_reason": "stop", "index": 0, "message": {"role": "assistant",
  "content": "{\n  \"invoice_number\": \"INV-20931\",\n  \"date\": \"2026-03-14\",\n  \"total\": 284.93,\n  \"currency\": \"USD\",\n  \"paid\": false\n}"}}],
 "usage": {"completion_tokens": 58, "prompt_tokens": 253, "total_tokens": 311}, ...}
```

A larger model reads more of the document. Qwen3-8B (Q8_0, greedy, 12
threads of an Apple M chip in a Linux container) fills the full invoice
schema of `scripts/test_structured.py`, line items included, 287 tokens in
14 s, every value right:

```json
{
  "invoice_number": "INV-20931",
  "date": "2026-03-14",
  "vendor": "ACME Industrial Supply Co.",
  "customer": "Northwind Traders",
  "currency": "USD",
  "line_items": [
    {"sku": "BR-220", "description": "Ball bearing 22mm", "quantity": 40, "unit_price": 3.10, "amount": 124.00},
    {"sku": "HX-018", "description": "Hex bolt M8 (box of 100)", "quantity": 3, "unit_price": 18.50, "amount": 55.50},
    {"sku": "GS-905", "description": "Gasket set, nitrile", "quantity": 2, "unit_price": 41.25, "amount": 82.50}
  ],
  "subtotal": 262.00,
  "tax": 22.93,
  "total": 284.93,
  "paid": false
}
```

(The model wrote each line item over seven indented lines; they are joined
here.) The schema holds the shape and the types; whether the values are
right is the model's part: Qwen3-0.6B gives the same values but leaves out
the optional subtotal and tax, and files the claim's burst pipe under
`"peril": "fire"`.

## Request

| `response_format` | reply |
|---|---|
| absent, `null`, `{"type": "text"}` | free text |
| `{"type": "json_object"}` | one JSON object, any keys and values |
| `{"type": "json_schema", "json_schema": {"name": ..., "schema": {...}, "strict": ...}}` | one JSON value of `schema` |

`name` and `strict` are optional and change nothing: the reply follows the
schema either way. `"think": true` (or `enable_thinking`) together with a
`response_format` other than text is refused (400, `unsupported_parameter`):
the reasoning would have to be JSON too.

## What the reply guarantees

- With `finish_reason` `"stop"` the content parses as JSON and satisfies
  the schema. The end of text is allowed only once the value is complete,
  and nothing follows it.
- With `"length"` (`max_tokens` reached, or the context full) the content is
  the value cut off where generation stopped. Give `max_tokens` room; the
  extraction examples need 60 to 270 tokens.
- Object properties come in the order of `properties`. Optional ones may
  be left out; others never appear.
- Between tokens of the JSON there is nothing, one space, or a newline and
  up to 20 spaces or tabs (no `\r`), so a model's habit of indenting stays
  and a run of blank space cannot fill `max_tokens`.
- Strings are valid UTF-8; escapes (`\"`, `\\`, `\n`, `é` and the
  others of JSON) are allowed except inside a string with a `pattern` or
  `format`. `minLength` and `maxLength` count characters.
- Numbers are written plainly: `integer` up to 18 digits, `number` up to 12
  integer digits and 6 decimals, no exponent, no leading zeros, `-0` allowed.
  Bounds are exact (decimal, not floating point).

Streaming works as without a schema, except that the head of the event
stream waits for the first token: a schema the engine refuses is a plain
400, not an error event. `logprobs` (Go front end) describe the tokens the
schema allowed: the others count as probability 0 (-9999 in the answer).
`logit_bias` is added first, then the schema decides.

## The schema subset

| keyword | |
|---|---|
| `type` | `object`, `array`, `string`, `number`, `integer`, `boolean`, `null`, or an array of them (as `anyOf`) |
| `properties`, `required` | at most 64 properties; every `required` name must be in `properties` |
| `additionalProperties` | `false` (or absent) with `properties`; without `properties` an object takes any keys unless it is `false` |
| `items`, `minItems`, `maxItems` | `items` one schema (absent: any value) |
| `minLength`, `maxLength`, `pattern`, `format` | `format`: `date`, `time`, `date-time`, `uuid`, `email` (as patterns); not `pattern` and `format` together; at most 64 patterns and formats in a schema |
| `minimum`, `maximum`, `exclusiveMinimum`, `exclusiveMaximum` | numbers (draft 2020-12) or booleans (draft 4) |
| `enum`, `const` | strings, numbers, booleans, null; at most 1024 values |
| `anyOf`, `oneOf` | 1 to 16 branches that start with different JSON types (string or object or number ...): the first byte decides; at most 64 with a branch that is a recursive `$ref` |
| `allOf` | one schema, nothing next to it |
| `$ref`, `$defs`, `definitions` | `#`, `#/$defs/NAME`, `#/definitions/NAME`; recursion is allowed, a cycle of plain references is not; at most 127 definitions |
| `description`, `title`, `$schema`, `$id`, `$comment`, `default`, `examples`, `deprecated`, `readOnly`, `writeOnly` | ignored |
| `uniqueItems` | `false` only |

`pattern` is a subset of ECMAScript regular expressions, ASCII only:
literals, `.`, classes (`[a-z0-9_]`, `[^,]`), `\d \w \s \D \W \S`, groups
`( )` and `(?: )`, `|`, and `? * + {n} {n,} {n,m}`; `^` and `$` only at the
very start and end (without them the pattern may match anywhere in the
string, as JSON Schema says); at most 64 character positions after the
counts are written out, groups at most 32 deep. Not supported:
backreferences, lookaround, lazy quantifiers, Unicode classes, escapes in
the pattern's string value.

Anything else is refused before generation, with a 400 that names the
place in the schema:

```json
{"error": {"type": "invalid_request_error", "code": "invalid_schema", "param": "response_format",
  "message": "response_format: schema/properties/tags: \"uniqueItems\" is not supported"}}
```

Other messages: `unsupported keyword "patternProperties"`, `pattern:
unsupported syntax at offset 2`, `unsupported format "ipv4"`, `anyOf
branches must start with different JSON types`, `"$ref" cycle`, `no number
satisfies the bounds`, `schema nested too deeply` (32 levels of the schema
text, or 64 schemas inside each other counting the definitions a `$ref`
leads through), `pattern: groups nested too deeply (at most 32)`, `too many
patterns (at most 64)`, `schema too large (at most 16384 bytes)`, `schema is
not valid JSON`. The written JSON may nest 64 levels. An envelope that is
not of the shape above is a 400 with `code` `invalid_value` and `param`
`response_format`, `response_format.type`, `response_format.json_schema` or
`response_format.json_schema.schema`.

## How it works

The engine does all of it (`aarch64/jgram.s`, `shared/jgram.asm`); the Go
front end and the bare-metal HTTP server only check the envelope and pass
the schema's text in the GENERATE frame's grammar block
([aarch64/DESIGN.md](../aarch64/DESIGN.md#worker-mode), flag bit 5). That
is why the bare-metal images, which run the same engine as a guest, need
nothing of their own beyond parsing `response_format`.

llama.cpp turns a schema into a GBNF grammar and, at each token, runs the
grammar's stacks over candidate tokens. Here the schema is compiled into
nodes (object, array, string, number, literal set, anyOf, reference) that a
byte matcher interprets directly: a stack of 32-byte frames, one per value
being written, with the object's required-property mask, the string's
character count and pattern state (a bit set over the pattern's positions,
a Glushkov automaton), the number's digits and the exact bounds check of
what can still follow. A token is allowed when the matcher takes each of
its bytes in turn.

- Greedy decoding checks only the model's first choice; the mask is built
  only when the schema refuses it.
- The mask walks the vocabulary sorted by bytes, keeping the matcher state
  of every prefix, so tokens that share a prefix share its work and a
  refused prefix skips every token under it.
- Inside a plain string most tokens are text without quotes, backslashes
  or control bytes; those are a precomputed bit set (one per length up to
  15 characters, for `maxLength`), copied whole, and only the rest are
  walked.
- The vocabulary tables are built once per process, at the first request
  with a schema; a grammar lives in a 1 MiB arena per slot.
- A pattern step is the same work in every state: the next state is 16
  table lookups (the follow sets of each 4 positions) and one mask of the
  positions that take the character.

The limits bound the work: compiling any schema the limits let through
takes a few milliseconds, its memory is the slot's arena, and no schema
makes the compiler recurse more than 64 schemas or 32 pattern groups deep.
A mask costs at most one walk of the vocabulary's bytes, which is what a
string with a pattern that takes nearly any text asks for (the plain-string
shortcut does not apply there).

The pick is integer and byte work, and the mask applies before the
sampler, so exact mode gives the same bytes on every chip and at every
thread count with a schema as without one: CI compares the replies of the
x86 and the arm64 runners (`structured-compare`).

## Cost

Qwen3 vocabulary (151,936 tokens), `scripts/test_jgram.py --vocab-from
Qwen3-0.6B-Q8_0.gguf --bench 50`, the walk of a typical extraction reply:

| | x86-64 (cloud vCPU) | ARM64 (Apple M, Linux container) |
|---|---|---|
| vocabulary tables, once | 69 ms | 48 ms |
| mask, invoice schema (mean / max) | 43 / 166 us | 59 / 261 us |
| mask, claim schema | 37 / 155 us | 49 / 297 us |
| mask, `json_object` | 79 / 211 us | 111 / 249 us |

Against a decode step of 15 to 60 ms (Qwen3-0.6B and 1.7B, 4 threads) that
is a few percent at most even when every token needs the mask. End to end
(`make test-structured-perf`, CI's 4-vCPU runners, Qwen3-0.6B, best of 3
runs of 128 tokens):

| ms per token | x86-64 | arm64 |
|---|---|---|
| no schema, greedy | 21.47 | 15.15 |
| invoice schema, greedy | 21.72 | 15.16 |
| no schema, sampled | 22.77 | 15.88 |
| invoice schema, sampled (the mask every token) | 23.48 | 16.08 |

Greedy decoding builds the mask only when the schema refuses the model's
first choice, which is rare: the cost is at the noise level. Sampling pays
for the mask and for setting the refused logits to -inf (64 at a time
where a whole word of the mask is refused), 0.2 to 0.7 ms. On Qwen3-1.7B
the differences are below the run-to-run noise (about 1 ms). A request
without `response_format` runs the code it ran before plus one test of a
pointer per token: Qwen3-0.6B decodes at the same speed (56.3 against 56.4
ms per token, medians of 10 alternating runs on one x86 thread, and the
same text).

The costliest states, on CI's runners (`make fuzz-jgram-x86`,
`fuzz-jgram-a64` on the Qwen3-0.6B vocabulary): a mask inside a string
whose pattern takes any text walks the whole vocabulary, 6.0 ms on x86-64
and 7.5 ms on arm64, paid only while such a string is written and only
when the mask is built; every other state of the fuzz corpus stays under
0.3 ms, and its slowest compile takes 0.3 ms.

## Tests

- `make test-jgram` (`test-jgram-x86`, `test-jgram-a64`): both assembly
  versions against the reference model `scripts/jgram_ref.py`: 64 refused
  schemas with the reference's messages, random walks over 30 schemas and `json_object` where
  every mask equals the brute-force one, every finished text parses and
  passes an independent validator, and the two binaries give the same bytes.
- `make fuzz-jgram-x86`, `fuzz-jgram-a64` (`scripts/fuzz_jgram.py`; CI, on
  the Qwen3-0.6B vocabulary): about 550 schemas, every limit at, below and
  past its value, the costliest shapes for the compiler and the mask, and
  random schemas with byte mutations, compiled by the engine and the
  reference: the same answers, each compile under 50 ms, no hang or crash;
  walks of the accepted ones against the brute-force mask; the costliest
  masks under 50 ms on the real vocabulary; the binary's peak memory under
  96 MiB.
- `aarch64/tests/worker_test.py --group grammar`: the grammar block on the
  synthetic models, replayed through the reference; refused ids get -inf in
  LOGPROBS; slots and threads change nothing; malformed blocks and schemas
  get ERROR 5, 6 and 14.
- `server/structured_test.go`: the envelope, the frame, streamed and plain
  replies, refusals as 400, slots against single runs.
- `aarch64/baremetal/tests/bm_test.py server` (ARM64 and x86 images): the
  same structured requests and refusals to the image and to the Go front
  end, answers compared.
- `make test-structured REAL_MODEL=...`: invoice and claim extraction on a
  real Qwen3 model through the Go front end, greedy and sampled, plain and
  streamed, at 1 and 4 threads (CI: Qwen3-0.6B and 1.7B on x86 and arm64).
