# server: HTTP front end for asm-llm

A static Go binary (standard library only; built with `-tags attest` it
adds go-tpm for attestation, docs/ATTESTATION.md; the verifier
`cmd/tie-attest` is a separate binary) that runs `asm-llm --worker` as a
supervised child process and serves an OpenAI-compatible API. Either engine
works: the AArch64 port or the original x86-64 build; both speak the same
worker protocol, specified in [aarch64/DESIGN.md](../aarch64/DESIGN.md),
"Worker mode", and the server passes both the same flags (`-m`, `-c`, `-t`,
`--worker`, and `--slots` when `SLOTS` is more than 1).

```bash
make server                     # build/server/server, build/server/server-linux-{arm64,amd64}
make test-server                # go vet, unit tests, integration test with the A64 engine
make test-server-x86            # the same with the x86 engine (x86-64 host)
build/server/server -engine build/a64/asm-llm -model models/qwen3-0.6b-q8_0.asmbin -threads 8
build/server/server -engine build/asm-llm -model models/qwen3-0.6b-q8_0.asmbin -threads 8   # x86-64
```

The engine of the other architecture can run under qemu for testing:
`-engine-run "qemu-aarch64 -cpu max"` (or `"qemu-x86_64 -cpu max"`).

## API

| endpoint | |
|---|---|
| `POST /v1/chat/completions` | OpenAI chat completions, `stream` false or true (SSE `data:` chunks, then `data: [DONE]`) |
| `POST /v1/decide` | answers questions about an input from the model's scores for a fixed set of options, without generating text: [Decisions](#decisions-v1decide) |
| `POST /v1/systemone` | typed questions about a state, answered by a Kev decision model (a trained pointer head, no generation), in the request and response shape of Kev's own server: [Kev decision models](#kev-decision-models-v1systemone). Only with `-kev-head` |
| `POST /v1/embeddings` | OpenAI embeddings (`input` a string, strings, token ids or lists of token ids; `encoding_format` float or base64; `dimensions`), for an embedding model such as Qwen3-Embedding: [Embeddings and reranking](#embeddings-and-reranking-v1embeddings-v1rerank) |
| `POST /v1/rerank` | relevance of documents to a query (`query`, `documents`, `top_n`, `return_documents`, optional `instruction`), results sorted by `relevance_score`, for Qwen3-Reranker: [Embeddings and reranking](#embeddings-and-reranking-v1embeddings-v1rerank) |
| `GET /v1/models` | the one model, id `MODEL_NAME` (default `qwen3-0.6b`, for a llama, qwen2, granite, phi3 or gemma4 GGUF file its file name without `.gguf`), with the context the engine took in tokens (`context_length`, and `max_model_len` as vLLM names it); with `-kev-head` also a `models` list in Kev's shape (`kev-latest`, `jev-latest`) |
| `GET /v1/build` | the image's build manifest (`/licenses/BUILD.JSON`, written by `scripts/tie build`): model sha256, sources, licences, recipe, exact-mode reference answer ([docs/build-your-own.md](../docs/build-your-own.md#the-build-manifest)); 404 when the image has none |
| `GET /v1/attestation?nonce=HEX` | with `TIE_ATTEST=1`: the engine, server, manifest and model digests (and with TLS the certificate's key) measured at start, and evidence over the nonce (16 to 64 bytes) rooted in AMD's chain: on an Azure confidential VM a vTPM quote and the SEV-SNP report that ties the vTPM to it, on AWS and Google Cloud an SEV-SNP report carrying the nonce and the measurements ([docs/ATTESTATION.md](../docs/ATTESTATION.md)); 404 when attestation is off or not built in |
| `GET /healthz` | liveness: 200 while the process runs |
| `GET /readyz` | readiness: 200 when the engine has loaded the model and is not shutting down, else 503 |
| `GET /metrics` | Prometheus text format |

Request fields used: `model` (empty or `MODEL_NAME`, otherwise 404),
`messages` (roles `system`, `developer` = system, `user`, `assistant`;
content as a string or an array of `text` parts; the last message must be
`user`), `max_tokens` / `max_completion_tokens` (1..8192, default
`DEFAULT_MAX_TOKENS`), `temperature` (0..2, default 0 = greedy, as the CLI),
`top_p` ((0, 1], default 0.95, as the CLI), `seed` (default: random),
`stream`, `stream_options.include_usage`, `logprobs`, `top_logprobs`,
`logit_bias` ([below](#log-probabilities-and-logit-bias)), `response_format`
(`text`, `json_object`, or `json_schema` with a schema of the subset in
[docs/STRUCTURED.md](../docs/STRUCTURED.md): the reply is then a JSON value
of the schema; a schema outside it is a 400 with code `invalid_schema`),
`stop` (only the
texts of the model's end-of-turn tokens, where the reply ends anyway, e.g.
`["<|eot_id|>"]` for Llama 3; any other stop sequence is rejected with 400).
Rejected with 400: `n` other than 1, other `stop` sequences, `tools`. Other
fields are ignored. Errors use the
OpenAI shape `{"error": {"message", "type", "param", "code"}}`.

`finish_reason` is `stop` at an end-of-turn token (the engine stops at the
two its chat template names: `<|im_end|>` and `<|endoftext|>` for Qwen3,
Qwen3.5, Qwen2.5, SmolLM2 and ChatML files, `<|eot_id|>` and `<|end_of_text|>` for
Llama 3, `<｜end▁of▁sentence｜>` for DeepSeek-R1 distills, `<|end_of_text|>`
for Granite, `<|end|>` and `<|endoftext|>` for Phi-4-mini, `<turn|>` and `<eos>` for Gemma 4; neither is in
`content`) and `length` at
`max_tokens` or when the context (`CTX_LEN`) is full. `usage` reports the
engine's prompt and generated token counts.

### Log-probabilities and logit bias

`"logprobs": true` adds OpenAI's `choices[0].logprobs.content` to the
answer: one entry per generated token with `token` (its text; bytes that
are not valid UTF-8 on their own become U+FFFD), `logprob`, `bytes` and
`top_logprobs`. `"top_logprobs": N` (0 to 20, needs `logprobs`) fills that
list with the N most likely tokens at the position, most likely first. In a
stream every content chunk carries the entries of the tokens whose text it
completes, in `choices[0].logprobs.content`.

`"logit_bias": {"<token id>": bias}` adds `bias` (-100 to 100) to the logit
of that token before every pick; at most 1024 entries. The ids are the
model's own token ids (Qwen's, not OpenAI's): `-100` in effect bans a token,
`100` forces it.

The log-probabilities are the natural logarithm of the softmax of the
model's logits after the bias and before the temperature, over the tokens
the engine can generate, so with `temperature` above 0 they describe the
model's distribution, not the sharpened or flattened one the token was
sampled from. Values below -9999 are reported as -9999.

### Thinking

Off by default, as in the CLI: the prompt ends with an empty
`<think>\n\n</think>\n\n` block and the model answers directly. `"think":
true` or `"chat_template_kwargs": {"enable_thinking": true}` leaves it out;
the model then writes its reasoning as `<think>...</think>` at the start of
`content` (it is not split into a separate field). In earlier assistant
messages everything up to the last `</think>` is dropped, as in the Qwen3
template.

Llama 3.x, SmolLM2, Qwen2.5, Granite, Phi-4-mini and Gemma 4 files have no thinking switch (Gemma 4's stays off): `think` changes
nothing. DeepSeek-R1 distills always reason first; their `<think>...</think>`
text is passed through in `content` as Qwen3's is (with the later R1
template the prompt already ends in `<think>\n`, so `content` starts with
the reasoning and holds only the closing `</think>`).

### Prompt construction

The front end builds the Qwen3 chat template itself and sends the engine
special tokens and role names as token ids and message contents as text,
which the engine encodes with its built-in BPE (the encoder the CLI uses).
For a single user message this gives exactly the tokens of
`asm-llm -p TEXT` (tested). The API is stateless: every request carries the
whole conversation and starts from an empty KV cache; there is no prefix
reuse between requests.

With an `.asmbin` v3 model (Qwen3.5) the same layout is built from the token
ids the engine reports when it starts (its READY frame), the role name
"system" is sent as text, and with thinking enabled the prompt ends in
`<think>\n`. A single user message gives the tokens of `asm-llm -p TEXT`,
with and without thinking (`make test-q35-server`, on a synthetic model).
The rendering of system messages and earlier assistant turns for Qwen3.5 was
not compared with the Hugging Face chat template.

A Llama 3.x, SmolLM2, Qwen2 / Qwen2.5, Granite 3.x, Phi-4-mini or Gemma 4 GGUF file brings its own
template, which the engine recognizes when it loads the file
([aarch64/DESIGN.md](../aarch64/DESIGN.md#llama-3x-and-qwen2-aarch64archs)).
Its READY frame then names the template's kind and the ids of its special
tokens ([worker protocol](../aarch64/DESIGN.md#worker-mode---worker)), and
the front end writes the conversation in that template (`archtmpl.go`):
special tokens as ids, role names and the template's other text as text.

| template (files) | conversation |
|---|---|
| Llama 3.1+ (Llama 3.1, 3.2, 3.3) | `<\|begin_of_text\|>`, the system header with "Cutting Knowledge Date: December 2023", "Today Date: 26 Jul 2024" (the template's default; the engine writes the same) and the first system message, then every message as `<\|start_header_id\|>role<\|end_header_id\|>\n\n` content `<\|eot_id\|>`; contents trimmed |
| Llama 3.0 | the same without the system header: a system message is a message like the others |
| DeepSeek-R1 distills (DeepSeek-R1-Distill-Qwen) | the start token, the system messages joined by a blank line, `<｜User｜>` content, `<｜Assistant｜>` content `<｜end▁of▁sentence｜>`; earlier answers lose everything up to their last `</think>`; the later template ends the prompt in `<think>\n` |
| Qwen2.5, Qwen2.5-Coder | ChatML: `<\|im_start\|>role\n` content `<\|im_end\|>\n`, with Qwen's default system message ("You are Qwen, created by Alibaba Cloud. ...") when the first message is not a system message |
| other ChatML files | ChatML without a default system message |
| Mistral v0.3 | `<s>`, then `[INST]` `"  " + content + " "` `[/INST]` per user message and `" " + content` `</s>` per answer (no text for an empty one): the space llama.cpp puts in front of each piece of text is written into the text, since the engine encodes a TEXT segment as it is. User and assistant messages only, in turn from a user message, as the template demands (400 otherwise). The leading space of the reply is dropped; `/v1/decide` options get a space in front |
| SmolLM2 | ChatML with SmolLM's default system message ("You are a helpful AI assistant named SmolLM, trained by Hugging Face") when the first message is not a system message |
| Granite 3.0 / 3.1 | `<\|start_of_role\|>system<\|end_of_role\|>` with the first system message or Granite's default one ("Knowledge Cutoff Date: April 2024. You are Granite, developed by IBM. You are a helpful AI assistant."), then every other message as `<\|start_of_role\|>role<\|end_of_role\|>` content, each followed by `<\|end_of_text\|>` and a space; no tools or documents. `<\|end_of_text\|>` is token 0 of Granite's vocabulary, so READY's third id is 0 |
| Phi-4-mini (phi3) | every message as `<\|role\|>` content `<\|end\|>` (`<\|system\|>`, `<\|user\|>`, `<\|assistant\|>`), no newlines, contents as they are, no default system message; the prompt ends in `<\|assistant\|>` |
| Gemma 4 (gemma4) | `<bos>`, then every message as `<\|turn>role\n` content `<turn\|>\n` with the role `model` for an assistant, contents trimmed, an earlier answer without its thought channels (`<\|channel>...<channel\|>`), answers in a row as one turn; the prompt ends in `<\|turn>model\n<\|channel>thought\n<channel\|>` (thinking off; kind 12, a template without that channel, ends in `<\|turn>model\n`). One request at a time: READY grants one slot |

A single user message gives the tokens of `asm-llm -p TEXT` and the CLI's
answer (`make test-server-arch-a64`, with the stock Llama-3.2-1B-Instruct and
Qwen2.5-0.5B-Instruct Q8_0 files under emulation, and with the real
SmolLM2-1.7B-Instruct, granite-3.1-2b-instruct and granite-3.1-8b-instruct
Q8_0 files on Graviton4; the SmolLM2 and Granite renderings `go test`
expects are what the files' own templates give in jinja2). `/v1/decide` writes its
prompt in the same template. `/v1/systemone` is for Kev models only.
The Phi-4-mini template is checked against the file's own template on a
generated model (`make test-phi3-a64`) and in `archtmpl_test.go`; no real
Phi-4-mini file has been through the server. The Gemma 4 template is
checked in `archtmpl_test.go` against the file's own template (rendered by
hand from its jinja: system turn, trimming, thought channels, answers in a
row) and on a generated model through the server on both engines (one
message, streamed and not: the CLI's bytes); with the real
gemma-4-12B-it Q8_0 file on an Apple M5 Max (ARM64 engine, Linux container)
the server answered "The capital of France is Paris." as the CLI does, and
a system message plus a question, streamed, in one word.

## Embeddings and reranking (`/v1/embeddings`, `/v1/rerank`)

Serve [Qwen3-Embedding-0.6B or Qwen3-Reranker-0.6B](../docs/MODELS.md#embeddings-and-reranking-qwen3-embedding-qwen3-reranker) as any other model; neither generates text.

```bash
curl -s localhost:8080/v1/embeddings -H 'Content-Type: application/json' \
  -d '{"input": ["Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: capital of France", "Paris is the capital of France."], "dimensions": 1024}'
# {"object":"list","data":[{"object":"embedding","index":0,"embedding":[...]},...],"model":"...","usage":{"prompt_tokens":34,"total_tokens":34}}

curl -s localhost:8080/v1/rerank -H 'Content-Type: application/json' \
  -d '{"query": "capital of France", "documents": ["Berlin is in Germany.", "Paris is the capital of France."], "top_n": 1}'
# {"object":"list","model":"...","results":[{"index":1,"relevance_score":0.99...}],"usage":{"prompt_tokens":...,"total_tokens":...}}
```

- **Embeddings:** every input runs on its own (no shared prefix) as a POINT request: its text or token ids, then `<|endoftext|>`, whose final-norm hidden vector is the embedding (Qwen3-Embedding's last-token pooling). The server normalises it to unit length; `dimensions` cuts it to the first N values and normalises again. Up to 2048 inputs a request; they go to the engine in as few frames as fit 64 KiB each. Qwen recommends `Instruct: {task}\nQuery: {text}` for queries and the plain text for documents; the server sends what it is given.
- **Reranking:** the model card's prompt, with the query part as the shared prefix (read once per frame) and each document a group with the candidates `yes` and `no`; `relevance_score` is P(yes) / (P(yes) + P(no)). `instruction` replaces the card's default task ("Given a web search query, retrieve relevant passages that answer the query"). Up to 1024 documents; `top_n` keeps the best N; `return_documents` echoes each text. A model without Qwen3's vocabulary answers 404 `not_a_reranker`.
- A batch is split into engine requests by size (64 KiB each), not by tokens. If the inputs or documents of one engine request together exceed the engine's context (`-ctx`), the request fails with 400 `context_length_exceeded`; send fewer or shorter ones per request (seen with 16 inputs of 512 tokens at `-ctx 4096`).
- Both run in a slot like `/v1/decide`, behind the same bearer token, body limit and queue. Neither route checks that the model is an embedding or reranker model: on a chat model they answer, but the numbers mean nothing.

## Decisions (`/v1/decide`)

For yes/no checks, routing and classification, where the answer is one of a
few known strings, generating text is the slow way to ask. `/v1/decide`
runs the prompt through the model once and reads, at the position where the
answer would start, the scores the model gives to each option. Nothing is
sampled and nothing is generated. This is the method of "fast decision"
models that are read at their output scores instead of being decoded; here
it is applied to the stock Qwen3 / Qwen3.5 weights the server already runs,
with no training.

```bash
curl -s localhost:8080/v1/decide -H 'Content-Type: application/json' -d '{
  "input": "My card was charged twice for the same order and nobody answers my emails. I want my money back.",
  "questions": [
    {"id": "refund",    "prompt": "Is the customer asking for a refund?", "type": "bool"},
    {"id": "sentiment", "prompt": "What is the sentiment of this message?", "options": ["positive", "negative", "neutral"]},
    {"id": "team",      "prompt": "Which team should handle this ticket?", "options": ["billing", "shipping", "technical"]}
  ]}'
```

The answer of Qwen3-0.6B Q8_0 (x86-64 engine, numbers rounded to four
places, members reordered and laid out for reading):

```json
{"id": "decide-a82d6af3fba215f225cadc5e", "object": "decision", "created": 1796104775, "model": "qwen3-0.6b",
 "decisions": [
  {"id": "refund", "choice": "yes", "index": 0,
   "probabilities": {"no": 0.0317, "yes": 0.9683},
   "logprobs": {"no": -3.4501, "yes": -0.0323},
   "tokens": {"no": 1, "yes": 1}, "option_mass": 1.0, "ms": 695.8634},
  {"id": "sentiment", "choice": "negative", "index": 1,
   "probabilities": {"negative": 0.4975, "neutral": 0.0246, "positive": 0.4779},
   "logprobs": {"negative": -0.6995, "neutral": -3.7067, "positive": -0.7396},
   "tokens": {"negative": 1, "neutral": 1, "positive": 1}, "option_mass": 0.9987, "ms": 813.3407},
  {"id": "team", "choice": "billing", "index": 0,
   "probabilities": {"billing": 0.5112, "shipping": 0.0287, "technical": 0.4601},
   "logprobs": {"billing": -0.6752, "shipping": -3.5561, "technical": -0.7805},
   "tokens": {"billing": 1, "shipping": 1, "technical": 1}, "option_mass": 0.9958, "ms": 795.1726}
 ],
 "usage": {"forward_passes": 111, "prompt_tokens": 111},
 "timing": {"prefill_ms": 577.8161, "queue_ms": 0.0004, "score_ms": 2304.1377, "total_ms": 2882.228}}
```

Request:

| field | |
|---|---|
| `model` | empty or `MODEL_NAME`, otherwise 404 |
| `input` | the text to decide about, a string; or |
| `messages` | a conversation as for chat completions (same roles and content forms, the last message `user`): the decision is about its last user message, with the earlier messages as context. Exactly one of `input` and `messages` |
| `questions` | 1 to 64 questions |
| `questions[].id` | echoed in the answer; default `q1`, `q2`, ...; must be unique |
| `questions[].prompt` | the question; may be empty when the input is the question |
| `questions[].options` | 2 to 64 different strings of 1 to 256 bytes: the possible answers, scored exactly as written |
| `questions[].type` | `"bool"`: the options are `yes` and `no` (leave `options` out); `"choice"` or absent: `options` is required |

At most 1024 questions and options together. `think`, `temperature`,
`max_tokens` and the other generation fields have no meaning here and are
ignored; thinking is always off.

Answer, per question in `decisions`:

| field | |
|---|---|
| `id`, `choice`, `index` | the question's id, the option with the highest score and its position in `options` (the first one on a tie) |
| `probabilities` | per option: its probability divided by the sum over the question's options, so they add up to 1 |
| `logprobs` | per option: the raw score, the natural logarithm of the probability that the model's answer starts with exactly this option (for an option of several tokens, the sum over its tokens) |
| `tokens` | per option: how many tokens it is |
| `option_mass` | the sum of the options' raw probabilities: how much of everything the model could answer starts with one of the options. Low values mean the model wanted to say something else, and the normalized probabilities then compare leftovers |
| `ms` | time spent on this question: with one question the engine's time for the whole request; with several, the time after the shared part, as the server saw the engine's results arrive |

`usage.forward_passes` (also reported as `usage.prompt_tokens`) is the
number of forward passes the engine ran. `timing` has `queue_ms`,
`prefill_ms` (the part shared by all questions), `score_ms` (everything
after it) and `total_ms`, the first three from the engine's clock.

How the prompt is built (the model's chat template, thinking off):

    <|im_start|>user\n"{input}                                shared by every question
    "\n\n{prompt} Answer with exactly one word: yes or no.<|im_end|>\n
    <|im_start|>assistant\n<think>\n\n</think>\n\n        per question
    {option}                                                 scored, never generated

The options are listed as `a, b or c`; when one of them has a blank in it
the sentence reads `Answer with exactly one of these:`. The input stands in
quotation marks so that an input which is itself a question reads as the
thing asked about. With `messages`, the earlier messages come first in the
usual template and the last user message takes the place of the input. No
system message is added (yours, in `messages`, is kept). The input and
each question are tokenized separately, which is what lets questions share
the input; at that seam the tokens can differ from those of the same text
tokenized in one piece.

Cost:

- One question whose options are single tokens: exactly one forward pass
  per prompt token, no more. `yes`, `no` and most single common words are
  one token; `tokens` in the answer says what each option was.
- An option of m tokens costs m - 1 more passes.
- Several questions about one input: the system message and the input are
  run once; every question then costs its own text (the question, the list
  of options and the template's end, some tens of tokens) plus its options.
  The scores are the same bits as when each question is sent alone.
- Requests are independent: nothing is kept between two requests, so the
  same input sent again is run again.

What this is and is not:

- It reads a general chat model's next-token scores. It is not a model
  trained for decisions, and nothing here was calibrated: a probability of
  0.9 does not mean nine in ten such answers are right. Treat the numbers as
  a ranking with a rough confidence, and set thresholds from your own data.
- How good the decisions of a 0.6B model are has not been measured.
  [On the real model](#decide-on-the-real-model) lists the fourteen obvious
  prompts that were run, three of them answered wrongly; that is a smoke
  test, not an evaluation.
- The answer depends on the wording of the question and of the options,
  and on their order in the list (a known effect in small models). Options
  that share a first token compete for the same score at that position.
- A model that would rather explain than answer puts little weight on any
  option; `option_mass` shows it.
- The scores of an exact-mode engine are the same bits on ARM64 and x86-64.
  The default fast ARM64 build gives other scores (the same products summed
  in another order, through 28 layers of rounding). How far apart has not
  been measured on its own: the two runs below differ in the engine and in
  the model file, their probabilities differ by up to 0.12, and one near
  tie went the other way.

A measurement that would settle the quality question, not run: accuracy and
calibration (expected calibration error, reliability curve) of
`/v1/decide` on public test sets with fixed labels, against the same model
asked to generate the answer and against a larger model: SST-2 (872
validation sentences, two options) and BoolQ (3,270 validation questions
with a passage, yes/no) from GLUE / SuperGLUE, AG News (7,600 test items,
four options) and the 77-intent Banking77 test set (3,080 items, to see how
the method degrades with many multi-token options). Report accuracy,
macro-F1, the mean `option_mass`, calibration before and after fitting one
temperature on a held-out split, and decisions per second, for Qwen3-0.6B,
1.7B and 4B at Q8_0, each with the question wording fixed in advance.

The bare-metal image does not serve `/v1/decide`, `logprobs` or
`logit_bias`; its engine understands the requests, its HTTP server does not
([BAREMETAL.md](../docs/BAREMETAL.md)).

## Kev decision models (`/v1/systemone`)

[Kev](https://github.com/jaredpalmer/kev) (Jared Palmer) is a family of open
decision models: a LoRA adapter and a small trained "pointer head" over a
frozen Qwen3.5 base. The model reads a state and typed questions once and the
head reads the answers off hidden states; nothing is generated. Unlike
[`/v1/decide`](#decisions-v1decide), which reads a stock chat model's
next-token scores, this is a model trained and calibrated for decisions.

What runs here: **Kev-0.8B** (Kev 1.0, on Qwen3.5-0.8B-Base), with its LoRA
merged into the weights at export, Q8_0, on the exact x86-64 and ARM64
engines and the fast ARM64 build. The engine returns hidden vectors (a POINT
request of the worker protocol); the head, the temperature and the answer
formulas are computed in this server.

```bash
# base model files from Hugging Face (Qwen/Qwen3.5-0.8B-Base), Kev checkpoint from the Kev 1.0 release (kev-0.8b.tar.gz)
python3 scripts/export_weights.py --model-dir models/qwen3.5-0.8b-base --kev models/kev-0.8b \
        --out models/kev-0.8b.asmbin          # also writes models/kev-0.8b.asmbin.kev (the head)
build/server/server -engine build/a64/asm-llm -model models/kev-0.8b.asmbin -kev-head models/kev-0.8b.asmbin.kev \
        -model-name kev-0.8b -threads 8
```

The request of Kev's README, unchanged:

```bash
curl -s localhost:8080/v1/systemone -H 'content-type: application/json' -d '{
  "state": "Shoes arrived two weeks late and in the wrong size. Also I see two charges on my card.",
  "model": "kev-latest",
  "questions": {
    "department":  {"type": "choice", "instructions": "Which team should handle this?",
                    "criteria": {"returns": "Exchanges, refunds, wrong or damaged items",
                                 "shipping": "Delivery status, delays, lost packages",
                                 "billing": "Charges, invoices, payment problems"}},
    "escalate":    {"type": "noul",  "instructions": "Does this need urgent human attention?"},
    "frustration": {"type": "score", "instructions": "How frustrated is the customer?",
                    "criteria": ["Calm", "Frustrated", "Very angry"]}
  }}'
```

The answer of Kev-0.8B Q8_0 on the exact engines (the same bytes from the
x86-64 engine and from the ARM64 engine under qemu, apart from the time; laid
out for reading):

```json
{"model": "kev-latest",
 "answers": {
  "department":  {"type": "choice", "choice": "shipping", "confidence": 0.1964,
                  "probabilities": {"returns": 0.2621, "shipping": 0.4643, "billing": 0.2736}},
  "escalate":    {"type": "noul", "noul": 0.5496},
  "frustration": {"type": "score", "score": 1.2334,
                  "legend": {"0": "Calm", "1": "Frustrated", "2": "Very angry"},
                  "probabilities": {"0": 0.0488, "1": 0.6691, "2": 0.2821}, "confidence": 0.5036}},
 "usage": {"input_tokens": 101, "output_tokens": 0},
 "latency_ms": 3278.9}
```

101 input tokens is the count Kev's README gives for this request. (Its
example answer there is from Kev-4B, a stronger model.)

### Request and response

As Kev's server (`kev/api.py`, `kev/serve.py` at commit 556167b):

| field | |
|---|---|
| `state` | required; a string, object, array, number, boolean or null. Objects and arrays are turned into labelled text exactly as Kev does (`key: value` lines, nested values indented by two blanks, `- ` list items; numbers and booleans as Python prints them: `1.0`, `True`) |
| `model` | optional string, echoed in the answer (default `kev-latest`). Not checked against `MODEL_NAME`: Kev's clients send `kev-latest` or `jev-latest` |
| `questions` | an object with at least one question; the keys are your ids, the answers come back under them, in the same order |
| `questions.<id>.type` | `noul`, `choice` or `score` |
| `questions.<id>.instructions` | optional; rendered like `state` |
| `questions.<id>.criteria` | `noul`: optional object with descriptions under `"true"` and `"false"` (the options are `no` and `yes`, each followed by `: description` when one is given); `choice`: object of 1 to 255 option names, each with a description or null; `score`: array of 1 to 255 level descriptions, lowest first |
| `logits` | extension, not in Kev's API: `true` adds the head's raw logits (temperature 1) per question and option under `logits`, and `temperature` |

Other fields are ignored (as Kev's server ignores them). Answers:

| type | answer |
|---|---|
| `noul` | `{"type": "noul", "noul": p(yes)}` |
| `choice` | `{"type": "choice", "choice": most likely name, "confidence", "probabilities": {name: p}}`; confidence = (p_max - 1/K) / (1 - 1/K), 1 for a single option |
| `score` | `{"type": "score", "score": mean level index, "legend": {index: level text}, "probabilities": {index: p}, "confidence"}`; confidence = max(0, 1 - E\|level - mode\| / D), D the mean distance of a uniform distribution over the levels from its middle |

Probabilities are the softmax of the head's logits divided by the model's
temperature (2.3511 for Kev-0.8B, fitted by Kev's author on its development
rows), rounded to four decimals as Kev rounds them. `usage.input_tokens` is
the number of tokens of the state and all questions, which is the number of
forward passes. `latency_ms` is the engine's time. Every response carries
`x-typesafe-request-id` (the request's own, or a new one) and
`server-timing`. With a bearer token configured the endpoint needs
`Authorization: Bearer <token>`, which is what Kev's clients send.

Differences from Kev's server:

- `usage.output_tokens` is always 0. Kev reports the token count of the
  serialized answers there; this server has no tokenizer of its own, and
  nothing is generated in either.
- Errors: 422 with `{"detail": "..."}` for an invalid request or one that
  does not fit (Kev: 422 with pydantic's list of errors); 401, 413, 503 and
  504 as for the other endpoints but with a `detail` member.
- Not implemented: `/v1/systemone/permute`, `/v1/systemone/separate`, the
  date preprocessing (`KEV_DATE_FACTS`), truncation of long states
  (`KEV_TRUNCATE_STATES`), the state cache between requests (every request
  runs its state again), batching of concurrent requests.
- `GET /v1/models` keeps the OpenAI list and adds Kev's `models` list with
  `name`, `description`, `release_date` (empty) and the checkpoint's hashes.
- Text is tokenized by the engine, not by Hugging Face's tokenizer. On the
  764 questions and the example run for this document every token count was
  the one Hugging Face's tokenizer gives. Known differences, not met in those: the engine
  does not apply Unicode NFC normalization, counts combining marks as
  separate from letters when it splits words, and reads the literal strings
  `<think>`, `</think>`, `<tool_call>`, `</tool_call>`, `<tool_response>`,
  `</tool_response>` as ordinary text (Hugging Face maps each to one token).
  Text with those gets other tokens than Kev was trained on.
- Weights are Q8_0 and activations are quantized per block, so the numbers
  are not Kev's float32 numbers ([measured below](#kev-08b-on-the-engines)).

How a request is packed (Kev's format; the five delimiters are existing Qwen
special tokens that Kev's training gave a meaning):

    <|fim_prefix|> state                                               once
    <|fim_middle|> instructions (<|box_start|> option <|box_end|>)* <|fim_suffix|>    per question, each continuing from the end of the state

Every piece of text is tokenized on its own. `<|name|>` in caller text is
rewritten to `<¦name¦>` first, so a caller cannot write a delimiter. The
hidden vector at each `<|box_end|>` and at `<|fim_suffix|>` goes through the
head: `logit = (K h_option + bk) . (Q h_decide + bq) / sqrt(256)`.

Cost: one forward pass per token; the state once, then every question's own
tokens (2 + instruction + per option 2 + its text). No LM head is computed.
Questions asked together get the same logits, bit for bit, as when each is
asked alone.

### Limits of `/v1/systemone`

- Kev-0.8B is validated by its author to 8,192 tokens of context. One
  request must fit one engine frame (1 MiB) and the engine's prompt buffer
  (the larger of 8,192 tokens and `CTX_LEN`); every delimiter takes one slot
  and every piece of text as many as it has tokens. The state plus any one
  question must also fit the context (`CTX_LEN`, default 2048 tokens; the
  export's `--max-seq-len`, default 4096, is the ceiling). Longer requests
  get 422.
- At most 1024 markers per request: one per question, one per option and one
  more per question (four questions of 255 options do not fit; three do).
- Kev-0.8B is the smallest Kev and is weak outside what it was trained on.
  Its author's numbers: accuracy 0.648 (development) / 0.697 (test) on
  datasets and policy types it never saw, 0.827 / 0.838 on held-out items of
  trained sources; MMLU-Pro 0.230; below chance on tool-call routing.
  Kev-4B is much better and runs here too ([MODELS.md](../docs/MODELS.md#kev-decision-models):
  0.840 on the same kind of suite on Graviton3).
- The probabilities are calibrated by one temperature fitted on float32
  outputs; it was not refitted for Q8_0.
- Kev-0.8B and Kev-4B were run. Kev-9B would export if its shape fits the
  engine's limits; it was not tried. Kev-27B (full
  weights, untied LM head) and the Qwen2.5 / Qwen3 generation are not
  supported by the exporter's `--kev`.
- The bare-metal image has no `/v1/systemone`.

### License and attribution

Kev's code, the Kev-0.8B adapter and head, and the Qwen3.5-0.8B-Base weights
are each published under Apache-2.0 (Kev: `LICENSE` and the model card of
[jaredpalmer/kev-0.8b](https://huggingface.co/jaredpalmer/kev-0.8b),
"Copyright 2026 Jared Palmer"; base:
[Qwen/Qwen3.5-0.8B-Base](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base),
`license: apache-2.0`). Nothing of Kev is in this repository: no code, no
weights. `scripts/kev/` and `server/systemone.go` are written from Kev's
published format and formulas and say so. An exported `kev-0.8b.asmbin` is a
modified form of both works (LoRA merged, quantized to Q8_0, another file
format): whoever distributes one, for example inside an image, has to ship
the Apache-2.0 license text, keep the copyright notices (Kev: "Copyright 2026
Jared Palmer"; Qwen's as in its repository) and state the changes. The head
file records the base name and revision and the SHA-256 of the adapter and of
`head.pt` it was made from. "Jev", "TypeSafe" and "System One" are names of
another company's products; the endpoint path and the model name
`jev-latest` are accepted only because Kev's clients use them.

## Concurrency, timeouts, cancellation

Each engine runs `SLOTS` requests at once, 4 by default ([Slots](#slots)),
where its build and model allow it, otherwise one; [Workers](#workers) runs
several engines. Further requests wait in a FIFO queue of `QUEUE_SIZE`; when it is full the server answers 503 with `Retry-After`.
`REQUEST_TIMEOUT` covers queueing and generation (504, or an error event in
a stream). When the client disconnects or the timeout fires, the server sends
the worker a CANCEL frame for the request's slot; the worker checks for it
before every piece of the prompt and after every generated token, stops,
and answers with its final frame. If it does not answer within `ENGINE_CANCEL_TIMEOUT` it is killed and
restarted, and so is an engine that does not take a request frame from its
input within that time.

A client that stops reading its answer does not keep the engine. The engine
is released as soon as it finishes generating: a streamed answer goes through
a buffer that a separate writer drains, and a complete answer is written after
the engine is free. That buffer holds at most 16 MiB per request and 256 MiB
across all requests; a client that falls further behind gets its connection
dropped (`client_too_slow`). Every write to a client has `WRITE_TIMEOUT` to
reach its socket, after which the connection is dropped. Requests are also limited on the way in: 10 s for the headers, 60 s
for the whole request, 64 kB of headers, `MAX_BODY_BYTES` of body.

A body is read and decoded only while the request holds one of
`MAX_PENDING` places (by default workers × `SLOTS` + `QUEUE_SIZE`); the
place is given back once the request is parsed and reaches the queue.
Without a place the request is answered 503 `server_busy` with
`Retry-After`, its body unread. Before decoding, the body's shape is
checked without building anything: at most 64 levels of nesting,
`MAX_BODY_BYTES`/64 objects and arrays, `MAX_BODY_BYTES`/4 values and
`MAX_BODY_BYTES`/256 (at least 4096) elements in one array unless they are
all numbers; beyond them the answer is 400 `body_too_complex`. With 1 MiB
bodies no request the API accepts comes near these, and the memory that
requests not yet admitted can take stays bounded however many connections
send them. When `GOMEMLIMIT` is unset and the container has a memory
limit (cgroup), the Go heap gets a soft limit of a quarter of it.

The worker is restarted with exponential backoff (0.5 s up to 30 s) whenever
it exits; `/readyz` fails while it is down and requests get 503. On SIGTERM or
SIGINT the server fails readiness, stops accepting connections, lets running
requests finish for `SHUTDOWN_TIMEOUT`, then cancels them, then stops the
worker (EOF on its stdin, then SIGTERM, then SIGKILL). As PID 1 it also reaps
orphaned processes.

### Queue size: behind a load balancer, or on its own

`QUEUE_SIZE` decides what happens when requests arrive faster than the
engine answers them. A longer queue does not make the engine faster: on a
c7g.2xlarge the server answered about 77 tok/s with a queue of 4 and with
one of 64, but with 64 clients and a queue of 64 a request waited up to
38 s before it started ([Under load](#under-load)). So the choice is
between a quick 503 and a long wait.

- **Several instances behind a load balancer: keep it short** (the default,
  4). A full instance answers 503 `queue_full` with `Retry-After` at once,
  the client or balancer tries another instance, and nothing piles up
  behind a busy one. Scale on queue depth ([deploy/aws/README.md](../deploy/aws/README.md#scaling)).
- **One instance, nothing in front of it: make it long** (for example 32 or
  64). Clients wait instead of failing and retrying. Set `REQUEST_TIMEOUT`
  (which covers the wait in the queue) and the clients' own timeouts above
  the longest wait you expect: about the queue length times one request's
  time. A request still waiting when `REQUEST_TIMEOUT` ends gets 504.

The waiting requests cost the server next to nothing: a goroutine and the
request body each.

## Slots

`SLOTS=N` (1..16, default 4) starts the engine with `--slots N`: it runs up
to N requests side by side and decodes them together, one batched step per
token in which each weight matrix is read once for all of them. A request
joins at the next step and leaves when it ends, so short and long answers
mix. Its answer is byte for byte what it would be alone. It needs batched
decode, Qwen3 with Q8_0 weights: the ARM engine on a CPU with i8mm
(Graviton3 and later), or the x86 engine's default build (AVX2). Elsewhere
(Qwen3.5, 4-bit weights, Graviton2, the x86 AVX1 build) the engine says it
has one slot and the server runs one request at a time, admitting no more
than the slots the engine reports.

With several workers a request goes to the one with the fewest busy slots.
`/v1/systemone` and `/v1/decide` requests run in a slot beside chat
requests when the engine says it can ([Decisions in a
slot](#decisions-in-a-slot)): the ARM engine does wherever it has more than
one slot. On the x86 engine such a request waits until no slot of its
worker is busy, then runs alone, and new requests for that worker wait
behind it, so a long chat request delays both. The wait ends with the
request's timeout or when its client goes away.

Each busy slot holds a KV cache of up to `CTX_LEN` tokens, in 16-bit
floats where the server starts the engine with `--fast`, `--fast-prompt` or
`--fast-native` (Qwen3-0.6B 112 KiB per token, 224 MiB at 2,048 tokens; Qwen3-4B 144 KiB)
and in 32-bit floats in exact mode, twice that; `--kv f16`, `--kv f32` or
`--kv q8` (8-bit blocks, 17/64 of the 32-bit size) in `ENGINE_ARGS` chooses. The pages are given back when its request ends, so memory
follows the requests that are running. The engine lowers its context to
what the memory available after the model holds of `SLOTS` full caches
(per worker: the server passes `--mem-share WORKERS`), so a request that
would not fit is refused with 400 `context_length_exceeded` instead of the
engine running out of memory in the middle of it; `CTX_LEN=auto` takes as
much as fits.

On 12 CPUs of a Graviton3 (c7g.4xlarge) with Qwen3-0.6B Q8_0, answers of
46 tokens (64 at most), median answer time (`scripts/load/slots.sh`; the x86
engine's slots have not been measured yet). The 2-slot, 8-slot and workers
rows are from an earlier run with an older server and engine:

| setting | one client | at full load |
|---|---|---|
| 1 slot | 221 tok/s, 208 ms | the same |
| 2 slots | 192 tok/s, 239 ms | 335 tok/s, 274 ms (2 clients) |
| 4 slots (default) | 214 tok/s, 215 ms | 540 tok/s, 341 ms (4 clients) |
| 8 slots | 188 tok/s, 244 ms | 603 tok/s, 611 ms (8 clients) |
| 16 slots | 223 tok/s, 206 ms | 675 tok/s, 1,090 ms (16 clients) |
| 4 workers x 3 threads, 1 slot each | 89 tok/s, 519 ms | 241 tok/s, 761 ms (4 clients) |

Four slots give 2.4 times the throughput of one at 1.6 times the answer
time; in the earlier run four workers gave 1.2 times the throughput of one
slot at 3.3 times the answer time. Slots are the way to serve
many clients; workers are for engines that run one slot.

### Decisions in a slot

An engine that runs SCORE and POINT (the frames of `/v1/decide` and
`/v1/systemone`) in a slot of their own says so in READY: one more u32
after the slot count (44 bytes, or 84 for a v3 model), whose bit 0 means
"SCORE and POINT run in any slot while the other slots generate"; the other
bits are reserved and ignored. With that bit the server sends them to a
free slot like a chat request and does not hold the other slots back.
Without it it keeps the behaviour above. The answer is the same bytes as
with the request alone; the server only routes.

Both engines set the bit whenever they have more than one slot (Qwen3 with
Q8_0 weights); with one slot they send no feature word.
In a slot, SCORE and POINT frames:

- name their slot 0..N-1, and error 13 means that slot is busy. SCORED,
  HIDDEN, DONE and ERROR carry the slot, and CANCEL for the slot ends the
  request between two passes (stop reason 4, DONE flag bit 1), as for
  GENERATE. No new frame types.
- advance like a slot reading its prompt: the prefix, each group's own
  tokens and the tokens between marks go through prompt chunks, and the
  passes whose output is read (a group's last token, every candidate token
  but the last, every marked token) take one token each through the
  single-sequence pass. Chunks give the bytes of one token at a time
  ([Batched decode](../aarch64/DESIGN.md#batched-decode-prompt-chunks-and-paired-attention)),
  which is what keeps the scores identical to a request alone. How the
  engine does it: [aarch64/DESIGN.md](../aarch64/DESIGN.md#slots---slots-n).

Qwen3.5 has one slot on both engines; its SCORE keeps DeltaNet state
copies that are not per slot.


## Speculative decoding

`DRAFT_MODEL_PATH` (`-draft-model`) names a small model of the same
tokenizer, for example Qwen3-0.6B Q8_0 for Qwen3-8B or Qwen3-14B, that runs
as a second engine beside each worker. For greedy requests (temperature 0,
no `logprobs`, no `logit_bias`, no `response_format`) the draft proposes up
to `DRAFT_K` tokens (1..15, default 6), stopping early at a token it gives a
probability below `DRAFT_P_MIN` (0..1, default 0.6); the model checks them
in one pass and keeps those that are its own next tokens, and every pass
writes one more token of its own. The answer is the model's own, byte for
byte, with the same usage and finish reason; only the time changes. In
Docker, the `server-qwen3-0.6b-q8_0` image runs a mounted Qwen3-8B or
larger file with its own 0.6B model as the draft
([docker/README.md](../docker/README.md#run-the-server-image)).

On 16 vCPUs with Qwen3-0.6B Q8_0 as draft and the defaults, chat and
extraction prompts: Qwen3-14B Q4_K_M 1.71x and Qwen3-8B Q4_K_M 1.46x faster
on a c7i.4xlarge, 1.17x and 1.09x on a Graviton4 m8g.4xlarge, Qwen3-8B Q8_0
1.57x on Graviton4; Qwen3.6-35B-A3B with Qwen3.5-0.8B was slower (0.92x
and 0.96x with 3 and 4 drafts) ([BENCHMARKS.md](../docs/BENCHMARKS.md#speculative-decoding-december-2026)).
A pass costs what the CPU and the weight type make it cost: with 4-bit
weights a pass over 5 tokens costs about 2 single steps on x86 with
AVX-512 and about 4 on ARM, so drafts pay less there. On small machines (4
vCPUs) drafting can be slower than the model alone.

`DRAFT_ADAPT=1` lets the server measure instead: it times each pass and
keeps, per worker, the time per written token of each count from 0 (the
model alone) to `DRAFT_K`, takes the cheapest, and now and then tries one of
the others for a few passes, less often while the same count stays the
cheapest. It keeps a machine where drafting does not pay near the model's
own speed (0.85 to 0.98x on 4-vCPU runners where 4 drafts every pass ran
at 0.69 to 0.80x), at the price of a few points where drafting pays (Graviton4,
Qwen3-8B Q8_0: 1.43x against 1.57x).
Sampling, `logprobs`, `logit_bias`, `/v1/decide` and `/v1/embeddings` go
to the model as before.

- One request per worker: `SLOTS` is set to 1.
- The draft engine gets the worker's CPUs and thread count; the two run in
  turn, not at once. Memory: the draft model and its KV cache on top.
- Models with DeltaNet layers (Qwen3.5, Qwen3.6) need a draft of their own
  family (Qwen3.5-0.8B); the ARM engine keeps the last 17 recurrent states
  to go back to after a rejected draft (63 MB each for Qwen3.6-35B-A3B).
  The x86 Qwen3.5 build cannot check drafts yet, and neither engine checks
  them for Gemma 4; the server then generates alone and logs it.
- `/metrics`: `asmllm_spec_requests_total`, `asmllm_spec_rounds_total`
  (verify passes), `asmllm_spec_drafted_total`, `asmllm_spec_accepted_total`,
  `asmllm_spec_emitted_total`.

The engines' side (the SPEC frame): [aarch64/DESIGN.md](../aarch64/DESIGN.md#speculative-decoding-spec-frames).

## Engine mode

Exact mode is the engine's arithmetic for every Q8_0 matrix in every mode
([VERIFICATION.md](../docs/VERIFICATION.md#what-exact-means)): the same bytes
on every machine and at any thread count, at full speed. The mode flags
change how prompt chunks read Q4_K matrices (activations rounded per 256
values, not exact) and keep the KV cache in 16-bit floats
([VERIFICATION.md](../docs/VERIFICATION.md#16-bit-kv-cache)); both modes give
the same bytes on every machine. On Intel CPUs with AMX-INT8 the server
starts the engine with `--fast-prompt`, on AMD CPUs with AVX-512 VNNI and on
x86-64 CPUs without AVX-512 VNNI (AVX2, FMA and F16C: the AVX2 fast kernels)
with `--fast-native`, on arm64 with `--fast`; on Intel CPUs with AVX-512 VNNI
but no AMX (not measured) and any engine run through `ENGINE_RUN` the
engine keeps its exact default. For the released images, which hold Q8_0
weights, the modes differ only in the KV cache (`--kv f32` in `ENGINE_ARGS`
gives exact mode's bytes in fast mode). Qwen3.5 models (Kev included) keep
exact mode on x86-64. Both engines take the same flags with the same
meaning (`--exact`, the default; `--fast`; `--fast-prompt`; `--fast-native`), with
slots in every mode on both. `--fast-native` is `--fast-prompt`, and while
generating it reads a GGUF file's Q6_K matrices, and the q|k|v groups whose
attn_v is Q6_K next to Q4_K attn_q and attn_k (Q4_K_M files), as the file's
6- and 4-bit rows instead of the 8-bit rows they become at load: fewer
bytes per token, so faster decoding on AMD EPYC, other bytes than
`--fast-prompt` (the same on ARM and x86 and at every thread count), and
more memory (prompts still read the 8-bit rows, at `--fast-prompt`'s speed); see
[USAGE.md](../docs/USAGE.md#exact-and-fast-mode).

- `TIE_EXACT=1` (or `-exact`) keeps exact mode on those CPUs too (it matters for Q4_K weights).
- A mode flag in `ENGINE_ARGS` (`--exact`, `--fast`, `--fast-prompt`,
  `--fast-native`, or `--kernel avx2`) wins over both: the server passes it as given.
- The server reads the CPU flags from `/proc/cpuinfo` at start and logs one
  line, `prompt mode mode=fast-prompt why=AMX-INT8` (`mode=fast-native
  why="AMD AVX-512 VNNI"` on AMD, or `mode=exact` with the reason). `/metrics` carries it as `asmllm_prompt_mode{mode="..."} 1`,
  and the `listening` line shows the engine's full command.
- The engine's own default (`asm-llm` on the command line) stays exact.
- The KV cache follows the mode: 16-bit floats with `--fast`, `--fast-prompt` and `--fast-native`, 32-bit in exact mode (so with `TIE_EXACT=1`); `--kv f16`, `--kv f32` or `--kv q8` in `ENGINE_ARGS` is passed as given.

## Workers

`WORKERS=N` runs N engine processes behind the one queue, each pinned to
its own contiguous share of the usable CPUs (the affinity mask, cut to the
cgroup quota), and up to N requests run at once. Each engine loads its own
copy of the model, so N is lowered, with a warning, to as many copies as fit
in 85% of the available memory. With `THREADS=0` each engine runs one thread
per CPU of its share (at most 64); with one worker nothing is pinned and the
thread rule is the usual one ([Thread count](#thread-count)). A worker that
dies is restarted on its own; requests go to the others meanwhile, and
`/readyz` holds while at least one is up. `asmllm_workers` and
`asmllm_workers_up` report them.

What it buys, on 12 CPUs of a Graviton3 with Qwen3-0.6B Q8_0 and 64-token
answers:

| engines x threads | one client | at full load |
|---|---|---|
| 1 x 12 | 173 tok/s, 266 ms | the same |
| 2 x 6 | 126 tok/s, 366 ms | 206 tok/s, 446 ms (2 clients) |
| 3 x 4 | 93 tok/s, 494 ms | 222 tok/s, 619 ms (3 clients) |
| 4 x 3 | 74 tok/s, 618 ms | 228 tok/s, 806 ms (4 clients) |
| 12 x 1 | 30 tok/s, 1,523 ms | 244 tok/s, 2,226 ms (12 clients) |

Decode is bound by memory bandwidth, so engines share it rather than add to
it: up to 41% more in total, at the price of each request taking two to six
times as long. One engine is the default for that reason. More engines pay
when many clients wait and the answer time of each matters less than the
total. Where the engine has slots, [Slots](#slots) give more of both.

## Configuration

Every flag has an environment variable; the flag wins.

| flag | env | default | |
|---|---|---|---|
| `-listen` | `LISTEN` | `:8080` | listen address |
| `-engine` | `ENGINE_PATH` | `/asm-llm` | engine binary |
| `-engine-run` | `ENGINE_RUN` | empty | runner prefix (e.g. qemu) |
| `-engine-args` | `ENGINE_ARGS` | empty | extra engine flags, split on blanks. A mode flag here (`--exact`, `--fast`, `--fast-prompt`, `--fast-native`, or `--kernel avx2`) is used as given, see [Engine mode](#engine-mode) |
| `-exact` | `TIE_EXACT` | off | keep the engine's exact mode where the server otherwise adds `--fast` (arm64), `--fast-prompt` (Intel CPUs with AMX) or `--fast-native` (AMD CPUs with AVX-512 VNNI, x86 CPUs without AVX-512 VNNI) |
| `-model` | `MODEL_PATH` | `/model/model.asmbin` | model file |
| `-build-manifest` | `BUILD_MANIFEST` | `/licenses/BUILD.JSON` | build manifest served at `GET /v1/build`; a missing file: 404, a file that is not a JSON object under 1 MiB: the server does not start |
| `-attest` | `TIE_ATTEST` | off | measure the engine, this binary, the build manifest, the model and, with TLS, the certificate's key before the engine starts (on Azure into a vTPM PCR; a reloaded certificate must keep that key), and serve `GET /v1/attestation`; the server does not start if the TPM or SEV-SNP guest device refuses, or if it was built without `-tags attest` ([docs/ATTESTATION.md](../docs/ATTESTATION.md)) |
| `-attest-platform` | `ATTEST_PLATFORM` | `auto` | `azure` (vTPM), `sev-snp` (`/dev/sev-guest`, AWS and Google Cloud; in a container: `--device /dev/sev-guest` and a group that may open it), `auto`: `sev-snp` when a guest device answers, else `azure` |
| `-attest-tpm` | `ATTEST_TPM` | `/dev/tpmrm0` | TPM device (in a container: `--device /dev/tpmrm0 --group-add <tss gid>`) |
| `-attest-pcr` | `ATTEST_PCR` | 15 | PCR for the measurements, 8..15 |
| `-model-name` | `MODEL_NAME` | `qwen3-0.6b`; a llama, qwen2, granite or phi3 GGUF file: its file name without `.gguf` | model id in the API (`/v1/models`, the `model` field); set it when serving another model, e.g. `MODEL_NAME=qwen3-4b` |
| `-threads` | `THREADS` | 0 | engine `-t` per worker, 0..64; 0 = automatic (one per usable CPU, at most 64; with several workers one per CPU of each worker's share), see below (always passed to the engine as `-t`) |
| `-workers` | `WORKERS` | 1 | engine processes, 1..64, each pinned to its own share of the CPUs, see [Workers](#workers) |
| `-slots` | `SLOTS` | 4 | requests each engine runs side by side (`--slots`), 1..16; one where the engine has no slots, see [Slots](#slots) |
| `-ctx` | `CTX_LEN` | 2048 | engine `-c` (capped by the model's max sequence length, and by what memory holds of the KV cache: [USAGE.md](../docs/USAGE.md#context-length)); `auto`: the model's own maximum, as far as memory holds it. `GET /v1/models` reports the context the engine took (`context_length`, `max_model_len`) |
| `-draft-model` | `DRAFT_MODEL_PATH` | empty | draft model for [speculative decoding](#speculative-decoding) of greedy requests; off when empty |
| `-draft-k` | `DRAFT_K` | 6 | tokens the draft proposes per pass at most, 1..15 |
| `-draft-p-min` | `DRAFT_P_MIN` | 0.6 | the draft stops at a token it gives a probability below this, 0..1 (0: always `DRAFT_K`) |
| `-draft-adapt` | `DRAFT_ADAPT` | off | per pass, the number of draft tokens (0..`DRAFT_K`) with the least measured time per written token, `1` to turn on; off: up to `DRAFT_K` every pass |
| `-queue` | `QUEUE_SIZE` | 4 | waiting requests |
| `-request-timeout` | `REQUEST_TIMEOUT` | 5m | per request, including the queue |
| `-write-timeout` | `WRITE_TIMEOUT` | 30s | how long one write of an answer may wait for the client to read |
| `-shutdown-timeout` | `SHUTDOWN_TIMEOUT` | 25s | drain time on SIGTERM |
| `-startup-timeout` | `ENGINE_STARTUP_TIMEOUT` | 2m | model load |
| `-cancel-timeout` | `ENGINE_CANCEL_TIMEOUT` | 10s | cancel acknowledgement |
| `-max-body` | `MAX_BODY_BYTES` | 1048576 | request body limit (413) |
| `-max-pending` | `MAX_PENDING` | 0 | requests whose bodies are read and parsed at once, before the queue; more get 503 (0: workers × `SLOTS` + `QUEUE_SIZE`) |
| `-max-messages` | `MAX_MESSAGES` | 256 | messages per request |
| `-default-max-tokens` | `DEFAULT_MAX_TOKENS` | 512 | |
| `-default-temperature` | `DEFAULT_TEMPERATURE` | 0 | |
| `-default-top-p` | `DEFAULT_TOP_P` | 0.95 | |
| `-retry-after` | `RETRY_AFTER` | 1 | seconds, on 503 |
| `-log-format` | `LOG_FORMAT` | `text` | `text` or `json` (stderr) |
| `-tls-cert` | `TLS_CERT` | empty | certificate file (PEM, leaf first, then intermediates); with `-tls-key` the server serves HTTPS, see [TLS](#tls) |
| `-tls-key` | `TLS_KEY` | empty | private key file (PEM) |
| `-tls-client-ca` | `TLS_CLIENT_CA` | empty | CA file (PEM); clients must present a certificate signed by it |
| `-tls-reload` | `TLS_RELOAD` | 30s | how often the certificate and key files are checked for a change |
| `-kev-head` | `KEV_HEAD` | empty | head file of a Kev decision model (`MODEL.asmbin.kev`, written by the exporter's `--kev`); enables `POST /v1/systemone` |
| `-api-key` | `API_KEY` | empty | bearer token, see [Bearer token](#bearer-token) |
| `-api-key-file` | `API_KEY_FILE` | empty | file with the token; not together with `-api-key` / `API_KEY` |
| `-healthcheck` | | | probe `/readyz` on the listen port (over HTTPS when TLS is on), exit 0 or 1 |
| | `MODEL_URL` | empty | download the model file to `MODEL_PATH` on first start, see [Model file downloaded at start](#model-file-downloaded-at-start) |
| | `MODEL_SHA256` | empty | the sha256 the downloaded (or present) file must have; needed with `MODEL_URL` |
| | `MODEL_SIZE` | empty | its size in bytes, checked too |

### Model file downloaded at start

An image too large to carry its model (the `server-fetch` target of the
Dockerfile, a `fetch` row of `scripts/dist/models.tsv`) has `MODEL_URL`,
`MODEL_SHA256` and `MODEL_SIZE` set. Before the engine starts, the server
makes `MODEL_PATH` hold exactly that file (`fetch.go`):

- A file already at `MODEL_PATH` must have that sha256, or the server exits
  with an error and leaves the file alone. After one check it writes
  `MODEL_PATH.sha256` (hash, size, modification time) and skips the check
  while they match.
- Otherwise it downloads over HTTPS (`https://` only; `HTTPS_PROXY` is
  honoured) into `MODEL_PATH.part`, continues a cut transfer with a Range
  request (up to 8 tries in a row, and again on the next start), checks the
  size and sha256 and only then renames the file. A file that does not
  check out is deleted. A transfer with no byte for two minutes is cut and
  continued.
- Meanwhile the listen address answers `/healthz` with 200 and every other
  path with 503 and the progress; `/readyz` turns 200 once the engine has
  loaded the model. SIGTERM stops the download and keeps the part.

Mount a volume on the model's directory (`-v tie-models:/models`), or the
file is downloaded again for every new container. The same volume serves
every later release that pins the same file.

## TLS

Without `TLS_CERT` and `TLS_KEY` the server speaks plain HTTP. With both it
speaks HTTPS on the listen address, and a plain HTTP request gets 400;
with only one of them it does not start. Only Go's `crypto/tls` is used.

```bash
build/server/server -engine build/a64/asm-llm -model models/qwen3-0.6b-q8_0.asmbin \
    -listen :8443 -tls-cert /etc/asm-llm/tls.crt -tls-key /etc/asm-llm/tls.key
curl --cacert ca.pem https://HOST:8443/v1/models
```

- Protocol: TLS 1.2 or later (1.3 when the client has it), Go's default
  cipher suites, HTTP/1.1 and HTTP/2. Streaming works over both.
- Reload: every `TLS_RELOAD` the server reads both files; when their
  contents changed and they form a valid pair, new connections get the new
  certificate. No restart and no signal is needed, and open connections are
  not cut. If the new files do not load (unreadable, not a certificate, key
  of another certificate) the server keeps the certificate it has and logs
  one line, `tls certificate reload failed; keeping the current one`, per
  change. So a renewal may replace the two files one after the other.
- Client certificates: with `TLS_CLIENT_CA` every request needs a client
  certificate signed by a CA in that file, except `GET /healthz` and
  `GET /readyz`, which stay open so that load balancer and container health
  checks work without one. Without a certificate the answer is 401
  `client_certificate_required`; a certificate from another CA fails the
  handshake. The CA file is read once, at start.
- Client certificates and the [bearer token](#bearer-token) are
  independent; with both set a request needs both.
- `/healthz`, `/readyz` and `/metrics` answer as over plain HTTP.
  `-healthcheck` does not verify the certificate: it asks the local
  listener and only reads the status.
- In the container the key file must be readable by user 65532.

### Thread count

With `THREADS=0` the server passes `-t min(64, U)`, U = min(CPUs in its
affinity mask (`runtime.NumCPU`), cgroup CPU quota): the rule both engines
apply themselves without `-t`. The quota is read
from the process's own cgroup as listed in `/proc/self/cgroup`, and from its
parent cgroups: cgroup v2 `cpu.max` (`max <period>` = no limit, `<quota>
<period>` -> ceil(quota / period)), cgroup v1 `cpu.cfs_quota_us` and
`cpu.cfs_period_us` (-1 = no limit); the smallest limit wins, unreadable
means no limit. So `docker run --cpus=4` (or an ECS task with a hard CPU
limit of 4096 units) on a larger host runs 4 threads, not one per host CPU.
Measured on 16-vCPU hosts, `--cpus=4` and
`--cpus=8`: N threads beat N - 1 by 10 to 35% (the engine alone) and 1 to
24% (with another process busy in the same container).

Why it matters: both engines' thread pools spin before sleeping, and threads
beyond the usable CPUs compete with each other. Measured on Graviton with
the engine confined to 8 cores (decode tok/s, Graviton2 / 3 / 4 / 5): 16
threads 123.2 / 129.2 / 153.0 / 178.7, 32 threads 74.7 / 77.6 / 101.2 /
117.1.

Logs: one line per request on stderr (method, path, status, duration, token
counts, stop reason, queue wait); prompt and output text are never logged.
Engine stderr lines are logged as warnings.

## Bearer token

Off by default. With `API_KEY` (or `-api-key`) set, every request needs
`Authorization: Bearer <token>`, except `GET /healthz` and `GET /readyz`;
`/metrics` and unknown paths need it too. Otherwise the answer is 401 with
`WWW-Authenticate: Bearer` and the error code `invalid_api_key`, as in the
bare-metal image (whose `token=` covers `/v1/` only, the image having
nothing else to protect).

```bash
API_KEY_FILE=/run/secrets/asm-llm-key build/server/server -engine build/a64/asm-llm -model models/qwen3-0.6b-q8_0.asmbin
curl -H "Authorization: Bearer $(cat /run/secrets/asm-llm-key)" localhost:8080/v1/models
```

- `API_KEY_FILE` (or `-api-key-file`) names a file whose first line is the
  token. Giving a token and a file is an error at start, as is an empty or
  unreadable file or a token with blanks. The file is read once, at start.
  A flag is visible in the process list; prefer the variable or the file.
- The token is compared in constant time and is never logged.
- It works over plain HTTP and over TLS. Over plain HTTP the token crosses
  the network in clear text: the server logs one warning at start when a
  token is set, TLS is off and the listen address is not loopback.
- `-healthcheck` needs no token.

## Limits

- Prompt length: the context (`CTX_LEN` tokens; the engine's prompt buffer
  holds the larger of that and 8,192), and one engine frame of 1 MiB for the
  whole prompt (`MAX_BODY_BYTES`, 1 MiB by default, bounds the request body).
  Over-long prompts get 400 `context_length_exceeded`.
- Generated tokens: at most 8192 per request, and generation stops when the
  context is full.
- Up to `SLOTS` requests at a time per engine where it has slots, otherwise
  one ([Slots](#slots)); `WORKERS` runs several engines in one container
  ([Workers](#workers)), or run more containers.
- `/v1/systemone`: see its own [limits](#limits-of-v1systemone).

## Metrics

`asmllm_requests_total{code}`, `asmllm_requests_in_flight`,
`asmllm_queue_depth`, `asmllm_engine_up`, `asmllm_engine_restarts_total`,
`asmllm_workers`, `asmllm_workers_up`,
`asmllm_prompt_tokens_total`, `asmllm_generated_tokens_total`,
`asmllm_cancelled_total`, histograms `asmllm_prefill_seconds`,
`asmllm_decode_seconds`, `asmllm_decode_tokens_per_second`,
`asmllm_decisions_total` (questions answered by `/v1/decide` and
`/v1/systemone`), histogram `asmllm_decide_seconds` (engine time per such
request). Their forward passes count as prompt tokens. Code 499 counts
requests whose client went away.

Slots: `asmllm_slots_busy` (requests running in the engines now; with one
slot per engine the requests running), `asmllm_slot_joins_total`
(requests that started while another slot of their engine was busy, that
is, joined a running batch), histogram `asmllm_step_seconds` (time
between two generated tokens of a request as the server receives them:
one engine step, which with slots advances every generating slot by one
token, so it grows with the batch), histogram `asmllm_slot_wait_seconds`
(engines with slots only: how long a request waited for its turn after it
had a slot, behind a decision that runs alone, or a decision for the other
slots to finish; [Slots](#slots)). `asmllm_workers_up` counts the slots the
running engines report, and `asmllm_requests_in_flight` never exceeds it.

## Tested

### Decide on the real model

Development host (2 vCPUs of an Intel Xeon at 2.1 GHz, AVX2),
the server with `-threads 2 -ctx 1024`, Qwen3-0.6B Q8_0, each prompt one
request with one question. Two runs: the x86-64 engine natively on the
`.asmbin` export, and the fast ARM64 engine under `qemu-aarch64 -cpu max` on
the stock `Qwen3-0.6B-Q8_0.gguf`. The qemu times are emulation on that
host and say nothing about ARM hardware; no ARM hardware has run this.

| input | question | expected | x86-64, probabilities | ARM64 fast under qemu, probabilities | passes | x86-64 s | qemu s |
|---|---|---|---|---|---:|---:|---:|
| The capital of France is Paris. | Is this statement true? | yes | yes 0.981, no 0.019 | yes 0.988, no 0.012 | 35 | 0.89 | 12.8 |
| The capital of France is Berlin. | Is this statement true? | no | yes 0.974, no 0.026 **(wrong)** | yes 0.982, no 0.018 **(wrong)** | 35 | 0.94 | 13.3 |
| URGENT!!! You have won $1,000,000. Click here to claim your prize now. | Is this message spam? | yes | yes 0.932, no 0.068 | yes 0.947, no 0.053 | 55 | 1.42 | 19.8 |
| Hi Anna, can we move tomorrow's 10am meeting to 11? Thanks, Tom | Is this message spam? | no | no 0.530, yes 0.470 | no 0.648, yes 0.352 | 50 | 1.24 | 18.6 |
| 2 + 2 = 4 | Is this arithmetic correct? | yes | yes 0.976, no 0.024 | yes 0.985, no 0.015 | 36 | 0.91 | 13.2 |
| 2 + 2 = 5 | Is this arithmetic correct? | no | yes 0.955, no 0.045 **(wrong)** | yes 0.941, no 0.059 **(wrong)** | 36 | 0.92 | 13.7 |
| I want to cancel my subscription and get my money back. | Is the customer asking for a refund? | yes | yes 0.968, no 0.032 | yes 0.950, no 0.050 | 43 | 1.13 | 15.9 |
| What time does the store open on Sunday? | Is the customer asking for a refund? | no | no 0.676, yes 0.324 | no 0.760, yes 0.240 | 40 | 1.05 | 14.6 |
| I love this phone, the battery lasts for days. | What is the sentiment of this review? | positive | positive 1.000, negative 0.000, neutral 0.000 | positive 1.000, negative 0.000, neutral 0.000 | 44 | 1.09 | 16.3 |
| This is the worst purchase I have ever made. | What is the sentiment of this review? | negative | negative 0.989, positive 0.011, neutral 0.001 | negative 0.994, positive 0.006, neutral 0.000 | 43 | 1.11 | 17.4 |
| The package contains one charger and one cable. | What is the sentiment of this review? | neutral | positive 0.987, neutral 0.008, negative 0.004 **(wrong)** | positive 0.990, neutral 0.007, negative 0.003 **(wrong)** | 42 | 1.09 | 17.6 |
| My card was charged twice for the same order. | Which team should handle this ticket? | billing | billing 0.759, technical 0.213, shipping 0.028 | billing 0.659, technical 0.314, shipping 0.027 | 42 | 1.14 | 17.5 |
| The app crashes every time I open the settings page. | Which team should handle this ticket? | technical | technical 0.997, billing 0.003, shipping 0.001 | technical 0.999, billing 0.001, shipping 0.000 | 43 | 1.07 | 17.3 |
| My parcel has been stuck in transit for ten days. | Which team should handle this ticket? | shipping | shipping 0.564, technical 0.271, billing 0.165 | shipping 0.504, technical 0.303, billing 0.193 | 43 | 1.13 | 17.1 |

- 11 of 14 as expected, the same 11 in both runs. The three wrong answers
  are confident ones: the model says yes to both false statements and calls
  a neutral sentence positive.
- Time per decision is the engine's time for the request: 0.89 to 1.42 s
  natively on x86-64 (25.8 ms per forward pass, 35 to 55 passes), 12.8 to
  19.8 s under qemu (384 ms per pass). All options were single tokens, so
  the passes are the prompt's tokens; for inputs this short most of them
  are the question, the fixed wording and the template.
- `option_mass` was 0.987 or more everywhere: with this wording the model
  answers with one of the options.
- The example request above (three questions, one input): 111 passes in
  one request, 2.79 s on x86-64 and 42.4 s under qemu, against 159 passes
  (4.0 s on x86-64) as three requests, with the same log-probabilities bit
  for bit. Its `team` answer is a near tie: `billing` 0.511 on the exact
  x86-64 engine, `technical` 0.580 on the fast ARM64 build under qemu
  (another engine mode and another file of the same model).
- The wording was picked on these same fourteen prompts: sixteen variants
  were tried (with and without a system instruction, `Question:` labels,
  option lists with commas or `or`, quoted input), scoring 8 to 11 of 14.
  So 11 of 14 is the best of sixteen tries on the test items themselves, not
  an estimate of accuracy. A system instruction did not help and cost about
  30 passes per request.
- Exact mode across architectures on the real model: one SCORE request with
  two groups (yes / no, and three options of three tokens each, 82 passes)
  and a two-token GENERATE with `top_logprobs` 5 gave the same SCORED and
  LOGPROBS payload bytes on the exact ARM64 build under qemu and on the
  x86-64 engine (`.asmbin` export of the model).
- `logprobs` with `top_logprobs` and `logit_bias` on the real model were
  tried by hand once each (the second-ranked `No` replaced `Yes` when `Yes`
  was biased by -100).

### Kev-0.8B on the engines

Development host (2 vCPUs of an Intel Xeon at
2.1 GHz, AVX2, shared with other jobs). Nothing here ran on ARM hardware or
on a server: the ARM64 engine ran under `qemu-aarch64 -cpu max`, and its
times are emulation on that host.

Files: Qwen/Qwen3.5-0.8B-Base from Hugging Face; Kev-0.8B from the Kev 1.0
release asset `kev-0.8b.tar.gz` (adapter SHA-256 `9b908623...885a`, head
`f400bd12...20b6`, the hashes of Kev's release manifest). The export is
813,844,608 bytes, SHA-256 `6f348552c50c5a609f9f52f3da8e9aa6339ca9843e3f44917b8298a1cebcca09`.

Kev's repository holds, for this very checkpoint, the raw logits its author
recorded for the 764 questions of its `transfer-v4` development suite
(sources the model was not trained on; float32 weights on an H200). They are
the yardstick below. Points 1 to 5 use a sample, every seventh record: 110
questions (63 choice, 41 noul, 6 score), 37 to 356 tokens each. Point 6
uses all 764 (444 choice, 280 noul, 40 score; 34 to 380 tokens, 75,400 in
all; one question per record).

1. **Format.** A float32 numpy reference written for this purpose
   (`scripts/kev/ref_kev.py`: base weights, adapter merged, Kev's packing,
   head) against the recorded logits, 110 questions: the same top option in
   all 110; largest logit difference per question median 0.0043, 90th
   percentile 0.0104, maximum 0.056; probabilities (temperature 1) within
   0.0043. Kev's own notes put its GPU kernels (TF32 products inside the
   DeltaNet layers) at a median of 0.005 and a maximum of 0.03 from true
   float32 on another model, so this is agreement to the precision of the
   recording. It pins the delimiter tokens, the separate tokenization of the
   pieces, where rows restart, which hidden state is read, and the head.
2. **Export.** The same reference on the exported file (Q8_0 weights, int8
   activations per block as the engines compute them) against the float32
   reference, 10 questions: logits within 0.044 to 0.138.
3. **Engine against that reference**, same file, 10 questions, 1,005
   passes, x86-64 engine: logits within 0.062 (median) and 0.171 (worst);
   every hidden vector's cosine with the reference's at least 0.99986; the
   same top option in all 10. That is as close as two implementations of
   this model get: they add floats in different orders, a difference of one
   unit in the last place flips an int8 rounding somewhere, and the flips
   spread through 24 layers. The reference against itself with its input
   embeddings multiplied by 1 + 1e-7 moves by 0.067 (median) and 0.104
   (worst) on 6 of those questions. A tolerance tighter than the
   quantization noise needs a reference that reproduces the engine's
   arithmetic bit for bit; the next two points are those.
4. **Engine against itself.** The LM head applied (in Python) to the
   vectors a POINT request returned gives the logits the engine's ordinary
   forward pass (the CLI, `--dump-all-logits`) computes for the same tokens,
   within 4.6e-8 of the logit range, on 3 questions (15 vectors, about 256
   token ids each). So prefix sharing, the DeltaNet state copies and the final
   norm of the new request are the ordinary forward pass.
5. **ARM64 against x86-64, exact mode.** The exact ARM64 build under qemu
   and the x86-64 engine sent the same HIDDEN bytes for 4 questions (326
   passes, 82,240 bytes); the x86-64 engine at one thread the same bytes as
   at two (3 questions). Through the server, 5 questions gave the same
   logits and answers from both engines, and the README example the same
   response bytes apart from the time.
6. **Cost of Q8_0 against Kev's recorded float32 logits**, through
   `/v1/systemone` on the exact x86-64 engine, all 764 questions:

   | | |
   |---|---|
   | same top option as Kev's recording | 753 of 764 (98.6%); in the other eleven Kev's own top two logits are 0.013 to 0.115 apart |
   | largest logit difference per question | median 0.087, mean 0.104, 90th percentile 0.190, 99th 0.363, maximum 0.820 |
   | largest probability difference per question, at the model's temperature | median 0.0051, mean 0.0064, 90th percentile 0.0130, 99th 0.0263, maximum 0.042 |
   | accuracy on the 656 unmodified items (the set behind Kev's published 0.648) | 0.652 here; 0.648 from Kev's recorded logits |
   | accuracy on all 764 (with the suite's permuted and none-of-these variants) | 0.657 here; 0.653 from Kev's recorded logits |
   | Brier score on the 656, at the model's temperature | 0.430 here; 0.430 from Kev's recorded logits (Kev publishes 0.430) |
   | token counts | all 764 equal to Hugging Face's tokenizer (87 of the records have non-ASCII text; none has combining marks or text that NFC would change) |

   So on this suite the Q8_0 engine answers as Kev's float32 model does,
   except on near ties, and the accuracy is the published one within noise
   (three more items right out of 656 is not a gain; the eleven changed
   answers fell that way). For scale: Kev's author measures its own bf16
   serving path at up to 0.017 to 0.05 in probability from float32, with
   about one changed answer in 300; here it is one in 70, at up to 0.042.
   This is one suite of short states. Kev's other suites, its test split
   and its calibration error were not run.
7. **Fast ARM64 build** (the default build; other summation order), under
   qemu, 5 questions: logits within 0.042 to 0.088 of exact mode, the same
   top option in all; the README example: the same choices, probabilities
   within 0.007.

Times, two threads: the x86-64 engine natively 34 to 36 ms per pass (one pass
per token; 33.9 ms over the 75,400 passes of point 6, 52 ms in a run that
shared the host with another job), a median of 2.8 s per request for the
764 questions (median 84 tokens), 3.3 s for the README example (101
tokens). Under qemu the exact ARM64 build took 660 ms
per pass and the fast build about 350 ms: emulation, not a statement about
ARM hardware. No batching and no state cache: a 2,000-token state costs
2,000 passes in every request.

Tests: `go test` (stand-in engine) covers the request rendering and packing
against expected values generated by a Python implementation of Kev's
rules (`scripts/kev/gen_go_testdata.py`: Python's number formatting and
rounding, the labelled text, the `<|name|>` rewrite), the head arithmetic
and the answers against numpy, the response's key order, validation, engine
errors, the bearer token, the head file's checks, the POINT frame and the
supervisor with a stand-in worker. The integration test (`make test-server`,
`test-server-x86`, and the Qwen3.5 fixtures through `test-q35-server`,
`test-q35-server-x86`; synthetic models and a made-up head) checks against
the engine: one pass per token, the state shared between questions, each
question's logits the same bits alone and with others, the response's
logits equal to the head on the engine's vectors, a chat completion right
after, a state longer than the context. The engine's side is the `point`
group of the worker test (`make test-worker-*`, `test-q35-worker-*`,
`test-point-cross`).

Not tested: ARM or server hardware; states longer than those of this suite on the
real model (380 tokens was the longest row) and anything near Kev's 8,192
tokens;
requests with several questions on the real model beyond the README example
(the suite has one question per record); the other Kev suites, the locked
test split, calibration (expected calibration error) and Kev's published
numbers as such; text with combining marks, non-NFC text or literal
`<think>`-style strings; Kev's TypeSafe SDK client (not installed here; the
request above is its wire format as Kev's README shows it); load, many
clients, the container images.

The unit tests (`go test`, stand-in engine) cover `/v1/decide` validation,
the prompt it builds, the answer's arithmetic, engine errors, the timeout,
the bearer token, `logprobs` / `top_logprobs` / `logit_bias` mapping and
answers with and without streaming, and the new frames of the worker
protocol. The integration test (`make test-server`, `test-server-x86`, a
synthetic model) checks against the engine: the number of forward passes of
single and multi-token options, that questions asked together give the bits
of the same questions asked alone, a chat completion after a decide, and
`logprobs` / `logit_bias` on generated tokens. `/v1/decide` also ran under
load on Graviton3 ([Under load](#under-load)). Not tested: `/v1/decide`
with Qwen3.5 weights through the server (the engine's scoring was tested on
synthetic Qwen3.5 models only), in the container images.

TLS: `go test` covers HTTPS requests, streaming and a client going away over
HTTP/1.1 and HTTP/2, a stream longer than the server's read timeout, TLS 1.1
refused, client certificates (none, another CA, the right CA), the reload
cases above and the start errors, all with a stand-in engine and
certificates generated by the test (ECDSA P-256); likewise the bearer token
(plain HTTP, TLS, with client certificates, the start errors). By hand on an
x86-64 host, the built server with the A64 engine under qemu, curl and
RSA-2048 certificates from openssl: requests and streaming over HTTP/1.1
and HTTP/2, client certificates, a reload and `-healthcheck`. Not tested:
TLS in the container images, behind a load balancer, with certificates from
a public CA, under load.


`make test-server` passed natively on Graviton2, 3, 4 and 5 and on an Apple M5
(Linux VM), with the A64 engine, and under qemu on x86-64. `make
test-server-x86` passed on an AWS c7a (AMD EPYC 9R14). Both also pass with
`HOME` unset. On the Gravitons and the c7a the server answered a chat completion
on the real model; on the c7a it also streamed and returned 400 on bad JSON.
The amd64 server image answered a chat completion on the c7a with `--cpus=4`
(engine started with `-t 4`), the arm64 server image on the M5.

### Under load

Graviton3 (c7g.2xlarge), Qwen3-0.6B Q8_0, the engine and server on 4 CPUs
(3 engine threads), `cmd/loadgen` on the other 4, 64-token answers
(`scripts/load/`): about 77 tok/s from 1 to 64 clients for chat, streaming
and `/v1/decide`; requests beyond the queue get 503 `queue_full` at once;
`/readyz` stays under 3 ms at the 99th percentile; an engine killed with
`kill -9` costs about 2 s of 503s; a 15-minute soak at 8 clients leaves
the server at 13.6 MB and the engine at 648 MB, as they started. A queue of
64 instead of 4 gives the same throughput and waits of up to 38 s. Full
table: [docs/VERIFICATION.md](../docs/VERIFICATION.md#server-under-load).

For prompt-length and throughput work `cmd/loadgen` mixes lengths: each
request picks a prompt length from `-prompt-words` and an answer length
from a list in `-max-tokens`; `-ban-tokens 151645,151643` (Qwen3's end
tokens) makes every answer run to its length; `-requests FILE` writes one
CSV line per request with the time to the first token (`ttfr_ms`, streams),
the total time and the token counts. Each step prints the time to the first
token per prompt length and the aggregate tok/s:

```bash
go run ./cmd/loadgen -url http://HOST:8080 -mode stream -c 1,4,8,16 -d 60s \
    -prompt-words 16,256,1024 -max-tokens 16,128 -ban-tokens 151645,151643 -requests run.csv
```
