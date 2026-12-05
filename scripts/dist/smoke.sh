#!/bin/sh
# smoke.sh ROW URL -- one request that a running image of the row must
# answer, by what the model does:
#   embedding model   POST /v1/embeddings: three texts, unit vectors, the
#                     query nearer the passage that answers it
#   reranker          POST /v1/rerank: the document that answers the query
#                     ranked first, scored above 0.5
#   Kev row           GET /v1/models
#   any other row     POST /v1/chat/completions: a non-empty answer
# URL is where the server listens, e.g. http://127.0.0.1:8080. While the
# image starts, tries again every 10 s, until it has waited WAIT seconds
# (default 600) between tries.
#   TOKEN   the bearer token, if the server wants one
. "$(dirname "$0")/config.sh"
[ $# -eq 2 ] || die "usage: smoke.sh ROW URL   (TOKEN, WAIT)"
row "$1"
URL=${2%/}
: "${WAIT:=600}"
need_tool curl
need_tool python3
OUT=$(mktemp "${TMPDIR:-/tmp}/smoke.XXXXXX")
trap 'rm -f "$OUT"' EXIT

case $R_KIND:$R_MODEL in
kev:*) WHAT=models ;;
*:*embedding*) WHAT=embeddings ;;
*:*reranker*) WHAT=rerank ;;
*) WHAT=chat ;;
esac

ask() {
	set -- -fsS -m 120 -o "$OUT"
	[ -z "${TOKEN:-}" ] || set -- "$@" -H "Authorization: Bearer $TOKEN"
	case $WHAT in
	models) curl "$@" "$URL/v1/models" ;;
	embeddings) curl "$@" -H 'Content-Type: application/json' "$URL/v1/embeddings" \
		-d '{"input":["Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: capital of France","Paris is the capital of France.","Bananas are rich in potassium."]}' ;;
	rerank) curl "$@" -H 'Content-Type: application/json' "$URL/v1/rerank" \
		-d '{"query":"capital of France","documents":["Berlin is in Germany.","Paris is the capital of France.","Bananas are rich in potassium."]}' ;;
	chat) curl "$@" -H 'Content-Type: application/json' "$URL/v1/chat/completions" \
		-d '{"messages":[{"role":"user","content":"Say hello."}],"max_tokens":16}' ;;
	esac
}

check() {
	python3 - "$WHAT" "$OUT" <<'PY'
import json, math, sys
what, path = sys.argv[1], sys.argv[2]
r = json.load(open(path))
if what == "models":
    ids = [m.get("id") for m in r.get("data", [])]
    assert ids, "no model listed"
    print("models: %s" % " ".join(map(str, ids)))
elif what == "embeddings":
    v = [d["embedding"] for d in sorted(r["data"], key=lambda d: d["index"])]
    assert len(v) == 3, "%d vectors for 3 inputs" % len(v)
    n = len(v[0])
    assert n >= 64 and all(len(x) == n for x in v), "vector lengths %s" % [len(x) for x in v]
    for x in v:
        assert all(math.isfinite(a) for a in x), "a value is not finite"
        assert abs(math.sqrt(sum(a * a for a in x)) - 1) < 1e-3, "not unit length"
    cos = lambda a, b: sum(p * q for p, q in zip(a, b))
    near, far = cos(v[0], v[1]), cos(v[0], v[2])
    assert near > far, "query nearer the wrong passage: %.4f against %.4f" % (near, far)
    print("embeddings: %d values each; query to answer %.4f, to the other %.4f" % (n, near, far))
elif what == "rerank":
    res = r["results"]
    assert len(res) == 3, "%d results for 3 documents" % len(res)
    top = res[0]
    assert top["index"] == 1 and top["relevance_score"] > 0.5, "first: %s" % top
    print("rerank: %s" % " ".join("%d:%.4f" % (x["index"], x["relevance_score"]) for x in res))
else:
    c = r["choices"][0]["message"]["content"]
    assert c.strip(), "empty answer"
    print("chat: %r" % c)
PY
}

say "smoke $ROW at $URL: $WHAT"
t0=$(date +%s) waited=0
while :; do
	if ask 2>/dev/null; then
		check || die "$ROW: $WHAT: the answer is wrong: $(head -c 400 "$OUT")"
		say "$ROW answered after $(( $(date +%s) - t0 )) s"
		exit 0
	fi
	[ "$waited" -lt "$WAIT" ] || die "$ROW: no answer from $URL in $WAIT s"
	sleep 10; waited=$((waited + 10))
done
