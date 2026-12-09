// Command server is the HTTP front end for the asm-llm engine: it runs
// `asm-llm --worker` as a supervised child and serves an OpenAI-compatible
// chat completions API. Standard library only; built with -tags attest it adds go-tpm
// and go-sev-guest for attestation (attest.go, off unless TIE_ATTEST=1).
package main

import (
	"context"
	"crypto/tls"
	"crypto/x509"
	"errors"
	"flag"
	"fmt"
	"io"
	stdlog "log"
	"log/slog"
	"net"
	"net/http"
	"os"
	"os/signal"
	"runtime"
	"strconv"
	"strings"
	"syscall"
	"time"
)

// Config: every flag also reads an environment variable (flag wins).
type Config struct {
	Listen             string
	EnginePath         string
	EngineRun          string
	EngineArgs         string
	Exact              bool   // TIE_EXACT / -exact: never turn on --fast-prompt by itself
	PromptMode         string // exact, fast, fast-prompt or fast-native, as chosen at start (choosePromptMode)
	ModelPath          string
	ModelName          string
	DraftModel         string // speculative decoding: the draft model's file (off when empty)
	DraftK             int    // drafts per verify pass
	DraftPMin          float64
	DraftAdapt         bool // pick the drafts per pass by measured time (DRAFT_K the most)
	Threads            int
	Workers            int
	Slots              int
	CtxLen             int
	QueueSize          int
	MaxPending         int // requests that may be read and parsed at once; 0: Workers*Slots+QueueSize
	RequestTimeout     time.Duration
	ShutdownTimeout    time.Duration
	StartupTimeout     time.Duration
	CancelTimeout      time.Duration
	WriteTimeout       time.Duration
	MaxBodyBytes       int64
	MaxMessages        int
	DefaultMaxTokens   int
	DefaultTemperature float64
	DefaultTopP        float64
	RetryAfter         int
	LogFormat          string
	TLSCert            string
	TLSKey             string
	TLSClientCA        string
	TLSReload          time.Duration
	APIKey             string // the bearer token itself, from -api-key or the file
	APIKeyFile         string
	KevHead            string // head file of a Kev model: enables POST /v1/systemone
	BuildManifest      string // build manifest of the image (scripts/tie build): served at GET /v1/build
	Attest             bool   // TIE_ATTEST: measure at start, serve GET /v1/attestation (attest.go)
	AttestTPM          string // TPM device
	AttestPlatform     string // auto, azure (vTPM + HCL report), sev-snp (/dev/sev-guest)
	AttestPCR          int    // PCR the measurements are extended into (8..15)
}

func env(name, def string) string {
	if v, ok := os.LookupEnv(name); ok {
		return v
	}
	return def
}

// errNoAttest: TIE_ATTEST on a server built without -tags attest.
var errNoAttest = errors.New("this image was built without attestation; build with tie build --attest")

// errNoReceipts: TIE_RECEIPTS, from before receipts were removed.
var errNoReceipts = errors.New("TIE_RECEIPTS: per-answer receipts are not supported; attestation is per start (docs/ATTESTATION.md)")

func parseConfig(args []string, out io.Writer) (Config, bool, error) {
	var c Config
	fs := flag.NewFlagSet("server", flag.ContinueOnError)
	fs.SetOutput(out)
	str := func(p *string, name, envName, def, usage string) {
		fs.StringVar(p, name, env(envName, def), usage+" (env "+envName+")")
	}
	var ints = map[string]*int{}
	num := func(p *int, name, envName string, def int, usage string) {
		ints[envName] = p
		*p = def
		fs.Func(name, fmt.Sprintf("%s (env %s, default %d)", usage, envName, def), func(s string) error {
			v, err := atoiAuto(envName, s)
			*p = v
			return err
		})
	}
	durs := map[string]*time.Duration{}
	dur := func(p *time.Duration, name, envName string, def time.Duration, usage string) {
		durs[envName] = p
		*p = def
		fs.Func(name, fmt.Sprintf("%s (env %s, default %s)", usage, envName, def), func(s string) error {
			v, err := time.ParseDuration(s)
			*p = v
			return err
		})
	}
	flts := map[string]*float64{}
	flt := func(p *float64, name, envName string, def float64, usage string) {
		flts[envName] = p
		*p = def
		fs.Func(name, fmt.Sprintf("%s (env %s, default %g)", usage, envName, def), func(s string) error {
			v, err := strconv.ParseFloat(s, 64)
			*p = v
			return err
		})
	}
	var maxBody int
	str(&c.Listen, "listen", "LISTEN", ":8080", "listen address")
	str(&c.EnginePath, "engine", "ENGINE_PATH", "/asm-llm", "asm-llm binary")
	str(&c.EngineRun, "engine-run", "ENGINE_RUN", "", "runner prefix for the engine, e.g. 'qemu-aarch64 -cpu max'")
	str(&c.EngineArgs, "engine-args", "ENGINE_ARGS", "", "extra engine flags, e.g. --fast-prompt (x86 with AMX)")
	fs.BoolVar(&c.Exact, "exact", envTrue("TIE_EXACT"), "keep the engine's exact mode on Intel CPUs with AMX, AMD CPUs with AVX-512 VNNI and x86 CPUs without AVX-512 VNNI, where the server otherwise adds --fast-prompt (Intel with AMX) or --fast-native (env TIE_EXACT=1)")
	str(&c.ModelPath, "model", "MODEL_PATH", "/model/model.asmbin", ".asmbin model")
	fs.BoolVar(&c.DraftAdapt, "draft-adapt", envTrue("DRAFT_ADAPT"), "with a draft model: per pass, propose the number of tokens (0 to DRAFT_K) that has cost the least time per written token so far, 0 being the model alone (env DRAFT_ADAPT=1)")
	str(&c.DraftModel, "draft-model", "DRAFT_MODEL_PATH", "", "draft model for speculative decoding of greedy requests (a small model of the same tokenizer, e.g. Qwen3-0.6B for Qwen3-8B); the text is the target's own. Off when empty")
	str(&c.ModelName, "model-name", "MODEL_NAME", "", "model id served by the API (default qwen3-0.6b; a Llama 3.x or Qwen2 GGUF file: its file name without .gguf)")
	str(&c.LogFormat, "log-format", "LOG_FORMAT", "text", "log format: text or json")
	str(&c.TLSCert, "tls-cert", "TLS_CERT", "", "certificate file (PEM, leaf first); with -tls-key the server serves HTTPS")
	str(&c.TLSKey, "tls-key", "TLS_KEY", "", "private key file (PEM) of -tls-cert")
	str(&c.TLSClientCA, "tls-client-ca", "TLS_CLIENT_CA", "", "CA file (PEM): require a client certificate signed by it (needs -tls-cert and -tls-key)")
	str(&c.APIKeyFile, "api-key-file", "API_KEY_FILE", "", "file with the bearer token (its first line); not together with -api-key")
	str(&c.KevHead, "kev-head", "KEV_HEAD", "", "head file of a Kev decision model (written by export_weights.py --kev as MODEL.kev): enables POST /v1/systemone")
	str(&c.BuildManifest, "build-manifest", "BUILD_MANIFEST", "/licenses/BUILD.JSON", "build manifest written by scripts/tie build, served at GET /v1/build; a missing file: 404")
	fs.BoolVar(&c.Attest, "attest", envTrue("TIE_ATTEST"), "measure the engine, server, build manifest and model at start and serve GET /v1/attestation (an SEV-SNP confidential VM: Azure's vTPM, or SNP reports on AWS and Google Cloud; docs/ATTESTATION.md) (env TIE_ATTEST=1)")
	str(&c.AttestTPM, "attest-tpm", "ATTEST_TPM", "/dev/tpmrm0", "TPM device for -attest")
	str(&c.AttestPlatform, "attest-platform", "ATTEST_PLATFORM", "auto", "-attest evidence: auto (sev-snp when an SEV-SNP guest device answers, else azure), azure (the vTPM of an Azure confidential VM), sev-snp (SNP reports from /dev/sev-guest: AWS, Google Cloud)")
	// not through str: the usage text shows a default, and the token must not appear there
	c.APIKey = os.Getenv("API_KEY")
	fs.Func("api-key", "bearer token: require 'Authorization: Bearer <token>' except on /healthz and /readyz (env API_KEY)", func(v string) error {
		c.APIKey = v
		return nil
	})
	num(&c.Threads, "threads", "THREADS", 0, "engine threads (-t) per worker, 0 = automatic: one per usable CPU, or per CPU of each worker's group; at most 64")
	num(&c.Workers, "workers", "WORKERS", 1, "engine workers, each a process pinned to its own share of the usable CPUs; requests run on as many workers at once")
	num(&c.Slots, "slots", "SLOTS", 4, "requests each worker runs side by side (engine --slots), decoding them together; engines without batched decode (Qwen3.5, 4-bit weights, ARM without i8mm or in exact mode, x86 AVX1) run one. Each busy slot holds a KV cache of up to ctx tokens")
	num(&c.DraftK, "draft-k", "DRAFT_K", 6, "tokens the draft model proposes per verify pass (1..15)")
	num(&c.CtxLen, "ctx", "CTX_LEN", 2048, "context length (KV cache) in tokens; auto: the model's own, as far as memory holds its KV cache (the engine lowers any context to that, and READY and /v1/models report it)")
	num(&c.AttestPCR, "attest-pcr", "ATTEST_PCR", 15, "PCR (8..15) that -attest extends with the measurements")
	num(&c.QueueSize, "queue", "QUEUE_SIZE", 4, "requests that may wait for the engine")
	num(&c.MaxPending, "max-pending", "MAX_PENDING", 0, "requests whose bodies may be read and parsed at once, before they reach the queue; more are answered 503 unread (0 = workers*slots + queue)")
	num(&maxBody, "max-body", "MAX_BODY_BYTES", 1<<20, "maximum request body size")
	num(&c.MaxMessages, "max-messages", "MAX_MESSAGES", 256, "maximum messages per request")
	num(&c.DefaultMaxTokens, "default-max-tokens", "DEFAULT_MAX_TOKENS", 512, "max_tokens when the request has none")
	num(&c.RetryAfter, "retry-after", "RETRY_AFTER", 1, "Retry-After seconds on 503")
	flt(&c.DraftPMin, "draft-p-min", "DRAFT_P_MIN", 0.6, "the draft stops proposing at a token it gives a probability below this (0..1; 0 = always DRAFT_K tokens)")
	flt(&c.DefaultTemperature, "default-temperature", "DEFAULT_TEMPERATURE", 0, "temperature when the request has none (0 = greedy, as the CLI)")
	flt(&c.DefaultTopP, "default-top-p", "DEFAULT_TOP_P", 0.95, "top_p when the request has none (as the CLI)")
	dur(&c.RequestTimeout, "request-timeout", "REQUEST_TIMEOUT", 5*time.Minute, "per-request limit including queueing")
	dur(&c.ShutdownTimeout, "shutdown-timeout", "SHUTDOWN_TIMEOUT", 25*time.Second, "time to finish in-flight requests on SIGTERM")
	dur(&c.StartupTimeout, "startup-timeout", "ENGINE_STARTUP_TIMEOUT", 2*time.Minute, "time for the engine to load the model")
	dur(&c.CancelTimeout, "cancel-timeout", "ENGINE_CANCEL_TIMEOUT", 10*time.Second, "time for the engine to stop after a cancel before it is killed")
	dur(&c.WriteTimeout, "write-timeout", "WRITE_TIMEOUT", 30*time.Second, "time one write of an answer may wait for the client to read; after it the connection is dropped and its request cancelled")
	dur(&c.TLSReload, "tls-reload", "TLS_RELOAD", 30*time.Second, "how often the certificate and key files are checked for a change")
	healthcheck := fs.Bool("healthcheck", false, "probe GET /readyz on the listen port and exit 0 (ready) or 1")

	// environment for the numeric settings, before flags override them
	for name, p := range ints {
		if v, ok := os.LookupEnv(name); ok {
			n, err := atoiAuto(name, v)
			if err != nil {
				return c, false, fmt.Errorf("%s=%q: %v", name, v, err)
			}
			*p = n
		}
	}
	for name, p := range durs {
		if v, ok := os.LookupEnv(name); ok {
			d, err := time.ParseDuration(v)
			if err != nil {
				return c, false, fmt.Errorf("%s=%q: %v", name, v, err)
			}
			*p = d
		}
	}
	for name, p := range flts {
		if v, ok := os.LookupEnv(name); ok {
			f, err := strconv.ParseFloat(v, 64)
			if err != nil {
				return c, false, fmt.Errorf("%s=%q: %v", name, v, err)
			}
			*p = f
		}
	}
	if err := fs.Parse(args); err != nil {
		return c, false, err
	}
	if fs.NArg() > 0 {
		return c, false, fmt.Errorf("unexpected arguments: %v", fs.Args())
	}
	c.MaxBodyBytes = int64(maxBody)
	if c.ModelName == "" {
		c.ModelName = modelNameFor(c.ModelPath)
	}
	switch {
	case c.Threads < 0 || c.Threads > 64:
		return c, false, errors.New("threads must be 0..64")
	case c.Workers < 1 || c.Workers > 64:
		return c, false, errors.New("workers must be 1..64")
	case c.Slots < 1 || c.Slots > 16:
		return c, false, errors.New("slots must be 1..16")
	case c.CtxLen < 0:
		return c, false, errors.New("ctx must be >= 1, or auto")
	case c.DraftK < 1 || c.DraftK > maxDraft:
		return c, false, fmt.Errorf("draft-k must be 1..%d", maxDraft)
	case !(c.DraftPMin >= 0 && c.DraftPMin <= 1):
		return c, false, errors.New("draft-p-min must be 0..1")
	case c.QueueSize < 0:
		return c, false, errors.New("queue must be >= 0")
	case c.MaxPending < 0:
		return c, false, errors.New("max-pending must be >= 0")
	case c.MaxBodyBytes < 1024:
		return c, false, errors.New("max-body must be >= 1024")
	case c.MaxMessages < 1:
		return c, false, errors.New("max-messages must be >= 1")
	case c.DefaultMaxTokens < 1 || c.DefaultMaxTokens > 8192:
		return c, false, errors.New("default-max-tokens must be 1..8192")
	case c.DefaultTemperature < 0 || c.DefaultTemperature > 2:
		return c, false, errors.New("default-temperature must be 0..2")
	case !(c.DefaultTopP > 0 && c.DefaultTopP <= 1):
		return c, false, errors.New("default-top-p must be in (0, 1]")
	case c.RequestTimeout <= 0 || c.ShutdownTimeout <= 0 || c.StartupTimeout <= 0 || c.CancelTimeout <= 0 || c.WriteTimeout <= 0:
		return c, false, errors.New("timeouts must be positive")
	case c.LogFormat != "text" && c.LogFormat != "json":
		return c, false, errors.New("log-format must be text or json")
	case (c.TLSCert == "") != (c.TLSKey == ""):
		return c, false, errors.New("tls-cert and tls-key must be given together")
	case c.TLSClientCA != "" && c.TLSCert == "":
		return c, false, errors.New("tls-client-ca needs tls-cert and tls-key")
	case c.TLSReload < time.Second:
		return c, false, errors.New("tls-reload must be >= 1s")
	case c.APIKey != "" && c.APIKeyFile != "":
		return c, false, errors.New("api-key and api-key-file must not be given together")
	case envTrue("TIE_RECEIPTS"):
		return c, false, errNoReceipts
	case c.Attest && !attestBuilt:
		return c, false, errNoAttest
	case c.AttestPlatform != "auto" && c.AttestPlatform != "azure" && c.AttestPlatform != "sev-snp":
		return c, false, errors.New("attest-platform must be auto, azure or sev-snp")
	case c.AttestPCR < 8 || c.AttestPCR > 15:
		return c, false, errors.New("attest-pcr must be 8..15")
	}
	if c.APIKeyFile != "" {
		key, err := readAPIKey(c.APIKeyFile)
		if err != nil {
			return c, false, fmt.Errorf("api-key-file: %v", err)
		}
		c.APIKey = key
	}
	if strings.ContainsAny(c.APIKey, " \t\r\n") {
		return c, false, errors.New("api-key must not contain blanks or line breaks")
	}
	return c, *healthcheck, nil
}

func engineArgv(c Config) []string {
	n := c.Threads
	if n == 0 {
		// The engines' automatic rule: one thread per usable CPU (affinity
		// mask and cgroup CPU quota), at least 1, at most 64. Passed
		// explicitly so the count is logged and fixed.
		n = defaultThreads(cpuCount())
	}
	return engineArgvThreads(c, n)
}

func engineArgvThreads(c Config, threads int) []string {
	return engineArgvModel(c, c.ModelPath, threads)
}

func engineArgvModel(c Config, model string, threads int) []string {
	argv := strings.Fields(c.EngineRun)
	ctx := strconv.Itoa(c.CtxLen)
	if c.CtxLen == 0 {
		ctx = "auto"
	}
	argv = append(argv, c.EnginePath, "-m", model, "-c", ctx)
	argv = append(argv, "-t", strconv.Itoa(threads))
	argv = append(argv, strings.Fields(c.EngineArgs)...)
	if c.Slots > 1 {
		argv = append(argv, "--slots", strconv.Itoa(c.Slots))
	}
	if c.Workers > 1 { // the engines share the memory their KV caches may take
		argv = append(argv, "--mem-share", strconv.Itoa(c.Workers))
	}
	return append(argv, "--worker")
}

// workerPlan is one engine worker: the CPUs it is pinned to (nil = not
// pinned) and its thread count.
type workerPlan struct {
	CPUs    []int
	Threads int
}

// planWorkers splits the usable CPUs between n workers. cpus is the affinity
// mask (nil = unknown), usable the usable-CPU count (mask and cgroup quota),
// threads the configured -t (0 = automatic). With one worker nothing is
// pinned and the engine keeps the whole mask, as before workers existed.
// With more, the first usable CPUs of the mask are cut into n contiguous
// groups (the first groups get one more CPU when they do not divide evenly)
// and each worker gets threads, or one thread per CPU of its group (at most
// 64): an idle CPU per group costs 10 to 30% of the total. n is capped at
// the number of usable CPUs.
func planWorkers(n int, cpus []int, usable, threads int) []workerPlan {
	if n <= 1 {
		t := threads
		if t == 0 {
			t = defaultThreads(usable)
		}
		return []workerPlan{{Threads: t}}
	}
	pool := cpus
	if usable > 0 && len(pool) > usable {
		pool = pool[:usable]
	}
	total := len(pool)
	if total == 0 { // mask unknown: share the usable count, unpinned
		total = max(1, usable)
	}
	n = min(n, total)
	plans := make([]workerPlan, n)
	off := 0
	for i := range n {
		k := total / n
		if i < total%n {
			k++
		}
		if len(pool) > 0 {
			plans[i].CPUs = pool[off : off+k]
		}
		off += k
		plans[i].Threads = threads
		if threads == 0 {
			plans[i].Threads = min(maxThreads, k)
		}
	}
	return plans
}

// capWorkersByMemory lowers n so that n copies of the model (size bytes)
// fit in 85% of the available memory (avail bytes, 0 = unknown); at least 1.
func capWorkersByMemory(n int, size, avail int64) int {
	if size <= 0 || avail <= 0 {
		return n
	}
	fit := int(avail * 85 / 100 / size)
	return max(1, min(n, fit))
}

// memAvailable is MemAvailable from /proc/meminfo in bytes, 0 if unknown.
func memAvailable() int64 {
	b, err := os.ReadFile("/proc/meminfo")
	if err != nil {
		return 0
	}
	for _, line := range strings.Split(string(b), "\n") {
		if f := strings.Fields(line); len(f) >= 2 && f[0] == "MemAvailable:" {
			kb, _ := strconv.ParseInt(f[1], 10, 64)
			return kb * 1024
		}
	}
	return 0
}

// probe implements -healthcheck for container HEALTHCHECK without a shell.
// With TLS it asks over HTTPS without verifying the certificate: the probe
// goes to this host's own listener, sends nothing secret and only reads the
// status, and the certificate need not name the loopback address.
func probe(c Config) int {
	host, port, err := net.SplitHostPort(c.Listen)
	if err != nil {
		fmt.Fprintln(os.Stderr, "healthcheck:", err)
		return 1
	}
	if host == "" || host == "0.0.0.0" || host == "::" {
		host = "127.0.0.1"
	}
	client := &http.Client{Timeout: 3 * time.Second}
	scheme := "http"
	if c.TLSCert != "" {
		scheme = "https"
		client.Transport = &http.Transport{TLSClientConfig: &tls.Config{InsecureSkipVerify: true}}
	}
	resp, err := client.Get(scheme + "://" + net.JoinHostPort(host, port) + "/readyz")
	if err != nil {
		fmt.Fprintln(os.Stderr, "healthcheck:", err)
		return 1
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		fmt.Fprintln(os.Stderr, "healthcheck: status", resp.StatusCode)
		return 1
	}
	return 0
}

func newHTTPServer(cfg Config, h http.Handler, tlsConf *tls.Config, baseCtx context.Context, log *slog.Logger) *http.Server {
	hs := &http.Server{
		Addr:              cfg.Listen,
		Handler:           h,
		ReadHeaderTimeout: 10 * time.Second,
		ReadTimeout:       60 * time.Second,
		IdleTimeout:       120 * time.Second,
		MaxHeaderBytes:    64 << 10,
		BaseContext:       func(net.Listener) context.Context { return baseCtx },
		TLSConfig:         tlsConf,
	}
	if tlsConf != nil {
		hs.ErrorLog = stdlog.New(tlsErrorLog{log}, "", 0)
	}
	return hs
}

func main() {
	cfg, healthcheck, err := parseConfig(os.Args[1:], os.Stderr)
	if err != nil {
		if errors.Is(err, flag.ErrHelp) {
			os.Exit(0)
		}
		fmt.Fprintln(os.Stderr, "server:", err)
		os.Exit(2)
	}
	if healthcheck {
		os.Exit(probe(cfg))
	}
	var handler slog.Handler = slog.NewTextHandler(os.Stderr, nil)
	if cfg.LogFormat == "json" {
		handler = slog.NewJSONHandler(os.Stderr, nil)
	}
	log := slog.New(handler)
	if n := heapLimit(cgroupMemFiles); n > 0 {
		log.Info("heap soft limit from the container's memory limit", "bytes", n)
	}
	tlsConf, reloader, err := newTLSConfig(cfg, log)
	if err != nil {
		log.Error("tls", "err", err)
		os.Exit(1)
	}

	// the model file first: the prompt mode reads its header
	if fs, ok, err := fetchSpecFromEnv(cfg); err != nil {
		log.Error("model file", "err", err)
		os.Exit(2)
	} else if ok && !fetchModel(cfg, fs, tlsConf, log) {
		os.Exit(1)
	}

	var why string
	cfg.EngineArgs, cfg.PromptMode, why = choosePromptMode(cfg, runtime.GOARCH, readCPUInfo())
	log.Info("prompt mode", "mode", cfg.PromptMode, "why", why)

	// measured before the engine reads the model
	var att *attDevice
	if cfg.Attest {
		var cert *x509.Certificate
		if reloader != nil {
			cert = reloader.pinKey()
		}
		if att, err = startAttestation(cfg, log, cert); err != nil {
			log.Error("attestation", "err", err)
			os.Exit(1)
		}
		defer att.Close()
	}

	var specStats *SpecStats
	if cfg.DraftModel != "" {
		specStats = &SpecStats{}
		if cfg.Slots > 1 {
			log.Info("speculative decoding: one request per worker", "slots", 1)
			cfg.Slots = 1
		}
	}

	pid1 := os.Getpid() == 1
	reaper := NewReaper(pid1)
	nWorkers := cfg.Workers
	if nWorkers > 1 {
		var size int64
		if st, err := os.Stat(cfg.ModelPath); err == nil {
			size = st.Size()
		}
		if capped := capWorkersByMemory(nWorkers, size, memAvailable()); capped < nWorkers {
			log.Warn("fewer workers than asked: each holds a copy of the model", "asked", nWorkers, "workers", capped,
				"model_bytes", size)
			nWorkers = capped
		}
	}
	plans := planWorkers(nWorkers, affinityCPUs(), cpuCount(), cfg.Threads)
	var sups []*Supervisor
	var workers []poolWorker
	for i, pl := range plans {
		name := ""
		if len(plans) > 1 {
			name = fmt.Sprintf("w%d", i+1)
			log.Info("worker", "worker", name, "cpus", fmt.Sprint(pl.CPUs), "threads", pl.Threads)
		}
		sup := NewSupervisor(SupervisorConfig{
			Argv: engineArgvThreads(cfg, pl.Threads), StartupTimeout: cfg.StartupTimeout, CancelTimeout: cfg.CancelTimeout,
			StopTimeout: 5 * time.Second, BackoffMin: 500 * time.Millisecond, BackoffMax: 30 * time.Second,
			StableAfter: time.Minute, CPUs: pl.CPUs, Name: name, Slots: cfg.Slots,
		}, reaper, log)
		go sup.Run()
		sups = append(sups, sup)
		if cfg.DraftModel != "" {
			dc := cfg
			dc.Slots = 1
			dname := "draft"
			if name != "" {
				dname = name + "-draft"
			}
			dsup := NewSupervisor(SupervisorConfig{
				Argv: engineArgvModel(dc, cfg.DraftModel, pl.Threads), StartupTimeout: cfg.StartupTimeout,
				CancelTimeout: cfg.CancelTimeout, StopTimeout: 5 * time.Second, BackoffMin: 500 * time.Millisecond,
				BackoffMax: 30 * time.Second, StableAfter: time.Minute, CPUs: pl.CPUs, Name: dname, Slots: 1,
			}, reaper, log)
			go dsup.Run()
			sups = append(sups, dsup)
			workers = append(workers, NewSpeculator(sup, dsup, cfg.DraftK, cfg.DraftPMin, cfg.DraftAdapt, specStats, log))
			continue
		}
		if cfg.Slots > 1 {
			for i := range cfg.Slots {
				workers = append(workers, sup.View(i))
			}
		} else {
			workers = append(workers, sup)
		}
	}
	var eng Engine = sups[0]
	if len(workers) == 1 {
		eng = workers[0]
	}
	if len(workers) > 1 {
		eng = NewPool(workers)
	}

	srv := NewServer(cfg, eng, log)
	srv.att = att
	srv.metrics.Spec = specStats
	if cfg.DraftModel != "" {
		log.Info("speculative decoding", "draft", cfg.DraftModel, "k", cfg.DraftK, "p_min", cfg.DraftPMin, "adapt", cfg.DraftAdapt)
	}
	if cfg.KevHead != "" {
		if srv.kev, err = loadKevHead(cfg.KevHead, cfg.ModelPath); err != nil {
			log.Error("kev head", "err", err)
			os.Exit(1)
		}
		log.Info("kev head", "base", srv.kev.Base, "dim", srv.kev.Dim, "head_dim", srv.kev.HeadDim,
			"temperature", srv.kev.Temperature)
	}
	if srv.build, err = loadBuildManifest(cfg.BuildManifest); err != nil {
		log.Error("build manifest", "err", err)
		os.Exit(1)
	}
	baseCtx, cancelAll := context.WithCancel(context.Background())
	hs := newHTTPServer(cfg, srv.Handler(), tlsConf, baseCtx, log)
	if reloader != nil {
		go reloader.watch(baseCtx, cfg.TLSReload)
	}
	ln, err := net.Listen("tcp", cfg.Listen)
	if err != nil {
		log.Error("listen", "err", err)
		os.Exit(1)
	}
	log.Info("listening", "addr", ln.Addr().String(), "engine", strings.Join(engineArgvThreads(cfg, plans[0].Threads), " "), "workers", len(plans), "pid1", pid1,
		"tls", tlsConf != nil, "client_certs", cfg.TLSClientCA != "", "api_key", cfg.APIKey != "")
	if apiKeyInClear(cfg) {
		log.Warn("the bearer token crosses the network in clear text: API_KEY is set, TLS is off and the listen address is not loopback")
	}
	serveErr := make(chan error, 1)
	go func() { serveErr <- serve(hs, ln) }()

	sigs := make(chan os.Signal, 2)
	signal.Notify(sigs, syscall.SIGTERM, syscall.SIGINT)
	select {
	case sig := <-sigs:
		log.Info("shutting down", "signal", sig.String(), "deadline", cfg.ShutdownTimeout.String())
	case err := <-serveErr:
		log.Error("serve", "err", err)
	}
	// Stop accepting, fail readiness, let in-flight requests finish; at the
	// deadline cancel them (which cancels the engine request), then stop the
	// engine (EOF on its stdin, then SIGTERM, then SIGKILL).
	srv.draining.Store(true)
	ctx, cancel := context.WithTimeout(context.Background(), cfg.ShutdownTimeout)
	if err := hs.Shutdown(ctx); err != nil {
		log.Warn("deadline reached; cancelling in-flight requests")
		cancelAll()
		ctx2, cancel2 := context.WithTimeout(context.Background(), cfg.CancelTimeout+time.Second)
		_ = hs.Shutdown(ctx2)
		cancel2()
		hs.Close()
	}
	cancel()
	cancelAll()
	for _, sup := range sups {
		sup.Stop()
	}
	log.Info("stopped")
}

// atoiAuto is strconv.Atoi, and "auto" for CTX_LEN is 0 (the engine's -c auto).
func atoiAuto(name, s string) (int, error) {
	if name == "CTX_LEN" && s == "auto" {
		return 0, nil
	}
	return strconv.Atoi(s)
}
