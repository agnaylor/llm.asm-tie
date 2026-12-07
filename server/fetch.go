package main

// A model file fetched at first start, for an image that does not carry its
// model (MODEL_URL with MODEL_SHA256, MODEL_SIZE). Before the engine starts,
// MODEL_PATH is made to hold exactly the pinned file:
//
//   - MODEL_PATH exists: its sha256 must be MODEL_SHA256. A marker file
//     MODEL_PATH.sha256, written after a check, holds the hash, the size and
//     the modification time; while they still match, the check is not done
//     again. A file that is not the pinned one is refused, never replaced.
//   - otherwise the file is downloaded over HTTPS into MODEL_PATH.part (a
//     download cut off is continued with a Range request on the next try or
//     the next start), its size and sha256 checked, and only then renamed to
//     MODEL_PATH. A part that does not check out is deleted.
//
// Meanwhile the listen address answers /healthz with 200 and everything else
// with 503 and the progress, so readiness stays false until the engine has
// loaded the model.

import (
	"context"
	"crypto/sha256"
	"crypto/tls"
	"encoding/hex"
	"errors"
	"fmt"
	"hash"
	"io"
	"log/slog"
	"net"
	"net/http"
	"net/url"
	"os"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"sync/atomic"
	"syscall"
	"time"
)

type fetchSpec struct {
	URL    string
	SHA256 string
	Size   int64 // 0: not known in advance
	Path   string
}

// fetchProgress: bytes on disk and expected, for the 503 answers and the log
type fetchProgress struct {
	have, want atomic.Int64
}

func (p *fetchProgress) String() string {
	h, w := p.have.Load(), p.want.Load()
	if w > 0 {
		return fmt.Sprintf("%d of %d bytes (%.1f%%)", h, w, 100*float64(h)/float64(w))
	}
	return fmt.Sprintf("%d bytes", h)
}

func (s fetchSpec) check() error {
	u, err := url.Parse(s.URL)
	if err != nil || u.Scheme != "https" || u.Host == "" {
		return fmt.Errorf("MODEL_URL %q: an https:// URL is needed", s.URL)
	}
	if len(s.SHA256) != 64 || strings.Trim(s.SHA256, "0123456789abcdef") != "" {
		return errors.New("MODEL_URL needs MODEL_SHA256: the file's sha256, 64 lower-case hex digits")
	}
	if s.Size < 0 {
		return errors.New("MODEL_SIZE must be >= 0")
	}
	if s.Path == "" {
		return errors.New("MODEL_URL needs MODEL_PATH")
	}
	return nil
}

func markerLine(sha string, st os.FileInfo) string {
	return fmt.Sprintf("%s %d %d\n", sha, st.Size(), st.ModTime().UnixNano())
}

func hashFile(path string, h hash.Hash, p *fetchProgress) (int64, error) {
	f, err := os.Open(path)
	if err != nil {
		return 0, err
	}
	defer f.Close()
	var w io.Writer = h
	if p != nil {
		w = io.MultiWriter(h, progressWriter{p})
	}
	return io.Copy(w, f)
}

type progressWriter struct{ p *fetchProgress }

func (w progressWriter) Write(b []byte) (int, error) { w.p.have.Add(int64(len(b))); return len(b), nil }

// ensureModel: MODEL_PATH holds the pinned file when it returns nil.
func ensureModel(ctx context.Context, s fetchSpec, client *http.Client, log *slog.Logger, p *fetchProgress) error {
	if err := s.check(); err != nil {
		return err
	}
	p.want.Store(s.Size)
	if st, err := os.Stat(s.Path); err == nil {
		if m, err := os.ReadFile(s.Path + ".sha256"); err == nil && string(m) == markerLine(s.SHA256, st) {
			log.Info("model file present", "path", s.Path, "sha256", s.SHA256)
			return nil
		}
		log.Info("model file present: checking its sha256", "path", s.Path, "bytes", st.Size())
		h := sha256.New()
		if _, err := hashFile(s.Path, h, nil); err != nil {
			return err
		}
		if got := hex.EncodeToString(h.Sum(nil)); got != s.SHA256 {
			return fmt.Errorf("%s is not the pinned model file (sha256 %s, expected %s): move it away or mount an empty volume", s.Path, got, s.SHA256)
		}
		return os.WriteFile(s.Path+".sha256", []byte(markerLine(s.SHA256, st)), 0o644)
	} else if !errors.Is(err, os.ErrNotExist) {
		return err
	}
	dir := filepath.Dir(s.Path)
	if f, err := os.CreateTemp(dir, ".write-test-*"); err != nil {
		return fmt.Errorf("cannot write the model file into %s (%v): mount a volume there, e.g. -v tie-models:%s", dir, err, dir)
	} else {
		f.Close()
		os.Remove(f.Name())
	}
	log.Info("downloading the model file", "url", s.URL, "path", s.Path, "bytes", s.Size, "sha256", s.SHA256)
	var err error
	for try, wait := 1, 5*time.Second; ; try, wait = try+1, min(2*wait, 2*time.Minute) {
		if err = download(ctx, s, client, log, p); err == nil || ctx.Err() != nil || errors.Is(err, errFatal) || try == 8 {
			break
		}
		log.Warn("download interrupted; trying again", "err", err, "try", try, "in", wait.String(), "have", p.String())
		select {
		case <-ctx.Done():
		case <-time.After(wait):
		}
	}
	if err != nil {
		return err
	}
	st, err := os.Stat(s.Path)
	if err != nil {
		return err
	}
	return os.WriteFile(s.Path+".sha256", []byte(markerLine(s.SHA256, st)), 0o644)
}

var errFatal = errors.New("model file")

// download: one attempt, continuing MODEL_PATH.part where it ends
func download(ctx context.Context, s fetchSpec, client *http.Client, log *slog.Logger, p *fetchProgress) error {
	part := s.Path + ".part"
	h := sha256.New()
	p.have.Store(0)
	have, err := hashFile(part, h, p)
	if errors.Is(err, os.ErrNotExist) {
		have, err = 0, nil
	}
	if err != nil {
		return err
	}
	if s.Size > 0 && have > s.Size {
		os.Remove(part)
		return fmt.Errorf("%s is larger than MODEL_SIZE: deleted", part)
	}
	if s.Size == 0 || have < s.Size {
		ctx, cancel := context.WithCancel(ctx)
		defer cancel()
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, s.URL, nil)
		if err != nil {
			return err
		}
		req.Header.Set("User-Agent", "tie-server")
		if have > 0 {
			req.Header.Set("Range", fmt.Sprintf("bytes=%d-", have))
		}
		resp, err := client.Do(req)
		if err != nil {
			return err
		}
		defer resp.Body.Close()
		flags := os.O_WRONLY | os.O_CREATE | os.O_APPEND
		switch {
		case resp.StatusCode == http.StatusPartialContent && have > 0:
			if !strings.HasPrefix(resp.Header.Get("Content-Range"), fmt.Sprintf("bytes %d-", have)) {
				return fmt.Errorf("answer to a Range request starts elsewhere: %q", resp.Header.Get("Content-Range"))
			}
			log.Info("continuing the download", "from", have)
		case resp.StatusCode == http.StatusRequestedRangeNotSatisfiable && have > 0 && s.Size == 0:
			// the part is the whole file: checked below
			resp.Body.Close()
			goto verify
		case resp.StatusCode == http.StatusOK:
			if have > 0 {
				log.Info("the server does not continue downloads: starting again")
			}
			have = 0
			h.Reset()
			p.have.Store(0)
			flags = os.O_WRONLY | os.O_CREATE | os.O_TRUNC
			if s.Size == 0 && resp.ContentLength > 0 {
				p.want.Store(resp.ContentLength)
			}
		case resp.StatusCode >= 400 && resp.StatusCode < 500 && resp.StatusCode != http.StatusTooManyRequests &&
			resp.StatusCode != http.StatusRequestedRangeNotSatisfiable:
			return fmt.Errorf("%w: %s answered %s", errFatal, s.URL, resp.Status)
		default:
			return fmt.Errorf("%s answered %s", s.URL, resp.Status)
		}
		f, err := os.OpenFile(part, flags, 0o644)
		if err != nil {
			return err
		}
		// a stalled transfer is cut off: no byte for two minutes
		var last atomic.Int64
		last.Store(time.Now().UnixNano())
		stop := make(chan struct{})
		defer close(stop)
		go func() {
			tick := time.NewTicker(10 * time.Second)
			defer tick.Stop()
			lastLog := time.Now()
			for {
				select {
				case <-stop:
					return
				case now := <-tick.C:
					if now.Sub(time.Unix(0, last.Load())) > 2*time.Minute {
						cancel()
						return
					}
					if now.Sub(lastLog) >= 30*time.Second {
						log.Info("downloading", "have", p.String())
						lastLog = now
					}
				}
			}
		}()
		buf := make([]byte, 1<<20)
		var werr error
		for {
			n, rerr := resp.Body.Read(buf)
			if n > 0 {
				last.Store(time.Now().UnixNano())
				if _, werr = f.Write(buf[:n]); werr != nil {
					break
				}
				h.Write(buf[:n])
				p.have.Add(int64(n))
				have += int64(n)
				if s.Size > 0 && have > s.Size {
					werr = fmt.Errorf("the download is larger than MODEL_SIZE (%d bytes)", s.Size)
					f.Close()
					os.Remove(part)
					return fmt.Errorf("%w: %v", errFatal, werr)
				}
			}
			if rerr == io.EOF {
				break
			}
			if rerr != nil {
				werr = rerr
				break
			}
		}
		if err := f.Sync(); werr == nil {
			werr = err
		}
		if err := f.Close(); werr == nil {
			werr = err
		}
		if werr != nil {
			return werr
		}
	}
verify:
	if s.Size > 0 && have != s.Size {
		return fmt.Errorf("download ended at %d of %d bytes", have, s.Size)
	}
	if got := hex.EncodeToString(h.Sum(nil)); got != s.SHA256 {
		os.Remove(part)
		return fmt.Errorf("%w: the download has sha256 %s, expected %s: deleted", errFatal, got, s.SHA256)
	}
	if err := os.Rename(part, s.Path); err != nil {
		return err
	}
	if d, err := os.Open(filepath.Dir(s.Path)); err == nil {
		d.Sync()
		d.Close()
	}
	log.Info("model file downloaded and checked", "path", s.Path, "bytes", have, "sha256", s.SHA256)
	return nil
}

// fetchHandler: what the listen address answers while the file downloads
func fetchHandler(p *fetchProgress) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/healthz" {
			w.Write([]byte("ok\n"))
			return
		}
		w.Header().Set("Content-Type", "application/json")
		w.Header().Set("Retry-After", "30")
		w.WriteHeader(http.StatusServiceUnavailable)
		fmt.Fprintf(w, `{"error":{"message":%s,"type":"unavailable"}}`+"\n",
			strconv.Quote("downloading the model file: "+p.String()))
	})
}

func fetchSpecFromEnv(c Config) (fetchSpec, bool, error) {
	s := fetchSpec{URL: os.Getenv("MODEL_URL"), SHA256: os.Getenv("MODEL_SHA256"), Path: c.ModelPath}
	if s.URL == "" {
		return s, false, nil
	}
	if v := os.Getenv("MODEL_SIZE"); v != "" {
		n, err := strconv.ParseInt(v, 10, 64)
		if err != nil {
			return s, true, fmt.Errorf("MODEL_SIZE=%q: %v", v, err)
		}
		s.Size = n
	}
	return s, true, s.check()
}

// fetchModel: ensureModel while the listen address answers fetchHandler;
// SIGTERM or SIGINT stops the download (the part stays for the next start).
// False: the file is not there, the reason logged.
func fetchModel(cfg Config, s fetchSpec, tlsConf *tls.Config, log *slog.Logger) bool {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	sigs := make(chan os.Signal, 1)
	signal.Notify(sigs, syscall.SIGTERM, syscall.SIGINT)
	defer signal.Stop(sigs)
	go func() {
		select {
		case sig := <-sigs:
			log.Info("stopping the download", "signal", sig.String())
			cancel()
		case <-ctx.Done():
		}
	}()
	var p fetchProgress
	hs := newHTTPServer(cfg, fetchHandler(&p), tlsConf, ctx, log)
	if ln, err := net.Listen("tcp", cfg.Listen); err != nil {
		log.Error("listen", "err", err)
		return false
	} else {
		go serve(hs, ln)
	}
	err := ensureModel(ctx, s, &http.Client{Transport: &http.Transport{
		Proxy:                 http.ProxyFromEnvironment,
		TLSHandshakeTimeout:   30 * time.Second,
		ResponseHeaderTimeout: time.Minute,
		IdleConnTimeout:       time.Minute,
	}}, log, &p)
	sctx, scancel := context.WithTimeout(context.Background(), 2*time.Second)
	hs.Shutdown(sctx)
	scancel()
	if err != nil {
		log.Error("model file", "err", err)
		return false
	}
	return true
}
