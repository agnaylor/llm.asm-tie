package main

// TLS for the listener: a certificate and key from files, reloaded when the
// files change, and optional client-certificate verification.

import (
	"bytes"
	"context"
	"crypto/sha256"
	"crypto/tls"
	"crypto/x509"
	"fmt"
	"log/slog"
	"net"
	"net/http"
	"os"
	"sync"
	"sync/atomic"
	"time"
)

// certReloader holds the serving certificate. check re-reads the two files;
// when their contents changed and form a valid pair, new handshakes get the
// new certificate. A pair that does not load leaves the current one in place.
// After pinKey (attestation measured the key) only a certificate for the
// same key is taken: a renewal, not a new key.
type certReloader struct {
	certFile, keyFile string
	log               *slog.Logger
	cur               atomic.Pointer[tls.Certificate]
	mu                sync.Mutex
	seen              [sha256.Size]byte // contents last tried, loaded or not
	pin               []byte            // tlsKeyDigest the certificate must keep; nil: any
}

// tlsKeyDigest: SHA-256 of the certificate's SubjectPublicKeyInfo, the
// attestation's tls event (attest.TLSKeyDigest).
func tlsKeyDigest(c *x509.Certificate) []byte {
	s := sha256.Sum256(c.RawSubjectPublicKeyInfo)
	return s[:]
}

// pinKey returns the current certificate and holds later reloads to its key.
func (r *certReloader) pinKey() *x509.Certificate {
	r.mu.Lock()
	defer r.mu.Unlock()
	leaf := r.cur.Load().Leaf
	r.pin = tlsKeyDigest(leaf)
	return leaf
}

func newCertReloader(certFile, keyFile string, log *slog.Logger) (*certReloader, error) {
	r := &certReloader{certFile: certFile, keyFile: keyFile, log: log}
	cert, sum, err := r.read()
	if err != nil {
		return nil, err
	}
	r.cur.Store(cert)
	r.seen = sum
	return r, nil
}

// read loads the pair from disk -> (certificate, digest of both files).
// The digest is valid whenever both files could be read, also with an error.
func (r *certReloader) read() (*tls.Certificate, [sha256.Size]byte, error) {
	var sum [sha256.Size]byte
	certPEM, err := os.ReadFile(r.certFile)
	if err != nil {
		return nil, sum, err
	}
	keyPEM, err := os.ReadFile(r.keyFile)
	if err != nil {
		return nil, sum, err
	}
	h := sha256.New()
	fmt.Fprintf(h, "%d\n", len(certPEM))
	h.Write(certPEM)
	h.Write(keyPEM)
	h.Sum(sum[:0])
	cert, err := tls.X509KeyPair(certPEM, keyPEM)
	if err != nil {
		return nil, sum, err
	}
	if cert.Leaf == nil {
		if cert.Leaf, err = x509.ParseCertificate(cert.Certificate[0]); err != nil {
			return nil, sum, err
		}
	}
	return &cert, sum, nil
}

// check reloads the pair if the files changed since the last attempt. A
// failure is logged once per change, not on every check.
func (r *certReloader) check() {
	r.mu.Lock()
	defer r.mu.Unlock()
	cert, sum, err := r.read()
	if sum == ([sha256.Size]byte{}) {
		// a file is unreadable: say so once, try again on the next check
		if r.seen != sum {
			r.seen = sum
			r.log.Warn("tls certificate reload failed; keeping the current one", "err", err)
		}
		return
	}
	if sum == r.seen {
		return
	}
	r.seen = sum
	if err != nil {
		r.log.Warn("tls certificate reload failed; keeping the current one", "err", err)
		return
	}
	if r.pin != nil && !bytes.Equal(tlsKeyDigest(cert.Leaf), r.pin) {
		r.log.Error("tls certificate reload refused: attestation measured the current key at start; restart to change the key")
		return
	}
	r.cur.Store(cert)
	r.log.Info("tls certificate reloaded", "subject", cert.Leaf.Subject.String(), "not_after", cert.Leaf.NotAfter.Format(time.RFC3339))
}

// watch runs check every interval until ctx is done.
func (r *certReloader) watch(ctx context.Context, interval time.Duration) {
	t := time.NewTicker(interval)
	defer t.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-t.C:
			r.check()
		}
	}
}

func (r *certReloader) GetCertificate(*tls.ClientHelloInfo) (*tls.Certificate, error) {
	return r.cur.Load(), nil
}

func loadCertPool(file string) (*x509.CertPool, error) {
	pem, err := os.ReadFile(file)
	if err != nil {
		return nil, err
	}
	pool := x509.NewCertPool()
	if !pool.AppendCertsFromPEM(pem) {
		return nil, fmt.Errorf("%s: no certificates found", file)
	}
	return pool, nil
}

// newTLSConfig -> nil, nil, nil without TLS_CERT and TLS_KEY. Otherwise TLS
// 1.2 or later with Go's default cipher suites. With a client CA a client
// certificate is verified against it when one is sent; requireClientCert then
// refuses requests without one, except the health endpoints.
func newTLSConfig(c Config, log *slog.Logger) (*tls.Config, *certReloader, error) {
	if c.TLSCert == "" && c.TLSKey == "" {
		return nil, nil, nil
	}
	r, err := newCertReloader(c.TLSCert, c.TLSKey, log)
	if err != nil {
		return nil, nil, fmt.Errorf("tls certificate: %w", err)
	}
	tc := &tls.Config{MinVersion: tls.VersionTLS12, GetCertificate: r.GetCertificate}
	if c.TLSClientCA != "" {
		pool, err := loadCertPool(c.TLSClientCA)
		if err != nil {
			return nil, nil, fmt.Errorf("tls client CA: %w", err)
		}
		tc.ClientCAs = pool
		tc.ClientAuth = tls.VerifyClientCertIfGiven
	}
	return tc, r, nil
}

// requireClientCert answers 401 to a request whose connection has no verified
// client certificate. /healthz and /readyz are exempt, so that load balancer
// and container health checks, which have no certificate, keep working. A
// certificate that the CA did not sign fails the handshake before this.
func requireClientCert(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/healthz" && r.URL.Path != "/readyz" && (r.TLS == nil || len(r.TLS.VerifiedChains) == 0) {
			writeError(w, http.StatusUnauthorized, "invalid_request_error", "client_certificate_required", "",
				"a client certificate is required")
			return
		}
		next.ServeHTTP(w, r)
	})
}

// tlsErrorLog gives http.Server's own messages (failed handshakes) to the
// structured log instead of the standard logger.
type tlsErrorLog struct{ log *slog.Logger }

func (l tlsErrorLog) Write(p []byte) (int, error) {
	l.log.Warn(string(bytes.TrimRight(p, "\n")))
	return len(p), nil
}

// serve runs hs on ln: HTTPS (HTTP/1.1 and HTTP/2) when hs has a TLS
// configuration, plain HTTP otherwise.
func serve(hs *http.Server, ln net.Listener) error {
	if hs.TLSConfig != nil {
		return hs.ServeTLS(ln, "", "")
	}
	return hs.Serve(ln)
}
