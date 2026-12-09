package verify

// Evidence recorded from the bare-metal image on real Azure confidential VMs
// (Standard_DC2as_v5, AMD SEV-SNP, westus; make baremetal-image-x86-cvm
// BMX_ENGINE=asmllm with Qwen3-0.6B Q8_0 and qwen3-0.6b-BUILD.JSON as
// \LICENSES\BUILD.JSON), fetched with tie-attest verify --fetch-certs --save
// (the VCEK from AMD's KDS is in the files). azure-bm: the clean image;
// azure-bm-tmodel: one bit of the model flipped; azure-bm-tefi: one byte of
// BOOTX64.EFI's banner changed. qemu-bm: the echo CVM image under QEMU with
// OVMF and swtpm (no HCL report, so no platform), for the event log and
// quote without hardware.

import (
	"bytes"
	"encoding/binary"
	"strings"
	"testing"
	"time"
)

// Authenticode SHA-256 of the BOOTX64.EFI each image booted (ImageDigestFile)
const (
	bmImage     = "ca308c72f376d6bfb92363c005e352378e22336597518efdc437c551d93898ac"
	bmImageTEFI = "5c3705f2bda758471e8a746efddca1b24ce13bb9f22dfe5566c5ddbb310bb82a"
	qemuImage   = "5ce2be20b4db851b86d22cec84e146cb9662ef8bf6769284ff973d77b5fbb1a2"
	// SHA-256 of the LLM.CFG of the Azure images (its token included)
	bmConfig = "a804046a6279328c5fca6460894f7aae13a9dd52c76f1680c61fc033dc63bd63"
)

// recorded 2026-12-09; certificates are checked as of then
var bmRecorded = time.Date(2026, 12, 9, 9, 35, 0, 0, time.UTC)

func bmExpect(t *testing.T, nonce []byte) Expect {
	return Expect{Nonce: nonce, Manifest: manifest(t), SNPMeasurements: []string{azureMeasurement},
		ImageDigests: []string{bmImage}, ConfigSHA256: bmConfig, Now: bmRecorded}
}

func TestBareMetalEvidence(t *testing.T) {
	ev, nonce := load(t, "azure-bm")
	res := Verify(ev, bmExpect(t, nonce))
	if !res.OK() {
		t.Fatalf("failed: %q", failedChecks(res))
	}
	if res.ModelSHA256 != "14dc92c18dfd4182be6627558f716b9e7c5ebf9bc657b0ff700304e5a6502796" {
		t.Fatalf("model %s", res.ModelSHA256)
	}
	for _, want := range []string{"boot image is the expected BOOTX64.EFI", "event log replays to the quoted PCR 4",
		"event log replays to the quoted PCR 15", "platform report is fresh", "measured LLM.CFG is the expected one"} {
		found := false
		for _, c := range res.Checks {
			found = found || (c.Status == "ok" && strings.HasPrefix(c.What, want))
		}
		if !found {
			t.Errorf("no passing check %q", want)
		}
	}
}

// exactly one check fails, and it is the one named
func mustFailOnly(t *testing.T, r *Result, substr string) {
	t.Helper()
	f := failedChecks(r)
	if len(f) != 1 || !strings.Contains(f[0], substr) {
		t.Fatalf("want exactly one failed check containing %q, failed: %q", substr, f)
	}
}

func TestBareMetalTamperedModel(t *testing.T) {
	ev, nonce := load(t, "azure-bm-tmodel")
	mustFailOnly(t, Verify(ev, bmExpect(t, nonce)), "measured model")
}

func TestBareMetalOtherImage(t *testing.T) {
	ev, nonce := load(t, "azure-bm-tefi")
	mustFailOnly(t, Verify(ev, bmExpect(t, nonce)), "boot image is the expected BOOTX64.EFI")
	exp := bmExpect(t, nonce)
	exp.ImageDigests = []string{bmImageTEFI}
	if res := Verify(ev, exp); !res.OK() {
		t.Fatalf("with its own image: %q", failedChecks(res))
	}
}

func TestBareMetalWrongNonceAndConfig(t *testing.T) {
	ev, nonce := load(t, "azure-bm")
	exp := bmExpect(t, append([]byte{1}, nonce[1:]...))
	res := Verify(ev, exp)
	mustFail(t, res, "nonce is ours")
	mustFail(t, res, "quote covers SHA-256(nonce)")
	mustFail(t, res, "platform report is fresh")
	exp = bmExpect(t, nonce)
	exp.ConfigSHA256 = strings.Repeat("0", 64)
	mustFailOnly(t, Verify(ev, exp), "measured LLM.CFG")
}

// A measurement changed in the served events, with the quote and the log
// as they were: the replay and the log both disagree.
func TestBareMetalEditedEvent(t *testing.T) {
	ev, nonce := load(t, "azure-bm")
	ev.Events[2].SHA256 = "14dc92c18dfd4182be6627558f716b9e7c5ebf9bc657b0ff700304e5a6502797"
	res := Verify(ev, bmExpect(t, nonce))
	mustFail(t, res, "events replay to the quoted PCR 15 value")
	mustFail(t, res, "PCR 15 events are the measurements")
}

// The event log edited: a PCR 4 digest changed no longer replays.
func TestBareMetalEditedLog(t *testing.T) {
	ev, nonce := load(t, "azure-bm")
	log, err := ParseEventLog(ev.EventLog)
	if err != nil {
		t.Fatal(err)
	}
	var d []byte
	for _, e := range log {
		if e.PCR == 4 && e.Type == evEFIBootSvcsApp {
			d = e.SHA256
		}
	}
	i := bytes.Index(ev.EventLog, d)
	if d == nil || i < 0 {
		t.Fatal("no boot application event")
	}
	ev.EventLog[i] ^= 1
	res := Verify(ev, bmExpect(t, nonce))
	mustFail(t, res, "event log replays to the quoted PCR 4")
	mustFail(t, res, "boot image is the expected BOOTX64.EFI")
}

func TestBareMetalQEMU(t *testing.T) {
	ev, nonce := load(t, "qemu-bm")
	res := Verify(ev, Expect{Nonce: nonce, AllowNoPlatform: true, ImageDigests: []string{qemuImage}})
	// the echo image has no model; the served manifest names Qwen3's
	mustFailOnly(t, res, "measured model")
	res = Verify(ev, Expect{Nonce: nonce, ImageDigests: []string{qemuImage}})
	mustFail(t, res, "platform report present")
}

// Every truncation of a real log is refused or parses to fewer events,
// never read past its end.
func TestParseEventLogTruncated(t *testing.T) {
	ev, _ := load(t, "azure-bm")
	full, err := ParseEventLog(ev.EventLog)
	if err != nil || len(full) != 61 {
		t.Fatalf("%d events, %v", len(full), err)
	}
	for n := 0; n < len(ev.EventLog); n += 7 {
		got, err := ParseEventLog(ev.EventLog[:n])
		if err == nil && len(got) >= len(full) {
			t.Fatalf("truncated to %d: %d events, no error", n, len(got))
		}
	}
	// the first event2's data size made huge
	bad := append([]byte(nil), ev.EventLog...)
	spec := 32 + int(binary.LittleEndian.Uint32(bad[28:]))
	off := spec + 12
	for i := 0; i < int(binary.LittleEndian.Uint32(bad[spec+8:])); i++ {
		alg := binary.LittleEndian.Uint16(bad[off:])
		off += 2 + map[uint16]int{4: 20, 0xB: 32, 0xC: 48}[alg]
	}
	binary.LittleEndian.PutUint32(bad[off:], 1<<30)
	if _, err := ParseEventLog(bad); err == nil {
		t.Fatal("an event length past the end was not refused")
	}
}
