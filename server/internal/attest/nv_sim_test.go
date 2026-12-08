//go:build tpmsim

package attest

import (
	"bytes"
	"testing"

	"github.com/google/go-tpm/tpm2/transport/simulator"
)

// The user-data index is defined on first use, then rewritten.
func TestSimNVUserData(t *testing.T) {
	sim, err := simulator.OpenSimulator()
	if err != nil {
		t.Fatal(err)
	}
	defer sim.Close()
	for _, n := range []string{"first nonce", "second nonce"} {
		if err := nvWrite(sim, AzureUserDataIndex, UserData([]byte(n))); err != nil {
			t.Fatalf("write: %v", err)
		}
		got, err := nvRead(sim, AzureUserDataIndex)
		if err != nil || !bytes.Equal(got, UserData([]byte(n))) {
			t.Fatalf("read back: %v %x", err, got)
		}
	}
}
