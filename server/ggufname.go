package main

// The default model id. Without MODEL_NAME the server answers to
// "qwen3-0.6b", as it always has, except for a llama, qwen2, granite, phi3,
// gemma4 or gpt-oss GGUF file: that answers to its file name without ".gguf". The architecture is read
// from the file's key / value table (general.architecture).

import (
	"bufio"
	"encoding/binary"
	"errors"
	"io"
	"os"
	"path/filepath"
	"strings"
)

const defaultModelName = "qwen3-0.6b"

func modelNameFor(path string) string {
	base := filepath.Base(path)
	if !strings.EqualFold(filepath.Ext(base), ".gguf") {
		return defaultModelName
	}
	switch arch, _ := ggufArch(path); arch {
	case "llama", "qwen2", "granite", "phi3", "gemma4", "gpt-oss":
		return base[:len(base)-len(".gguf")]
	}
	return defaultModelName
}

// ggufArch reads general.architecture from a GGUF file (version 2 or 3).
func ggufArch(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	return ggufArchFrom(bufio.NewReader(f))
}

func ggufArchFrom(r *bufio.Reader) (string, error) {
	le := binary.LittleEndian
	var hdr [24]byte
	if _, err := io.ReadFull(r, hdr[:]); err != nil {
		return "", err
	}
	if string(hdr[:4]) != "GGUF" || (le.Uint32(hdr[4:]) != 2 && le.Uint32(hdr[4:]) != 3) {
		return "", errors.New("not a GGUF file of version 2 or 3")
	}
	u32 := func() (uint32, error) {
		var b [4]byte
		_, err := io.ReadFull(r, b[:])
		return le.Uint32(b[:]), err
	}
	u64 := func() (uint64, error) {
		var b [8]byte
		_, err := io.ReadFull(r, b[:])
		return le.Uint64(b[:]), err
	}
	str := func(keep bool) (string, error) {
		n, err := u64()
		if err != nil {
			return "", err
		}
		if n > 1<<24 {
			return "", errors.New("GGUF string too long")
		}
		if !keep {
			_, err = r.Discard(int(n))
			return "", err
		}
		b := make([]byte, n)
		_, err = io.ReadFull(r, b)
		return string(b), err
	}
	size := map[uint32]int{0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
	skip := func(typ uint32) error {
		if n, ok := size[typ]; ok {
			_, err := r.Discard(n)
			return err
		}
		if typ == 8 {
			_, err := str(false)
			return err
		}
		if typ != 9 {
			return errors.New("GGUF value of unknown type")
		}
		et, err := u32()
		if err != nil {
			return err
		}
		cnt, err := u64()
		if err != nil {
			return err
		}
		if n, ok := size[et]; ok {
			if cnt > 1<<40 {
				return errors.New("GGUF array too long")
			}
			_, err = r.Discard(int(cnt) * n)
			return err
		}
		if et != 8 {
			return errors.New("GGUF array of unsupported type")
		}
		for ; cnt > 0; cnt-- {
			if _, err := str(false); err != nil {
				return err
			}
		}
		return nil
	}
	for n := le.Uint64(hdr[16:]); n > 0; n-- {
		key, err := str(true)
		if err != nil {
			return "", err
		}
		typ, err := u32()
		if err != nil {
			return "", err
		}
		if key == "general.architecture" && typ == 8 {
			return str(true)
		}
		if err := skip(typ); err != nil {
			return "", err
		}
	}
	return "", errors.New("GGUF file without general.architecture")
}
