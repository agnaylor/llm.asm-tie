package main

// GET /v1/build: the build manifest that scripts/tie build put into the image
// (/licenses/BUILD.JSON): the model file's sha256, its sources and licences,
// the engine version and commit, and an exact-mode reference answer that any
// deployment of the image must reproduce byte for byte (scripts/tie verify).
// The file is read once at start and served as it is.

import (
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"net/http"
	"os"
)

const maxBuildManifest = 1 << 20

// loadBuildManifest reads the manifest; a missing file is no error (images
// built before scripts/tie, or a model mounted by hand): nil, and /v1/build
// answers 404. A file that is there must be a JSON object under 1 MiB.
func loadBuildManifest(path string) ([]byte, error) {
	if path == "" {
		return nil, nil
	}
	b, err := os.ReadFile(path)
	if errors.Is(err, fs.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	if len(b) > maxBuildManifest {
		return nil, fmt.Errorf("%s: %d bytes, more than %d", path, len(b), maxBuildManifest)
	}
	var obj map[string]any
	if err := json.Unmarshal(b, &obj); err != nil {
		return nil, fmt.Errorf("%s: not a JSON object: %v", path, err)
	}
	return b, nil
}

func (s *Server) handleBuild(w http.ResponseWriter, r *http.Request) {
	if s.build == nil {
		writeError(w, http.StatusNotFound, "invalid_request_error", "not_found", "", "this image has no build manifest")
		return
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	w.Write(s.build)
}
