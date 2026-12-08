package main

// Structured output: OpenAI's response_format on /v1/chat/completions.
//
//   {"type": "text"}                         no constraint (as if absent)
//   {"type": "json_object"}                  the reply is one JSON object
//   {"type": "json_schema", "json_schema": {"name": "...", "schema": {...},
//    "strict": true}}                         the reply is a JSON value of the schema
//
// The engine does the work (aarch64/jgram.s, shared/jgram.asm): it compiles
// the schema into a byte matcher and, at every token, allows only the tokens
// that continue a value of the schema, and the end of text only once the
// value is complete. The supported subset of JSON Schema, and the messages
// of what it refuses, are the engine's (docs/STRUCTURED.md); a refused
// schema comes back as ERROR 14 and is answered 400 here, before any of the
// reply is sent (a stream's head waits for the first token). "strict" is
// accepted either way: the reply always follows the schema.

import (
	"bytes"
	"encoding/json"
	"fmt"
	"net/http"
)

type responseFormat struct {
	Type       string          `json:"type"`
	JSONSchema json.RawMessage `json:"json_schema"`
}

type jsonSchemaFormat struct {
	Name   string          `json:"name"`
	Schema json.RawMessage `json:"schema"`
	Strict *bool           `json:"strict"`
}

// parseResponseFormat -> the request's grammar block, or nil for none.
func parseResponseFormat(raw json.RawMessage) (*Grammar, *apiError) {
	if isNullOrEmpty(raw) {
		return nil, nil
	}
	var rf responseFormat
	dec := json.NewDecoder(bytes.NewReader(raw))
	if err := dec.Decode(&rf); err != nil || raw[0] != '{' {
		return nil, badRequest("response_format", "invalid_value", "response_format must be an object with a type")
	}
	switch rf.Type {
	case "text":
		return nil, nil
	case "json_object":
		return &Grammar{Kind: grammarJSONObject}, nil
	case "json_schema":
	default:
		return nil, badRequest("response_format.type", "invalid_value",
			"response_format.type must be text, json_object or json_schema")
	}
	var js jsonSchemaFormat
	if isNullOrEmpty(rf.JSONSchema) || rf.JSONSchema[0] != '{' || json.Unmarshal(rf.JSONSchema, &js) != nil {
		return nil, badRequest("response_format.json_schema", "invalid_value",
			"response_format.json_schema must be an object with a schema")
	}
	if len(js.Schema) == 0 || string(js.Schema) == "null" {
		return nil, badRequest("response_format.json_schema.schema", "invalid_value",
			"response_format.json_schema.schema is required")
	}
	var compact bytes.Buffer
	if err := json.Compact(&compact, js.Schema); err != nil {
		return nil, badRequest("response_format.json_schema.schema", "invalid_value",
			"response_format.json_schema.schema is not valid JSON")
	}
	if compact.Len() > maxSchemaBytes {
		return nil, schemaError(fmt.Sprintf("schema too large (at most %d bytes)", maxSchemaBytes))
	}
	return &Grammar{Kind: grammarJSONSchema, Schema: compact.Bytes()}, nil
}

// schemaError: the 400 of a schema the engine refuses, its message as the
// engine wrote it.
func schemaError(msg string) *apiError {
	return &apiError{http.StatusBadRequest, "invalid_request_error", "invalid_schema",
		"response_format", "response_format: " + msg}
}
