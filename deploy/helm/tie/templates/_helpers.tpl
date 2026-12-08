{{- define "tie.name" -}}
{{- .Chart.Name | trunc 63 | trimSuffix "-" -}}
{{- end -}}

{{- define "tie.fullname" -}}
{{- if contains .Chart.Name .Release.Name -}}
{{- .Release.Name | trunc 63 | trimSuffix "-" -}}
{{- else -}}
{{- printf "%s-%s" .Release.Name .Chart.Name | trunc 63 | trimSuffix "-" -}}
{{- end -}}
{{- end -}}

{{- define "tie.selectorLabels" -}}
app.kubernetes.io/name: {{ include "tie.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end -}}

{{- define "tie.labels" -}}
helm.sh/chart: {{ printf "%s-%s" .Chart.Name .Chart.Version | replace "+" "_" }}
{{ include "tie.selectorLabels" . }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
tie.trustedinference.ai/model: {{ .Values.model | quote }}
{{- end -}}

{{- define "tie.serviceAccountName" -}}
{{- if .Values.serviceAccount.create -}}
{{- default (include "tie.fullname" .) .Values.serviceAccount.name -}}
{{- else -}}
{{- default "default" .Values.serviceAccount.name -}}
{{- end -}}
{{- end -}}

{{/* The model's preset, as YAML (empty for a model without one). */}}
{{- define "tie.preset" -}}
{{- toYaml (index .Values.presets .Values.model | default dict) -}}
{{- end -}}

{{- define "tie.image" -}}
{{- $i := .Values.image -}}
{{- if $i.digest -}}
{{- printf "%s@%s" $i.repository $i.digest -}}
{{- else if $i.tag -}}
{{- printf "%s:%s" $i.repository $i.tag -}}
{{- else if eq .Chart.AppVersion "latest" -}}
{{- printf "%s:server-%s" $i.repository .Values.model -}}
{{- else -}}
{{- printf "%s:server-%s-v%s" $i.repository .Values.model .Chart.AppVersion -}}
{{- end -}}
{{- end -}}

{{/* Does the server download a model file into /models? */}}
{{- define "tie.fetch" -}}
{{- $p := include "tie.preset" . | fromYaml -}}
{{- if or $p.fetch .Values.modelFile.url -}}true{{- end -}}
{{- end -}}

{{/* Is there a volume at /models? */}}
{{- define "tie.persistence" -}}
{{- $e := .Values.persistence.enabled -}}
{{- if or .Values.persistence.existingClaim (eq (toString $e) "true") (and (eq (toString $e) "<nil>") (include "tie.fetch" .)) -}}true{{- end -}}
{{- end -}}

{{/* StatefulSet: a volume made by the chart, one claim per replica. */}}
{{- define "tie.statefulset" -}}
{{- if and (include "tie.persistence" .) (not .Values.persistence.existingClaim) -}}true{{- end -}}
{{- end -}}

{{- define "tie.secretName" -}}
{{- default (include "tie.fullname" .) .Values.apiKey.existingSecret -}}
{{- end -}}

{{/* "4" -> 4, "1500m" -> 2: whole cores, rounded up. */}}
{{- define "tie.cores" -}}
{{- $c := toString . -}}
{{- if hasSuffix "m" $c -}}
{{- div (add (trimSuffix "m" $c | atoi) 999) 1000 -}}
{{- else -}}
{{- ceil (float64 $c) | int -}}
{{- end -}}
{{- end -}}

{{- define "tie.resources" -}}
{{- if .Values.resources -}}
{{- toYaml .Values.resources -}}
{{- else -}}
{{- $p := include "tie.preset" . | fromYaml -}}
{{- $cpu := .Values.cpu | default $p.cpu | default 4 -}}
{{- $mem := .Values.memory | default $p.memory -}}
{{- if not $mem -}}
{{- fail (printf "model %q has no preset: set memory (or resources)" .Values.model) -}}
{{- end -}}
requests:
  cpu: {{ $cpu | quote }}
  memory: {{ $mem | quote }}
limits:
  cpu: {{ $cpu | quote }}
  memory: {{ $mem | quote }}
{{- end -}}
{{- end -}}

{{/* THREADS: the threads value, else whole cores of requests.cpu when there is no CPU limit. */}}
{{- define "tie.threads" -}}
{{- if .Values.threads -}}
{{- .Values.threads -}}
{{- else -}}
{{- $r := include "tie.resources" . | fromYaml -}}
{{- if and (not (dig "limits" "cpu" "" $r)) (dig "requests" "cpu" "" $r) -}}
{{- include "tie.cores" (dig "requests" "cpu" "" $r) -}}
{{- end -}}
{{- end -}}
{{- end -}}
