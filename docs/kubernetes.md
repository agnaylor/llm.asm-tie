# Kubernetes

The Helm chart in [`deploy/helm/tie`](../deploy/helm/tie) runs a server image
on any cluster with arm64 or x86-64 (AVX2) nodes. The images are multi-arch,
so the same release runs on either.

```bash
git clone --depth 1 https://github.com/jpr5/llm.asm.git
helm install tie llm.asm/deploy/helm/tie --namespace tie --create-namespace \
  --set model=qwen3-1.7b-q8_0
kubectl -n tie rollout status deployment/tie --timeout 15m
TOKEN=$(kubectl -n tie get secret tie -o jsonpath='{.data.api-key}' | base64 -d)
kubectl -n tie port-forward svc/tie 8080:8080 &
curl -s localhost:8080/v1/chat/completions -H "Authorization: Bearer $TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":64}'
```

`model` is a row of [`scripts/dist/models.tsv`](../scripts/dist/models.tsv)
that ships a server image; the pod runs `ghcr.io/jpr5/tie:server-<model>`.
Each row has a preset in `values.yaml` with the memory it needs. Every value
is described in [`values.yaml`](../deploy/helm/tie/values.yaml).

## What it creates

- A Deployment, or a StatefulSet when the model downloads into a volume (below).
- A ClusterIP Service on port 8080.
- A Secret with a generated bearer token (48 characters, kept across
  upgrades), mounted as a file and passed with `API_KEY_FILE`. Every request
  but `/healthz` and `/readyz` needs it.
- A ServiceAccount with no API token mounted.
- Optional: an Ingress, a PodDisruptionBudget, a NetworkPolicy.

Your own token: `--set apiKey.existingSecret=NAME` (key `api-key`, or set
`apiKey.existingSecretKey`), or `--set apiKey.value=...`. The server reads it
at start, so restart the pods after changing it:
`kubectl -n tie rollout restart deployment/tie`. `apiKey.enabled=false`
leaves the API open to anyone who can reach the Service.

## CPUs, threads and memory

`cpu` (default 4, 16 for Qwen3.6-35B-A3B) is both the request and the limit.
The server reads the pod's CPU quota from its cgroup and runs the engine with
one thread per core of it, so `cpu` is the number of cores TIE uses: the
engine is built to use every CPU it is given, and threads beyond the quota
only compete with each other. Whole cores with equal requests and limits give
the pod the Guaranteed QoS class, and with the kubelet's `static` CPU manager
policy, cores of its own.

`memory` defaults to the model's preset: the model plus four slots of
2,048-token cache with headroom. Raise it with `SLOTS` or `CTX_LEN`.

`resources` replaces both when set. Without `limits.cpu` the chart passes
`THREADS` as `requests.cpu` rounded up; `threads` sets it outright.

Other server settings go in `env`, as in [server/README.md](../server/README.md#configuration):

```yaml
env:
  SLOTS: "8"
  CTX_LEN: "4096"
  QUEUE_SIZE: "16"
  LOG_FORMAT: json
```

## Models downloaded on first start

The Qwen3.6-35B-A3B image holds no model: on first start the server downloads
the pinned 22.1 GB file into `/models`, checks its size and sha256, then loads
it. For such a model the chart runs a StatefulSet with one ReadWriteOnce claim
per replica (32 GiB), so every replica downloads once and keeps the file
across restarts and upgrades. The claims stay after `helm uninstall`
(`persistence.retain`); delete them with the namespace or by hand.

```bash
helm install tie llm.asm/deploy/helm/tie --namespace tie --create-namespace \
  -f llm.asm/deploy/helm/tie/examples/qwen3.6-35b.yaml
kubectl -n tie logs -f statefulset/tie      # download progress
kubectl -n tie rollout status statefulset/tie --timeout 60m
```

Set `persistence.storageClass` where the cluster has no default class. A
StatefulSet does not replace a pod that keeps failing when you upgrade it:
after fixing the values, delete the pod (`kubectl -n tie delete pod tie-0`). To
share one volume, give `persistence.existingClaim` (a Deployment then mounts
it; use ReadWriteMany for more than one replica, with the file already in
it, as two pods would download into the same place). Behind a proxy, add
`HTTPS_PROXY` to `env`.

`modelFile` (`url`, `sha256`, `size`, `name`) makes the server download
another file the same way. Only the download images carry a CA bundle; the
others have no certificates to check HTTPS with.

## Probes

`/healthz` answers 200 while the process runs, through the download and the
model load; `/readyz` answers 200 once the engine has loaded the model. The
liveness and startup probes use `/healthz`, so a pod still downloading or
loading is never restarted, and the readiness probe keeps it out of the
Service until `/readyz` passes. A model that takes longer than the server's
`ENGINE_STARTUP_TIMEOUT` (2 minutes; 15 for Qwen3.6-35B-A3B) to load makes
the server exit and the pod restart: raise it in `env` for slow disks.

## Security

The images are built from scratch and run as user 65532. The chart runs them
with a read-only root filesystem, no privilege escalation, all capabilities
dropped and the runtime's default seccomp profile; the only writable path is
the model volume.

TIE speaks plain HTTP. Keep the Service inside the cluster, or terminate TLS
at the ingress controller:

```yaml
ingress:
  enabled: true
  className: nginx
  annotations:
    nginx.ingress.kubernetes.io/proxy-read-timeout: "600"
    nginx.ingress.kubernetes.io/proxy-buffering: "off"   # streamed answers
  hosts:
    - host: tie.example.com
      paths: [{path: /, pathType: Prefix}]
  tls:
    - secretName: tie-tls
      hosts: [tie.example.com]
```

`networkPolicy.enabled=true` admits port 8080 from `networkPolicy.from`
(default: pods in the same namespace) and allows egress only to DNS and, for
a model that downloads, to port 443. Add the ingress controller's namespace to
`from` when using an Ingress.

## Choosing nodes

```yaml
nodeSelector:
  kubernetes.io/arch: arm64     # or amd64
```

[`examples/arm64.yaml`](../deploy/helm/tie/examples/arm64.yaml) and
[`examples/amd64.yaml`](../deploy/helm/tie/examples/amd64.yaml) do the same
with node affinity, with commented instance-type, toleration and AVX2 label
examples. Several replicas spread with `topologySpreadConstraints`; with
`podDisruptionBudget.enabled=true` a drain keeps `minAvailable` of them up.

## Pinning a release

From the repository, the chart runs the moving `server-<model>` tag. Pin a
release with `--set image.tag=server-<model>-v<release>`, or a digest with
`image.digest`. The chart published with each release (below) pins its own
release's tags.

## Published chart

From the next release, each release tag also pushes the chart to
`oci://ghcr.io/jpr5/charts/tie`, versioned as the release and signed with
the same keyless identity as the images:

```bash
helm install tie oci://ghcr.io/jpr5/charts/tie --version <release> \
  --namespace tie --create-namespace --set model=qwen3-0.6b-q8_0
```

## Tested

CI (`.github/workflows/helm.yml`) lints the chart, renders it for every
model, validates every optional object against a kind API server, and on
kind clusters on x86-64 and arm64 runners installs Qwen3-0.6B, waits for it
to be ready, checks a chat answer and that requests without the token or with
a wrong one get 401, and runs `helm test`. It also installs the download path:
the Qwen3.6 image with Qwen3.5-2B's 2 GB file in place of its own, which runs
as a StatefulSet that downloads into its claim through the NetworkPolicy and
turns ready, refuses a pod in another namespace, and after an upgrade starts
from the file already in its claim. Not tested: the 22.1 GB file, an Ingress
controller in front, and managed clusters (EKS, AKS, GKE).
