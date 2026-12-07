# Release notes template

The blocks that go between a release's headline and its "Since X:" list
(v0.5.4 is the model). Fill in VERSION, the AMI ids from the release's
`*.aws.txt` files and the rows, one column per region of `DIST_AMI_REGIONS`
(now us-west-2 only). The AMI block follows the public AMI switch
(`python3 scripts/site/public-amis.py`, [DISTRIBUTION.md](DISTRIBUTION.md#public-amis-the-limit-and-the-switch)).

```markdown
**Containers** (linux/amd64 + linux/arm64, cosign-signed, provenance + SBOM). Mirrored at `public.ecr.aws/l8v8o8l0/tie`.

- `ghcr.io/jpr5/tie:server-qwen3-0.6b-q8_0`
- `ghcr.io/jpr5/tie:server-qwen3-1.7b-q8_0`
- `ghcr.io/jpr5/tie:server-kev-4b-q8_0` (Kev decisions at `/v1/systemone`)
- `ghcr.io/jpr5/tie:eval-qwen3-0.6b-q8_0`
- `ghcr.io/jpr5/tie:eval-qwen3-1.7b-q8_0`
- `ghcr.io/jpr5/tie:import-vVERSION` (makes an AMI of a bare-metal image in your own AWS account)

All of them: `curl -L trustedinference.ai/images`
```

<!-- public-amis:limited -->
```markdown
**AMIs** (arm64, no operating system, IMDSv2 only, owner 035136508051). Pass `TIE_TOKEN=...` in the user data. Without a token the image refuses `/v1/`.

| | us-west-2 |
|---|---|
| Qwen3-0.6B | ami-… |
| Qwen3-1.7B | ami-… |

Another region: `aws ec2 copy-image --source-region us-west-2 --source-image-id ami-… --region REGION --name NAME` copies one into your own account.

AWS lets our new account make only 5 AMIs public per region until it raises the limit (we've asked), so older releases aren't public. Any release, any region, in your own account: `docker run --rm -v ~/.aws:/root/.aws:ro -e AWS_PROFILE ghcr.io/jpr5/tie:import-vVERSION qwen3-0.6b-q8_0 --region us-west-2` prints the AMI id ([how it works](https://github.com/jpr5/llm.asm/blob/main/docs/DISTRIBUTION.md#your-own-ami)).
```

A row the release could not make public (the `public` job's summary says
which) gets "not public yet: use the import image" in place of its ids.
<!-- /public-amis:limited -->
<!-- public-amis:open (switched off)
```markdown
**AMIs** (arm64, no operating system, IMDSv2 only, owner 035136508051). Pass `TIE_TOKEN=...` in the user data. Without a token the image refuses `/v1/`.

| | us-west-2 |
|---|---|
| Qwen3-0.6B | ami-… |
| Qwen3-1.7B | ami-… |

Another region: `aws ec2 copy-image --source-region us-west-2 --source-image-id ami-… --region REGION --name NAME` copies one into your own account.
```
/public-amis:open -->

```markdown
**Raw images** for Azure, Google Cloud or your own hardware are attached below, signed (`.sigstore.json`), with sha256.
```
