# AMI instructions from before the public AMI limit

Verbatim, as of main 35235a5 (2026-12-03), for reference. The live copies of
these texts are the `open` variants behind the switch
(`python3 scripts/site/public-amis.py open`, [DISTRIBUTION.md](../DISTRIBUTION.md#public-amis-the-limit-and-the-switch)).

## README.md

On AWS each release is also a public AMI in us-west-2, us-east-1 and eu-west-1. Look up the newest one by owner and name rather than copying an id:

```bash
AMI=$(aws ec2 describe-images --region us-west-2 --owners 035136508051 \
  --filters 'Name=name,Values=tie-qwen3-0.6b-q8_0-v*' \
  --query 'sort_by(Images,&CreationDate)[-1].ImageId' --output text)
aws ec2 run-instances --region us-west-2 --image-id "$AMI" --instance-type c7g.xlarge \
  --metadata-options HttpTokens=required --user-data 'TIE_TOKEN=<token>'
```

The ids of each version are in the release's `*.aws.txt`; an older id keeps launching after its deprecation date.

## Model pages (scripts/site/model.html.erb), above the recipes

Bare-metal images (arm64, no operating system) of MODELS are on the latest GitHub release, each with a `.sha256` checksum and a Sigstore signature. Public AMIs of the same images are in us-west-2, us-east-1 and eu-west-1; the AWS command below finds the newest.

## Model pages (scripts/site/models.rb), recipe "AWS, bare-metal AMI"

Public arm64 AMIs, no operating system. The image reads its token from `TIE_TOKEN` in the user data; launched without one it refuses every `/v1/` request. Owner account 035136508051, IMDSv2 only. The command looks up the newest release of MODEL by name, among AMIs owned by our release account only, so it keeps working as releases ship. To pin a release, put its tag in place of `v*`.

(The command, gotchas and teardown of that recipe did not change.)

## docs/DISTRIBUTION.md, AWS

  To launch the newest released AMI of a model without an id, look it up
  by owner and name (the owner is `tie-release`, 035136508051):

  ```bash
  AMI=$(aws ec2 describe-images --region us-west-2 --owners 035136508051 \
    --filters 'Name=name,Values=tie-qwen3-0.6b-q8_0-v*' \
    --query 'sort_by(Images,&CreationDate)[-1].ImageId' --output text)
  aws ec2 run-instances --region us-west-2 --image-id "$AMI" --instance-type c7g.xlarge \
    --metadata-options HttpTokens=required --user-data 'TIE_TOKEN=<token>'
  ```

  The name filter is `tie-<row>-v*`; adding `--include-deprecated` also
  finds AMIs past their deprecation time.

## /images

Had no AWS section; it ended with the raw images and the package page.

## Release notes (v0.5.4's AMI block)

**AMIs** (arm64, no operating system, IMDSv2 only, owner 035136508051). Pass `TIE_TOKEN=...` in the user data. Without a token the image refuses `/v1/`.

| | us-west-2 | us-east-1 | eu-west-1 |
|---|---|---|---|
| Qwen3-0.6B | ami-… | ami-… | ami-… |
| Qwen3-1.7B | ami-… | ami-… | ami-… |
