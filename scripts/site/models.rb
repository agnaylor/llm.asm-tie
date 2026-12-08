#!/usr/bin/env ruby
# Renders the per-model pages of trustedinference.ai from scripts/site/families/*.yml.
#
#   ruby scripts/site/models.rb OUTDIR      # OUTDIR: a checkout of the gh-pages branch
#
# Writes OUTDIR/models/index.html, OUTDIR/models/<slug>/index.html and
# OUTDIR/models/build-your-own/index.html (build-your-own.html.erb, .yml).
# One YAML file per model family; release.yml holds the shared settings. No
# page carries a release number, digest, checksum or AMI id, so a release
# needs no edit here.

require 'yaml'
require 'erb'
require 'cgi'
require 'fileutils'

DATA = File.join(__dir__, 'families')
# Sigstore's own cosign image, for checking our images with Docker alone.
COSIGN_IMAGE = 'ghcr.io/sigstore/cosign/cosign:v3.1.6'
# The Helm chart's per-model presets (memory, download), for the Kubernetes recipe.
CHART_VALUES = File.expand_path('../../deploy/helm/tie/values.yaml', __dir__)
CHART_PRESETS = YAML.load_file(CHART_VALUES)['presets']

out = ARGV[0] or abort 'usage: models.rb OUTDIR'
abort "#{out}: not a directory" unless File.directory?(out)

release = YAML.load_file(File.join(DATA, 'release.yml'))
HOW = YAML.load_file(File.join(DATA, 'how.yml'))
families = Dir[File.join(DATA, '*.yml')].sort
  .reject { |f| %w[release.yml how.yml].include?(File.basename(f)) }
  .map { |f| YAML.load_file(f) }
  .sort_by { |f| [f['order'] || 99, f['slug']] }

# Everything a template can call.
class Page
  attr_reader :f, :r, :families

  def initialize(family, release, families)
    @f = family
    @r = release
    @families = families
  end

  def h(s)
    CGI.escapeHTML(s.to_s)
  end

  def slug(s)
    s.to_s.downcase.gsub(/[^a-z0-9]+/, '-').gsub(/\A-|-\z/, '')
  end

  # Inline markup in the YAML: `code` and [text](url), nothing else.
  def md(s)
    t = h(s)
    t = t.gsub(/`([^`]+)`/) { "<code>#{$1}</code>" }
    t.gsub(/\[([^\]]+)\]\(([^)\s]+)\)/) { %(<a href="#{$2}">#{$1}</a>) }
  end

  def cmd(code, label = nil)
    l = label ? %(<p class="cmd-label">#{md(label)}</p>) : ''
    %(#{l}<div class="cmd multi"><pre class="snippet"><code>#{h(code.to_s.chomp)}</code></pre>) +
      %(<button type="button" class="copy" data-copy>Copy</button><span class="sr-only" role="status" data-copy-status></span></div>)
  end

  def badge(status)
    case status
    when 'tested' then %(<span class="badge ok">verified</span>)
    when 'next' then %(<span class="badge warn">next release</span>)
    when 'untested' then %(<span class="badge warn">needs verification</span>)
    when 'unshipped' then %(<span class="badge off">not shipped</span>)
    else ''
    end
  end

  # A recipe with `arch:` variants carries one badge when they agree, else one per variant.
  ARCH_TAB = { 'arm64' => 'arm64 (Graviton)', 'amd64' => 'x86-64 (Intel)' }.freeze
  def arch_statuses(rc)
    (rc['arch'] || []).map { |a| a['status'] }.uniq
  end

  def recipe_badge(rc)
    return badge(rc['status']) unless rc['arch']
    s = arch_statuses(rc)
    s.size == 1 ? badge(s.first) : ''
  end

  # The command of a recipe, or an arm64 | x86-64 switch over one command per
  # architecture. Without JavaScript every variant shows under its label.
  def recipe_cmd(rc)
    return cmd(rc['code']) unless rc['arch']
    id = h(rc['id'] || slug(rc['title']))
    each = arch_statuses(rc).size > 1
    tabs = rc['arch'].each_with_index.map do |a, i|
      %(<button type="button" role="tab" id="#{id}-#{a['id']}-tab" aria-controls="#{id}-#{a['id']}" aria-selected="#{i.zero?}" tabindex="#{i.zero? ? 0 : -1}" data-arch="#{a['id']}">#{h(a['tab'] || ARCH_TAB.fetch(a['id'], a['id']))}</button>)
    end
    panels = rc['arch'].map do |a|
      label = md(a['label']) + (each ? " #{badge(a['status'])}" : '')
      %(<div class="arch-panel" id="#{id}-#{a['id']}" data-arch="#{a['id']}"><p class="cmd-label">#{label}</p>#{cmd(a['code'])}</div>)
    end
    %(<div class="arch" data-arch-switch><div class="arch-tabs" role="tablist" aria-label="CPU architecture" hidden>#{tabs.join}</div>) +
      panels.join + '</div>'
  end

  # A row of the Variants table: what the reader can do with it, and the recipe if they build it.
  VARIANT = { 'shipped' => ['shipped', 'ok'], 'source' => ['build it yourself', nil], 'next' => ['next release', 'warn'],
              'held' => ['held back', 'off'], 'unshipped' => ['not supported', 'off'] }.freeze
  def variant_status(v)
    label, cls = VARIANT.fetch(v['status']) { abort "#{f['slug']}: variant status #{v['status'].inspect}" }
    ids = ((f['source'] || {})['recipes'] || []).map { |rc| rc['id'] }
    abort "#{f['slug']}: #{v['name']} is build-it-yourself with no recipe" if v['status'] == 'source' && !v['recipe']
    abort "#{f['slug']}: no recipe #{v['recipe']}" if v['recipe'] && !ids.include?(v['recipe'])
    b = %(<span class="badge#{cls ? " #{cls}" : ''}">#{label}</span>)
    v['recipe'] ? %(#{b} <a class="how" href="#build-#{h v['recipe']}">how</a>) : b
  end

  def image(tag)
    img = r['images'][tag] or abort "#{f['slug']}: image #{tag} not in release.yml"
    img.merge('tag' => tag, 'ref' => "#{r['registry']}:#{tag}")
  end

  # A model file that is not baked into an image: the server image runs it from a mounted directory.
  # Returns the docker flags and the line that fetches the file.
  def mount_flags(m)
    flags = "-v $PWD/models:/models:ro -e MODEL_PATH=/models/#{m['file']} "
    flags += "-e MODEL_NAME=#{m['model_name']} " if m['model_name']
    fetch = m['url'] ? "mkdir -p models && curl -L -o models/#{m['file']} #{m['url']}\n" : "# models/#{m['file']}: see Build it yourself above\n"
    [flags, fetch]
  end

  # An Azure VM size counts against two vCPU quotas in its region: the regional
  # total (`cores`) and its size family; a new subscription gets 4 of each.
  # Standard_E8ps_v5 -> 8 vCPU, standardEPSv5Family.
  def azure_quota_note(size)
    size =~ /\AStandard_([A-Z])(\d+)([a-z]+)_v5\z/ or abort "#{f['slug']}: no quota family known for #{size}"
    vcpu, fam = $2.to_i, "standard#{$1}#{$3.upcase}v5Family"
    scope = '/subscriptions/$SUB/providers/Microsoft.Compute/locations/westus2'
    base = "#{size} counts against two vCPU quotas in westus2: Total Regional vCPUs (`cores`) and its family, `#{fam}`. A new subscription gets 4 of each; `az vm list-usage --location westus2 -o table` shows them."
    return "#{base} A bigger size, or a second VM, needs more: Portal, Quotas, Compute." if vcpu <= 4
    "#{base} This size needs both raised to #{vcpu}: in the Portal under Quotas, Compute (region West US 2), or with " \
      "`az quota update --resource-name #{fam} --scope #{scope} --limit-object value=#{vcpu} --resource-type dedicated` " \
      "and the same with `--resource-name cores`, where `SUB=$(az account show --query id -o tsv)` (once per subscription first: `az provider register --namespace Microsoft.Quota`)."
  end

  # The Helm chart in deploy/helm/tie, for the image's row. Its presets give
  # the memory and whether the pod downloads its model.
  def kubernetes_recipe(c, img)
    row = img['tag'].delete_prefix('server-')
    p = CHART_PRESETS[row] or abort "#{f['slug']}: no preset for #{row} in #{CHART_VALUES}"
    kind = p['fetch'] ? 'statefulset' : 'deployment'
    cores = p['cpu'] || 4
    gib = ->(q) { q.to_s.sub(/Gi\z/, ' GiB') }
    {
      'id' => 'kubernetes', 'title' => 'Kubernetes (Helm)', 'status' => c['k8s_status'] || 'untested',
      'text' => "The Helm chart in the repository: a #{p['fetch'] ? 'StatefulSet' : 'Deployment'}, a ClusterIP Service and a generated bearer token, " \
                "on arm64 or x86-64 (AVX2) nodes. #{cores} cores and #{gib.(p['memory'])} per pod. " \
                "The pod runs as a non-root user with a read-only root filesystem.",
      'code' => "git clone --depth 1 https://github.com/jpr5/llm.asm.git\n" \
                "helm install tie llm.asm/deploy/helm/tie --namespace tie --create-namespace \\\n" \
                "  --set model=#{row}\n" \
                "kubectl -n tie rollout status #{kind}/tie --timeout #{p['fetch'] ? '60m' : '15m'}   # #{p['fetch'] ? 'the download and ' : ''}the model load\n" \
                "TOKEN=$(kubectl -n tie get secret tie -o jsonpath='{.data.api-key}' | base64 -d)\n" \
                "kubectl -n tie port-forward svc/tie 8080:8080 >/dev/null &\n" \
                'HOST=localhost',
      'gotchas' => [
        "`--set cpu=N` gives each pod N cores, as both request and limit, and the engine runs N threads. Whole cores give the pod the Guaranteed QoS class.",
        (p['fetch'] ? "Each replica downloads the model file into its own #{gib.(p['storage'])} ReadWriteOnce volume before it turns ready, and keeps it across restarts and upgrades. Set `persistence.storageClass` where the cluster has no default." : nil),
        "Plain HTTP inside the cluster. To reach it from outside, `--set ingress.enabled=true` with an ingress controller that terminates TLS.",
        "Pin a release with `--set image.tag=#{img['tag']}-v<release>`. Node selection, the NetworkPolicy, the PodDisruptionBudget and every other value: [docs/kubernetes.md](https://github.com/jpr5/llm.asm/blob/main/docs/kubernetes.md)."
      ].compact + (c['k8s_gotchas'] || []),
      'teardown' => 'helm uninstall tie --namespace tie && kubectl delete namespace tie'
    }
  end

  # The ways to stand a container image up; the same for every family that ships one.
  def container_recipes(c)
    img = image(c['image'])
    env = c['env'] ? c['env'].map { |k, v| "-e #{k}=#{v} " }.join : ''
    # A named volume, for an image that downloads its model on first start.
    env += "-v #{c['volume']} " if c['volume']
    fetch = ''
    if (m = c['mount'])
      flags, fetch = mount_flags(m)
      env += flags
    end
    out = []
    out << {
      'id' => 'docker', 'title' => 'Docker', 'status' => c['docker_status'] || 'untested',
      'text' => c['docker_text'] || "Any x86-64 (AVX2) or ARM64 host with Docker. The image picks the engine for the CPU. `API_KEY` turns on the bearer token; without it the server is open to anyone who can reach the port.",
      'code' => fetch + "TOKEN=$(openssl rand -hex 24)\n" \
                "docker run -d --name tie -p 8080:8080 -e API_KEY=$TOKEN #{env}#{img['ref']}\n" \
                "until curl -fs localhost:8080/readyz >/dev/null; do sleep 2; done   # the model loads first",
      'gotchas' => [
        "The tag follows the latest release. To pin one, add its number: `#{img['tag']}-v<release>`. `docker buildx imagetools inspect #{img['ref']}` shows the digest.",
        "`--cpus N` limits the engine too: it runs N threads.",
        "Plain HTTP. Keep it on a private network or behind a TLS-terminating load balancer, or give it `TLS_CERT` and `TLS_KEY`."
      ] + (c['docker_gotchas'] || []),
      'teardown' => 'docker rm -f tie'
    }
    if (y = c['byo'])
      # Another model file of the family, mounted into a server image.
      bimg = image(y['image'] || c['image'])
      flags, bfetch = mount_flags(y)
      out << {
        'id' => 'docker-file', 'title' => 'Docker, your own model file', 'status' => y['status'] || 'untested',
        'text' => y['text'],
        'code' => bfetch + "TOKEN=$(openssl rand -hex 24)\n" \
                  "docker run -d --name tie -p 8080:8080 -e API_KEY=$TOKEN #{flags}#{bimg['ref']}\n" \
                  "until curl -fs localhost:8080/readyz >/dev/null; do sleep 2; done",
        'gotchas' => y['gotchas'] || [],
        'teardown' => 'docker rm -f tie'
      }
    end
    out << kubernetes_recipe(c, img)
    if c['aci']
      out << {
        'id' => 'aci', 'title' => 'Azure Container Instances', 'status' => c['aci_status'] || 'untested',
        'text' => "The quickest way onto Azure. One container, a public IP, billed per second.",
        'code' => "az provider register --namespace Microsoft.ContainerInstance --wait   # once per subscription\n" \
                  "az group create --name tie-rg --location westus2\n" \
                  "TOKEN=$(openssl rand -hex 24)\n" \
                  "az container create --resource-group tie-rg --name tie \\\n" \
                  "  --image #{img['ref']} --os-type Linux \\\n" \
                  "  --cpu #{c['aci']['cpu']} --memory #{c['aci']['memory']} --ports 8080 --ip-address Public \\\n" \
                  "  --secure-environment-variables API_KEY=$TOKEN\n" \
                  "HOST=$(az container show --resource-group tie-rg --name tie --query ipAddress.ip -o tsv)",
        'gotchas' => [
          "ACI runs x86-64 only, at most 4 vCPU per container. #{c['aci']['speed']}",
          "The IP is public and the traffic is plain HTTP, so the token crosses the internet in the clear. For anything real, put it in a VNet (`--vnet`, `--subnet`) instead.",
          "The first start pulls the whole image (#{c['image_size']}); allow a few minutes before `/readyz` answers.",
          "A new subscription can run 4 vCPU of containers per region, so one of these at a time."
        ],
        'teardown' => 'az group delete --name tie-rg --yes --no-wait'
      }
    end
    # The same cloud-init for every VM: install Docker, fetch the model file if there is one, start the container.
    cloud_init = [
      'TOKEN=$(openssl rand -hex 24)',
      'cat > cloud-init.yaml <<EOF',
      '#cloud-config',
      'package_update: true',
      'packages: [docker.io]',
      'runcmd:',
      '  - systemctl enable --now docker',
      (c['mount'] && c['mount']['url'] ? "  - mkdir -p /models && curl -L -o /models/#{c['mount']['file']} #{c['mount']['url']}" : nil),
      "  - docker run -d --restart unless-stopped -p 8080:8080 -e API_KEY=$TOKEN #{env.gsub('$PWD/models', '/models')}#{img['ref']}",
      'EOF'
    ].compact
    ready = 'until curl -fs $HOST:8080/readyz >/dev/null; do sleep 5; done   # Docker, the image and the model come first'
    pull = if c['volume']
      "Docker installs and pulls the image after the machine reports running, then the container downloads its model file into the volume; the last line waits for that."
    else
      "Docker installs and pulls the image after the machine reports running#{c['mount'] && c['mount']['url'] ? ', then the model file downloads' : ''}; the last line waits for that, usually a few minutes."
    end
    # Boot disk in GB: the clouds' 30 GB unless the family needs room for a downloaded model.
    disk = c['disk_gb'] || 30
    # Notes for every VM recipe, such as how long a first-start download takes.
    vm_notes = c['cloud_gotchas'] || []
    if c['vm']
      out << {
        'id' => 'azure-vm', 'title' => 'Azure ARM VM running the container', 'status' => c['vm_status'] || 'untested',
        'text' => "An Arm64 Ubuntu VM that installs Docker and starts the container at boot (cloud-init). Use this when you want more than 4 vCPU or ARM. Port 8080 and SSH are open to your address only.",
        'code' => (cloud_init + [
          'az group create --name tie-rg --location westus2',
          'az vm create --resource-group tie-rg --name tie \\',
          "  --image Canonical:ubuntu-24_04-lts:server-arm64:latest --size #{c['vm']['size']} \\",
          '  --custom-data cloud-init.yaml --admin-username azureuser --generate-ssh-keys' + (c['disk_gb'] ? ' \\' : ''),
          (c['disk_gb'] ? "  --os-disk-size-gb #{disk}" : nil),
          'az vm open-port --resource-group tie-rg --name tie --port 8080',
          '# 8080 and SSH from your address only (az vm create named the NSG tieNSG)',
          'az network nsg rule update -g tie-rg --nsg-name tieNSG -n open-port-8080 \\',
          '  --source-address-prefixes $(curl -s https://checkip.amazonaws.com)/32',
          'az network nsg rule update -g tie-rg --nsg-name tieNSG -n default-allow-ssh \\',
          '  --source-address-prefixes $(curl -s https://checkip.amazonaws.com)/32',
          'HOST=$(az vm show -d --resource-group tie-rg --name tie --query publicIps -o tsv)',
          ready
        ]).compact.join("\n"),
        'gotchas' => [
          "#{c['vm']['size']}: #{c['vm']['desc']}. #{c['vm']['speed']}",
          azure_quota_note(c['vm']['size']),
          "`SkuNotAvailable` means the size isn't offered in that region: `az vm list-skus --location westus2 --size #{c['vm']['size']} -o table` lists it where it is, and an empty Restrictions column means your subscription can use it.",
          "Custom data, and the token in it, is readable by anyone with read access to the VM in the subscription. Use a Key Vault secret for anything that matters.",
          "Only your current address can reach 8080 and SSH. Add other clients by listing them all: `az network nsg rule update -g tie-rg --nsg-name tieNSG -n open-port-8080 --source-address-prefixes <cidr> <cidr>`; for anything public, put a load balancer that terminates TLS in front.",
          "`--generate-ssh-keys` writes a key pair to `~/.ssh/id_rsa` if you have none. Nothing here uses SSH.",
          pull
        ] + vm_notes,
        'teardown' => 'az group delete --name tie-rg --yes --no-wait'
      }
    end
    if (e = c['ec2'])
      out << {
        'id' => 'aws-ec2', 'title' => 'AWS EC2 (Graviton) running the container', 'status' => c['ec2_status'] || 'untested',
        'text' => "An arm64 Ubuntu instance that installs Docker and starts the container at boot, from the same cloud-init. Port 8080 is open to your address only.",
        'code' => (cloud_init + [
          'export AWS_REGION=us-west-2',
          'AMI=$(aws ec2 describe-images --owners 099720109477 \\',
          "  --filters 'Name=name,Values=ubuntu/images/hvm-ssd-gp3/ubuntu-noble-24.04-arm64-server-*' \\",
          "  --query 'sort_by(Images,&CreationDate)[-1].ImageId' --output text)   # newest Ubuntu 24.04 arm64, Canonical's account",
          'SG=$(aws ec2 create-security-group --group-name tie-sg --description "TIE 8080" --query GroupId --output text)',
          'aws ec2 authorize-security-group-ingress --group-id $SG --protocol tcp --port 8080 \\',
          '  --cidr $(curl -s https://checkip.amazonaws.com)/32',
          "ID=$(aws ec2 run-instances --image-id $AMI --instance-type #{e['size']} \\",
          '  --security-group-ids $SG --user-data file://cloud-init.yaml \\',
          '  --metadata-options HttpTokens=required \\',
          "  --block-device-mappings 'DeviceName=/dev/sda1,Ebs={VolumeSize=#{disk},VolumeType=gp3}' \\",
          "  --tag-specifications 'ResourceType=instance,Tags=[{Key=Name,Value=tie}]' \\",
          "  --query 'Instances[0].InstanceId' --output text)",
          'aws ec2 wait instance-running --instance-ids $ID',
          "HOST=$(aws ec2 describe-instances --instance-ids $ID \\",
          "  --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)",
          ready
        ]).join("\n"),
        'gotchas' => [
          "#{e['size']}: #{e['desc']}. #{e['speed']}",
          "It uses the region's default VPC. Without one, give `create-security-group` a `--vpc-id` and `run-instances` a `--subnet-id` in a public subnet.",
          "User data, and the token in it, is readable by anyone who can describe the instance's attributes in the account. Use Secrets Manager for anything that matters.",
          "Only your current address can reach 8080. Add other clients with `authorize-security-group-ingress`; for anything public, put a load balancer that terminates TLS in front.",
          pull,
          "No key pair, so no SSH: to change anything, replace the instance. Add `--key-name` and open port 22 if you want a shell."
        ] + vm_notes,
        'teardown' => "aws ec2 terminate-instances --instance-ids $ID\n" \
                      "aws ec2 wait instance-terminated --instance-ids $ID\n" \
                      'aws ec2 delete-security-group --group-id $SG'
      }
    end
    if (g = c['gce'])
      out << {
        'id' => 'gcp-vm', 'title' => 'Google Cloud VM (Axion ARM) running the container', 'status' => c['gce_status'] || 'untested',
        'text' => "An Arm64 Ubuntu VM on Google's Axion (C4A) that installs Docker and starts the container at boot, from the same cloud-init. Port 8080 is open to your address only.",
        'code' => (cloud_init + [
          'export CLOUDSDK_CORE_PROJECT=your-project',
          'gcloud compute firewall-rules create tie-8080 --allow tcp:8080 --target-tags tie \\',
          '  --source-ranges $(curl -s https://checkip.amazonaws.com)/32',
          "gcloud compute instances create tie --zone us-central1-a --machine-type #{g['size']} \\",
          '  --image-family ubuntu-2404-lts-arm64 --image-project ubuntu-os-cloud \\',
          "  --boot-disk-size #{disk}GB --boot-disk-type hyperdisk-balanced \\",
          '  --tags tie --metadata-from-file user-data=cloud-init.yaml',
          "HOST=$(gcloud compute instances describe tie --zone us-central1-a \\",
          "  --format 'get(networkInterfaces[0].accessConfigs[0].natIP)')",
          ready
        ]).join("\n"),
        'gotchas' => [
          "#{g['size']}: #{g['desc']}. #{g['speed']}",
          "C4A is offered in some zones only: `gcloud compute machine-types list --filter name=#{g['size']}` lists them. Where it isn't, T2A (Ampere Altra) is the older Arm choice: `#{g['t2a'] || g['size'].sub(/\Ac4a-highcpu/, 't2a-standard')}` with `--boot-disk-type pd-balanced`.",
          "A new project has a small vCPU quota per region; `gcloud compute regions describe us-central1` shows it.",
          "Metadata, and the token in it, is readable by anyone with read access to the instance in the project. Use Secret Manager for anything that matters.",
          "The firewall rule lets only your current address reach 8080, on the project's `default` network. Add other ranges with `gcloud compute firewall-rules update tie-8080 --source-ranges`.",
          "An organization policy that forbids external IPs (`constraints/compute.vmExternalIpAccess`) refuses the `create`. Then add `--no-address`, give the network Cloud NAT so the VM can install Docker and fetch the model, add `35.235.240.0/20` to the firewall rule, and reach it through an IAP tunnel: `gcloud compute start-iap-tunnel tie 8080 --local-host-port=localhost:8080 --zone us-central1-a`, with `HOST=localhost`.",
          pull
        ] + vm_notes + (g['notes'] || []),
        'teardown' => "gcloud compute instances delete tie --zone us-central1-a --quiet\n" \
                      'gcloud compute firewall-rules delete tie-8080 --quiet'
      }
    end
    out
  end

  # release.yml `public_amis`: limited while AWS holds our account to a few
  # public AMIs per region (only the newest release is public; the pages add
  # the import image), open once the limit is raised (today's text before
  # the limit hit). scripts/site/public-amis.py flips it with the docs.
  def public_amis_limited?
    case r['public_amis']
    when 'limited' then true
    when 'open', nil then false
    else raise "release.yml: public_amis is limited or open, not #{r['public_amis'].inspect}"
    end
  end

  # Your own AMI from the released raw image, with the import image.
  def aws_import_recipe(row, b)
    img = "#{r['registry']}:import-$V"
    code = lambda do |arch|
      "V=$(basename \"$(curl -sLo /dev/null -w '%{url_effective}' #{r['release_url']}/latest)\")   # newest release\n" \
      "AMI=$(docker run --rm -v ~/.aws:/root/.aws:ro -e AWS_PROFILE \\\n" \
      "  #{img} #{row} --region us-west-2#{arch ? " --arch #{arch}" : ''})"
    end
    {
      'id' => 'aws-import', 'title' => 'AWS, your own AMI',
      'text' => "Our AWS account is new, and AWS lets a new account make only 5 AMIs public per region until it raises the limit. We've asked for more; until then only recent releases are public. For any release in any region, this makes a private AMI in your own account. The import image downloads the bare-metal image from the GitHub release, checks its signature and checksum, uploads it as an EBS snapshot and registers the AMI with the same settings as ours, then prints its id. Launch it with the command above. Once AWS raises our limit, every release will be public again.",
      'arch' => [
        { 'id' => 'arm64', 'status' => r['import_status'] || 'untested', 'label' => 'arm64 AMI, for Graviton:', 'code' => code.call(nil) },
        { 'id' => 'amd64', 'status' => r['import_x86_status'] || 'untested', 'label' => 'x86-64 AMI, for Intel and AMD:', 'code' => code.call('amd64') }
      ],
      'gotchas' => [
        "Your AWS credentials need `ebs:StartSnapshot`, `ebs:PutSnapshotBlock`, `ebs:CompleteSnapshot`, `ec2:RegisterImage`, `ec2:DescribeImages`, `ec2:DescribeSnapshots` and `ec2:CreateTags`. No S3 bucket, no import role.",
        "With AWS SSO, run `aws sso login` first: the container reads your login but can't renew it. Keys in the environment work too: `-e AWS_ACCESS_KEY_ID -e AWS_SECRET_ACCESS_KEY -e AWS_SESSION_TOKEN` in place of the `~/.aws` mount.",
        "On an EC2 instance using its role, set the instance's metadata hop limit to 2 (`aws ec2 modify-instance-metadata-options --http-put-response-hop-limit 2`): the container is one network hop further from the instance's credentials than the instance is.",
        "We ran it on Graviton (c7g) and Intel (c7i) instances, with the instance's role and with keys passed in, for Qwen3-0.6B and 1.7B: 30 and 90 seconds there, then each AMI booted and answered, and refused requests without the token. Those were arm64 AMIs. Not tried: `--arch amd64` (an x86-64 AMI), an account that encrypts new disks by default, and `--kms-key-id`.",
        "To check the import image yourself first: `docker run --rm #{COSIGN_IMAGE} verify #{img} --certificate-identity-regexp '^https://github\\.com/jpr5/llm\\.asm/\\.github/workflows/release\\.yml@refs/tags/v' --certificate-oidc-issuer https://token.actions.githubusercontent.com`. It checks the bare-metal image's signature itself either way.",
        "The snapshot is billed to you as EBS snapshot storage. Any other release: put its tag in place of `$V`."
      ],
      'teardown' => "aws ec2 deregister-image --region us-west-2 --image-id $AMI\n" \
                    "aws ec2 delete-snapshot --region us-west-2 --snapshot-id snap-XXXXXXXX   # printed by the import"
    }
  end

  # The bare-metal image: public AMIs, and the raw image for Azure and Google Cloud.
  def baremetal_recipes(b)
    row = b['rows'].first
    # The newest release's file, found without a release number in the page.
    fetch = lambda do |arch|
      "V=$(basename \"$(curl -sLo /dev/null -w '%{url_effective}' #{r['release_url']}/latest)\")   # newest release\n" \
      "F=tie-#{row}-$V-#{arch}.img.gz\n" \
      "curl -LO #{r['release_url']}/download/$V/$F -LO #{r['release_url']}/download/$V/$F.sha256\n" \
      "shasum -a 256 -c $F.sha256 && gunzip $F\n"
    end
    out = []
    limited = public_amis_limited?
    ami_text = if limited
      "Public AMIs, no operating system, for arm64 (Graviton) and x86-64 (Intel), of recent releases, in us-west-2. The image reads its token from `TIE_TOKEN` in the user data; launched without one it refuses every `/v1/` request. Owner account #{r['ami_owner']}, IMDSv2 only. The command looks up the newest one of #{b['labels'][row]} by name, among AMIs owned by our release account only. For another region, copy it into your own account there (`aws ec2 copy-image --source-region us-west-2 --source-image-id $AMI --region REGION --name NAME`); for an older release, make the AMI in your own account (next)."
    else
      "Public AMIs, no operating system, for arm64 (Graviton) and x86-64 (Intel), of the two newest releases, in us-west-2. The image reads its token from `TIE_TOKEN` in the user data; launched without one it refuses every `/v1/` request. Owner account #{r['ami_owner']}, IMDSv2 only. The command looks up the newest release of #{b['labels'][row]} by name, among AMIs owned by our release account only, so it keeps working as releases ship. To pin a release, put its tag in place of `v*`. For another region, copy it into your own account there (`aws ec2 copy-image --source-region us-west-2 --source-image-id $AMI --region REGION --name NAME`)."
    end
    ami_code = lambda do |arch, instance|
      "AMI=$(aws ec2 describe-images --region us-west-2 --owners #{r['ami_owner']} \\\n" \
      "  --filters 'Name=name,Values=tie-#{row}-v*-#{arch}' \\\n" \
      "  --query 'sort_by(Images,&CreationDate)[-1].ImageId' --output text)\n" \
      "TOKEN=$(openssl rand -hex 24); echo \"TIE_TOKEN=$TOKEN\" > ud.txt\n" \
      "aws ec2 run-instances --region us-west-2 --image-id $AMI \\\n" \
      "  --instance-type #{instance} --user-data file://ud.txt \\\n" \
      "  --metadata-options HttpTokens=required,HttpEndpoint=enabled \\\n" \
      "  --security-group-ids sg-XXXXXXXX --subnet-id subnet-XXXXXXXX"
    end
    x86 = b['instance_x86'] or abort "#{f['slug']}: baremetal needs instance_x86"
    out << {
      'id' => 'aws-ami', 'title' => 'AWS, bare-metal AMI',
      'text' => ami_text,
      'arch' => [
        { 'id' => 'arm64', 'status' => 'tested', 'label' => "arm64, on a #{b['instance']} (Graviton):", 'code' => ami_code.call('arm64', b['instance']) },
        { 'id' => 'amd64', 'status' => b['x86_status'] || 'untested', 'label' => "x86-64, on a #{x86} (Intel):", 'code' => ami_code.call('amd64', x86) }
      ],
      'gotchas' => [
        "The arm64 us-west-2 AMIs passed our boot test launched from a separate account (28 of 28 checks: serving, 401 without the token, answer, power-off).",
        "Every release boots its new #{b['labels'][row]} AMI of each architecture before it goes out, arm64 on a c7g.large and x86-64 on a #{x86}, and waits for a chat answer. The x86-64 AMI boots in UEFI mode, so it needs a current (Nitro) instance type; built from main, it has booted AMD (c7a.large) too.",
        "The security group must allow TCP 8080 from your clients only. The image has no TLS: keep it private, or behind a load balancer that terminates TLS.",
        "User data is not a secret: anyone who can describe the instance can read it.",
        "There is no SSH and no shell. To change anything, replace the instance."
      ],
      'teardown' => 'aws ec2 terminate-instances --region us-west-2 --instance-ids i-XXXXXXXX'
    }
    out << aws_import_recipe(row, b) if limited
    azure_code = lambda do |arch, env|
      fetch.call(arch) + \
        "git clone https://github.com/jpr5/llm.asm.git && cd llm.asm/scripts/baremetal/azure\n" \
        "export SUBSCRIPTION=your-subscription-id   # az account show --query id -o tsv\n#{env}" \
        "export TOKEN=$(openssl rand -hex 24); echo \"TIE_TOKEN=$TOKEN\" > ud.txt\n" \
        "./0-check.sh && ./1-make-vhd.sh ../../../../${F%.gz}\n" \
        "./2-upload.sh && USERDATA=$PWD/ud.txt ./3-launch.sh\n" \
        "until curl -fs -m 5 http://$(cat .state/ip):8080/healthz >/dev/null; do sleep 5; done   # the model loads first\n" \
        "./5-http-test.sh     # /healthz, /v1/models, a chat"
    end
    out << {
      'id' => 'azure-bm', 'title' => 'Azure, bare-metal image',
      'text' => "There is no Azure Marketplace image. The repo's Azure scripts turn the released raw image into a VHD, upload it, and boot a generation-2 VM from it: Arm64, or x86-64 with `ARCH=x64`. The token goes in the VM's `userData` as `TIE_TOKEN=...`.",
      'arch' => [
        { 'id' => 'arm64', 'tab' => 'arm64', 'status' => b['azure_status'] || 'untested',
          'label' => 'Arm64, on a Standard_D2pls_v5 (Ampere) or v6 (Cobalt 100):', 'code' => azure_code.call('arm64', '') },
        { 'id' => 'amd64', 'tab' => 'x86-64', 'status' => b['azure_x86_status'] || 'untested',
          'label' => 'x86-64, on a Standard_D2s_v7 (Intel) or D2as_v7 (AMD):', 'code' => azure_code.call('amd64', "export ARCH=x64\n") }
      ],
      'gotchas' => [
        "Arm64: we booted the released Qwen3-0.6B file this way on Standard_D2pls_v5 (Ampere Altra, 2 vCPU), the size the scripts pick when the v6 sizes are not offered: it served `/healthz` and refused requests without the token. The chat check through `5-http-test.sh` has not run with these exact commands yet.",
        "x86-64: #{b['azure_x86_note'] || 'not run on Azure yet.'}",
        "Secure Boot must be off (security type Standard): the image is not signed. Accelerated networking is not used.",
        "`LOCATION` (default westus2), `RG` and `VM_SIZE` can be set the same way as `SUBSCRIPTION`, or in `config.local.sh` next to the scripts. Everything goes into one resource group. A size counts against the region's vCPU quota and its family's (4 each on a new subscription)."
      ],
      'teardown' => './6-cleanup.sh     # deletes the resource group'
    }
    gcp_code = lambda do |arch, env, type|
      fetch.call(arch) + \
        "git clone https://github.com/jpr5/llm.asm.git && cd llm.asm/scripts/baremetal/gcp\n" \
        "export PROJECT=your-project\n#{env}" \
        "export TOKEN=$(openssl rand -hex 24); echo \"TIE_TOKEN=$TOKEN\" > ud.txt\n" \
        "./0-check.sh #{type} && ./1-prebuilt.sh ../../../../${F%.gz}\n" \
        "USERDATA=$PWD/ud.txt ./3-launch.sh #{type}\n" \
        "./5-http-test.sh     # through an IAP tunnel"
    end
    out << {
      'id' => 'gcp-bm', 'title' => 'Google Cloud, bare-metal image',
      'text' => "The repo's Google Cloud scripts pack the raw image for Compute Engine and boot it: Arm64 on an Axion (C4A) instance, or x86-64 with `ARCH=x86_64` on an N2 or E2 instance (virtio-net). The token goes in the `user-data` metadata key as `TIE_TOKEN=...`.",
      'arch' => [
        { 'id' => 'arm64', 'tab' => 'arm64', 'status' => 'untested',
          'label' => 'Arm64, on a c4a-standard-4 (Axion):', 'code' => gcp_code.call('arm64', '', 'c4a-standard-4') },
        { 'id' => 'amd64', 'tab' => 'x86-64', 'status' => b['gcp_x86_status'] || 'untested',
          'label' => 'x86-64, on an n2-standard-2 (Intel):', 'code' => gcp_code.call('amd64', "export ARCH=x86_64\n", 'n2-standard-2') }
      ],
      'gotchas' => [
        "The Arm64 image has booted on a C4A instance from our own build, with the token read from the metadata in 1 ms. This released file has not been run there.",
        "x86-64: #{b['gcp_x86_note'] || 'not run on Google Cloud yet.'} It has no gVNIC driver yet, so it needs a machine type whose card is virtio-net (N1, N2, N2D, E2, C2), not C3 or later.",
        "`3-launch.sh` gives the instance no external address; the test script reaches it through an IAP tunnel.",
        "Metadata is readable by anyone with read access to the instance."
      ],
      'teardown' => './6-cleanup.sh     # instances, firewall rule, image, bucket'
    }
    out
  end

  # "How it works and what's non-obvious": shared notes from how.yml by key, then the family's own.
  def how
    (f['how'] || []).map { |k| HOW[k] or abort "#{f['slug']}: no note #{k} in how.yml" } + (f['how_extra'] || [])
  end


  # Is it fast enough? Writing speed, one request at a time, from measured numbers only.
  # Decision models (Kev) are judged on time per request instead.
  def speed_rank(s)
    return(s['ms'] <= 1000 ? 2 : 0) if s['ms']
    s['tok_s'] >= 20 ? 2 : (s['tok_s'] >= 10 ? 1 : 0)
  end

  def tier(s)
    label, cls = [['batch only', 'off'], ['usable', 'warn'], ['good', 'ok']][speed_rank(s)]
    %(<span class="badge #{cls}">#{label}</span>)
  end

  def speed_value(s)
    s['ms'] ? "#{s['ms'] >= 1000 ? format('%.1f s', s['ms'] / 1000.0) : "#{s['ms']} ms"} per request" : "#{s['tok_s']} tok/s"
  end

  def speed
    f['speed'] || []
  end

  # Models in the sizing table with no measured speed.
  def speed_unmeasured
    (f['sizing'] || []).map { |z| z['model'] }.reject { |m| speed.any? { |s| s['model'] == m } }
  end

  # "c7g.xlarge (…), 4 threads" -> ["c7g.xlarge (…)", "4"]; no thread count -> [where, nil].
  def speed_where(s)
    s['where'] =~ /\A(.*), (\d+) threads\z/ ? [$1, $2] : [s['where'], nil]
  end

  def speed_threads?
    speed.any? { |s| speed_where(s)[1] }
  end

  # The Fast enough? table, one group per model in first-listed order:
  # [model, rows, pick, best]. pick is the smallest measured machine in the
  # "good" tier (first listed on a tie); with none, best is the fastest measured.
  def speed_groups
    speed.map { |s| s['model'] }.uniq.map do |m|
      rows = speed.select { |s| s['model'] == m }
      pick = rows.each_with_index.select { |s, _| speed_rank(s) == 2 }.min_by { |s, i| [s['vcpu'], i] }
      best = pick ? nil : rows.max_by { |s| s['ms'] ? -s['ms'] : s['tok_s'] }
      [m, rows, pick && pick[0], best]
    end
  end

  # Rows of Fast enough? that are neither the pick nor the best measured: folded
  # away behind "Show all" (shown without JavaScript).
  def speed_extra
    speed_groups.sum { |_, rows, pick, best| rows.count { |s| !s.equal?(pick) && !s.equal?(best) } }
  end

  # "Stand it up": one tab per platform, in this order; a recipe goes under
  # its `platform:` if it names one, else by id, else "Your own server".
  PLATFORMS = [%w[docker Docker], %w[k8s Kubernetes], %w[aws AWS], %w[azure Azure], ['gcp', 'Google Cloud'], ['server', 'Your own server']].freeze
  PLATFORM_OF = { 'docker' => 'docker', 'docker-file' => 'docker', 'kubernetes' => 'k8s', 'aws-ec2' => 'aws', 'aws-ami' => 'aws',
                  'aws-import' => 'aws', 'aci' => 'azure', 'azure-vm' => 'azure', 'azure-bm' => 'azure',
                  'gcp-vm' => 'gcp', 'gcp-bm' => 'gcp' }.freeze
  def platform_tabs
    groups = recipes.group_by { |rc| rc['platform'] || PLATFORM_OF[rc['id']] || 'server' }
    bad = groups.keys - PLATFORMS.map(&:first)
    abort "#{f['slug']}: unknown platform #{bad.join(', ')}" unless bad.empty?
    PLATFORMS.select { |id, _| groups[id] }.map { |id, label| [id, label, groups[id]] }
  end

  def speed_none_usable?
    !speed.empty? && speed.none? { |s| speed_rank(s) >= 1 }
  end

  # The endpoints of "Call it". A family with `structured:` gets structured
  # output (docs/STRUCTURED.md) after its chat completions: document field
  # extraction with a JSON Schema, and the answer it gave.
  STRUCTURED_SCHEMA = <<~JSON.chomp
    {"type": "object",
     "properties": {
       "invoice_number": {"type": "string"},
       "date": {"type": "string", "format": "date"},
       "total": {"type": "number", "minimum": 0},
       "currency": {"enum": ["USD", "EUR", "GBP"]},
       "paid": {"type": "boolean"}},
     "required": ["invoice_number", "date", "total", "currency", "paid"],
     "additionalProperties": false}
  JSON
  def structured_endpoint(st)
    doc = 'ACME Industrial Supply Co., INVOICE No. INV-20931, Date: 2026-03-14. ' \
          'Bearings 124.00, bolts 55.50, gaskets 82.50; tax 22.93; TOTAL DUE (USD) 284.93. Payment received: no.'
    code = "curl -s http://$HOST:8080/v1/chat/completions -H \"Authorization: Bearer $TOKEN\" \\\n" \
           "  -H 'Content-Type: application/json' -d '{\n" \
           "  \"messages\": [{\"role\": \"user\", \"content\": \"Extract the invoice fields.\\n\\n#{doc}\"}],\n" \
           "  \"response_format\": {\"type\": \"json_schema\", \"json_schema\": {\"name\": \"invoice\", \"strict\": true, \"schema\":\n" +
           STRUCTURED_SCHEMA.lines.map { |l| "    #{l}" }.join.chomp + "}}}'"
    e = { 'path' => 'POST /v1/chat/completions, structured', 'status' => st['status'] || 'untested',
          'text' => 'For field extraction: with `response_format` `json_schema` the reply is JSON of the schema, ' \
                    'checked token by token as it is written, so a reply that ends with `finish_reason` `stop` always ' \
                    'parses and matches; `{"type": "json_object"}` asks for any JSON object. The schema subset and its limits: ' \
                    '[STRUCTURED.md](https://github.com/jpr5/llm.asm/blob/main/docs/STRUCTURED.md).',
          'code' => code }
    e.merge!('answer_label' => st['answer_label'], 'answer' => st['answer']) if st['answer']
    e
  end

  def endpoints
    list = f['endpoints'] || []
    return list unless f['structured']
    i = list.index { |e| e['path'] == 'POST /v1/chat/completions' } or abort "#{f['slug']}: structured without chat completions"
    list[0..i] + [structured_endpoint(f['structured'])] + list[(i + 1)..]
  end

  def recipes
    list = []
    list.concat(container_recipes(f['container'])) if f['container']
    list.concat(f['recipes']) if f['recipes']
    list.concat(baremetal_recipes(f['baremetal'])) if f['baremetal']
    list
  end
end

def render(tpl, page)
  ERB.new(File.read(File.join(__dir__, tpl)), nil, '-').result(page.instance_eval { binding })
end

# The "On this page" sidebar: every h2 and h3 that has an id, in page order, but
# those marked notoc (the recipes under "Stand it up"), placed after the lede
# (a sticky column on wide screens, a floating "Contents" button on narrow ones).
def add_toc(html, slug)
  items = html.scan(%r{<h([23]) id="([^"]+)"([^>]*)>(.*?)</h\1>}m).map do |lvl, id, attrs, inner|
    t = inner.gsub(%r{<span class="badge[^"]*">.*?</span>}m, '').gsub(/<[^>]+>/, '')
    [lvl, id, CGI.unescapeHTML(t).strip.squeeze(' '), attrs.include?('notoc')]
  end
  dup = items.map { |i| i[1] }.group_by(&:itself).select { |_, v| v.size > 1 }.keys
  abort "#{slug}: duplicate heading ids #{dup.join(', ')}" unless dup.empty?
  items = items.reject { |i| i[3] }.map { |i| i[0, 3] }
  return html if items.size < 2
  lis = items.map { |l, id, t| %(      <li class="l#{l}"><a href="##{id}">#{CGI.escapeHTML(t)}</a></li>\n) }.join
  toc = %(  <details class="toc" open>\n    <summary><span class="toc-label">On this page</span><span class="toc-btn">Contents</span></summary>\n    <nav aria-label="On this page"><ul>\n#{lis}    </ul></nav>\n  </details>\n)
  html.sub('<main id="main" class="wrap article v">', '<main id="main" class="wrap article v has-toc">')
      .sub(%r{(<p class="lede">.*?</p>\n)}m) { "#{$1}\n#{toc}" }
end

families.each do |fam|
  page = Page.new(fam, release, families)
  dir = File.join(out, 'models', fam['slug'])
  FileUtils.mkdir_p(dir)
  File.write(File.join(dir, 'index.html'), add_toc(render('model.html.erb', page), fam['slug']))
  puts "models/#{fam['slug']}/index.html"
end
FileUtils.mkdir_p(File.join(out, 'models'))
File.write(File.join(out, 'models', 'index.html'), render('index.html.erb', Page.new({}, release, families)))
puts 'models/index.html'

# "Bring your own model" (models/build-your-own/): the steps of scripts/tie build.
# The architectures it takes and the fidelity bounds are read from scripts/tie
# and scripts/tie_fidelity.py, so the page cannot list others; the words and
# what we ran are in build-your-own.yml.
BYO_SLUG = 'build-your-own'
BYO_LLAMA_CPP = 'b12855'

class ByoPage < Page
  TIE = File.expand_path('../tie', __dir__)
  FIDELITY = File.expand_path('../tie_fidelity.py', __dir__)

  def byo
    @byo ||= YAML.load_file(File.join(__dir__, 'build-your-own.yml'))
  end

  def byo_archs
    src = File.read(TIE)[/^ARCH_BUILD = \{(.*?)\}/m, 1] or abort "#{TIE}: no ARCH_BUILD"
    ids = src.scan(/"([a-z0-9]+)":/).flatten.uniq
    known = byo['archs'].map { |a| a['id'] }
    abort "build-your-own.yml: archs #{(ids - known).join(', ')} missing, #{(known - ids).join(', ')} not in scripts/tie" unless ids.sort == known.sort
    byo['archs']
  end

  # [types shown, key in THRESHOLDS]; the types of a row share one bound.
  BOUND_ROWS = [[%w[Q8_0 F16 BF16], 'q8_0'], [%w[Q6_K], 'q6_k'], [%w[Q5_K_M], 'q5_k_m'], [%w[Q4_K_M], 'q4_k_m']].freeze
  def byo_bounds
    src = File.read(FIDELITY)[/^THRESHOLDS = \{(.*?)\}/m, 1] or abort "#{FIDELITY}: no THRESHOLDS"
    t = src.scan(/"(\w+)": \(([\d.]+), ([\d.]+)\)/).map { |k, kl, top| [k, [kl, top]] }.to_h
    BOUND_ROWS.map do |types, key|
      types.each { |ty| abort "#{FIDELITY}: #{ty} has another bound than #{key}" unless t[ty.downcase] == t[key] }
      kl, top = t.fetch(key)
      { 'types' => types.join(', '), 'top1' => top, 'kl' => kl }
    end
  end
end

dir = File.join(out, 'models', BYO_SLUG)
FileUtils.mkdir_p(dir)
File.write(File.join(dir, 'index.html'), add_toc(render('build-your-own.html.erb', ByoPage.new({}, release, families)), BYO_SLUG))
puts "models/#{BYO_SLUG}/index.html"
