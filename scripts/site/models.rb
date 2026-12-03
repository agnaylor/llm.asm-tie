#!/usr/bin/env ruby
# Renders the per-model pages of trustedinference.ai from scripts/site/families/*.yml.
#
#   ruby scripts/site/models.rb OUTDIR      # OUTDIR: a checkout of the gh-pages branch
#
# Writes OUTDIR/models/index.html and OUTDIR/models/<slug>/index.html.
# One YAML file per model family; release.yml holds what changes with every
# release (version, image digests, raw-image checksums, AMI ids).
#
# TODO(release hook): the release workflow's `site` job already rewrites
# /images on every tag. It can rewrite scripts/site/families/release.yml the same way,
# from the release assets (*.aws.txt for the AMI ids, *.sha256 for the raw
# images) and the container package's versions (digest per tag), then run this
# script into its gh-pages checkout. Not wired yet: release.yml is edited by
# hand for now.

require 'yaml'
require 'erb'
require 'cgi'
require 'fileutils'

DATA = File.join(__dir__, 'families')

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
    when 'tested' then %(<span class="badge ok">run by us</span>)
    when 'untested' then %(<span class="badge warn">untested as written</span>)
    when 'unshipped' then %(<span class="badge off">not shipped</span>)
    else ''
    end
  end

  def image(tag)
    img = r['images'][tag] or abort "#{f['slug']}: image #{tag} not in release.yml"
    img.merge('tag' => tag, 'ref' => "#{r['registry']}:#{tag}")
  end

  def raw(row)
    r['raw'][row] or abort "#{f['slug']}: raw image #{row} not in release.yml"
  end

  def ami(row)
    r['amis'][row] or abort "#{f['slug']}: AMIs for #{row} not in release.yml"
  end

  # The ways to stand a container image up; the same for every family that ships one.
  def container_recipes(c)
    img = image(c['image'])
    env = c['env'] ? c['env'].map { |k, v| "-e #{k}=#{v} " }.join : ''
    fetch = ''
    if (m = c['mount'])
      # A model file that is not baked into an image: the server image runs it from a mounted directory.
      env += "-v $PWD/models:/models:ro -e MODEL_PATH=/models/#{m['file']} "
      env += "-e MODEL_NAME=#{m['model_name']} " if m['model_name']
      fetch = m['url'] ? "mkdir -p models && curl -L -o models/#{m['file']} #{m['url']}\n" : "# models/#{m['file']}: see From source above\n"
    end
    out = []
    out << {
      'id' => 'docker', 'title' => 'Docker', 'status' => c['docker_status'] || 'untested',
      'text' => c['docker_text'] || "Any x86-64 (AVX2) or ARM64 host with Docker. The image picks the engine for the CPU. `API_KEY` turns on the bearer token; without it the server is open to anyone who can reach the port.",
      'code' => fetch + "TOKEN=$(openssl rand -hex 24)\n" \
                "docker run -d --name tie -p 8080:8080 -e API_KEY=$TOKEN #{env}#{img['ref']}\n" \
                "until curl -fs localhost:8080/readyz >/dev/null; do sleep 2; done   # the model loads first",
      'gotchas' => [
        "Pin a release with the versioned tag `#{img['tag']}-v#{r['version']}` or the digest `#{img['digest']}`.",
        "`--cpus N` caps the engine's threads too: the server reads the cgroup quota and runs N-1 threads.",
        "Plain HTTP. Keep it on a private network or behind a TLS-terminating load balancer, or give it `TLS_CERT` and `TLS_KEY`."
      ] + (c['docker_gotchas'] || []),
      'teardown' => 'docker rm -f tie'
    }
    if c['aci']
      out << {
        'id' => 'aci', 'title' => 'Azure Container Instances', 'status' => 'untested',
        'text' => "The quickest way onto Azure. One container, a public IP, billed per second.",
        'code' => "az group create --name tie-rg --location westus2\n" \
                  "TOKEN=$(openssl rand -hex 24)\n" \
                  "az container create --resource-group tie-rg --name tie \\\n" \
                  "  --image #{img['ref']} --os-type Linux \\\n" \
                  "  --cpu #{c['aci']['cpu']} --memory #{c['aci']['memory']} --ports 8080 --ip-address Public \\\n" \
                  "  --secure-environment-variables API_KEY=$TOKEN\n" \
                  "HOST=$(az container show --resource-group tie-rg --name tie --query ipAddress.ip -o tsv)",
        'gotchas' => [
          "ACI runs x86-64 only, at most 4 vCPU per container. #{c['aci']['speed']}",
          "The IP is public and the traffic is plain HTTP, so the token crosses the internet in the clear. For anything real, put it in a VNet (`--vnet`, `--subnet`) instead.",
          "The first start pulls the whole image (#{c['image_size']}); allow a few minutes before `/readyz` answers."
        ],
        'teardown' => 'az group delete --name tie-rg --yes --no-wait'
      }
    end
    if c['vm']
      out << {
        'id' => 'azure-vm', 'title' => 'Azure ARM VM running the container', 'status' => 'untested',
        'text' => "An Arm64 Ubuntu VM that installs Docker and starts the container at boot (cloud-init). Use this when you want more than 4 vCPU or ARM.",
        'code' => [
          'TOKEN=$(openssl rand -hex 24)',
          'cat > cloud-init.yaml <<EOF',
          '#cloud-config',
          'package_update: true',
          'packages: [docker.io]',
          'runcmd:',
          '  - systemctl enable --now docker',
          (c['mount'] && c['mount']['url'] ? "  - mkdir -p /models && curl -L -o /models/#{c['mount']['file']} #{c['mount']['url']}" : nil),
          "  - docker run -d --restart unless-stopped -p 8080:8080 -e API_KEY=$TOKEN #{env.gsub('$PWD/models', '/models')}#{img['ref']}",
          'EOF',
          'az group create --name tie-rg --location westus2',
          'az vm create --resource-group tie-rg --name tie \\',
          "  --image Canonical:ubuntu-24_04-lts:server-arm64:latest --size #{c['vm']['size']} \\",
          '  --custom-data cloud-init.yaml --admin-username azureuser --generate-ssh-keys',
          'az vm open-port --resource-group tie-rg --name tie --port 8080',
          'HOST=$(az vm show -d --resource-group tie-rg --name tie --query publicIps -o tsv)'
        ].compact.join("\n"),
        'gotchas' => [
          "#{c['vm']['size']} is a Cobalt 100 size (#{c['vm']['vcpu']} vCPU). #{c['vm']['speed']}",
          "Custom data, and the token in it, is readable by anyone with read access to the VM in the subscription. Use a Key Vault secret for anything that matters.",
          "`az vm open-port` opens 8080 to the whole internet. Narrow it to your address with an NSG rule (`az network nsg rule update --source-address-prefixes`).",
          "Docker installs and pulls the image after the VM reports running; give it a few minutes."
        ],
        'teardown' => 'az group delete --name tie-rg --yes --no-wait'
      }
    end
    out
  end

  # The bare-metal image: public AMIs, and the raw image for Azure and Google Cloud.
  def baremetal_recipes(b)
    row = b['rows'].first
    a = ami(row)
    rw = raw(row)
    out = []
    out << {
      'id' => 'aws-ami', 'title' => 'AWS, bare-metal AMI', 'status' => 'tested',
      'text' => "Public arm64 AMIs, no operating system. The image reads its token from `TIE_TOKEN` in the user data; launched without one it refuses every `/v1/` request. Owner account #{r['ami_owner']}, IMDSv2 only. The command looks up the newest release of #{b['labels'][row]} by name, among AMIs owned by our release account only, so it keeps working as releases ship; to pin one version, use its id from the table above.",
      'code' => "AMI=$(aws ec2 describe-images --region us-west-2 --owners #{r['ami_owner']} \\\n" \
                "  --filters 'Name=name,Values=tie-#{row}-v*' \\\n" \
                "  --query 'sort_by(Images,&CreationDate)[-1].ImageId' --output text)\n" \
                "TOKEN=$(openssl rand -hex 24); echo \"TIE_TOKEN=$TOKEN\" > ud.txt\n" \
                "aws ec2 run-instances --region us-west-2 --image-id $AMI \\\n" \
                "  --instance-type #{b['instance']} --user-data file://ud.txt \\\n" \
                "  --metadata-options HttpTokens=required,HttpEndpoint=enabled \\\n" \
                "  --security-group-ids sg-XXXXXXXX --subnet-id subnet-XXXXXXXX",
      'gotchas' => [
        "The us-west-2 AMIs passed our boot test launched from a separate account (28 of 28 checks: serving, 401 without the token, answer, power-off). The us-east-1 and eu-west-1 copies are the same image.",
        "The security group must allow TCP 8080 from your clients only. The image has no TLS: keep it private, or behind a load balancer that terminates TLS.",
        "User data is not a secret: anyone who can describe the instance can read it.",
        "There is no SSH and no shell. To change anything, replace the instance."
      ],
      'teardown' => 'aws ec2 terminate-instances --region us-west-2 --instance-ids i-XXXXXXXX'
    }
    out << {
      'id' => 'azure-bm', 'title' => 'Azure, bare-metal image', 'status' => 'untested',
      'text' => "There is no Azure Marketplace image. The repo's Azure scripts turn the released raw image into a VHD, upload it, and boot an Arm64 generation-2 VM from it. The token goes in the VM's `userData` as `TIE_TOKEN=...`.",
      'code' => "curl -LO #{r['release_url']}/download/v#{r['version']}/#{rw['file']}\n" \
                "echo \"#{rw['sha256_gz']}  #{rw['file']}\" | shasum -a 256 -c && gunzip #{rw['file']}\n" \
                "git clone https://github.com/jpr5/llm.asm.git && cd llm.asm/scripts/baremetal/azure\n" \
                "TOKEN=$(openssl rand -hex 24); echo \"TIE_TOKEN=$TOKEN\" > ud.txt\n" \
                "./0-check.sh && ./1-make-vhd.sh ../../../../#{rw['file'].sub(/\.gz\z/, '')}\n" \
                "./2-upload.sh && USERDATA=$PWD/ud.txt ./3-launch.sh\n" \
                "TOKEN=$TOKEN ./5-http-test.sh     # /healthz, /v1/models, a chat",
      'gotchas' => [
        "The image has booted and served on Azure Standard_D2pls_v5 (Ampere) from our own build. This released file has not been run on Azure.",
        "Secure Boot must be off (security type Standard): the image is not signed. Accelerated networking is not used.",
        "Set `SUBSCRIPTION`, `LOCATION`, `RG` and `VM_SIZE` in `config.sh` first. Everything goes into one resource group."
      ],
      'teardown' => './6-cleanup.sh     # deletes the resource group'
    }
    out << {
      'id' => 'gcp-bm', 'title' => 'Google Cloud, bare-metal image', 'status' => 'untested',
      'text' => "The repo's Google Cloud scripts pack the raw image for Compute Engine and boot it on an Axion (C4A) instance. The token goes in the `user-data` metadata key as `TIE_TOKEN=...`.",
      'code' => "curl -LO #{r['release_url']}/download/v#{r['version']}/#{rw['file']}\n" \
                "echo \"#{rw['sha256_gz']}  #{rw['file']}\" | shasum -a 256 -c && gunzip #{rw['file']}\n" \
                "git clone https://github.com/jpr5/llm.asm.git && cd llm.asm/scripts/baremetal/gcp\n" \
                "export PROJECT=your-project\n" \
                "TOKEN=$(openssl rand -hex 24); echo \"TIE_TOKEN=$TOKEN\" > ud.txt\n" \
                "./0-check.sh c4a-standard-4 && ./1-prebuilt.sh ../../../../#{rw['file'].sub(/\.gz\z/, '')}\n" \
                "USERDATA=$PWD/ud.txt ./3-launch.sh c4a-standard-4\n" \
                "TOKEN=$TOKEN ./5-http-test.sh     # through an IAP tunnel",
      'gotchas' => [
        "The image has booted on a C4A instance from our own build, with the token read from the metadata in 1 ms. This released file has not been run there.",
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

# The "On this page" sidebar: every h2 and h3 that has an id, in page order,
# placed after the lede (a sticky column on wide screens, a dropdown on narrow ones).
def add_toc(html, slug)
  items = html.scan(%r{<h([23]) id="([^"]+)"[^>]*>(.*?)</h\1>}m).map do |lvl, id, inner|
    t = inner.gsub(%r{<span class="badge[^"]*">.*?</span>}m, '').gsub(/<[^>]+>/, '')
    [lvl, id, CGI.unescapeHTML(t).strip.squeeze(' ')]
  end
  dup = items.map { |i| i[1] }.group_by(&:itself).select { |_, v| v.size > 1 }.keys
  abort "#{slug}: duplicate heading ids #{dup.join(', ')}" unless dup.empty?
  return html if items.size < 2
  lis = items.map { |l, id, t| %(      <li class="l#{l}"><a href="##{id}">#{CGI.escapeHTML(t)}</a></li>\n) }.join
  toc = %(  <details class="toc" open>\n    <summary>On this page</summary>\n    <nav aria-label="On this page"><ul>\n#{lis}    </ul></nav>\n  </details>\n)
  html.sub(%r{(<p class="lede">.*?</p>\n)}m) { "#{$1}\n#{toc}" }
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
