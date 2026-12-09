package verify

import (
	snpverify "github.com/google/go-sev-guest/verify"
	"github.com/google/go-sev-guest/verify/trust"
)

// amdRoots: AMD's ARK and ASK (VCEK chains) and ASVK (VLEK chains) per
// product line, as embedded in go-sev-guest (from AMD's KDS). The
// certificates served with the evidence are not trusted as roots.
func amdRoots() map[string][]*trust.AMDRootCerts {
	bundles := []struct {
		line       string
		vcek, vlek []byte
	}{
		{"Milan", trust.AskArkMilanVcekBytes, trust.AskArkMilanVlekBytes},
		{"Genoa", trust.AskArkGenoaVcekBytes, trust.AskArkGenoaVlekBytes},
		{"Turin", trust.AskArkTurinVcekBytes, trust.AskArkTurinVlekBytes},
	}
	out := map[string][]*trust.AMDRootCerts{}
	for _, b := range bundles {
		r := trust.AMDRootCertsProduct(b.line)
		r.ProductCerts = &trust.ProductCerts{}
		if err := r.ProductCerts.FromKDSCertBytes(b.vcek); err != nil {
			continue
		}
		vl := &trust.ProductCerts{}
		if err := vl.FromKDSCertBytes(b.vlek); err == nil && vl.Ark != nil && vl.Ark.Equal(r.ProductCerts.Ark) {
			r.ProductCerts.Asvk = vl.Asvk
		}
		out[b.line] = []*trust.AMDRootCerts{r}
	}
	return out
}

// snpOptions: go-sev-guest's checks against AMD's embedded roots.
func snpOptions(exp Expect) *snpverify.Options {
	opts := snpverify.DefaultOptions()
	opts.TrustedRoots = amdRoots()
	if exp.roots != nil {
		opts.TrustedRoots = exp.roots
	}
	opts.DisableCertFetching = !exp.FetchCerts
	if !exp.Now.IsZero() {
		opts.Now = exp.Now
	}
	return opts
}
