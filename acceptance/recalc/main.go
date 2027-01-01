// recalc <raw data folder> <results folder> <market> [details.json]
//
// Works everything out again from the raw files and compares it with what is about to be published. The screen only gets the names
// of the fields and how many differ (the log is public); codes and figures go to the details file.
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime/debug"
	"sort"
	"strings"
	"time"
)

var oldRules bool // the rule as it was before 2027-01-02, only to compare the two programs with each other

type Row struct {
	C   string                 `json:"c"`
	X   string                 `json:"x"`
	Px  *float64               `json:"px"`
	Ch  *float64               `json:"ch"`
	Ok  bool                   `json:"ok"`
	Liq bool                   `json:"liq"`
	G   map[string]*float64    `json:"g"`
	K   map[string][]*float64  `json:"k"`
	V   map[string]*float64    `json:"v"`
	F   map[string]*float64    `json:"f"`
	P   map[string]*float64    `json:"p"`
	B   int                    `json:"b"`
	_   map[string]interface{} `json:"-"`
}
type Screen struct {
	Asof string `json:"asof"`
	Rows []Row  `json:"rows"`
}
type Nav struct {
	D        []string              `json:"d"`
	V        map[string][]*float64 `json:"v"`
	B        []*float64            `json:"b"`
	Turnover map[string]float64    `json:"turnover"`
	Fx       *struct {
		D        []string `json:"d"`
		Usd, Cny []float64
	} `json:"fx"`
}

type Diff struct {
	Field string      `json:"field"`
	Code  string      `json:"code"`
	Page  interface{} `json:"page"`
	Mine  interface{} `json:"mine"`
}
type Check struct {
	Name string `json:"name"`
	N    int    `json:"n"`
	Bad  int    `json:"bad"`
	Some []Diff `json:"some,omitempty"`
}
type Report struct{ by map[string]*Check }

func (r *Report) of(f string) *Check {
	if r.by[f] == nil {
		r.by[f] = &Check{Name: f}
	}
	return r.by[f]
}
func (r *Report) add(f, code string, ok bool, page, mine interface{}) {
	c := r.of(f)
	c.N++
	if !ok {
		c.Bad++
		if len(c.Some) < 60 {
			c.Some = append(c.Some, Diff{f, code, clean(page), clean(mine)})
		}
	}
}
func clean(x interface{}) interface{} {
	if p, ok := x.(*float64); ok {
		if p == nil {
			return nil
		}
		return *p
	}
	if v, ok := x.(float64); ok && !fin(v) {
		return nil
	}
	if _, err := json.Marshal(x); err != nil { // figures that are missing inside a list
		return fmt.Sprint(x)
	}
	return x
}

// shown: a rounded figure on the page against the exact one
func shown(page *float64, mine float64, nd int) bool {
	if page == nil {
		return !fin(mine)
	}
	if !fin(mine) {
		return false
	}
	return math.Abs(*page-mine) <= .5*math.Pow(10, -float64(nd))+2e-6*math.Abs(mine)+1e-9
}

// point: a percentile on the page is cut, not rounded
func point(page *float64, mine float64) bool {
	if page == nil {
		return !fin(mine)
	}
	if !fin(mine) {
		return false
	}
	lo, hi := math.Min(99, math.Floor(mine*100-1e-4)), math.Min(99, math.Floor(mine*100+1e-4))
	return *page == lo || *page == hi
}

func readJSON(path string, v interface{}) bool {
	b, e := os.ReadFile(path)
	if e != nil {
		return false
	}
	if e := json.Unmarshal(b, v); e != nil {
		panic(fmt.Errorf("%s: %w", path, e))
	}
	return true
}

func main() {
	flag.BoolVar(&oldRules, "old", false, "the rule before 2027-01-02")
	trace := flag.String("trace", "", "also write every figure of every day to this file")
	study := flag.Bool("study", false, "also the evidence behind the rule (slow, once a week)")
	flag.Parse()
	debug.SetGCPercent(40)
	debug.SetMemoryLimit(5500 << 20)
	a := flag.Args()
	if oldRules {
		halted = 5
	}
	rep := &Report{by: map[string]*Check{}}
	if a[2] == "mix" {
		compareMix(rep, a[0], a[1])
		rep.finish("mix", a)
	}
	store, dist, mk := filepath.Join(a[0], a[2]), filepath.Join(a[1], a[2]), a[2]
	t0 := time.Now()
	tick := func(s string) { fmt.Printf("%5.0fs  %s\n", time.Since(t0).Seconds(), s) }
	var sc Screen
	if !readJSON(filepath.Join(dist, "screen.js"), &sc) {
		fmt.Println("no results to compare")
		os.Exit(2)
	}
	asof := parseDay(sc.Asof)
	var m *Market
	switch mk {
	case "tw":
		m = taiwan(store, asof)
	case "us":
		m = united(store, asof)
	case "cn":
		m = china(store, asof)
	case "hk":
		m = hongkong(store, asof)
	case "jp":
		m = japan(store, asof)
	}
	tick("facts")
	R := rules[mk]
	if R != nil {
		m.Bench = bench(store, m.G)
		m.Prepare(R)
		m.Score(R)
		tick("gates and totals")
		if *trace != "" {
			m.trace(*trace, R)
		}
	}
	compareScreen(rep, m, R, sc)
	steady(rep, m)
	compareCharts(rep, m, R, sc, dist)
	m.Close = nil
	tick("screen and charts compared")
	if R != nil {
		fs := comparePortfolios(rep, m, R, store, dist)
		compareSummary(rep, m, R, fs, dist)
		if *study {
			var s interface{}
			readJSON(filepath.Join(dist, "study.json"), &s)
			m.Study = obj(s, "own_test")
			rep.add("study: a rule for every stock", "there", m.Study != nil, nil, nil)
		}
		m.optimise(rep, dist)
		if *study {
			tick("single stocks compared")
			m.evidence(rep, R, dist)
		}
		tick("portfolios compared")
	}
	rep.finish(mk, a)
}

// finish prints the names of what differs (the log is public) and writes the rest to the details file
func (rep *Report) finish(mk string, a []string) {
	var names []string
	for k := range rep.by {
		names = append(names, k)
	}
	sort.Strings(names)
	bad := 0
	for _, k := range names {
		c := rep.by[k]
		if c.Bad > 0 {
			bad++
			fmt.Printf("DIFF  %-34s %d of %d\n", k, c.Bad, c.N)
		}
	}
	fmt.Printf("%s: %d fields compared, %d with differences\n", mk, len(names), bad)
	if len(a) > 3 {
		out := []*Check{}
		for _, k := range names {
			out = append(out, rep.by[k])
		}
		b, err := json.MarshalIndent(out, "", " ")
		if err != nil {
			fmt.Println("the details cannot be written:", err)
			os.Exit(2)
		}
		os.WriteFile(a[3], b, 0o644)
	}
	if bad > 0 {
		os.Exit(1)
	}
	os.Exit(0)
}

func bench(dir string, g *Grid) []float64 {
	t := Load(dir, "bench", "code", "adj_close")
	type ob struct {
		d int32
		v float64
	}
	var o []ob
	for i, d := range t.Date {
		if v := t.Num["adj_close"][i]; fin(v) {
			o = append(o, ob{d, v})
		}
	}
	sort.SliceStable(o, func(a, b int) bool { return o[a].d < o[b].d })
	out, k, prev := make([]float64, len(g.Cal)), -1, nan
	for s, d := range g.Cal {
		for k+1 < len(o) && o[k+1].d <= d {
			k++
		}
		v := nan
		if k >= 0 {
			v = o[k].v
		}
		out[s], prev = v/prev-1, v
	}
	return out
}

var halted = 25 // sessions without a trade after which a stock is no longer shown

func (m *Market) alive(j int) bool {
	p := m.Px[j]
	for t := len(p) - 1; t >= len(p)-halted; t-- {
		if fin(p[t]) {
			return true
		}
	}
	return false
}

// steady: both programs read the same raw data, so a day on which the source is broken looks right to both. What gives it away is that
// most of the stocks that could be ranked the day before no longer can.
func steady(rep *Report, m *Market) {
	T := len(m.G.Cal)
	days := func(what string, from int, in func(j, t int) bool) {
		n := make([]int, T)
		for t := max(0, from-20); t < T; t++ {
			for j := range m.Px {
				if in(j, t) {
					n[t]++
				}
			}
		}
		watch(rep, m, what, n, from)
	}
	days("stocks that can be ranked", 270, func(j, t int) bool { return m.Ok != nil && m.Ok[j][t] || m.Ok == nil && m.Liquid[j][t] })
	for k, tot := range m.Tot { // and a table that the rule needs did not arrive: no totals
		tot := tot
		days("stocks with a total, "+k, T-60, func(j, t int) bool { return fin(tot[j][t]) && m.Ok[j][t] })
	}
}

func watch(rep *Report, m *Market, what string, n []int, from int) {
	T := len(n)
	for t := from; t < T; t++ {
		var near []int
		for u := max(0, t-20, from-20); u <= min(T-1, t+20); u++ {
			if u != t {
				near = append(near, n[u])
			}
		}
		sort.Ints(near)
		usual, least := near[len(near)/2], .5
		if t >= T-5 {
			least = .8
		}
		rep.add("count: "+what+", day by day", iso(m.G.Cal[t]), float64(n[t]) >= least*float64(usual), n[t], usual)
	}
}

func compareScreen(rep *Report, m *Market, R *RuleDef, sc Screen) {
	T := len(m.G.Cal) - 1
	rep.add("asof", "", m.G.Cal[T] == parseDay(sc.Asof), sc.Asof, iso(m.G.Cal[T]))
	on := map[string]bool{}
	N := len(m.G.Codes)
	okNow := func(j int) bool { return m.Ok != nil && m.Ok[j][T] }
	if R == nil {
		okNow = func(j int) bool { return m.Liquid[j][T] && m.alive(j) }
	}
	pr := map[string][]float64{} // percentiles of the reference facts
	var idx []int
	x := make([]float64, N)
	refs := refOf[m.Name]
	for _, f := range refs {
		a := m.fact(f.Key)
		for j := range x {
			x[j] = a[j][T]
		}
		r := make([]float64, N)
		for j := range x {
			x[j] = float64(float32(x[j]))
		}
		idx = rankDay(x, okNow, r, idx)
		pr[f.Key] = r
	}
	for _, w := range sc.Rows {
		on[w.C] = true
		j, ok := m.G.Col[words.Find(w.C)]
		rep.add("rows: unknown stock", w.C, ok, w.C, nil)
		if !ok {
			continue
		}
		c := carry(m.Px[j], halted-1)
		px, was := c[T], nan
		c5 := carry(m.Px[j], 5)
		if T > 0 {
			was = c5[T-1]
		}
		rep.add("px", w.C, shown(w.Px, px, 3), w.Px, px)
		rep.add("ch", w.C, shown(w.Ch, c5[T]/was-1, 4), w.Ch, c5[T]/was-1)
		rep.add("liq", w.C, w.Liq == m.Liquid[j][T], w.Liq, m.Liquid[j][T])
		rep.add("ok", w.C, w.Ok == okNow(j), w.Ok, okNow(j))
		for _, f := range refs {
			v := m.fact(f.Key)[j][T] * f.Scale
			rep.add("ref."+f.Key, w.C, shown(w.F[f.Key], v, f.ND), w.F[f.Key], v)
			rep.add("ref%."+f.Key, w.C, point(w.P[f.Key], pr[f.Key][j]), w.P[f.Key], pr[f.Key][j])
		}
		if R == nil {
			continue
		}
		rep.add("disposition", w.C, (w.B == 1) == (m.Block != nil && m.Block[j][T]), w.B, nil)
		for _, k := range R.Order {
			rep.add("gate."+k, w.C, point(w.G[k], m.P[k][j][T]), w.G[k], m.P[k][j][T])
			ins := R.Gates[k].In
			if q := R.Gates[k].Must; q != nil {
				ins = append(append([]Input{}, ins...), *q)
			}
			for _, i := range ins {
				v := m.V[i.Key][j][T]
				if s := m.F[map[string]string{"sbl_dtc": "sbl_shown", "short_margin_ratio": "smr_shown"}[i.Key]]; s != nil {
					v = s[j][T]
				}
				rep.add("fact."+i.Key, w.C, shown(w.V[i.Key], v*i.Scale, i.ND), w.V[i.Key], v*i.Scale)
			}
		}
		for _, v := range R.Versions {
			for q, b := range []int{0, 1, 5, 20} {
				r := m.Rank[v.Key][j][T-b]
				rep.add(fmt.Sprintf("total.%s-%d", v.Key, b), w.C, point(w.K[v.Key][q], r), w.K[v.Key][q], r)
			}
		}
	}
	for j, c := range m.G.Codes {
		if m.alive(j) {
			rep.add("rows: stock left out", words.name[c], on[words.name[c]], nil, words.name[c])
		}
	}
}

type Ref struct {
	Key   string
	ND    int
	Scale float64
}

var refOf = map[string][]Ref{
	"tw": {{"foreign_net_60", 2, .01}, {"trust_net_60", 2, .01}, {"foreign_net_20", 2, .01}, {"trust_net_20", 2, .01}, {"foreign_ratio", 1, 1}, {"foreign_ratio_chg_60", 2, 1},
		{"margin_use", 1, 1}, {"margin_chg_20", 1, 1}, {"daytrade_ratio_20", 1, 1}, {"sbl_ratio", 2, 1}, {"big400_pct", 1, 1}, {"big400_chg_4w", 2, 1}, {"big1000_chg_13w", 2, 1}, {"insider_pledge_ratio", 1, 1}},
	"us": {{"inst_own_pct", 1, 1}, {"short_interest_pct", 1, 1}, {"short_interest_dtc", 1, 1}, {"short_vol_ratio_20", 1, 1}, {"ftd_pct_20", 3, 1}, {"insider_buyers_90", 0, 1}, {"insider_net_buy_90", 2, 1}},
	"cn": {{"margin_amt_ratio", 1, 1}, {"short_qty_chg_20", 0, 1}, {"north_pct", 2, 1}, {"lhb_inst_60", 2, 1}, {"insider_net_chg", 2, 1}, {"short_dtc", 2, 1}},
	"hk": {{"south_pct", 2, 1}, {"south_chg_5", 2, 1}, {"south_chg_20", 2, 1}, {"short_sell_ratio_20", 1, 1}, {"short_pos_value_ratio", 1, 1}, {"short_pos_chg_4w", 1, 1}},
	"jp": {{"short_pos_pct", 2, 1}, {"short_pos_chg_20", 2, 1}, {"short_reporters", 0, 1}, {"margin_ratio_jp", 2, 1}, {"margin_buy_pct", 2, 1}, {"margin_buy_vol", 1, 1}, {"margin_buy_chg_20", 1, 1}, {"margin_sell_chg_20", 1, 1}},
}

func (m *Market) fact(k string) Mat {
	if a, ok := m.F[k]; ok {
		return a
	}
	if a, ok := m.V[k]; ok {
		return a
	}
	return m.G.New()
}

func comparePortfolios(rep *Report, m *Market, R *RuleDef, store, dist string) map[string]*Folio {
	var nav Nav
	readJSON(filepath.Join(dist, "nav.json"), &nav)
	orders := published(store, m)
	if m.Name == "tw" { // the three-market portfolio takes its rates from here
		compareRates(rep, store, &nav)
	}
	s0 := m.G.From(parseDay(nav.D[0]))
	T := len(m.G.Cal)
	rep.add("nav: days", "", len(nav.D) == T-s0 && nav.D[len(nav.D)-1] == iso(m.G.Cal[T-1]), len(nav.D), T-s0)
	b := 1.0
	for t := s0; t < T; t++ {
		if t > s0 && fin(m.Bench[t]) {
			b *= 1 + m.Bench[t]
		}
		if i := t - s0; i < len(nav.B) {
			rep.add("nav: fund", iso(m.G.Cal[t]), nav.B[i] != nil && math.Abs(*nav.B[i]/b-1) < 2e-5, nav.B[i], b)
		}
	}
	type job struct {
		v    Version
		f    string
		n, i int
		p    Phase
	}
	folios := map[string]*Folio{}
	for _, v := range R.Versions {
		for _, f := range []string{"M", "Q"} {
			for _, n := range sizes {
				for i, p := range phases(R, f) {
					var od map[int][]int
					var fixed func(int) bool
					key := fmt.Sprintf("%s|%s%d", v.Key, f, n)
					if i == 0 {
						if o := orders[key]; len(o) > 0 {
							lo := T
							for t := range o {
								lo = min(lo, t)
							}
							od, fixed = o, func(t int) bool { _, ok := o[t]; return ok || t >= lo && t < T-1 }
						}
					}
					folios[fmt.Sprintf("%s|%d", key, i)] = m.Follow(R, v, p, n, od, fixed)
				}
			}
		}
	}
	for k, two := range R.Pairs {
		for _, f := range []string{"M", "Q"} {
			for _, n := range sizes {
				for i := range phases(R, f) {
					s := fmt.Sprintf("|%s%d|%d", f, n, i)
					folios[k+s] = m.halves(R, folios[two[0]+s], folios[two[1]+s])
				}
			}
		}
	}
	seen := map[string]bool{}
	for k, x := range nav.V {
		f := folios[k]
		rep.add("nav: versions", k, f != nil, k, nil)
		if f == nil {
			continue
		}
		seen[k] = true
		worst, at := 0.0, 0
		for i, p := range x {
			mine := f.Nav[s0+i] / f.Nav[s0]
			if p == nil || !fin(mine) {
				worst, at = 9, i
				break
			}
			if d := math.Abs(*p/mine - 1); d > worst {
				worst, at = d, i
			}
		}
		rep.add("nav: every version, every day", k+" "+nav.D[at], worst < 5e-5, worst, 0.0)
	}
	for k := range folios {
		rep.add("nav: versions", k, seen[k], nil, k)
	}
	return folios
}

// halves: half of the money in each, brought back to that on the first session of every year, paying for what is moved
func (m *Market) halves(R *RuleDef, a, b *Folio) *Folio {
	T := len(m.G.Cal)
	s := max(a.Start, b.Start)
	f := &Folio{Nav: make([]float64, T), Start: s, Cost: (a.Cost + b.Cost) / 2, Turnover: (a.Turnover + b.Turnover) / 2}
	for t := range f.Nav {
		f.Nav[t] = nan
	}
	x, y := .5, .5
	f.Nav[s] = 1
	for t := s + 1; t < T; t++ {
		x *= a.Nav[t] / a.Nav[t-1]
		y *= b.Nav[t] / b.Nav[t-1]
		if iso(m.G.Cal[t])[:4] != iso(m.G.Cal[t-1])[:4] {
			w := x + y
			w -= math.Abs(x-w/2) * (R.Buy + R.Sell)
			x, y = w/2, w/2
		}
		f.Nav[t] = x + y
	}
	return f
}

func published(store string, m *Market) map[string]map[int][]int {
	t := Load(store, "orders", "code")
	out := map[string]map[int][]int{}
	from := dayOf(2026, 12, 24)
	for i, d := range t.Date {
		s, ok := m.G.at[d]
		if d < from || !ok {
			continue
		}
		p := strings.SplitN(words.name[t.Code()[i]], "|", 3)
		if j, ok := m.G.Col[words.Find(p[2])]; ok {
			k := p[0] + "|" + p[1]
			if out[k] == nil {
				out[k] = map[int][]int{}
			}
			out[k][s] = append(out[k][s], j)
		}
	}
	return out
}
