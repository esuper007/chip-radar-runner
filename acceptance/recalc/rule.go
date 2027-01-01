// The rule: gates, totals, lists, the model portfolio day by day.
package main

import (
	"math"
	"sort"
)

type Input struct {
	Key   string
	Sign  float64
	ND    int
	Scale float64
}
type GateDef struct {
	In     []Input
	Need   bool    // has to be passed before a purchase
	Floor  float64 // percentile that is enough
	Weight int     // how often it counts in the total
	Free   bool    // a stock that is not on the published list has nothing to fear here
	Must   *Input  // has to be above zero
}
type Version struct {
	Key   string
	Gates []string
	Exit  float64
	// other ways of doing it, for the evidence
	NoCore, NoGrow, NoKin, Rare bool // Rare: looks only on adjustment days
	Once                        bool // no gate counts twice
}
type RuleDef struct {
	Order    []string
	Gates    map[string]GateDef
	Versions []Version
	Pairs    map[string][2]string
	Must     string // the fact without which a stock is not ranked
	Anchor   int
	QPhase   int
	Buy, Sell,
	Limit float64
	MinValue float64
	Top      int
	Slip     [][2]float64 // from this traded value on: slippage
}

func in(k string, s float64, nd int) Input { return Input{k, s, nd, 1} }

const (
	baseSlip = 0.001
	minAge   = 250
	start    = 260
	known    = 60 // sessions after which it is known that a stock will not trade again
	keepAt   = 0.85
	capInd   = 0.30
	capKin   = 0.30
	kinCorr  = 0.3
	kinDays  = 120
	growAt   = 2.0
	growTo   = 1.5
	coreBand = 0.02
)

var sizes = []int{10, 20}

var rules = map[string]*RuleDef{
	"tw": {
		Order: []string{"big", "short", "price", "calm", "rev", "holders", "dealer"},
		Gates: map[string]GateDef{
			"big":     {In: []Input{in("small_chg_13w", -1, 2), in("mid_chg_13w", 1, 2)}, Need: true, Floor: .5, Weight: 1},
			"short":   {In: []Input{in("sbl_dtc", -1, 1), in("short_margin_ratio", -1, 1)}, Need: true, Floor: .5, Weight: 1},
			"price":   {In: []Input{in("x_high", 1, 1), in("x_cost", 1, 1)}, Need: true, Floor: .5, Weight: 1},
			"calm":    {In: []Input{in("vol_60", -1, 0)}, Floor: .5, Weight: 1},
			"rev":     {In: []Input{in("rev_accel", 1, 1), in("rev_yoy_3m", 1, 1)}, Need: true, Floor: .5, Weight: 1, Must: &Input{"rev_trend", 1, 1, 1}},
			"holders": {In: []Input{in("holders_chg_13w", -1, 1)}, Floor: .5, Weight: 1},
			"dealer":  {In: []Input{{"dealer_net_20", 1, 3, .01}}, Floor: .5, Weight: 1},
		},
		Versions: []Version{{Key: "rev", Gates: []string{"big", "short", "price", "rev", "holders", "dealer"}, Exit: .5},
			{Key: "calm", Gates: []string{"big", "short", "price", "calm", "rev", "holders", "dealer"}, Exit: .4}},
		Pairs:  map[string][2]string{"both": {"rev", "calm"}},
		Anchor: 11, QPhase: 0, Buy: .001425 + .001, Sell: .001425 + .003 + .001, Limit: .095, MinValue: 30e6,
		Slip: [][2]float64{{100e6, .001}, {30e6, .0015}, {0, .003}},
	},
	"us": {
		Order: []string{"big", "price"},
		Gates: map[string]GateDef{
			"big":   {In: []Input{in("f13_w_chg", 1, 1), in("f13_act_chg", 1, 2), in("f13_top_chg", 1, 2), in("f13_breadth_chg", 1, 2)}, Need: true, Floor: .5, Weight: 2},
			"price": {In: []Input{in("x_high", 1, 1), in("x_cost", 1, 1)}, Need: true, Floor: .5, Weight: 1},
		},
		Versions: []Version{{Key: "core", Gates: []string{"big", "price"}, Exit: .4}}, Must: "f13_w_chg",
		Anchor: 18, QPhase: 1, Buy: .001, Sell: .00103, MinValue: 10e6, Top: 1000,
	},
	"cn": {
		Order: []string{"big", "price", "calm", "margin"},
		Gates: map[string]GateDef{
			"big":    {In: []Input{in("holders_chg_q", -1, 1)}, Need: true, Floor: .5, Weight: 1},
			"price":  {In: []Input{in("x_high", 1, 1)}, Need: true, Floor: .5, Weight: 1},
			"calm":   {In: []Input{in("vol_60", -1, 0), in("ret_20", -1, 1)}, Need: true, Floor: .5, Weight: 1},
			"margin": {In: []Input{in("margin_chg_20", -1, 1)}, Need: true, Floor: .33, Weight: 0, Free: true},
		},
		Versions: []Version{{Key: "core", Gates: []string{"big", "price", "calm", "margin"}, Exit: .4}},
		Anchor:   11, QPhase: 2, Buy: .00025 + .00001 + .001, Sell: .00025 + .00001 + .0005 + .001, Limit: .095, MinValue: 100e6,
	},
}

// Market is everything that was measured, stock by stock.
type Market struct {
	Name   string
	Study  interface{} // the page's weekly test of single stocks, when it is checked too
	G      *Grid
	Px     Mat // adjusted close
	Close  Mat // as traded (Taiwan) or split-adjusted; for the page's "px"
	Value  Mat // average traded value of 20 sessions
	Liquid [][]bool
	Age    [][]int32 // sessions since the listing
	Cap    Mat
	V, F   map[string]Mat
	Bench  []float64 // daily return
	Ind    []int
	Block  [][]bool
	Core   int       // -1: none
	CoreW  []float64 // weight of the core stock
	Listed [][]bool  // margin list published (per stock and session); nil: not used

	Ret    Mat
	Ok     [][]bool
	Buy    [][]bool
	Ew     []float64
	P      map[string]Mat // gate percentiles
	Tot    map[string]Mat
	Rank   map[string]Mat
	Pass   map[string][][]bool
	beyond Mat
}

func bools(n, m int) [][]bool {
	a, out := make([]bool, n*m), make([][]bool, n)
	for i := range out {
		out[i], a = a[:m:m], a[m:]
	}
	return out
}

// Prepare: which stocks are ranked, which may be bought, and the average stock.
func (m *Market) Prepare(R *RuleDef) {
	N, T := len(m.G.Codes), len(m.G.Cal)
	m.Ret = make(Mat, N)
	m.Ok, m.Buy = bools(N, T), bools(N, T)
	for j := range m.Px {
		r, last := make([]float64, T), nan
		for t, p := range m.Px[j] {
			if p == p {
				if last == last {
					r[t] = same(math.Max(-.95, math.Min(5, p/last-1)), 10)
				}
				last = p
			}
			m.Ok[j][t] = p == p && m.Liquid[j][t] && m.Age[j][t] >= minAge && m.Value[j][t] >= R.MinValue*.5
			m.Buy[j][t] = m.Ok[j][t] && m.Value[j][t] >= R.MinValue
		}
		m.Ret[j] = r
	}
	if R.Top > 0 {
		idx := make([]int, 0, N)
		for t := 0; t < T; t++ {
			idx = idx[:0]
			for j := 0; j < N; j++ {
				if m.Ok[j][t] && m.Cap[j][t] == m.Cap[j][t] {
					idx = append(idx, j)
				}
			}
			sort.Slice(idx, func(a, b int) bool { return m.Cap[idx[a]][t] > m.Cap[idx[b]][t] })
			place := map[int]int{}
			for i, j := range idx {
				place[j] = i + 1
			}
			for j := 0; j < N; j++ {
				p, ok := place[j]
				m.Buy[j][t] = m.Buy[j][t] && ok && p <= R.Top
				m.Ok[j][t] = m.Ok[j][t] && ok && float64(p) <= float64(R.Top)*1.2
			}
		}
	}
	m.Ew = make([]float64, T)
	for t := 1; t < T; t++ {
		s, n := 0.0, 0
		for j := 0; j < N; j++ {
			if m.Buy[j][t-1] {
				s += m.Ret[j][t]
				n++
			}
		}
		if n >= 30 {
			m.Ew[t] = s / float64(n)
		}
	}
	m.beyond = make(Mat, N)
	for j := range m.beyond {
		b := make([]float64, T)
		for t := range b {
			b[t] = m.Ret[j][t] - m.Ew[t]
		}
		m.beyond[j] = b
	}
}

// Score: every fact as a percentile, the gates, the totals, who may be bought.
func (m *Market) Score(R *RuleDef) {
	N, T := len(m.G.Codes), len(m.G.Cal)
	m.P, m.Tot, m.Rank, m.Pass = map[string]Mat{}, map[string]Mat{}, map[string]Mat{}, map[string][][]bool{}
	for k := range R.Gates {
		m.P[k] = m.G.New()
	}
	x, r, sum, cnt := make([]float64, N), make([]float64, N), make([]float64, N), make([]float64, N)
	var idx []int
	for t := 0; t < T; t++ {
		ok := func(j int) bool { return m.Ok[j][t] }
		for k, g := range R.Gates {
			for j := range sum {
				sum[j], cnt[j] = 0, 0
			}
			for _, i := range g.In {
				a := m.V[i.Key]
				for j := range x {
					x[j] = a[j][t]
				}
				idx = rankDay(x, ok, r, idx)
				for _, j := range idx {
					if i.Sign > 0 {
						sum[j] += r[j]
					} else {
						sum[j] += 1 - r[j]
					}
					cnt[j]++
				}
			}
			for j := range x {
				x[j] = nan
				if int(cnt[j]) == len(g.In) || oldRules && cnt[j] > 0 { // one of its facts is missing: no score
					x[j] = same(sum[j]/cnt[j], 9)
				}
			}
			idx = rankDay(x, ok, r, idx)
			for _, j := range idx {
				m.P[k][j][t] = r[j]
			}
		}
	}
	for _, v := range R.Versions {
		m.totals(R, v)
	}
}

// totals of one way of choosing, kept under its key
func (m *Market) totals(R *RuleDef, v Version) {
	tot, rank, pass := m.totalsOf(R, v)
	m.Tot[v.Key], m.Rank[v.Key], m.Pass[v.Key] = tot, rank, pass
}

func (m *Market) totalsOf(R *RuleDef, v Version) (Mat, Mat, [][]bool) {
	N, T := len(m.G.Codes), len(m.G.Cal)
	tot, rank, pass := m.G.New(), m.G.New(), bools(N, T)
	x, r := make([]float64, N), make([]float64, N)
	var idx []int
	for t := 0; t < T; t++ {
		for j := range x {
			x[j] = nan
			if !m.Ok[j][t] || R.Must != "" && !fin(m.V[R.Must][j][t]) {
				continue
			}
			s, n, lack := 0.0, 0.0, false
			for _, k := range v.Gates {
				g, p := R.Gates[k], m.P[k][j][t]
				if p != p {
					lack = lack || g.Need && !g.Free
					continue
				}
				w := float64(g.Weight)
				if v.Once && w > 1 {
					w = 1
				}
				s += p * w
				n += w
			}
			if n > 0 && !(lack && !oldRules) {
				x[j] = same(s/n, 9)
			}
		}
		idx = rankDay(x, func(j int) bool { return m.Ok[j][t] }, r, idx)
		for _, j := range idx {
			tot[j][t], rank[j][t] = x[j], r[j]
		}
		for j := 0; j < N; j++ {
			pass[j][t] = m.Buy[j][t] && x[j] == x[j] && !(m.Block != nil && m.Block[j][t]) && m.gatesOpen(R, v, j, t)
		}
	}
	return tot, rank, pass
}

func (m *Market) gatesOpen(R *RuleDef, v Version, j, t int) bool {
	for _, k := range v.Gates {
		g := R.Gates[k]
		if g.Need {
			p := m.P[k][j][t]
			if p != p {
				if !g.Free || !oldRules && m.Listed != nil && !m.Listed[j][t] {
					return false
				}
			} else if f32(p) < f32(g.Floor) {
				return false
			}
		}
		if g.Must != nil && m.V[g.Must.Key][j][t] <= 0 {
			return false
		}
	}
	return true
}

func f32(x float64) float32 { return float32(x) }

func (m *Market) fading(R *RuleDef, v Version, j, t int) bool {
	for _, k := range v.Gates {
		if g := R.Gates[k]; g.Must != nil && m.V[g.Must.Key][j][t] <= 0 {
			return true
		}
	}
	return false
}

// ---------------------------------------------------------------- adjustment days
type Phase struct {
	Freq  string
	Day   int
	Month int
}

func phases(R *RuleDef, freq string) []Phase {
	out := []Phase{{freq, R.Anchor, R.QPhase}}
	if freq == "M" {
		for d := 2; d < 27; d += 3 {
			if d < R.Anchor-1 || d > R.Anchor+1 {
				out = append(out, Phase{"M", d, 0})
			}
		}
		return out
	}
	for _, d := range []int{3, 13, 23} {
		for p := 0; p < 3; p++ {
			if d != 13 || p != R.QPhase {
				out = append(out, Phase{"Q", d, p})
			}
		}
	}
	return out
}

// the first session on or after the day of the month; without one, the first session of the next month
func (g *Grid) schedule(p Phase) map[int]bool {
	out := map[int]bool{}
	first, _, _ := ymd(g.Cal[0])
	last, _, _ := ymd(g.Cal[len(g.Cal)-1])
	for y := first; y <= last; y++ {
		for mo := 1; mo <= 12; mo++ {
			if p.Freq == "Q" && (mo-1)%3 != p.Month {
				continue
			}
			ny, nm := y, mo+1
			if nm > 12 {
				ny, nm = y+1, 1
			}
			a, b := g.From(dayOf(y, mo, 1)), g.From(dayOf(ny, nm, 1))
			if a == b { // no session in that month at all
				continue
			}
			s := g.From(dayOf(y, mo, min(p.Day, 28)))
			if s >= b { // nothing left in the month
				if b == len(g.Cal) {
					continue
				}
				s = b
			}
			out[s] = true
		}
	}
	return out
}

// ---------------------------------------------------------------- the model portfolio
type Lot struct {
	since int
	paid  float64
}
type Trade struct {
	In, Out, J int
	R          float64
}
type Folio struct {
	Nav      []float64
	Start    int
	Turnover float64
	Cost     float64
	Trades   []Trade
	Held     map[int][]int
	Weight   []float64
	Trims    map[int]float64
	Invested float64
	NAvg     float64
}

func (m *Market) kin(t, j int, own []int) int {
	lo, n := max(0, t-kinDays+1), 0
	a := m.beyond[j][lo : t+1]
	ma, va := mean(a)
	for _, q := range own {
		b := m.beyond[q][lo : t+1]
		mb, vb := mean(b)
		c := 0.0
		for i := range a {
			c += (a[i] - ma) * (b[i] - mb)
		}
		if va*vb > 0 && c/math.Sqrt(va*vb) > kinCorr {
			n++
		}
	}
	return n
}

func mean(a []float64) (float64, float64) {
	s := 0.0
	for _, x := range a {
		s += x
	}
	s /= float64(len(a))
	q := 0.0
	for _, x := range a {
		q += (x - s) * (x - s)
	}
	return s, q
}

func (m *Market) slipAt(R *RuleDef, j, t int) float64 {
	if R.Slip == nil {
		return baseSlip
	}
	v := m.Value[j][t]
	for _, s := range R.Slip {
		if v >= s[0] {
			return s[1]
		}
	}
	return R.Slip[len(R.Slip)-1][1]
}

// Best stocks that fit in, best first. Limits count the stocks in `own` too.
func (m *Market) choose(v Version, t, n, want int, own []int, free func(j int) bool, left map[int]string) []int {
	var cand []int
	tot := m.Tot[v.Key]
	for j := range tot {
		if m.Pass[v.Key][j][t] && free(j) {
			cand = append(cand, j)
		}
	}
	sort.SliceStable(cand, func(a, b int) bool { return tot[cand[a]][t] > tot[cand[b]][t] })
	perInd, perKin := int(math.Ceil(capInd*float64(n))), max(2, int(math.RoundToEven(capKin*float64(n))))
	cnt := map[int]int{}
	for _, j := range own {
		cnt[m.Ind[j]]++
	}
	var out []int
	for _, j := range cand {
		if len(out) >= want {
			break
		}
		if g := m.Ind[j]; g >= 0 && cnt[g] >= perInd {
			if left != nil {
				left[j] = "ind"
			}
			continue
		}
		if !v.NoKin && m.kin(t, j, append(append([]int{}, own...), out...)) >= perKin {
			if left != nil {
				left[j] = "kin"
			}
			continue
		}
		cnt[m.Ind[j]]++
		out = append(out, j)
	}
	return out
}

// Follow: one investor who starts on the first adjustment day of the phase and looks every evening.
// orders: decisions that were already published {session: stocks to hold; nil = nothing was published, nothing changes}.
func (m *Market) Follow(R *RuleDef, v Version, p Phase, n int, orders map[int][]int, fixed func(t int) bool) *Folio {
	N, T := len(m.G.Codes), len(m.G.Cal)
	adj := m.G.schedule(p)
	first := T
	for s := range adj {
		if s >= start && s < first {
			first = s
		}
	}
	core := m.Core
	if v.NoCore {
		core = -1
	}
	f := &Folio{Nav: make([]float64, T), Start: first, Held: map[int][]int{}, Weight: make([]float64, N)}
	for t := range f.Nav {
		f.Nav[t] = nan
	}
	lastTrade := make([]int, N)
	for j := range lastTrade {
		lastTrade[j] = -1
		for t := T - 1; t >= 0; t-- {
			if m.Px[j][t] == m.Px[j][t] {
				lastTrade[j] = t
				break
			}
		}
	}
	pos, lots, cash := map[int]float64{}, map[int]Lot{}, 1.0
	keys := func() []int {
		k := make([]int, 0, len(pos))
		for j := range pos {
			k = append(k, j)
		}
		sort.Ints(k)
		return k
	}
	worth := func() float64 {
		s := cash
		for _, j := range keys() {
			s += pos[j]
		}
		return s
	}
	canSell := func(j, t int) bool {
		if t > lastTrade[j]+known {
			return true
		}
		return fin(m.Px[j][t]) && !(R.Limit > 0 && m.Ret[j][t] <= -R.Limit)
	}
	canBuy := func(j, t int) bool { return fin(m.Px[j][t]) && !(R.Limit > 0 && m.Ret[j][t] >= R.Limit) }
	moved, fees := 0.0, 0.0
	sell := func(j, t int, v float64) {
		c := R.Sell - baseSlip + m.slipAt(R, j, t-1)
		all := v < 0 || v >= pos[j]
		if all {
			v = pos[j]
		}
		cash += v * (1 - c)
		moved += v
		fees += v * c
		l := lots[j]
		if !all {
			lots[j] = Lot{l.since, l.paid * (1 - v/pos[j])}
			pos[j] -= v
			return
		}
		f.Trades = append(f.Trades, Trade{l.since, t, j, v*(1-c)/l.paid - 1})
		delete(pos, j)
		delete(lots, j)
	}
	buy := func(j, t int, amt, whole float64) {
		c := R.Buy - baseSlip + m.slipAt(R, j, t-1)
		amt = math.Min(amt, cash/(1+c))
		if amt <= whole*1e-4 {
			return
		}
		cash -= amt * (1 + c)
		moved += amt
		fees += amt * c
		l, had := lots[j]
		if !had {
			l = Lot{t, 0}
		}
		pos[j] += amt
		lots[j] = Lot{l.since, l.paid + amt*(1+c)}
	}
	var want []int
	var trims map[int]float64
	wantW, coreT := 0.0, nan
	pending := false
	inv, days, held := 0.0, 0, 0
	slot := func(t int) float64 {
		if core >= 0 {
			return (1 - m.CoreW[t]) / float64(n)
		}
		return 1 / float64(n)
	}
	for t := first; t < T; t++ {
		for j := range pos {
			pos[j] *= 1 + m.Ret[j][t]
		}
		if pending {
			keep := map[int]bool{}
			for _, j := range want {
				keep[j] = true
			}
			for _, j := range keys() {
				if !keep[j] && j != core && canSell(j, t) {
					sell(j, t, -1)
				}
			}
			whole := worth()
			for _, j := range sorted(trims) {
				if pos[j] > trims[j]*whole && canSell(j, t) {
					sell(j, t, pos[j]-trims[j]*whole)
				}
			}
			if fin(coreT) && pos[core] > (coreT+coreBand)*whole && canSell(core, t) {
				sell(core, t, pos[core]-coreT*whole)
			}
			for _, j := range want {
				if pos[j] == 0 && canBuy(j, t) {
					buy(j, t, whole*wantW, whole)
				}
			}
			if fin(coreT) {
				edge := coreT
				if pos[core] > 0 {
					edge = coreT - coreBand
				}
				if pos[core] < edge*whole && canBuy(core, t) {
					buy(core, t, coreT*whole-pos[core], whole)
				}
			}
		}
		whole := worth()
		f.Nav[t] = whole
		if t > first {
			inv += (whole - cash) / whole
			days++
		}
		pub := fixed != nil && fixed(t)
		var own, stay []int
		for _, j := range keys() {
			if j != core {
				own = append(own, j)
			}
		}
		quiet := pub && orders[t] == nil || v.Rare && !adj[t]
		pub = pub || quiet
		switch {
		case quiet:
			stay = own
		case pub:
			stay = orders[t]
		default:
			for _, j := range own {
				if m.stays(R, v, j, t, adj[t], lastTrade[j], T) {
					stay = append(stay, j)
				}
			}
		}
		want = append([]int{}, stay...)
		if !pub {
			want = append(want, m.choose(v, t, n, n-len(stay), stay, func(j int) bool { return pos[j] == 0 && j != core }, nil)...)
		}
		wantW, coreT, pending = slot(t), nan, true
		if core >= 0 && adj[t] && !quiet {
			coreT = m.CoreW[t]
		}
		trims = map[int]float64{}
		for _, j := range stay {
			if pos[j] > growAt*slot(t)*whole && !v.NoGrow && !(v.Rare && !adj[t]) {
				trims[j] = growTo * slot(t)
			}
		}
		f.Held[t] = append([]int{}, want...)
		held += len(want)
	}
	for _, j := range keys() {
		f.Trades = append(f.Trades, Trade{lots[j].since, -1, j, pos[j]/lots[j].paid - 1})
		f.Weight[j] = pos[j] / f.Nav[T-1]
	}
	f.Trims = trims
	yrs, avg := yearsBetween(m.G, first, T-1), 0.0
	for t := first; t < T; t++ {
		avg += f.Nav[t]
	}
	avg /= float64(T - first)
	f.Turnover, f.Cost = moved/2/avg/yrs, fees/avg/yrs
	f.Invested, f.NAvg = inv/float64(days), float64(held)/float64(T-first)
	return f
}

func sorted(m map[int]float64) []int {
	k := make([]int, 0, len(m))
	for j := range m {
		k = append(k, j)
	}
	sort.Ints(k)
	return k
}

// stays: does a holding survive this evening?
func (m *Market) stays(R *RuleDef, v Version, j, t int, adjust bool, last, T int) bool {
	if m.fading(R, v, j, t) {
		return false
	}
	r := m.Rank[v.Key][j][t]
	if r != r {
		if !fin(m.Px[j][t]) { // halted: left alone, unless it never trades again
			return t <= last+known
		}
		if !oldRules && !adjust && m.Ok[j][t] { // still tradable, only a chip figure is missing: the adjustment day decides
			return true
		}
		return false
	}
	if adjust {
		return f32(r) >= f32(keepAt)
	}
	return f32(r) >= f32(v.Exit)
}

func yearsBetween(g *Grid, a, b int) float64 {
	return math.Max(float64(g.Cal[b]-g.Cal[a]), 1) / 365.25
}
