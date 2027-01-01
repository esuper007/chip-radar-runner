// Taiwan: facts from the raw files of the two exchanges, the depository and the companies' monthly sales.
package main

import (
	"math"
	"regexp"
	"sort"
)

var stockCode = regexp.MustCompile(`^[1-9]\d{3}$`)

func before(t *Table, day int32) { // rows after the last complete session do not exist
	for i, d := range t.Date {
		if d > day {
			t.Date[i] = -1
			for _, c := range t.Num {
				c[i] = nan
			}
		}
	}
}

func lastOf(t *Table, col string) map[int32]int32 { // newest text per code
	at, out := map[int32]int32{}, map[int32]int32{}
	x := t.Str[col]
	for i, c := range t.Code() {
		if d, ok := at[c]; !ok || t.Date[i] >= d {
			at[c], out[c] = t.Date[i], x[i]
		}
	}
	return out
}

func taiwan(dir string, asof int32) *Market {
	quote := Load(dir, "quote", "code", "volume", "close", "mkt")
	yahoo := Load(dir, "price", "code", "adj_close", "close", "volume")
	inst := Load(dir, "inst", "code", "foreign", "foreign_dealer", "trust", "dealer_self", "inst_total", "foreign_gross")
	uni := Load(dir, "universe", "code", "industry", "mkt")
	for _, t := range []*Table{quote, yahoo, inst} {
		before(t, asof)
	}
	openDays(yahoo) // this source also has bars for days on which a typhoon closed the exchange
	days, have, known := map[int32]bool{}, map[int32]bool{}, map[int32]bool{}
	for _, t := range []*Table{quote, yahoo, inst} {
		for i, d := range t.Date {
			if d >= 0 {
				days[d], have[t.Code()[i]] = true, true
			}
		}
	}
	for _, c := range uni.Code() {
		known[c] = true
	}
	for i, c := range inst.Code() {
		if inst.Date[i] >= 0 {
			known[c] = true
		}
	}
	for i, c := range quote.Code() {
		if quote.Date[i] >= 0 && stockCode.MatchString(words.name[c]) {
			known[c] = true
		}
	}
	var codes []int32
	for c := range have {
		if known[c] {
			codes = append(codes, c)
		}
	}
	sort.Slice(codes, func(a, b int) bool { return words.name[codes[a]] < words.name[codes[b]] })
	g := NewGrid(days, codes)
	N, T := len(codes), len(g.Cal)
	m := &Market{Name: "tw", G: g, V: map[string]Mat{}, F: map[string]Mat{}, Core: g.Col[words.Of([]byte("2330"))]}

	// --- prices: closes of the exchanges, carried over dividends by the exchanges' reference prices
	C, vq := g.Wide(quote, "close", 0), g.Wide(quote, "volume", 0)
	yc, ya, yv := g.Wide(yahoo, "close", 0), g.Wide(yahoo, "adj_close", 0), g.Wide(yahoo, "volume", 0)
	yahoo = nil
	ex := g.New() // factor of the day
	e := Load(dir, "exright", "code", "pre_close", "ref_price")
	for i, d := range e.Date {
		if s, ok := g.at[d]; ok {
			if r, ok := g.Col[e.Code()[i]]; ok {
				ex[r][s] = e.Num["pre_close"][i] / e.Num["ref_price"][i]
			}
		}
	}
	e = Load(dir, "tpex_ref", "code", "close", "next_ref")
	for i, d := range e.Date {
		c, n := e.Num["close"][i], e.Num["next_ref"][i]
		if n > 0 && math.Abs(c/n-1) > .001 {
			if s := g.From(d + 1); s < T {
				if r, ok := g.Col[e.Code()[i]]; ok {
					ex[r][s] = c / n
				}
			}
		}
	}
	m.Px, m.Close = make(Mat, N), C
	vol := make(Mat, N)
	for j := 0; j < N; j++ {
		vol[j] = make([]float64, T)
		for t := range vol[j] {
			vol[j][t] = vq[j][t]
			if vq[j][t] != vq[j][t] {
				vol[j][t] = yv[j][t]
			}
		}
		m.Px[j] = adjusted(C[j], yc[j], ya[j], ex[j])
	}
	yc, ya, yv, vq, ex = nil, nil, nil, nil, nil

	// --- shares outstanding: the exchange's table; before the first one, the first
	q := Load(dir, "qfii", "code", "shares", "foreign_ratio")
	sh := g.Wide(q, "shares", 260)
	for j := range sh {
		sh[j] = carry(sh[j], -1)
		k := 0
		for k < T && sh[j][k] != sh[j][k] {
			k++
		}
		if k < T {
			for t := 0; t < k; t++ {
				sh[j][t] = sh[j][k]
			}
		}
	}
	fr := g.Wide(q, "foreign_ratio", 5)
	q = nil
	perShare := func(x []float64, j int, scale float64) []float64 {
		out := make([]float64, T)
		for t := range out {
			out[t] = nan
			if sh[j][t] > 0 {
				out[t] = x[t] / sh[j][t] * scale
			}
		}
		return out
	}

	// --- institutions
	fo, fd, tr, ds, it := g.Wide(inst, "foreign", 0), g.Wide(inst, "foreign_dealer", 0), g.Wide(inst, "trust", 0), g.Wide(inst, "dealer_self", 0), g.Wide(inst, "inst_total", 0)
	inst0 := inst
	inst = nil
	zero := func(x float64) float64 {
		if x != x {
			return 0
		}
		return x
	}
	for _, k := range []string{"foreign_net_20", "foreign_net_60", "trust_net_20", "trust_net_60"} {
		m.F[k] = make(Mat, N)
	}
	m.V["dealer_net_20"] = make(Mat, N)
	for j := 0; j < N; j++ {
		day := shift(rollSum(vol[j], 20, 12), 1)
		a, b := make([]float64, T), make([]float64, T)
		for t := range a {
			a[t] = nan
			if it[j][t] == it[j][t] {
				a[t] = zero(fo[j][t]) + zero(fd[j][t])
			}
			b[t] = tr[j][t]
			if d := day[t] / 20; d == d {
				a[t], b[t] = math.Max(-d, math.Min(d, a[t])), math.Max(-d, math.Min(d, b[t]))
			}
		}
		m.F["foreign_net_20"][j], m.F["foreign_net_60"][j] = perShare(rollSum(a, 20, 12), j, 1e4), perShare(rollSum(a, 60, 36), j, 1e4)
		m.F["trust_net_20"][j], m.F["trust_net_60"][j] = perShare(rollSum(b, 20, 12), j, 1e4), perShare(rollSum(b, 60, 36), j, 1e4)
		m.V["dealer_net_20"][j] = perShare(rollSum(ds[j], 20, 12), j, 1e4)
	}
	// for the page on single stocks: runs, and flows against the volume
	gross := g.Wide(inst0, "foreign_gross", 0)
	for _, k := range []string{"foreign_streak", "trust_streak", "big_flow_20", "big_flow_60", "foreign_flow_20", "trust_flow_20", "foreign_share_20", "turnover_20"} {
		m.F[k] = make(Mat, N)
	}
	for j := 0; j < N; j++ {
		a, b := make([]float64, T), make([]float64, T)
		for t := range a {
			a[t], b[t] = nan, nan
			if it[j][t] == it[j][t] {
				a[t] = zero(fo[j][t]) + zero(fd[j][t])
				b[t] = a[t] + zero(tr[j][t])
			}
		}
		m.F["foreign_streak"][j], m.F["trust_streak"][j] = streakOf(a), streakOf(tr[j])
		v20, v60 := rollSum(vol[j], 20, 12), rollSum(vol[j], 60, 36)
		over := func(x []float64, n int, v []float64, by float64) []float64 {
			s := rollSum(x, n, n*6/10)
			for t := range s {
				if v[t] > 0 {
					s[t] = s[t] / v[t] * 100 / by
				} else {
					s[t] = nan
				}
			}
			return s
		}
		m.F["big_flow_20"][j], m.F["big_flow_60"][j] = over(b, 20, v20, 1), over(b, 60, v60, 1)
		m.F["foreign_flow_20"][j], m.F["trust_flow_20"][j] = over(a, 20, v20, 1), over(tr[j], 20, v20, 1)
		m.F["foreign_share_20"][j] = over(gross[j], 20, v20, 2)
		m.F["turnover_20"][j] = perShare(v20, j, 100.0/20)
	}
	gross, inst0 = nil, nil
	fo, fd, tr, ds, it = nil, nil, nil, nil, nil
	m.F["foreign_ratio"], m.F["foreign_ratio_chg_60"] = fr, make(Mat, N)
	for j := range fr {
		m.F["foreign_ratio_chg_60"][j] = diffN(fr[j], 60)
	}

	// --- lending and margin. A stock that is not in a table that did come out has none; without the table nothing is known
	mkt := make([]int, N)
	mm := lastOf(quote, "mkt")
	um := lastOf(uni, "mkt")
	tpex := words.Of([]byte("TPEx"))
	for j, c := range codes {
		w, ok := mm[c]
		if !ok {
			w = um[c]
		}
		if w == tpex {
			mkt[j] = 1
		}
	}
	side := func(t *Table) func(i int) int {
		k := t.Str["mkt"]
		return func(i int) int {
			if k[i] == tpex {
				return 1
			}
			return 0
		}
	}
	mg := Load(dir, "margin", "code", "margin_bal", "short_bal", "margin_limit", "mkt")
	mb, sb, ml := g.Wide(mg, "margin_bal", 3), g.Wide(mg, "short_bal", 3), g.Wide(mg, "margin_limit", 3)
	mOut := g.Known(mg, side(mg), 2, 3)
	mg = nil
	sl := Load(dir, "sbl", "code", "sbl_bal", "sbl_sell", "mkt")
	bal, lent := g.Wide(sl, "sbl_bal", 3), g.Wide(sl, "sbl_sell", 0)
	sOut := g.Known(sl, side(sl), 2, 3)
	sl = nil
	for _, k := range []string{"margin_use", "margin_chg_20", "sbl_ratio", "sbl_ratio_ranked", "daytrade_ratio_20", "sbl_shown", "smr_shown", "margin_ratio", "margin_chg_5", "short_dtc", "sbl_chg_20", "sbl_sell_20"} {
		m.F[k] = make(Mat, N)
	}
	dt := g.Wide(Load(dir, "daytrade", "code", "daytrade_shares"), "daytrade_shares", 0)
	m.V["sbl_dtc"], m.V["short_margin_ratio"] = g.New(), g.New()
	for j := 0; j < N; j++ {
		use, day, ds, dv := make([]float64, T), rollSum(vol[j], 20, 12), rollSum(dt[j], 20, 12), make([]float64, T)
		s1, s2 := make([]float64, T), make([]float64, T)
		for t := 0; t < T; t++ {
			use[t], dv[t], s1[t], s2[t] = nan, nan, nan, nan
			if ml[j][t] > 0 {
				use[t] = mb[j][t] / ml[j][t] * 100
			}
			if day[t] > 0 {
				dv[t] = ds[t] / day[t] * 100
				s1[t] = bal[j][t] / (day[t] / 20)
			}
			if mb[j][t] > 0 {
				s2[t] = sb[j][t] / mb[j][t] * 100
			}
			a, b := s1[t], s2[t]
			if oldRules {
				if a != a {
					a = 0
				}
			} else {
				if bal[j][t] != bal[j][t] && sOut[mkt[j]][t] && fin(C[j][t]) {
					a = 0
				}
				if mb[j][t] != mb[j][t] && mOut[mkt[j]][t] && fin(C[j][t]) || mb[j][t] == 0 && sb[j][t] == 0 {
					b = 0
				} else if mb[j][t] == 0 && sb[j][t] > 0 {
					b = 1e9 // short sellers and not one buyer on margin: the most extreme ratio there is
				}
			}
			m.V["sbl_dtc"][j][t], m.V["short_margin_ratio"][j][t] = a, b
		}
		m.F["sbl_shown"][j], m.F["smr_shown"][j] = s1, s2
		m.F["margin_use"][j], m.F["margin_chg_20"][j], m.F["daytrade_ratio_20"][j] = use, growth(mb[j], 20), dv
		m.F["sbl_ratio"][j] = perShare(bal[j], j, 100)
		m.F["margin_ratio"][j], m.F["margin_chg_5"][j], m.F["sbl_chg_20"][j] = perShare(mb[j], j, 1e5), growth(mb[j], 5), diffN(m.F["sbl_ratio"][j], 20)
		sd, ss := make([]float64, T), rollSum(lent[j], 20, 12)
		ranked := append([]float64{}, m.F["sbl_ratio"][j]...)
		for t := range sd {
			sd[t] = nan
			m.F["sbl_chg_20"][j][t] = same(m.F["sbl_chg_20"][j][t], 4)
			if day[t] > 0 {
				sd[t] = sb[j][t] * 1000 / (day[t] / 20)
				ss[t] = ss[t] / day[t] * 100
			} else {
				ss[t] = nan
			}
			if mb[j][t] != mb[j][t] && mOut[mkt[j]][t] && fin(C[j][t]) && !fin(sd[t]) {
				sd[t] = 0
			}
			if bal[j][t] != bal[j][t] && sOut[mkt[j]][t] && fin(C[j][t]) {
				for _, x := range []*float64{&ss[t], &m.F["sbl_chg_20"][j][t], &ranked[t]} {
					if !fin(*x) {
						*x = 0
					}
				}
			}
		}
		m.F["short_dtc"][j], m.F["sbl_sell_20"][j], m.F["sbl_ratio_ranked"][j] = sd, ss, ranked
	}
	dt, ml = nil, nil

	holders(m, dir, sh)
	pledge(m, dir)
	sales(m, dir)

	// --- liquidity, age, size
	m.Value, m.Cap, m.Liquid, m.Age = make(Mat, N), make(Mat, N), bools(N, T), make([][]int32, N)
	for j := 0; j < N; j++ {
		c := carryRows(C[j], 5)
		amt, cap := make([]float64, T), make([]float64, T)
		for t := range amt {
			amt[t], cap[t] = c[t]*vol[j][t], nan
			if sh[j][t] > 0 {
				cap[t] = c[t] * sh[j][t]
			}
		}
		full, some := rollSum(amt, 20, 12), rollSum(amt, 20, 10)
		m.Value[j], m.Cap[j], m.Age[j] = make([]float64, T), cap, make([]int32, T)
		n := int32(0)
		for t := range amt {
			m.Value[j][t] = some[t] / 20
			m.Liquid[j][t] = full[t]/20 >= 10e6 && c[t] >= 10
			if oldRules && fin(m.Px[j][t]) || !oldRules && fin(C[j][t]) {
				n++
			}
			m.Age[j][t] = n
		}
	}
	prices(m, vol)
	// --- under disposition in the next session
	m.Block = bools(N, T)
	p := Load(dir, "punish", "code", "end")
	for i, d := range p.Date {
		if r, ok := g.Col[p.Code()[i]]; ok {
			for t := g.From(d); t < g.From(p.Day["end"][i]); t++ {
				m.Block[r][t] = true
			}
		}
	}
	m.Ind = industries(codes, lastOf(uni, "industry"))
	coreWeight(m)
	return m
}

// a close that is at most `keep` sessions old
func carryRows(x []float64, keep int) []float64 { return carry(x, keep) }

// adjusted: today's close and backwards from it. Between two closes of the exchange counts what the exchange itself says;
// where it has no closes yet, the other source's adjusted prices.
func adjusted(c, yc, ya, ex []float64) []float64 {
	T := len(c)
	out := make([]float64, T)
	lvl, started, end := 1.0, false, nan
	last, prev := -1, -1 // sessions of the last exchange close and of the last day with any price
	for t := 0; t < T; t++ {
		out[t] = nan
		if !fin(c[t]) && !fin(ya[t]) {
			continue
		}
		if started {
			r := nan
			switch {
			case fin(c[t]) && last == t-1:
				f := 1.0
				if fin(ex[t]) && ex[t] != 1 {
					f = ex[t]
				} else if fin(ya[t]) && fin(ya[t-1]) && fin(yc[t]) && fin(yc[t-1]) {
					if y := ya[t] / yc[t] / (ya[t-1] / yc[t-1]); math.Abs(y-1) > .005 {
						f = y
					}
				}
				r = c[t] / c[last] * f
			case fin(ya[t]) && fin(ya[prev]): // over a halt: a reduction of capital changes the price without a trade, only this source has it carried over
				r = ya[t] / ya[prev]
			case fin(c[t]) && last >= 0:
				r = c[t] / c[last]
				for s := last + 1; s <= t; s++ {
					if fin(ex[s]) {
						r *= ex[s]
					}
				}
			}
			if fin(r) {
				lvl *= r
			}
		}
		started = true
		out[t], end = lvl, lvl
		if fin(c[t]) {
			last = t
		}
		prev = t
	}
	px := nan
	for t := T - 1; t >= 0 && !fin(px); t-- {
		px = c[t]
	}
	for t := T - 1; t >= 0 && !fin(px); t-- {
		px = yc[t]
	}
	for t := range out {
		out[t] = out[t] / end * px
		if !oldRules && !fin(c[t]) { // no trade, no price
			out[t] = nan
		}
	}
	return out
}

// prices: distance from the one-year high, from what the average buyer paid, and how much it moves.
func prices(m *Market, vol Mat) {
	N, T := len(m.Px), len(m.G.Cal)
	for _, k := range []string{"x_high", "x_cost", "vol_60", "ret_20"} {
		m.V[k] = make(Mat, N)
	}
	for j, p := range m.Px {
		hi, known := rollMax(carry(p, 5), 250, 120), p
		if !oldRules { // twenty sessions ago the stock may have been suspended: its last price then
			known = carry(p, 5)
		}
		r, a, b := make([]float64, T), make([]float64, T), make([]float64, T)
		for t := range p {
			r[t] = same(p[t]/back(p, t, 1)-1, 10)
			if v := p[t] * vol[j][t]; fin(v) {
				a[t] = v
			}
			if fin(vol[j][t]) {
				b[t] = vol[j][t]
			}
		}
		pv, vv, sd := rollSum(a, 250, 120), rollSum(b, 250, 120), rollStd(r, 60, 40)
		h, c, w, q := make([]float64, T), make([]float64, T), make([]float64, T), make([]float64, T)
		for t := range p {
			h[t], w[t], q[t] = same((p[t]/hi[t]-1)*100, 4), same(sd[t]*math.Sqrt(252)*100, 4), same((p[t]/back(known, t, 20)-1)*100, 4)
			c[t] = nan
			if vv[t] > 0 {
				c[t] = same((p[t]/(pv[t]/vv[t])-1)*100, 4)
			}
		}
		m.V["x_high"][j], m.V["x_cost"][j], m.V["vol_60"][j], m.V["ret_20"][j] = h, c, w, q
	}
}

// holders: the weekly table of the depository. A Friday's table is out on Saturday and counts from Monday, for three weeks at most.
func holders(m *Market, dir string, sh Mat) {
	g, T := m.G, len(m.G.Cal)
	cols := []string{"le10_pct", "m100_400_pct", "big400_pct", "big1000_pct", "holders"}
	t := Load(dir, "tdcc", append([]string{"code"}, cols...)...)
	set := map[int32]bool{}
	for _, d := range t.Date {
		set[d] = true
	}
	var days []int32
	for d := range set {
		days = append(days, d)
	}
	sort.Slice(days, func(a, b int) bool { return days[a] < days[b] })
	at := map[int32]int{}
	for i, d := range days {
		at[d] = i
	}
	tab := map[string]Mat{}
	for _, c := range cols {
		x := make(Mat, len(g.Codes))
		for j := range x {
			x[j] = make([]float64, len(days))
			for i := range x[j] {
				x[j][i] = nan
			}
		}
		for i, d := range t.Date {
			if r, ok := g.Col[t.Code()[i]]; ok {
				x[r][at[d]] = t.Num[c][i]
			}
		}
		tab[c] = x
	}
	src := make([]int, T) // which table a session uses
	for s := range src {
		src[s] = -1
	}
	for i, d := range days {
		for s := g.From(d + 3); s < T && s <= g.From(d+3)+15; s++ {
			src[s] = i
		}
	}
	on := func(d int32) int { // the last session up to a day
		s := g.From(d + 1)
		return max(0, s-1)
	}
	lay := func(name string, x func(j, i int) float64) Mat {
		out := g.New()
		for j := range out {
			for s, i := range src {
				if i >= 0 {
					out[j][s] = x(j, i)
				}
			}
		}
		return out
	}
	for _, c := range []string{"le10_pct", "m100_400_pct", "big400_pct"} {
		x := tab[c]
		m.F[c] = lay(c, func(j, i int) float64 { return x[j][i] })
	}
	old := func(i, weeks int) int { // the table that many weeks earlier, up to five weeks older
		want := days[i] - int32(7*weeks-3)
		k := sort.Search(len(days), func(q int) bool { return days[q] > want }) - 1
		if k < 0 || want-days[k] > 35 {
			return -1
		}
		return k
	}
	change := func(c string, weeks int, pct bool) Mat {
		x := tab[c]
		was := make([]int, len(days))
		for i := range was {
			was[i] = old(i, weeks)
		}
		return lay(c, func(j, i int) float64 {
			k := was[i]
			if k < 0 {
				return nan
			}
			n, n0 := sh[j][on(days[i])], sh[j][on(days[k])]
			if !(math.Abs(n/n0-1) <= .03+1e-9) { // new, fewer or split shares move people into another class without a trade
				return nan
			}
			if pct {
				return same((x[j][i]/x[j][k]-1)*100, 7)
			}
			return same(x[j][i]-x[j][k], 7)
		})
	}
	m.V["small_chg_13w"], m.V["mid_chg_13w"], m.V["holders_chg_13w"] = change("le10_pct", 13, false), change("m100_400_pct", 13, false), change("holders", 13, true)
	m.F["big1000_chg_13w"], m.F["big400_chg_4w"] = change("big1000_pct", 13, false), change("big400_pct", 4, false)
}

func pledge(m *Market, dir string) {
	t := Load(dir, "insider", "code", "insider_shares", "insider_pledge")
	d := make([]int32, t.N)
	for i, x := range t.Date {
		y, mo, q := ymd(x)
		d[i] = -1
		if q == 1 {
			mo++
			if mo > 12 {
				y, mo = y+1, 1
			}
			d[i] = dayOf(y, mo, 21)
		}
	}
	a, b := m.G.WideOn(t, d, t.Num["insider_pledge"], 70), m.G.WideOn(t, d, t.Num["insider_shares"], 70)
	for j := range a {
		for s := range a[j] {
			if b[j][s] > 0 {
				a[j][s] = a[j][s] / b[j][s] * 100
			} else {
				a[j][s] = nan
			}
		}
	}
	m.F["insider_pledge_ratio"] = a
}

// sales: months are calendar months. A company that skipped a report has no three-month figure for it.
func sales(m *Market, dir string) {
	t := Load(dir, "revenue", "code", "rev", "rev_ly", "ym")
	type mon struct {
		rev, ly float64
		pub     int32
	}
	by := map[int32]map[int]mon{}
	for i, c := range t.Code() {
		if _, ok := m.G.Col[c]; !ok {
			continue
		}
		if by[c] == nil {
			by[c] = map[int]mon{}
		}
		ym := int(t.Num["ym"][i])
		by[c][ym/100*12+ym%100-1] = mon{t.Num["rev"][i], t.Num["rev_ly"][i], t.Date[i]}
	}
	x := &Table{Num: map[string][]float64{}, Str: map[string][]int32{}}
	keys := []string{"rev_yoy_3m", "rev_accel", "rev_trend", "rev_yoy"}
	clip := func(v float64) float64 {
		if v != v {
			return v
		}
		return math.Max(-100, math.Min(500, v))
	}
	for c, h := range by {
		sum3 := func(k int) (float64, float64) {
			a, b := 0.0, 0.0
			for i := 0; i < 3; i++ {
				q, ok := h[k-i]
				if !ok {
					return nan, nan
				}
				a, b = a+q.rev, b+q.ly
			}
			return a, b
		}
		yoy := func(k int) float64 {
			a, b := sum3(k)
			if !(b > 0) {
				return nan
			}
			return clip((a/b - 1) * 100)
		}
		for k, q := range h {
			s, n := 0.0, 0
			for i := 0; i < 12; i++ {
				if z, ok := h[k-i]; ok && fin(z.rev) {
					s += z.rev
					n++
				}
			}
			a, _ := sum3(k)
			trend := nan
			if n >= 10 && s > 0 {
				trend = clip((a/3/(s/float64(n)) - 1) * 100)
			}
			x.Date, x.Str["code"], x.N = append(x.Date, q.pub), append(x.Str["code"], c), x.N+1
			month := nan
			if q.ly > 0 {
				month = clip((q.rev/q.ly - 1) * 100)
			}
			for i, v := range []float64{yoy(k), yoy(k) - yoy(k-3), trend, month} {
				x.Num[keys[i]] = append(x.Num[keys[i]], same(v, 7))
			}
		}
	}
	for _, k := range keys {
		m.V[k] = m.G.Wide(x, k, 45)
	}
}

func industries(codes []int32, name map[int32]int32) []int {
	out, n := make([]int, len(codes)), 0
	for j, c := range codes {
		out[j] = -1
		if w, ok := name[c]; ok && w >= 0 && words.name[w] != "" {
			out[j] = int(w)
			n++
		}
	}
	if float64(n) <= .4*float64(len(codes)) {
		for j := range out {
			out[j] = -1
		}
	}
	return out
}

// coreWeight: TSMC's share of the 50 largest companies, the others counted with the 80% that is free to trade.
func coreWeight(m *Market) {
	T := len(m.G.Cal)
	m.CoreW = make([]float64, T)
	caps := make([]float64, 0, len(m.Px))
	for t := range m.CoreW {
		caps = caps[:0]
		for j := range m.Px {
			if fin(m.Px[j][t]) && fin(m.Cap[j][t]) {
				caps = append(caps, m.Cap[j][t])
			}
		}
		sort.Sort(sort.Reverse(sort.Float64Slice(caps)))
		s := 0.0
		for i := 0; i < 50 && i < len(caps); i++ {
			s += caps[i]
		}
		c := nan
		if fin(m.Px[m.Core][t]) {
			c = m.Cap[m.Core][t]
		}
		m.CoreW[t] = c / (c + (s-c)*.8)
	}
	m.CoreW = carry(m.CoreW, -1)
	for t := T - 2; t >= 0; t-- {
		if !fin(m.CoreW[t]) {
			m.CoreW[t] = m.CoreW[t+1]
		}
	}
}
