// 個股最佳化: every stock against its own history. Weekly rows; a slope may only use outcomes that were complete by then.
package main

import (
	"math"
	"path/filepath"
	"sort"
	"strings"
)

const (
	ahead    = 20
	best8    = 8
	firstY   = 2019
	minWeeks = 104
	record   = 52
	said     = 8
)

var ownVars = strings.Fields(`foreign_net_20 trust_net_20 foreign_net_60 trust_net_60 dealer_net_20 foreign_streak trust_streak foreign_ratio foreign_ratio_chg_60 margin_ratio margin_chg_20
 margin_chg_5 margin_use short_margin_ratio sbl_ratio sbl_chg_20 sbl_sell_20 sbl_dtc short_dtc daytrade_ratio_20 le10_pct m100_400_pct big400_pct small_chg_13w mid_chg_13w big1000_chg_13w holders_chg_13w
 big400_chg_4w big_flow_20 big_flow_60 foreign_flow_20 trust_flow_20 foreign_share_20 short_vol_ratio_20 short_interest_pct short_interest_chg short_interest_dtc ftd_pct_20 insider_net_buy_90 insider_buyers_90
 inst_own_pct f13_breadth_chg f13_act_chg f13_top_chg f13_w_chg f13_act_share margin_amt_ratio short_qty_chg_20 north_pct lhb_inst_60 holders_chg_q insider_net_chg rev_yoy_3m rev_yoy rev_accel
 x_cost ret_20 vol_60 turnover_20`)

type series struct {
	own bool
	key string
	x   Mat // week x stock, 0 to 1
}

func streakOf(x []float64) []float64 {
	out := make([]float64, len(x))
	for t, v := range x {
		s := 0.0
		if v > 0 {
			s = 1
		} else if v < 0 {
			s = -1
		}
		out[t] = s
		if t > 0 && s != 0 && out[t-1]*s > 0 {
			out[t] = out[t-1] + s
		}
	}
	return out
}

// technical: what anybody can read from the chart, on the weekly rows only (week x stock)
func (m *Market) technical(weeks []int) map[string]Mat {
	N, T := len(m.Px), len(m.G.Cal)
	out := map[string]Mat{}
	set := func(k string, j int, x []float64) {
		if out[k] == nil {
			out[k] = make(Mat, len(weeks))
			for i := range weeks {
				out[k][i] = make([]float64, N)
			}
		}
		for i, t := range weeks {
			out[k][i][j] = x[t]
		}
	}
	avg := func(p []float64, n, least int) []float64 {
		a := make([]float64, T)
		s, k := rollSum(p, n, least), make([]float64, T)
		for t := range p {
			if fin(p[t]) {
				k[t] = 1
			}
		}
		k = rollSum(k, n, 1)
		for t := range a {
			a[t] = s[t] / k[t]
		}
		return a
	}
	for j := range m.Px {
		p := carry(m.Px[j], 5)
		r, up, dn := make([]float64, T), make([]float64, T), make([]float64, T)
		for t := range p {
			r[t] = p[t]/back(p, t, 1) - 1
			up[t], dn[t] = math.Max(r[t], 0), math.Max(-r[t], 0)
			if r[t] != r[t] {
				up[t], dn[t] = nan, nan
			}
		}
		for _, n := range []struct {
			k string
			n int
		}{{"t_ret5", 5}, {"t_ret60", 60}, {"t_ret120", 120}, {"t_ret250", 250}} {
			x := make([]float64, T)
			for t := range p {
				x[t] = p[t]/back(p, t, n.n) - 1
			}
			set(n.k, j, x)
		}
		x := make([]float64, T)
		for t := range p {
			x[t] = back(p, t, 20)/back(p, t, 250) - 1
		}
		set("t_ret250x20", j, x)
		ma := map[int][]float64{}
		var b50 []float64
		for _, n := range []int{10, 22, 50, 120, 240} {
			ma[n] = avg(p, n, int(float64(n)*.8))
		}
		for _, n := range []struct {
			k string
			n int
		}{{"t_bias22", 22}, {"t_bias50", 50}, {"t_bias120", 120}, {"t_bias240", 240}} {
			x := make([]float64, T)
			for t := range p {
				x[t] = p[t]/ma[n.n][t] - 1
			}
			set(n.k, j, x)
			if n.n == 50 {
				b50 = x
			}
		}
		al, rs, hi, low, vo := make([]float64, T), make([]float64, T), make([]float64, T), make([]float64, T), make([]float64, T)
		u, d := avg(up, 14, 14), avg(dn, 14, 14)
		mx := rollMax(p, 250, 120)
		neg := make([]float64, T)
		for t := range p {
			neg[t] = -p[t]
		}
		mn := rollMax(neg, 250, 120)
		val := m.Value[j]
		vm := avg(shift(val, 20), 100, 60)
		for t := range p {
			al[t] = nan
			if fin(ma[50][t]) {
				al[t] = 0
				if ma[10][t] > ma[22][t] {
					al[t]++
				}
				if ma[22][t] > ma[50][t] {
					al[t]++
				}
				al[t] += .001 * math.Max(-1, math.Min(1, b50[t]))
			}
			rs[t] = u[t] / (u[t] + d[t])
			hi[t], low[t], vo[t] = p[t]/mx[t]-1, p[t]/-mn[t]-1, val[t]/vm[t]-1
		}
		set("t_align", j, al)
		set("t_rsi", j, rs)
		set("t_high", j, hi)
		set("t_low", j, low)
		set("t_vol", j, vo)
	}
	return out
}

type owner struct {
	m       *Market
	W, N    int
	w       []int // session of every weekly row
	year    []int
	ok, buy [][]bool // week x stock
	lev     []series
	y20     Mat
	y60     Mat
	size    Mat
	rule    Mat
}

func (o *owner) grid() Mat {
	a := make(Mat, o.W)
	for i := range a {
		a[i] = make([]float64, o.N)
		for j := range a[i] {
			a[i][j] = nan
		}
	}
	return a
}

func (o *owner) ranks(x Mat) Mat {
	out := o.grid()
	var idx []int
	for i := range x {
		idx = rankDay(x[i], func(j int) bool { return o.ok[i][j] }, out[i], idx)
	}
	return out
}

func (o *owner) known(row, h int) int {
	n := 0
	for n < o.W && o.w[n]+1+h < o.w[row] {
		n++
	}
	return n
}

type slope struct {
	b, se2, n float64
}

func slopeOf(x, y []float64) slope { // x and y without gaps
	n := float64(len(x))
	if n == 0 {
		return slope{nan, nan, 0}
	}
	mx, sxx := mean(x)
	my, syy := mean(y)
	sxy := 0.0
	for i := range x {
		sxy += (x[i] - mx) * (y[i] - my)
	}
	if !(sxx > n*.005) {
		return slope{nan, nan, n}
	}
	b := sxy / sxx
	return slope{b, math.Max(syy-b*sxy, 1e-12) / math.Max(n-2, 1) * (ahead / 5) / sxx, n}
}

type fitted struct {
	s              *series
	b, t, use, pee []float64
	rank           []float64
	own            float64
}

func median(x []float64) float64 {
	y := append([]float64{}, x...)
	sort.Float64s(y)
	if len(y) == 0 {
		return nan
	}
	return (y[len(y)/2] + y[(len(y)-1)/2]) / 2
}

func (o *owner) fit(row int, alone bool) []fitted {
	n0 := o.known(row, ahead)
	third := make([]int, o.N)
	for j := range third {
		s, k := 0.0, 0
		for i := max(0, n0-52); i < n0; i++ {
			if o.ok[i][j] && fin(o.size[i][j]) {
				s += o.size[i][j]
				k++
			}
		}
		a := .5
		if k > 0 {
			a = s / float64(k)
		}
		if a >= 1.0/3 {
			third[j]++
		}
		if a >= 2.0/3 {
			third[j]++
		}
	}
	groups := map[int][]int{}
	for j, g := range o.m.Ind {
		if g >= 0 {
			groups[g] = append(groups[g], j)
		}
		groups[-1-third[j]] = append(groups[-1-third[j]], j)
	}
	var out []fitted
	for q := range o.lev {
		x := o.lev[q].x
		f := fitted{s: &o.lev[q]}
		b, e := make([]float64, o.N), make([]float64, o.N)
		var errs []float64
		good := 0
		for j := 0; j < o.N; j++ {
			var a, c []float64
			for i := 0; i < n0; i++ {
				if v, y := x[i][j], o.y20[i][j]; o.ok[i][j] && fin(v) && fin(y) {
					a, c = append(a, v), append(c, math.Max(-.6, math.Min(.6, y)))
				}
			}
			s := slopeOf(a, c)
			b[j], e[j] = nan, nan
			if s.n >= minWeeks && fin(s.b) {
				b[j], e[j] = s.b, s.se2
				errs = append(errs, s.se2)
				good++
			}
		}
		if good < 50 {
			continue
		}
		md := median(errs)
		wt := make([]float64, o.N)
		sw, g := 0.0, 0.0
		for j := range b {
			if fin(b[j]) {
				wt[j] = 1 / (e[j] + md)
				sw += wt[j]
				g += wt[j] * b[j]
			}
		}
		g /= sw
		a1, a2 := 0.0, 0.0
		for j := range b {
			if fin(b[j]) {
				a1 += wt[j] * (b[j] - g) * (b[j] - g)
				a2 += wt[j] * e[j]
			}
		}
		tau := math.Max((a1-a2)/sw, 0)
		f.b, f.t, f.use, f.pee, f.rank = b, make([]float64, o.N), make([]float64, o.N), make([]float64, o.N), make([]float64, o.N)
		for j := range f.pee {
			f.pee[j] = g
		}
		for _, mem := range groups {
			s1, s2, s3, k := 0.0, 0.0, 0.0, 0
			for _, j := range mem {
				if fin(b[j]) {
					s1 += wt[j] * b[j]
					s2 += wt[j]
					s3 += 1 / math.Max(e[j], 1e-12)
					k++
				}
			}
			if k >= 8 && tau > 0 {
				for _, j := range mem {
					f.pee[j] += (s1/s2 - g) * tau / (tau + 4/s3)
				}
			}
		}
		for j := range b {
			f.t[j] = b[j] / math.Sqrt(e[j])
			w := 0.0
			if fin(b[j]) {
				w = tau / (tau + e[j])
				f.own += w / float64(good)
				f.use[j] = w*b[j] + (1-w)*f.pee[j]
			} else {
				f.use[j] = f.pee[j]
			}
			f.rank[j] = math.Abs(f.use[j])
			if alone {
				f.use[j], f.rank[j] = 0, 0
				if fin(b[j]) {
					f.use[j], f.rank[j] = b[j], math.Abs(f.t[j])
				}
			}
		}
		out = append(out, f)
	}
	return out
}

func strongest(r []fitted, j int, by func(f *fitted) float64) []int {
	ix := make([]int, len(r))
	for i := range ix {
		ix[i] = i
	}
	sort.SliceStable(ix, func(a, b int) bool { return by(&r[ix[a]]) > by(&r[ix[b]]) })
	return ix
}

func (m *Market) optimise(rep *Report, dist string) {
	var page interface{}
	if !readJSON(filepath.Join(dist, "own.js"), &page) {
		return
	}
	alone := m.Name == "us"
	T, N := len(m.G.Cal), len(m.Px)
	o := &owner{m: m, N: N}
	for t := 0; t < T; t++ {
		if t == T-1 || (m.G.Cal[t]+3)/7 != (m.G.Cal[t+1]+3)/7 { // last session of a calendar week (Monday to Sunday)
			o.w = append(o.w, t)
			y, _, _ := ymd(m.G.Cal[t])
			o.year = append(o.year, y)
		}
	}
	o.W = len(o.w)
	o.ok, o.buy = bools(o.W, N), bools(o.W, N)
	okays := 0
	for i, t := range o.w {
		for j := 0; j < N; j++ {
			o.ok[i][j], o.buy[i][j] = m.Ok[j][t], m.Buy[j][t]
			if m.Ok[j][t] {
				okays++
			}
		}
	}
	// what followed: bought at the next close, against the average stock
	ce := make([]float64, T)
	c := 1.0
	for t, e := range m.Ew {
		c *= 1 + e
		ce[t] = c
	}
	after := func(h int) Mat {
		y := o.grid()
		for j := range m.Px {
			lastPx := carry(m.Px[j], -1)
			for i, t := range o.w {
				if t+1+h < T && fin(m.Px[j][t]) {
					if r := lastPx[t+1+h]/lastPx[t+1] - 1; fin(r) {
						y[i][j] = r - (ce[t+1+h]/ce[t+1] - 1)
					}
				}
			}
		}
		return y
	}
	o.y20, o.y60 = after(20), after(60)
	weekly := func(a Mat) Mat {
		x := o.grid()
		for i, t := range o.w {
			for j := range a {
				x[i][j] = a[j][t]
			}
		}
		return x
	}
	if m.Cap != nil && m.Name != "cn" {
		o.size = o.ranks(weekly(m.Cap))
	} else {
		o.size = o.ranks(weekly(m.Value))
	}
	o.rule = weekly(m.Rank[rules[m.Name].Versions[0].Key])
	add := func(k string, x Mat) {
		n := 0
		for i := range x {
			for j := range x[i] {
				if !fin(x[i][j]) && !(math.IsInf(x[i][j], 0)) {
					x[i][j] = nan
				}
				x[i][j] = float64(float32(x[i][j]))
				if fin(x[i][j]) && o.ok[i][j] {
					n++
				}
			}
		}
		if float64(n) < .05*float64(okays) {
			return
		}
		lv := o.grid()
		col := make([]float64, 0, 156)
		for j := 0; j < N; j++ {
			for i := 52; i < o.W; i++ {
				if !fin(x[i][j]) {
					continue
				}
				col = col[:0]
				below, equal := 0.0, 0.0
				for q := max(0, i-155); q <= i; q++ {
					if v := x[q][j]; fin(v) {
						col = append(col, v)
						if v < x[i][j] {
							below++
						} else if v == x[i][j] {
							equal++
						}
					}
				}
				if len(col) >= 52 {
					lv[i][j] = (below + equal/2) / float64(len(col))
				}
			}
		}
		o.lev = append(o.lev, series{true, k, lv}, series{false, k, o.ranks(x)})
	}
	for _, k := range ownVars {
		if m.Name == "tw" && k == "margin_chg_5" || m.Name == "cn" && k == "x_cost" { // not among the variables of this market
			continue
		}
		if a, ok := m.F[k]; ok {
			add(k, weekly(a))
		} else if a, ok := m.V[k]; ok {
			add(k, weekly(a))
		}
	}
	tec := m.technical(o.w)
	for _, k := range strings.Fields("t_ret5 t_ret60 t_ret120 t_ret250 t_ret250x20 t_bias22 t_bias50 t_bias120 t_bias240 t_align t_rsi t_high t_low t_vol") {
		add(k, tec[k])
	}
	// every year from the slopes that were known on its first row
	sc := o.grid()
	var last []fitted
	for y := firstY; y <= o.year[o.W-1]; y++ {
		row := -1
		for i := range o.w {
			if o.year[i] == y {
				row = i
				break
			}
		}
		if row < 0 || o.known(row, ahead) < minWeeks {
			continue
		}
		r := o.fit(row, alone)
		if r == nil {
			continue
		}
		last = r
		for j := 0; j < N; j++ {
			top := strongest(r, j, func(f *fitted) float64 { return f.rank[j] })[:min(best8, len(r))]
			for i := row; i < o.W && o.year[i] == y; i++ {
				s, n := 0.0, 0
				for _, q := range top {
					if v := r[q].s.x[i][j]; fin(v) {
						s += (v - .5) * r[q].use[j]
						n++
					}
				}
				if n >= best8/2 {
					sc[i][j] = float64(float32(s / float64(n)))
				}
			}
		}
	}
	if last == nil {
		rep.add("own: page without results", "", false, nil, nil)
		return
	}
	sc = o.ranks(sc)
	// record of a stock's own scores up to a day, and of the advice given
	passed := func(row int) (has, good []bool) {
		n := o.known(row, ahead)
		has, good = make([]bool, N), make([]bool, N)
		for j := range has {
			var a, c []float64
			for i := 0; i < n; i++ {
				if v, y := sc[i][j], o.y20[i][j]; o.buy[i][j] && fin(v) && fin(y) {
					a, c = append(a, v), append(c, math.Max(-1, math.Min(3, y)))
				}
			}
			if s := slopeOf(a, c); s.n >= record && fin(s.b) {
				has[j] = true
				good[j] = s.b/math.Sqrt(s.se2) > 1
			}
		}
		return
	}
	up := func(i, j int) bool { return sc[i][j] >= .7 && o.rule[i][j] >= .7 }
	dn := func(i, j int) bool { return sc[i][j] < .5 && o.rule[i][j] < .4 }
	honest := func(i, j int, sig func(i, j int) bool, sign float64) bool {
		n, s := 0, 0.0
		for q := 0; q < o.known(i, ahead); q++ {
			if y := o.y20[q][j]; sig(q, j) && o.buy[q][j] && fin(y) {
				n++
				s += math.Max(-1, math.Min(3, y))
			}
		}
		return !(n >= said && s*sign <= 0)
	}
	i := o.W - 1
	row := 0
	for o.year[row] != o.year[i] {
		row++
	}
	has, good := passed(row)
	names := list(obj(page, "vars"))
	_ = names
	rows, _ := obj(page, "rows").(O)
	keys := map[string]bool{}
	for _, f := range last {
		keys[f.s.key] = true
	}
	var order []string
	for k := range keys {
		order = append(order, k)
	}
	sort.Strings(order)
	rep.add("own: number of variables", "", len(names) == len(order), len(names), len(order))
	for j := 0; j < N; j++ {
		cd := code(m, j)
		l := list(rows[cd])
		want := o.ok[i][j] && fin(sc[i][j])
		rep.add("own: stocks", cd, want == (l != nil), l != nil, want)
		if !want || l == nil {
			continue
		}
		st := "hold"
		switch {
		case !has[j]:
			st = "none"
		case !good[j]:
			st = "fail"
		case dn(i, j):
			st = "doubt"
			if honest(i, j, dn, -1) {
				st = "sell"
			}
		case up(i, j) && o.buy[i][j] && !(m.Block != nil && m.Block[j][T-1]):
			st = "doubt"
			if honest(i, j, up, 1) {
				st = "buy"
			}
		}
		rep.add("own: advice", cd, text(l[0]) == st, l[0], st)
		pt := func(x interface{}, v float64) bool {
			p := num(x)
			if fin(p) {
				return point(&p, v)
			}
			return !fin(v)
		}
		rep.add("own: score", cd, pt(l[1], sc[i][j]), l[1], sc[i][j])
		rep.add("own: total of the market", cd, pt(l[2], o.rule[i][j]), l[2], o.rule[i][j])
		rec := list(l[3])
		for q, sig := range []func(i, j int) bool{up, dn} {
			n, s := 0, 0.0
			for w := 0; w < o.W; w++ {
				if y := o.y20[w][j]; sig(w, j) && o.buy[w][j] && fin(y) {
					n++
					s += math.Max(-1, math.Min(3, y))
				}
			}
			v := nan
			if n > 0 {
				v = s / float64(n)
			}
			rep.add("own: record", cd, int(num(rec[2*q])) == n && near4(rec[2*q+1], v, 4), rec, v)
		}
		top := strongest(last, j, func(f *fitted) float64 { return f.rank[j] })
		for q, u := range list(l[4]) {
			f, x := &last[top[q]], list(u)
			ok := order[int(num(x[0]))] == f.s.key && (num(x[1]) == 1) == f.s.own && near4(x[2], f.use[j]*50, 2) && pt(x[3], f.s.x[i][j])
			rep.add("own: variables in use", cd, ok, u, f.s.key)
		}
		tt := strongest(last, j, func(f *fitted) float64 {
			if fin(f.t[j]) {
				return math.Abs(f.t[j])
			}
			return 0
		})
		k := 0
		used := map[string]bool{}
		for _, q := range tt {
			f := &last[q]
			if used[f.s.key] || !fin(f.b[j]) {
				continue
			}
			used[f.s.key] = true
			if g := list(l[5]); k < len(g) {
				x := list(g[k])
				ok := order[int(num(x[0]))] == f.s.key && (num(x[1]) == 1) == f.s.own && near4(x[2], f.b[j]*50, 2) && pt(x[3], f.s.x[i][j]) && near4(x[4], f.pee[j]*50, 2)
				rep.add("own: best of its own past", cd, ok, g[k], []interface{}{f.s.key, f.s.own, f.b[j] * 50, f.s.x[i][j], f.pee[j] * 50})
			}
			if k++; k == 3 {
				break
			}
		}
	}
}
