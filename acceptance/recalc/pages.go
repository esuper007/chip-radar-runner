// What the page shows beyond the table of stocks: charts, lists, the model portfolio's book, results.
package main

import (
	"fmt"
	"math"
	"path/filepath"
	"sort"
	"strings"
)

type O = map[string]interface{}

func obj(x interface{}, path ...string) interface{} {
	for _, k := range path {
		m, ok := x.(O)
		if !ok {
			return nil
		}
		x = m[k]
	}
	return x
}
func num(x interface{}) float64 {
	if v, ok := x.(float64); ok {
		return v
	}
	return nan
}
func text(x interface{}) string { s, _ := x.(string); return s }
func list(x interface{}) []interface{} {
	l, _ := x.([]interface{})
	return l
}
func code(m *Market, j int) string { return words.name[m.G.Codes[j]] }

var loose float64 // the portfolio of the three markets is computed from values that were rounded to five decimals

func near4(page interface{}, mine float64, nd int) bool {
	p := num(page)
	if !fin(p) || !fin(mine) {
		return fin(p) == fin(mine)
	}
	return math.Abs(p-mine) <= .5*math.Pow(10, -float64(nd))*1.0001+(3e-6+loose)*math.Abs(mine)+1e-9
}

// ---------------------------------------------------------------- charts
type chart struct {
	key   string
	scale float64
}

var charts = map[string][]chart{
	"tw": {{"le10_pct", 1}, {"m100_400_pct", 1}, {"foreign_net_60", .01}, {"trust_net_60", .01}, {"foreign_ratio", 1}, {"sbl_shown", 1}, {"smr_shown", 1}, {"rev_yoy_3m", 1}, {"big400_pct", 1}},
	"us": {{"f13_act_share", 1}, {"inst_own_pct", 1}, {"short_interest_pct", 1}},
	"cn": {{"holders_chg_q", 1}, {"margin_amt_ratio", 1}, {"margin_chg_20", 1}, {"short_qty_chg_20", 1}, {"north_pct", 1}},
	"hk": {{"south_pct", 1}, {"short_sell_ratio_20", 1}, {"short_pos_value_ratio", 1}},
	"jp": {{"short_pos_pct", 1}, {"margin_ratio_jp", 1}, {"margin_buy_vol", 1}},
}
var shownAs = map[string]string{"sbl_shown": "sbl_dtc", "smr_shown": "short_margin_ratio"}

func compareCharts(rep *Report, m *Market, R *RuleDef, sc Screen, dist string) {
	T := len(m.G.Cal)
	lo := T - 130
	got := map[string]bool{}
	for k := 0; k < 8; k++ {
		var x interface{}
		if !readJSON(filepath.Join(dist, fmt.Sprintf("series_%d.js", k)), &x) {
			rep.add("chart: files", fmt.Sprint(k), false, nil, nil)
			continue
		}
		ds := list(obj(x, "dates"))
		ok := len(ds) == 130
		for i, d := range ds {
			ok = ok && i+lo < T && text(d) == iso(m.G.Cal[lo+i])
		}
		rep.add("chart: days", fmt.Sprint(k), ok, len(ds), 130)
		var wk []int
		for t := T - 1; t >= lo; t -= 5 {
			wk = append([]int{t}, wk...)
		}
		data, _ := obj(x, "data").(O)
		for c, d := range data {
			got[c] = true
			sum := 0
			for _, r := range c {
				sum += int(r)
			}
			rep.add("chart: file of the stock", c, sum%8 == k, k, sum%8)
			j, in := m.G.Col[words.Find(c)]
			if !in {
				continue
			}
			for i, v := range list(obj(d, "px")) {
				if !near4(v, m.Px[j][lo+i], 3) {
					rep.add("chart: price", c+" "+iso(m.G.Cal[lo+i]), false, v, m.Px[j][lo+i])
					break
				}
				if i == 129 {
					rep.add("chart: price", c, true, nil, nil)
				}
			}
			if R != nil {
				for _, v := range R.Versions {
					bad := 0
					for i, p := range list(obj(d, "k", v.Key)) {
						q := num(p)
						var pp *float64
						if fin(q) {
							pp = &q
						}
						if !point(pp, m.Rank[v.Key][j][lo+i]) {
							bad++
						}
					}
					rep.add("chart: total", c+" "+v.Key, bad == 0, bad, 0)
				}
			}
			for _, h := range charts[m.Name] {
				n := h.key
				if s, ok := shownAs[n]; ok {
					n = s
				}
				a, l := m.fact(h.key)[j], list(obj(d, n))
				ok := len(l) == len(wk)
				for i := range l {
					ok = ok && near4(l[i], a[wk[i]]*h.scale, 3)
				}
				rep.add("chart: "+n, c, ok, nil, nil)
			}
		}
	}
	for _, r := range sc.Rows {
		want := r.Ok || r.Liq && m.Name != "us" && m.Name != "cn"
		rep.add("chart: stocks", r.C, want == got[r.C], got[r.C], want)
	}
}

// ---------------------------------------------------------------- results of a portfolio
type Perf map[string]float64

func newey(x []float64, lags int) float64 {
	n := float64(len(x))
	m, q := mean(x)
	if len(x) < 12 || q == 0 {
		return nan
	}
	s := q / n
	for k := 1; k <= lags; k++ {
		c := 0.0
		for i := k; i < len(x); i++ {
			c += (x[i] - m) * (x[i-k] - m)
		}
		s += 2 * (1 - float64(k)/float64(lags+1)) * c / n
	}
	return m / math.Sqrt(math.Max(s, 1e-12)/n)
}

func fall(x []float64) float64 {
	top, w := math.Inf(-1), 0.0
	for _, v := range x {
		top = math.Max(top, v)
		w = math.Min(w, v/top-1)
	}
	return w
}

func (m *Market) perf(nav []float64, lo, hi int) Perf {
	for lo < hi && !fin(nav[lo]) {
		lo++
	}
	if hi-lo < 59 {
		return nil
	}
	n := hi - lo + 1
	v, b, e := make([]float64, n), make([]float64, n), make([]float64, n)
	b[0], e[0] = 1, 1
	rb := make([]float64, n)
	for i := range v {
		v[i] = nav[lo+i] / nav[lo]
		if i > 0 {
			if fin(m.Bench[lo+i]) {
				rb[i] = m.Bench[lo+i]
			}
			b[i], e[i] = b[i-1]*(1+rb[i]), e[i-1]*(1+m.Ew[lo+i])
		}
	}
	yrs := yearsBetween(m.G, lo, hi)
	ppy := float64(hi-lo) / yrs
	ann := func(x []float64) float64 { return math.Pow(x[n-1], 1/yrs) - 1 }
	day := func(x []float64) []float64 {
		r := make([]float64, n-1)
		for i := range r {
			r[i] = x[i+1]/x[i] - 1
		}
		return r
	}
	ends := []int{0}
	for i := 1; i < n; i++ {
		if i == n-1 || iso(m.G.Cal[lo+i])[:7] != iso(m.G.Cal[lo+i+1])[:7] {
			ends = append(ends, i)
		}
	}
	mon := func(x []float64) []float64 {
		r := make([]float64, len(ends)-1)
		for i := range r {
			r[i] = x[ends[i+1]]/x[ends[i]] - 1
		}
		return r
	}
	mv, mb, me := mon(v), mon(b), mon(e)
	xb, xe, wb, we := make([]float64, len(mv)), make([]float64, len(mv)), 0.0, 0.0
	rel := make([]float64, n)
	for i := range rel {
		rel[i] = v[i] / b[i]
	}
	for i := range mv {
		xb[i], xe[i] = mv[i]-mb[i], mv[i]-me[i]
		if xb[i] > 0 {
			wb++
		}
		if xe[i] > 0 {
			we++
		}
	}
	avg, q := mean(day(v))
	sd := math.Sqrt(q / float64(n-1))
	avb, qb := mean(day(b))
	sb := math.Sqrt(qb / float64(n-1))
	ax, qx := mean(xb)
	te := math.Sqrt(qx/float64(len(xb))) * math.Sqrt(12)
	return Perf{"ann": ann(v), "ann_b": ann(b), "ann_ew": ann(e), "vol": sd * math.Sqrt(ppy), "mdd": fall(v), "mdd_b": fall(b), "sharpe": avg / sd * math.Sqrt(ppy), "sharpe_b": avb / sb * math.Sqrt(ppy),
		"te": te, "ir": ax * 12 / te, "rdd": fall(rel), "t_b": newey(xb, 2), "t_ew": newey(xe, 2), "win_b": wb / float64(len(xb)), "win_ew": we / float64(len(xe)), "months": float64(len(mv))}
}

func (m *Market) average(navs [][]float64, lo, hi int) Perf {
	var ps []Perf
	for _, v := range navs {
		if p := m.perf(v, lo, hi); p != nil {
			ps = append(ps, p)
		}
	}
	if len(ps) == 0 {
		return nil
	}
	out := Perf{}
	for k := range ps[0] {
		for _, p := range ps {
			out[k] += p[k] / float64(len(ps))
		}
	}
	if len(ps) > 1 {
		out["ann_lo"], out["ann_hi"], out["rdd_w"] = math.Inf(1), math.Inf(-1), 0
		for _, p := range ps {
			out["ann_lo"], out["ann_hi"], out["rdd_w"] = math.Min(out["ann_lo"], p["ann"]), math.Max(out["ann_hi"], p["ann"]), math.Min(out["rdd_w"], p["rdd"])
		}
	}
	return out
}

func samePerf(rep *Report, name, id string, page interface{}, p Perf) {
	if page == nil || p == nil {
		rep.add(name, id, page == nil && p == nil, page != nil, p != nil)
		return
	}
	for k, v := range p {
		rep.add(name+"."+k, id, near4(obj(page, k), v, 4), obj(page, k), v)
	}
}

func (m *Market) tradeStats(f *Folio, lo int) Perf {
	ce := make([]float64, len(m.Ew))
	c := 1.0
	for t, e := range m.Ew {
		c *= 1 + e
		ce[t] = c
	}
	var r, x []float64
	held := 0.0
	for _, t := range f.Trades {
		if t.Out >= 0 && t.In >= lo {
			r, x = append(r, t.R), append(x, t.R-(ce[t.Out]/ce[t.In]-1))
			held += float64(t.Out - t.In)
		}
	}
	if len(r) < 20 {
		return nil
	}
	n := float64(len(r))
	o := Perf{"n": n, "hold": held / n}
	up, dn := 0.0, 0.0
	for i := range r {
		o["avg"] += r[i] / n
		o["avg_x"] += x[i] / n
		if x[i] > 0 {
			o["beat"] += 1 / n
		}
		if r[i] > 0 {
			o["win"] += 1 / n
			up++
			o["avg_win"] += r[i]
		} else {
			dn++
			o["avg_loss"] += r[i]
		}
	}
	o["avg_win"] /= up
	o["avg_loss"] /= dn
	sort.Float64s(r)
	k := len(r)
	o["med"] = (r[k/2] + r[(k-1)/2]) / 2
	s := 0.0
	for _, v := range r[k-int(math.Max(1, math.RoundToEven(float64(k)/100))):] {
		s += v
	}
	if o["avg"] > 0 {
		o["top1"] = s / (o["avg"] * n)
	}
	return o
}

// ---------------------------------------------------------------- the summary
func compareSummary(rep *Report, m *Market, R *RuleDef, folios map[string]*Folio, dist string) {
	var s interface{}
	readJSON(filepath.Join(dist, "summary.js"), &s)
	T := len(m.G.Cal)
	t := T - 1
	split := m.G.From(dayOf(2021, 1, 1))
	n := 0
	for j := range m.Ok {
		if m.Ok[j][t] {
			n++
		}
	}
	rep.add("count: ranked stocks", "", int(num(obj(s, "n_ok"))) == n, obj(s, "n_ok"), n)
	// the rule's numbers that the page puts into its sentences
	top := 0.0
	if R.Top > 0 {
		top = float64(R.Top)
	}
	for k, v := range map[string]float64{"keep": (1 - keepAt) * 100, "exit": 60, "pass": 50, "cap": capInd * 100, "anchor": float64(R.Anchor), "min_value": R.MinValue, "top": top} {
		x := obj(s, "rule", k)
		rep.add("rule: numbers on the page", k, x == nil && v == 0 || near4(x, v, 2), x, v)
	}
	rep.add("rule: numbers on the page", "since", text(obj(s, "rule", "oos_from")) == "2021-01-01", obj(s, "rule", "oos_from"), nil)
	rep.add("rule: numbers on the page", "theme", near4(obj(s, "rule", "kin", "cap"), capKin*100, 2) && near4(obj(s, "rule", "kin", "corr"), kinCorr, 2), obj(s, "rule", "kin"), nil)
	grow, cost := list(obj(s, "rule", "grow")), list(obj(s, "rule", "cost"))
	rep.add("rule: numbers on the page", "grow", len(grow) == 2 && num(grow[0]) == 2 && num(grow[1]) == 1.5, grow, nil)
	rep.add("rule: numbers on the page", "cost", len(cost) == 2 && near4(cost[0], R.Buy, 5) && near4(cost[1], R.Sell, 5), cost, []float64{R.Buy, R.Sell})
	for _, v := range R.Versions {
		rep.add("rule: numbers on the page", v.Key, near4(obj(s, "v", v.Key, "exit"), (1-v.Exit)*100, 2), obj(s, "v", v.Key, "exit"), v.Exit)
		var g []string
		for _, x := range list(obj(s, "v", v.Key, "gates")) {
			g = append(g, text(x))
		}
		rep.add("rule: gates of the version", v.Key, strings.Join(g, ",") == strings.Join(v.Gates, ","), g, v.Gates)
	}
	for k, g := range R.Gates {
		x := obj(s, "gates", k)
		rep.add("rule: gates on the page", k, near4(obj(x, "floor"), g.Floor*100, 2) && int(num(obj(x, "weight"))) == g.Weight && (obj(x, "need") == true) == g.Need && (obj(x, "free") == true) == g.Free && len(list(obj(x, "inputs"))) == len(g.In), x, g)
	}
	rep.add("summary: day", "", text(obj(s, "asof")) == iso(m.G.Cal[t]), obj(s, "asof"), iso(m.G.Cal[t]))
	if m.Core >= 0 {
		rep.add("core: weight in the fund", "", near4(obj(s, "rule", "core", "w"), m.CoreW[t], 4), obj(s, "rule", "core", "w"), m.CoreW[t])
	}
	lists := map[string]map[int][]int{}
	lefts := map[string]map[int]map[int]string{}
	for _, v := range R.Versions {
		sv := obj(s, "v", v.Key)
		n := 0
		for j := range m.Px {
			if m.Pass[v.Key][j][t] {
				n++
			}
		}
		rep.add("count: stocks that pass", v.Key, int(num(obj(sv, "n_pass"))) == n, obj(sv, "n_pass"), n)
		lists[v.Key], lefts[v.Key] = map[int][]int{}, map[int]map[int]string{}
		for _, n := range sizes {
			left := map[int]string{}
			l := m.choose(v, t, n, n, nil, func(j int) bool { return j != m.Core }, left)
			lists[v.Key][n], lefts[v.Key][n] = l, left
			if len(l) > 0 {
				low := math.Inf(1)
				for _, j := range l {
					low = math.Min(low, m.Tot[v.Key][j][t])
				}
				for j := range m.Px {
					if m.heldBack(R, v, j, t) && m.Tot[v.Key][j][t] >= low {
						left[j] = "block"
					}
				}
			}
			sameList(rep, "list: what a new portfolio buys", fmt.Sprintf("%s %d", v.Key, n), m, obj(sv, "list", fmt.Sprint(n)), l)
		}
		var worst []int
		for j := range m.Px {
			if fin(m.Rank[v.Key][j][t]) {
				worst = append(worst, j)
			}
		}
		r := m.Rank[v.Key]
		sort.SliceStable(worst, func(a, b int) bool { return r[worst[a]][t] < r[worst[b]][t] })
		sameList(rep, "list: to avoid", v.Key, m, obj(sv, "avoid"), worst[:min(20, len(worst))])
	}
	for _, v := range versionsOf(R) {
		for _, f := range []string{"M", "Q"} {
			for _, n := range sizes {
				key := fmt.Sprintf("%s%d", f, n)
				id := v + " " + key
				var fs []*Folio
				for i := range phases(R, f) {
					fs = append(fs, folios[fmt.Sprintf("%s|%s|%d", v, key, i)])
				}
				s0 := 0
				var navs [][]float64
				for _, x := range fs {
					s0 = max(s0, x.Start)
					navs = append(navs, x.Nav)
				}
				p := obj(s, "v", v, "perf", key)
				samePerf(rep, "results: all years", id, obj(p, "full"), m.average(navs, s0, t))
				samePerf(rep, "results: before 2021", id, obj(p, "is"), m.average(navs, s0, split-1))
				samePerf(rep, "results: since 2021", id, obj(p, "oos"), m.average(navs, max(s0, split), t))
				samePerf(rep, "results: page's own day", id, obj(p, "own"), m.average(navs[:1], s0, t))
				c, to := 0.0, 0.0
				for _, x := range fs {
					c, to = c+x.Cost/float64(len(fs)), to+x.Turnover/float64(len(fs))
				}
				rep.add("results: cost", id, near4(obj(p, "cost"), c, 4), obj(p, "cost"), c)
				rep.add("results: turnover", id, near4(obj(p, "turnover"), to, 2), obj(p, "turnover"), to)
				for _, y := range list(obj(p, "years")) {
					yr := int(num(obj(y, "y")))
					a, b := m.G.From(dayOf(yr, 1, 1)), m.G.From(dayOf(yr+1, 1, 1))-1
					a = max(a-1, s0)
					w, e, bn := 0.0, 1.0, 1.0
					for _, x := range navs {
						w += (x[b]/x[a] - 1) / float64(len(navs))
					}
					for q := a + 1; q <= b; q++ {
						e *= 1 + m.Ew[q]
						if fin(m.Bench[q]) {
							bn *= 1 + m.Bench[q]
						}
					}
					i2 := fmt.Sprintf("%s %d", id, yr)
					rep.add("results: year by year", i2, near4(obj(y, "p"), w, 4) && near4(obj(y, "e"), e-1, 4) && near4(obj(y, "b"), bn-1, 4), obj(y, "p"), w)
				}
				if _, pair := R.Pairs[v]; !pair {
					tr := Perf{}
					k := map[string]float64{}
					var all []Perf
					for _, x := range fs {
						if q := m.tradeStats(x, s0); q != nil {
							all = append(all, q)
							for a := range q {
								k[a]++
							}
						}
					}
					for _, q := range all {
						for a, b := range q {
							tr[a] += b / k[a]
						}
					}
					samePerf(rep, "results: single trades", id, obj(p, "trades"), tr)
				}
			}
		}
	}
	// the model portfolio of every version
	for _, v := range R.Versions {
		for _, f := range []string{"M", "Q"} {
			for _, n := range sizes {
				key := fmt.Sprintf("%s%d", f, n)
				m.compareBook(rep, R, v, f, n, folios[fmt.Sprintf("%s|%s|0", v.Key, key)], obj(s, "v", v.Key, "book", key))
			}
		}
	}
}

func versionsOf(R *RuleDef) []string {
	var out []string
	for _, v := range R.Versions {
		out = append(out, v.Key)
	}
	for k := range R.Pairs {
		out = append(out, k)
	}
	return out
}

// good enough to be bought, but under disposition
func (m *Market) heldBack(R *RuleDef, v Version, j, t int) bool {
	return m.Block != nil && m.Block[j][t] && m.Buy[j][t] && fin(m.Tot[v.Key][j][t]) && m.gatesOpen(R, v, j, t)
}

func sameList(rep *Report, name, id string, m *Market, page interface{}, mine []int) {
	l := list(page)
	ok := len(l) == len(mine)
	var c []string
	for i, j := range mine {
		c = append(c, code(m, j))
		ok = ok && i < len(l) && text(l[i]) == code(m, j)
	}
	rep.add(name, id, ok, l, c)
}

func (m *Market) compareBook(rep *Report, R *RuleDef, v Version, f string, n int, x *Folio, b interface{}) {
	t := len(m.G.Cal) - 1
	id := fmt.Sprintf("%s %s%d", v.Key, f, n)
	want := map[int]bool{}
	for _, j := range x.Held[t] {
		want[j] = true
	}
	page := map[string]interface{}{}
	for _, h := range list(obj(b, "held")) {
		page[text(obj(h, "c"))] = h
	}
	if c := obj(b, "core"); c != nil {
		page[text(obj(c, "c"))] = c
	}
	cnt := 0
	lastRank := func(j int) float64 {
		for q := t; q > t-10 && q >= 0; q-- {
			if r := m.Rank[v.Key][j][q]; fin(r) {
				return r
			}
		}
		return nan
	}
	for _, d := range x.Trades {
		if d.Out >= 0 {
			continue
		}
		cnt++
		c := code(m, d.J)
		h := page[c]
		i := id + " " + c
		rep.add("book: stocks held", i, h != nil, h != nil, true)
		if h == nil {
			continue
		}
		rep.add("book: bought on", i, text(obj(h, "d")) == iso(m.G.Cal[d.In]), obj(h, "d"), iso(m.G.Cal[d.In]))
		rep.add("book: result so far", i, near4(obj(h, "r"), d.R, 4), obj(h, "r"), d.R)
		rep.add("book: weight", i, near4(obj(h, "w"), x.Weight[d.J], 4), obj(h, "w"), x.Weight[d.J])
		if d.J == m.Core {
			continue
		}
		r, st := lastRank(d.J), ""
		switch {
		case !want[d.J]:
			st = "sell"
		case !fin(r):
			st = "none"
		case f32(r) >= f32(keepAt) && (oldRules || fin(m.Rank[v.Key][d.J][t]) || !fin(m.Px[d.J][t])):
			st = "keep"
		default:
			st = "next"
		}
		rep.add("book: what happens next", i, text(obj(h, "s")) == st, obj(h, "s"), st)
		k := num(obj(h, "k"))
		var kp *float64
		if fin(k) {
			kp = &k
		}
		rep.add("book: total", i, point(kp, r), kp, r)
		to, cut := x.Trims[d.J]
		cut = cut && st != "sell"
		rep.add("book: cut back to", i, cut == (obj(h, "to") != nil) && (!cut || near4(obj(h, "to"), to, 4)), obj(h, "to"), to)
	}
	rep.add("book: stocks held", id, cnt == len(page), len(page), cnt)
	// bought next: with the holdings that would be sold today if it were an adjustment day
	held := map[int]bool{}
	var stay []int
	for _, d := range x.Trades {
		if d.Out < 0 && d.J != m.Core && want[d.J] {
			held[d.J] = true
		}
	}
	for _, q := range list(obj(b, "buys")) {
		if j, ok := m.G.Col[words.Find(text(obj(q, "c")))]; ok {
			held[j] = true
			rep.add("book: bought tomorrow", id+" "+code(m, j), want[j] && !isHeld(x, j), true, want[j])
		}
	}
	nb := 0
	for j := range want {
		if !isHeld(x, j) {
			nb++
		}
	}
	for j := range held {
		r := m.Rank[v.Key][j][t]
		if fin(r) && f32(r) >= f32(keepAt) || !fin(r) && !(fin(m.Px[j][t]) && !oldRules) {
			stay = append(stay, j)
		}
	}
	sort.Ints(stay)
	w := m.choose(v, t, n, 10, stay, func(j int) bool { return !held[j] && j != m.Core }, nil)
	sameList(rep, "book: waiting list", id, m, obj(b, "wait"), w)
	// the days
	adj := m.G.schedule(phases(R, f)[0])
	last := -1
	for s := range adj {
		if s <= t {
			last = max(last, s)
		}
	}
	rep.add("book: last adjustment", id, text(obj(b, "last")) == iso(m.G.Cal[last]), obj(b, "last"), iso(m.G.Cal[last]))
	did := ""
	if last < t {
		did = iso(m.G.Cal[last+1])
	}
	rep.add("book: carried out on", id, text(obj(b, "did")) == did, obj(b, "did"), did)
	// sold in the last 45 sessions
	sold := map[string]Trade{}
	k := 0
	for _, d := range x.Trades {
		if d.Out >= t-45 && d.J != m.Core {
			sold[code(m, d.J)+iso(m.G.Cal[d.Out])] = d
			k++
		}
	}
	l := list(obj(b, "closed"))
	rep.add("book: sold lately", id, len(l) == min(20, k), len(l), k)
	for _, q := range l {
		d, ok := sold[text(obj(q, "c"))+text(obj(q, "x"))]
		rep.add("book: sold lately", id+" "+text(obj(q, "c")), ok && near4(obj(q, "r"), d.R, 4) && text(obj(q, "d")) == iso(m.G.Cal[d.In]), obj(q, "r"), d.R)
	}
}

func isHeld(x *Folio, j int) bool { return x.Weight[j] > 0 }
