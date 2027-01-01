// The evidence on the page (study.json), worked out again: single facts, what followed each state, the rule without one of its
// gates, with more stocks, other ways of doing it, looking only once a month, and the gates chosen anew every January.
package main

import (
	"fmt"
	"math"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"sync"
)

// later: what a stock earned in the h sessions after the next close, beyond the average ranked stock; every fifth day
func (m *Market) later(h int) ([]int, Mat) {
	T := len(m.G.Cal)
	var days []int
	for d := minAge; d < T-h-1; d += 5 {
		days = append(days, d)
	}
	out := make(Mat, len(days))
	for i, d := range days {
		out[i] = make([]float64, len(m.Px))
		s, n := 0.0, 0
		for j := range m.Px {
			out[i][j] = nan
			if !m.Ok[j][d] || !fin(m.Px[j][d+1]) {
				continue
			}
			end := nan
			for t := d + 1 + h; t > d; t-- {
				if fin(m.Px[j][t]) {
					end = m.Px[j][t]
					break
				}
			}
			r := math.Max(-.9, math.Min(3, end/m.Px[j][d+1]-1))
			out[i][j] = r
			s += r
			n++
		}
		for j := range out[i] {
			out[i][j] -= s / float64(n)
		}
	}
	return days, out
}

type means struct{ q, y []float64 }

func (m *Market) periods(days []int, v []float64) means { // averages of quarters and of years, in order
	var o means
	lq, ly, sq, sy, nq, ny := "", "", 0.0, 0.0, 0.0, 0.0
	flush := func(a *[]float64, s, n *float64) {
		if *n > 0 {
			*a = append(*a, *s / *n)
		}
		*s, *n = 0, 0
	}
	for i, d := range days {
		if !fin(v[i]) {
			continue
		}
		y, mo, _ := ymd(m.G.Cal[d])
		q, yy := fmt.Sprint(y, (mo-1)/3), fmt.Sprint(y)
		if q != lq {
			flush(&o.q, &sq, &nq)
			lq = q
		}
		if yy != ly {
			flush(&o.y, &sy, &ny)
			ly = yy
		}
		sq, sy, nq, ny = sq+v[i], sy+v[i], nq+1, ny+1
	}
	flush(&o.q, &sq, &nq)
	flush(&o.y, &sy, &ny)
	return o
}

func avgOf(x []float64) float64 {
	s, n := 0.0, 0
	for _, v := range x {
		if fin(v) {
			s += v
			n++
		}
	}
	return s / float64(n)
}

func positive(x []float64) float64 {
	n := 0.0
	for _, v := range x {
		if v > 0 {
			n++
		}
	}
	return n
}

func (m *Market) states(rep *Report, R *RuleDef, v Version, page interface{}, split int) {
	rank, pass, tot := m.Rank[v.Key], m.Pass[v.Key], m.Tot[v.Key]
	sets := map[string]func(j, t int) bool{}
	for _, s := range []struct {
		k      string
		lo, hi float64
	}{{"a", .95, 1.01}, {"b", .85, .95}, {"c", .6, .85}, {"d", .4, .6}, {"e", -9, .4}, {"f", -.01, .2}} {
		s := s
		sets[s.k] = func(j, t int) bool { return rank[j][t] > s.lo && rank[j][t] <= s.hi }
	}
	for _, h := range []int{20, 60, 120} {
		days, x := m.later(h)
		best := make([]map[int]bool, len(days)) // the ten best of those that pass, ties included
		for i, d := range days {
			var c []int
			for j := range pass {
				if pass[j][d] {
					c = append(c, j)
				}
			}
			sort.SliceStable(c, func(a, b int) bool { return tot[c[a]][d] > tot[c[b]][d] })
			best[i] = map[int]bool{}
			for q, j := range c {
				if q < 10 || tot[j][d] == tot[c[9]][d] {
					best[i][j] = true
				}
			}
		}
		for _, k := range []string{"list", "a", "b", "c", "d", "e", "f"} {
			for _, from := range []struct {
				k string
				t int
			}{{"all", start}, {"oos", split}} {
				var day []float64
				var ds []int
				n, up := 0, 0
				for i, d := range days {
					if d < from.t {
						continue
					}
					s, c := 0.0, 0
					for j := range x[i] {
						if fin(x[i][j]) && (k == "list" && best[i][j] || k != "list" && sets[k](j, d)) {
							s += x[i][j]
							c++
							if x[i][j] > 0 {
								up++
							}
						}
					}
					n += c
					a := nan
					if c >= 3 {
						a = s / float64(c)
					}
					day, ds = append(day, a), append(ds, d)
				}
				pg := obj(page, k, fmt.Sprint(h), from.k)
				p := m.periods(ds, day)
				id := fmt.Sprintf("%s %s %d %s", v.Key, k, h, from.k)
				if pg == nil {
					rep.add("study: what followed", id, n < 200 || len(p.q) < 2, nil, n)
					continue
				}
				ok := int(num(obj(pg, "n"))) == n && near4(obj(pg, "x"), avgOf(day), 4) && near4(obj(pg, "beat"), float64(up)/float64(n), 4) && near4(obj(pg, "t"), newey(p.q, 1), 4) && int(num(obj(pg, "years"))) == len(p.y) && num(obj(pg, "pos_years")) == positive(p.y)
				rep.add("study: what followed", id, ok, pg, []float64{float64(n), avgOf(day), float64(up) / float64(n), newey(p.q, 1), positive(p.y)})
			}
		}
	}
}

func (m *Market) singles(rep *Report, page interface{}, split int) {
	days, x := m.later(60)
	N := len(m.Px)
	v, r := make([]float64, N), make([]float64, N)
	var idx []int
	for _, f := range list(page) {
		k, sign := text(obj(f, "k")), num(obj(f, "sign"))
		a := m.fact(k)
		if r, ok := m.F[k+"_ranked"]; ok {
			a = r // with the zero of a stock that is not in the list
		}
		if k == "issue_250" || k == "rev_high" {
			continue // only mentioned in the table of facts, not recomputed
		}
		hi, lo, d := make([]float64, len(days)), make([]float64, len(days)), make([]float64, len(days))
		for i, t := range days {
			for j := range v {
				v[j] = a[j][t]
			}
			idx = rankDay32(v, func(j int) bool { return m.Ok[j][t] }, r, idx)
			s1, n1, s2, n2 := 0.0, 0.0, 0.0, 0.0
			for _, j := range idx {
				if !fin(x[i][j]) {
					continue
				}
				if r[j] > .8 {
					s1, n1 = s1+x[i][j], n1+1
				} else if r[j] <= .2 {
					s2, n2 = s2+x[i][j], n2+1
				}
			}
			hi[i], lo[i] = s1/n1, s2/n2
			d[i] = sign * (hi[i] - lo[i])
		}
		p := m.periods(days, d)
		var is, oos []float64
		for i, t := range days {
			if t < split {
				is = append(is, d[i])
			} else {
				oos = append(oos, d[i])
			}
		}
		ok := near4(obj(f, "x"), avgOf(d), 4) && near4(obj(f, "t"), newey(p.q, 1), 2) && num(obj(f, "pos")) == positive(p.y) && near4(obj(f, "oos"), avgOf(oos), 4)
		rep.add("study: single facts", k, ok, f, []float64{avgOf(d), newey(p.q, 1), positive(p.y), avgOf(is), avgOf(oos)})
	}
}

func rankDay32(v []float64, use func(j int) bool, r []float64, idx []int) []int {
	for j := range v {
		v[j] = float64(float32(v[j]))
	}
	return rankDay(v, use, r, idx)
}

func (m *Market) several(R *RuleDef, v Version, freq string, n int, few bool) [][]float64 {
	var out [][]float64
	ps := phases(R, freq)
	if few {
		ps = []Phase{{"M", R.Anchor, 0}, {"M", (R.Anchor+9)%28 + 1, 0}, {"M", (R.Anchor+19)%28 + 1, 0}}
	}
	for _, p := range ps {
		out = append(out, m.Follow(R, v, p, n, nil, nil).Nav)
	}
	return out
}

func starting(navs [][]float64) int {
	s := 0
	for _, x := range navs {
		for t := range x {
			if fin(x[t]) {
				s = max(s, t)
				break
			}
		}
	}
	return s
}

func without(l []string, k string) []string {
	var o []string
	for _, x := range l {
		if x != k {
			o = append(o, x)
		}
	}
	return o
}

func (m *Market) evidence(rep *Report, R *RuleDef, dist string) {
	var s interface{}
	if !readJSON(filepath.Join(dist, "study.json"), &s) {
		return
	}
	T := len(m.G.Cal)
	split := m.G.From(dayOf(2021, 1, 1))
	rep.add("study: day", "", text(obj(s, "asof")) == iso(m.G.Cal[T-1]), obj(s, "asof"), iso(m.G.Cal[T-1]))
	m.singles(rep, obj(s, "facts"), split)
	type task struct {
		v    Version
		f    string
		n    int
		id   string
		page interface{}
		res  [][]float64
	}
	var ts []*task
	for _, v := range R.Versions {
		pg := obj(s, "v", v.Key)
		m.states(rep, R, v, obj(pg, "states"), split)
		for _, f := range []string{"M", "Q"} {
			ts = append(ts, &task{v: v, f: f, n: 30, id: v.Key + " 30 stocks " + f, page: obj(pg, "size", "30", f)})
			if m.Core >= 0 {
				w := v
				w.NoCore = true
				ts = append(ts, &task{v: w, f: f, n: 10, id: v.Key + " without the core stock " + f, page: obj(pg, "alone", f)})
			}
			for _, k := range v.Gates {
				w := v
				w.Key, w.Gates = v.Key+"-"+k, without(v.Gates, k)
				if f == "M" {
					m.totals(R, w)
				}
				ts = append(ts, &task{v: w, f: f, n: 10, id: v.Key + " without " + k + " " + f, page: obj(pg, "drop", k, f)})
			}
		}
		// the other ways that are defined by one switch
		rows := map[string]interface{}{}
		for _, r := range list(obj(pg, "tried")) {
			rows[text(obj(r, "name"))] = r
		}
		way := func(name string, change func(w *Version)) {
			w := v
			change(&w)
			if r := rows[name]; r != nil {
				ts = append(ts, &task{v: w, f: "M", n: 10, id: v.Key + ": " + name, page: O{"full": r, "oos": O{"ann": obj(r, "oos")}, "cost": obj(r, "cost")}})
			} else {
				rep.add("study: other ways", v.Key+" "+name, false, nil, name)
			}
		}
		way("現在的規則", func(w *Version) {})
		way("漲很多的股票不減碼", func(w *Version) { w.NoGrow = true })
		way("不限制同一個題材", func(w *Version) { w.NoKin = true })
		way("只在換股日賣，平常都不動", func(w *Version) { w.Rare = true })
	}
	work := func(n int, do func(i int)) {
		var wg sync.WaitGroup
		next := make(chan int)
		for k := 0; k < runtime.NumCPU(); k++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				for i := range next {
					do(i)
				}
			}()
		}
		for i := 0; i < n; i++ {
			next <- i
		}
		close(next)
		wg.Wait()
	}
	work(len(ts), func(i int) { ts[i].res = m.several(R, ts[i].v, ts[i].f, ts[i].n, false) })
	for _, t := range ts {
		s0 := starting(t.res)
		for k, p := range map[string]Perf{"full": m.average(t.res, s0, T-1), "oos": m.average(t.res, max(s0, split), T-1)} {
			pg := obj(t.page, k)
			ok := pg != nil
			for _, q := range []string{"ann", "mdd", "rdd", "ir", "sharpe"} {
				if x := obj(pg, q); x != nil {
					ok = ok && near4(x, p[q], 4)
				}
			}
			rep.add("study: other ways", t.id+" "+k, ok, pg, p)
		}
	}
	// looking only once a month
	for _, n := range sizes {
		navs := map[string][2][][]float64{}
		for _, v := range R.Versions {
			var two [2][][]float64
			for _, p := range phases(R, "M") { // whoever opens the page only on the adjustment days then trades until the holdings are the model's
				f := m.Follow(R, v, p, n, nil, nil)
				adj, want := m.G.schedule(p), map[int][]int{}
				for t := range adj {
					want[t] = append([]int{}, f.Held[t]...)
				}
				late := v
				late.Rare = true
				two[0] = append(two[0], f.Nav)
				two[1] = append(two[1], m.Follow(R, late, p, n, want, func(t int) bool { return adj[t] }).Nav)
			}
			navs[v.Key] = two
		}
		for k, two := range R.Pairs {
			var o [2][][]float64
			for q := range o {
				for i := range navs[two[0]][q] {
					fo := func(x []float64) *Folio { return &Folio{Nav: x, Start: starting([][]float64{x})} }
					o[q] = append(o[q], m.halves(R, fo(navs[two[0]][q][i]), fo(navs[two[1]][q][i])).Nav)
				}
			}
			navs[k] = o
		}
		for k, o := range navs {
			a, b := m.average(o[0], starting(o[0]), T-1)["ann"], m.average(o[1], starting(o[1]), T-1)["ann"]
			pg := obj(s, "look", k, fmt.Sprint(n))
			rep.add("study: looking once a month", fmt.Sprint(k, " ", n), near4(pg, (a-b)*100, 2), pg, (a-b)*100)
		}
	}
	m.walk(rep, R, obj(s, "walk"), work)
}

// walk: every January the set of gates with the best past is taken for the year
func (m *Market) walk(rep *Report, R0 *RuleDef, page interface{}, work func(n int, do func(i int))) {
	T := len(m.G.Cal)
	R := *R0
	R.Gates = map[string]GateDef{}
	order := append([]string{}, R0.Order...)
	for k, g := range R0.Gates {
		R.Gates[k] = g
	}
	more := map[string][]struct {
		k  string
		in []Input
	}{
		"tw": {{"inst", []Input{in("foreign_net_60", 1, 0), in("trust_net_60", 1, 0)}}, {"retail", []Input{in("margin_use", -1, 0)}}},
		"us": {{"short", []Input{in("ftd_pct_20", -1, 0), in("short_vol_ratio_20", -1, 0)}}, {"insider", []Input{in("insider_buyers_90", 1, 0)}}, {"calm", []Input{in("vol_60", -1, 0)}}},
		"cn": {{"short", []Input{in("short_qty_chg_20", -1, 0)}}, {"retail", []Input{in("margin_chg_20", -1, 0), in("margin_amt_ratio", 1, 0)}}},
	}[m.Name]
	N := len(m.Px)
	for _, g := range more {
		R.Gates[g.k] = GateDef{In: g.in, Need: true, Floor: .5, Weight: 1}
		order = append(order, g.k)
		p := m.G.New()
		x, r, sum, cnt := make([]float64, N), make([]float64, N), make([]float64, N), make([]int, N)
		var idx []int
		for t := 0; t < T; t++ {
			ok := func(j int) bool { return m.Ok[j][t] }
			for j := range sum {
				sum[j], cnt[j] = 0, 0
			}
			for _, i := range g.in {
				a := m.fact(i.Key)
				for j := range x {
					x[j] = a[j][t]
					if i.Key == "insider_buyers_90" && !fin(x[j]) {
						x[j] = 0
					}
				}
				idx = rankDay32(x, ok, r, idx)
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
				if cnt[j] == len(g.in) {
					x[j] = same(sum[j]/float64(cnt[j]), 9)
				}
			}
			idx = rankDay(x, ok, r, idx)
			for _, j := range idx {
				p[j][t] = r[j]
			}
		}
		m.P[g.k] = p
	}
	var twice []string
	for _, k := range order {
		if R0.Gates[k].Weight > 1 {
			twice = append(twice, k)
		}
	}
	type set struct {
		v    Version
		name string
		ret  [][]float64
		s0   int
	}
	var sets []*set
	for size := 2; size <= len(order); size++ {
		for b := 0; b < 1<<len(order); b++ {
			var g []string
			w := 0
			for i, k := range order {
				if b>>i&1 == 1 {
					g = append(g, k)
					w += R.Gates[k].Weight
				}
			}
			if len(g) != size || w <= 1 {
				continue
			}
			// it sells the way of the version that looks at calm too, or does not either
			ex := R0.Versions[0].Exit
			has := func(l []string, k string) bool {
				for _, x := range l {
					if x == k {
						return true
					}
				}
				return false
			}
			for _, v := range R0.Versions {
				if has(v.Gates, "calm") == has(g, "calm") {
					ex = v.Exit
					break
				}
			}
			sets = append(sets, &set{v: Version{Key: "w" + strings.Join(g, "+"), Gates: g, Exit: ex, Once: true}, name: strings.Join(g, ",")})
			for _, k := range twice {
				if has(g, k) {
					sets = append(sets, &set{v: Version{Key: "x" + strings.Join(g, "+"), Gates: g, Exit: ex}, name: strings.Join(g, ",") + ",x2"})
				}
			}
		}
	}
	work(len(sets), func(i int) {
		q := sets[i]
		mm := *m
		mm.Tot, mm.Rank, mm.Pass = map[string]Mat{}, map[string]Mat{}, map[string][][]bool{}
		mm.totals(&R, q.v)
		navs := mm.several(&R, q.v, "M", 10, true)
		first := T
		for _, x := range navs {
			r := make([]float64, T)
			for t := 1; t < T; t++ {
				if v := x[t]/x[t-1] - 1; fin(v) {
					r[t] = v
				}
			}
			q.ret = append(q.ret, r)
			for t := range x {
				if fin(x[t]) {
					first = min(first, t)
					break
				}
			}
		}
		q.s0 = starting(navs)
	})
	s0 := 0
	for _, q := range sets {
		s0 = max(s0, q.s0)
	}
	y0, _, _ := ymd(m.G.Cal[s0])
	y0 += 3
	last, _, _ := ymd(m.G.Cal[T-1])
	a := m.G.From(dayOf(y0, 1, 1))
	rep.add("study: chosen every January", "first day", text(obj(page, "from")) == iso(m.G.Cal[a]), obj(page, "from"), iso(m.G.Cal[a]))
	for _, v := range R0.Versions {
		var mine []*set
		calm := false
		for _, k := range v.Gates {
			calm = calm || k == "calm" && !R0.Gates[k].Need
		}
		for _, q := range sets {
			if !calm || strings.Contains(","+q.name+",", ",calm,") {
				mine = append(mine, q)
			}
		}
		pg := obj(page, "v", v.Key)
		rep.add("study: chosen every January", v.Key+" number of sets", int(num(obj(pg, "sets"))) == len(mine), obj(pg, "sets"), len(mine))
		for _, crit := range []string{"sharpe", "ann"} {
			rets := make([][]float64, 3)
			for i := range rets {
				rets[i] = make([]float64, T)
			}
			for y := y0; y <= last; y++ {
				e := m.G.From(dayOf(y, 1, 1))
				var best *set
				top := math.Inf(-1)
				for _, q := range mine {
					x := make([]float64, 0, e)
					for t := s0 + 1; t < e; t++ {
						x = append(x, (q.ret[0][t]+q.ret[1][t]+q.ret[2][t])/3)
					}
					av, sq := mean(x)
					if crit == "sharpe" {
						av /= math.Max(math.Sqrt(sq/float64(len(x))), 1e-9)
					}
					if av > top {
						top, best = av, q
					}
				}
				var got []string
				for _, k := range list(obj(pg, crit, "picks", fmt.Sprint(y))) {
					got = append(got, text(k))
				}
				sort.Strings(got)
				want := strings.Split(best.name, ",")
				sort.Strings(want)
				rep.add("study: chosen every January", fmt.Sprint(v.Key, " ", crit, " ", y), strings.Join(got, ",") == strings.Join(want, ","), got, want)
				for t := e; t < min(T, m.G.From(dayOf(y+1, 1, 1))); t++ {
					for i := range rets {
						rets[i][t] = best.ret[i][t]
					}
				}
			}
			var navs [][]float64
			for _, r := range rets {
				x, c := make([]float64, T), 1.0
				for t := range x {
					x[t] = nan
					if t == a-1 {
						x[t] = 1
					} else if t >= a {
						c *= 1 + r[t]
						x[t] = c
					}
				}
				navs = append(navs, x)
			}
			p := m.average(navs, a-1, T-1)
			ok := true
			for _, q := range []string{"ann", "ann_b", "mdd", "rdd", "sharpe", "ir"} {
				ok = ok && near4(obj(pg, crit, q), p[q], 4)
			}
			rep.add("study: chosen every January", v.Key+" "+crit+" result", ok, obj(pg, crit), p)
		}
	}
}
