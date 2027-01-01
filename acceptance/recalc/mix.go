// The three markets as one portfolio in Taiwan dollars, from the daily values of every market and the exchange rates.
package main

import (
	"fmt"
	"math"
	"path/filepath"
	"sort"
	"strings"
)

var trio = []string{"tw", "us", "cn"}

func compareMix(rep *Report, store, dist string) {
	var page interface{}
	loose = 1e-5
	readJSON(filepath.Join(dist, "mix", "summary.js"), &page)
	navs, turn := map[string]map[string]map[int32]float64{}, map[string]map[string]float64{}
	lo, hi := int32(0), int32(1<<30)
	days := map[int32]bool{}
	for _, m := range trio {
		var n Nav
		readJSON(filepath.Join(dist, m, "nav.json"), &n)
		navs[m], turn[m] = map[string]map[int32]float64{}, n.Turnover
		put := func(k string, v []*float64) {
			x := map[int32]float64{}
			for i, d := range n.D {
				if v[i] != nil {
					x[parseDay(d)] = *v[i]
				}
			}
			navs[m][k] = x
		}
		for k, v := range n.V {
			put(k, v)
		}
		put("fund", n.B)
		lo, hi = max(lo, parseDay(n.D[0])), min(hi, parseDay(n.D[len(n.D)-1]))
		for _, d := range n.D {
			days[parseDay(d)] = true
		}
	}
	for d := range days {
		if d < lo || d > hi {
			delete(days, d)
		}
	}
	g := NewGrid(days, nil)
	T := len(g.Cal)
	// Taiwan dollars per US dollar and per yuan
	t := Load(filepath.Join(store, "tw"), "fx", "code", "rate")
	rates := map[string]map[int32]float64{"USDTWD": {}, "USDCNY": {}}
	for i, d := range t.Date {
		rates[words.name[t.Code()[i]]][d] = t.Num["rate"][i]
	}
	if t.N == 0 { // no raw data next to the results: the rates that were checked together with Taiwan's results
		var nv Nav
		readJSON(filepath.Join(dist, "tw", "nav.json"), &nv)
		if nv.Fx != nil {
			for i, d := range nv.Fx.D {
				rates["USDTWD"][parseDay(d)], rates["USDCNY"][parseDay(d)] = nv.Fx.Usd[i], nv.Fx.Usd[i]/nv.Fx.Cny[i]
			}
		}
	}
	last := func(x map[int32]float64, first int32) []float64 { // the last known value on every day
		out := make([]float64, T)
		ks := make([]int32, 0, len(x))
		for d := range x {
			ks = append(ks, d)
		}
		sort.Slice(ks, func(a, b int) bool { return ks[a] < ks[b] })
		k := -1
		for i, d := range g.Cal {
			for k+1 < len(ks) && ks[k+1] <= d {
				k++
			}
			out[i] = nan
			if k >= 0 {
				out[i] = x[ks[k]]
			} else if len(ks) > 0 {
				out[i] = x[ks[0]]
			}
		}
		return out
	}
	usd, cny := last(rates["USDTWD"], 0), last(rates["USDCNY"], 0)
	worth := func(m, k string) []float64 {
		x := last(navs[m][k], 0)
		for i := range x {
			switch m {
			case "us":
				x[i] *= usd[i]
			case "cn":
				x[i] *= usd[i] / cny[i]
			}
		}
		b := x[0]
		for i := range x {
			x[i] /= b
		}
		return x
	}
	fx := map[string]float64{"tw": 0, "us": .002, "cn": .002}
	together := func(v map[string][]float64, w map[string]float64, pay bool) ([]float64, map[string]float64, int, int) {
		pos, out := map[string]float64{}, make([]float64, T)
		for m, x := range w {
			if x > 0 {
				pos[m] = x
			}
		}
		moves, when := 0, -1
		for i := range out {
			s := 0.0
			for m := range pos {
				if i > 0 {
					pos[m] *= v[m][i] / v[m][i-1]
				}
			}
			for _, m := range trio {
				s += pos[m]
			}
			if i > 0 && iso(g.Cal[i])[:7] != iso(g.Cal[i-1])[:7] {
				off := 0.0
				for m := range pos {
					off = math.Max(off, math.Abs(pos[m]/s-w[m]))
				}
				if off > .05 {
					fee := 0.0
					for m := range pos {
						if d := w[m]*s - pos[m]; d > 0 {
							fee += d * (rules[m].Buy + fx[m])
						} else {
							fee -= d * (rules[m].Sell + fx[m])
						}
					}
					if pay {
						s -= fee
					}
					for m := range pos {
						pos[m] = w[m] * s
					}
					moves++
					when = i
				}
			}
			out[i] = s
		}
		for m := range pos {
			pos[m] /= out[T-1]
		}
		return out, pos, moves, when
	}
	split := g.From(dayOf(2021, 1, 1))
	sub := map[string]float64{"tw": 0, "us": .002, "cn": .004}
	weights := map[string]map[string]float64{"a": {"tw": .5, "us": .3, "cn": .2}, "b": {"tw": .4, "us": .4, "cn": .2}, "c": {"tw": .5, "us": .5, "cn": 0}}
	funds := map[string][]float64{}
	for _, m := range trio {
		funds[m] = worth(m, "fund")
	}
	against := func(f []float64) *Market {
		r := make([]float64, T)
		for i := 1; i < T; i++ {
			r[i] = f[i]/f[i-1] - 1
		}
		return &Market{G: g, Bench: r, Ew: r}
	}
	trim := func(p Perf) Perf {
		for k := range p {
			if strings.HasSuffix(k, "_ew") {
				delete(p, k)
			}
		}
		return p
	}
	all, _ := obj(page, "v").(O)
	rep.add("mix: days", "", text(obj(page, "to")) == iso(g.Cal[T-1]), obj(page, "to"), iso(g.Cal[T-1]))
	for id, pg := range all {
		p := strings.Split(id, "|") // version | M10 | split
		w := weights[p[2]]
		kinds := map[string]string{"tw": p[0], "us": "core", "cn": "core"}
		f, _, _, _ := together(funds, w, false)
		mk := against(f)
		var ps [][]float64
		for i := 0; navs["tw"][fmt.Sprintf("%s|%s|%d", p[0], p[1], i)] != nil; i++ {
			v := map[string][]float64{}
			for _, m := range trio {
				v[m] = worth(m, fmt.Sprintf("%s|%s|%d", kinds[m], p[1], i))
			}
			x, now, moves, when := together(v, w, true)
			ps = append(ps, x)
			if i == 0 {
				for m, q := range now {
					rep.add("mix: share of every market today", id+" "+m, near4(obj(pg, "now", "w", m), q, 3), obj(pg, "now", "w", m), q)
				}
				d := ""
				if when >= 0 {
					d = iso(g.Cal[when])
				}
				rep.add("mix: money moved", id, int(num(obj(pg, "now", "moves"))) == moves && text(obj(pg, "now", "last")) == d, obj(pg, "now", "moves"), moves)
			}
		}
		rep.add("mix: adjustment days", id, len(ps) == 9, len(ps), 9)
		samePerf(rep, "mix: all years", id, obj(pg, "full"), trim(mk.average(ps, 0, T-1)))
		if split > 60 { // three months before 2021 are needed to split the record
			samePerf(rep, "mix: before 2021", id, obj(pg, "is"), trim(mk.average(ps, 0, split-1)))
			samePerf(rep, "mix: since 2021", id, obj(pg, "oos"), trim(mk.average(ps, split, T-1)))
		} else {
			rep.add("mix: before 2021", id, obj(pg, "is") == nil && obj(pg, "oos") == nil, obj(pg, "oos"), nil)
		}
		samePerf(rep, "mix: page's own day", id, obj(pg, "own"), trim(mk.average(ps[:1], 0, T-1)))
		more := 0.0
		for _, m := range trio {
			more += w[m] * 2 * turn[m][kinds[m]+"|"+p[1]] * sub[m]
		}
		rep.add("mix: extra cost through a Taiwanese broker", id, near4(obj(pg, "more_cost"), more, 4), obj(pg, "more_cost"), more)
		for _, y := range list(obj(pg, "years")) {
			yr := int(num(obj(y, "y")))
			a, b := max(0, g.From(dayOf(yr, 1, 1))-1), g.From(dayOf(yr+1, 1, 1))-1
			s := 0.0
			for _, x := range ps {
				s += (x[b]/x[a] - 1) / float64(len(ps))
			}
			rep.add("mix: year by year", fmt.Sprint(id, " ", yr), near4(obj(y, "p"), s, 4) && near4(obj(y, "b"), f[b]/f[a]-1, 4), obj(y, "p"), s)
		}
	}
	one, _ := obj(page, "one").(O)
	for id, pg := range one {
		p := strings.Split(id, "|")
		for _, m := range trio {
			k := "core"
			if m == "tw" {
				k = p[0]
			}
			var ps [][]float64
			for i := 0; i < 9; i++ {
				ps = append(ps, worth(m, fmt.Sprintf("%s|%s|%d", k, p[1], i)))
			}
			samePerf(rep, "mix: one market alone", id+" "+m, obj(pg, m), trim(against(funds[m]).average(ps, 0, T-1)))
		}
	}
	rep.add("mix: exchange rate", "", near4(obj(page, "fx", "usd"), last(rates["USDTWD"], 0)[T-1], 2), obj(page, "fx", "usd"), usd[T-1])
}

// compareRates: Taiwan dollars per US dollar and per yuan in the results against the central bank's table
func compareRates(rep *Report, store string, nav *Nav) {
	t := Load(store, "fx", "code", "rate")
	usd, cny := map[int32]float64{}, map[int32]float64{}
	for i, d := range t.Date {
		switch words.name[t.Code()[i]] {
		case "USDTWD":
			usd[d] = t.Num["rate"][i]
		case "USDCNY":
			cny[d] = t.Num["rate"][i]
		}
	}
	if nav.Fx == nil {
		rep.add("nav: exchange rates", "there", len(usd) == 0, nil, len(usd))
		return
	}
	u, c := nan, nan
	seen := map[int32]bool{}
	for i, s := range nav.Fx.D {
		d := parseDay(s)
		seen[d] = true
		if x, ok := usd[d]; ok {
			u = x
		}
		if x, ok := cny[d]; ok {
			c = x
		}
		rep.add("nav: exchange rates", s, math.Abs(nav.Fx.Usd[i]-u) < 1e-6 && (c != c || math.Abs(nav.Fx.Cny[i]-u/c) < 1e-6), nav.Fx.Usd[i], u)
	}
	for d := range usd {
		if _, both := cny[d]; both {
			rep.add("nav: exchange rates", "day "+iso(d), seen[d], nil, iso(d))
		}
	}
}
