// China, Hong Kong and Japan.
package main

import (
	"math"
	"sort"
)

func plain(dir, name string, asof int32) (*Market, Mat, Mat) {
	p := since(Load(dir, "price", "code", "adj_close", "close", "volume"), dayOf(2014, 1, 1))
	before(p, asof)
	if name == "hk" {
		fromExchange(p, Load(dir, "official", "code", "close", "volume"))
	}
	days := openDays(p)
	have := map[int32]bool{}
	for i, c := range p.Code() {
		if p.Date[i] >= 0 {
			have[c] = true
		}
	}
	var codes []int32
	for c := range have {
		codes = append(codes, c)
	}
	sort.Slice(codes, func(a, b int) bool { return words.name[codes[a]] < words.name[codes[b]] })
	g := NewGrid(days, codes)
	m := &Market{Name: name, G: g, V: map[string]Mat{}, F: map[string]Mat{}, Core: -1}
	px, close, vol := g.pricesOf(p)
	m.Px, m.Close = px, close
	m.ages()
	return m, close, vol
}

// fromExchange: on the days for which the exchange's own list is there, its close and volume count. The adjusted price keeps its distance to
// the close. A close more than a tenth away is counted in other shares (split since then) and is not used.
func fromExchange(p, list *Table) {
	type key struct{ d, c int32 }
	at := map[key]int{}
	for i, d := range list.Date {
		at[key{d, list.Code()[i]}] = i
	}
	c, a, v := p.Num["close"], p.Num["adj_close"], p.Num["volume"]
	for i, d := range p.Date {
		q, ok := at[key{d, p.Code()[i]}]
		if !ok || d < 0 {
			continue
		}
		x := list.Num["close"][q]
		if r := x / c[i]; fin(r) && math.Abs(r-1) < .1 {
			a[i], c[i], v[i] = a[i]*r, x, list.Num["volume"][q]
		}
	}
}

// tradedValue: average of 20 sessions; `least`: what the page shows
func (m *Market) tradedValue(close, vol Mat, least float64) Mat {
	N, T := len(m.Px), len(m.G.Cal)
	m.Value, m.Liquid = make(Mat, N), bools(N, T)
	amt := make(Mat, N)
	for j := range amt {
		a := make([]float64, T)
		for t := range a {
			a[t] = close[j][t] * vol[j][t]
		}
		amt[j] = a
	}
	full := rows(amt, func(a []float64) []float64 { return rollSum(a, 20, 12) })
	m.Value = rows(amt, func(a []float64) []float64 { return rollSum(a, 20, 10) })
	perSession(amt, full, 20)
	perSession(amt, m.Value, 20)
	for j := range full {
		for t := range full[j] {
			m.Liquid[j][t] = full[j][t] >= least && fin(m.Px[j][t])
		}
	}
	return amt
}

func each(a, b Mat, f func(x, y float64) float64) Mat {
	out := make(Mat, len(a))
	for j := range a {
		out[j] = make([]float64, len(a[j]))
		for t := range a[j] {
			out[j][t] = f(a[j][t], b[j][t])
		}
	}
	return out
}

func rows(a Mat, f func(x []float64) []float64) Mat {
	out := make(Mat, len(a))
	for j := range a {
		out[j] = f(a[j])
	}
	return out
}

func ratio(x, y float64) float64 {
	if y > 0 {
		return x / y
	}
	return nan
}

// events: nothing on a day means zero, but only from the first day of the file on
func (m *Market) events(t *Table, col string) Mat {
	first := int32(1 << 30)
	for _, d := range t.Date {
		if d >= 0 {
			first = min(first, d)
		}
	}
	s := m.G.From(first)
	a := m.G.Wide(t, col, 0)
	for j := range a {
		for i := range a[j] {
			if i < s {
				a[j][i] = nan
			} else if !fin(a[j][i]) {
				a[j][i] = 0
			}
		}
	}
	return a
}

func perDay(x Mat, n int) Mat {
	return rows(x, func(a []float64) []float64 {
		s := rollSum(a, n, int(float64(n)*.6))
		for t := range s {
			s[t] /= float64(n)
		}
		return s
	})
}

func china(dir string, asof int32) *Market {
	m, close, vol := plain(dir, "cn", asof)
	g, T, from := m.G, len(m.G.Cal), dayOf(2014, 1, 1)
	amt := m.tradedValue(close, vol, 30e6)
	prices(m, vol)
	day20, day60, vol20 := perDay(amt, 20), perDay(amt, 60), perDay(vol, 20)
	// margin: the exchanges publish on the next morning, so an evening knows the day before
	mg := since(Load(dir, "margin", "code", "margin_bal", "short_qty"), from)
	late := func(a []float64) []float64 { return shift(a, 1) }
	mb, sq := rows(g.Wide(mg, "margin_bal", 3), late), rows(g.Wide(mg, "short_qty", 3), late)
	side := func(c int32) int {
		if words.name[c][0] == '6' {
			return 0
		}
		return 1
	}
	out := g.Known(mg, func(i int) int { return side(mg.Code()[i]) }, 2, 3)
	m.Listed = bools(len(g.Codes), T)
	for j, c := range g.Codes {
		for t := 1; t < T; t++ {
			m.Listed[j][t] = out[side(c)][t-1]
		}
	}
	mg = nil
	m.V["margin_chg_20"] = rows(mb, func(a []float64) []float64 { return growth(a, 20) })
	m.F["margin_chg_5"] = rows(mb, func(a []float64) []float64 { return growth(a, 5) })
	m.F["margin_amt_ratio"] = each(mb, day20, ratio)
	m.F["short_qty_chg_20"] = rows(sq, func(a []float64) []float64 { return growth(a, 20) })
	m.F["short_dtc"] = each(sq, vol20, ratio)
	m.F["north_pct"] = g.Wide(since(Load(dir, "north", "code", "north_pct"), from), "north_pct", 5)
	m.F["lhb_inst_60"] = each(rows(m.events(since(Load(dir, "lhb", "code", "lhb_inst_net"), from), "lhb_inst_net"), func(a []float64) []float64 { return rollSum(a, 60, 1) }), day60, ratio)
	m.F["insider_net_chg"] = rows(m.events(since(Load(dir, "ggcg", "code", "holder_net_pct"), from), "holder_net_pct"), func(a []float64) []float64 {
		s := rollSum(a, 126, 1)
		for t := range s {
			s[t] = same(s[t], 4)
		}
		return s
	})
	m.V["holders_chg_q"] = shareholders(m, since(Load(dir, "gdhs", "code", "holders_chg_pct", "ann"), from))
	ind := Load(dir, "industry", "code", "industry")
	m.Ind = industries(g.Codes, lastOf(ind, "industry"))
	return m
}

// shareholders: a count is known from the day it was announced; without that day, from the last day the law allows.
// Of the counts that are known, the newest one is used, for at most 130 sessions.
func shareholders(m *Market, t *Table) Mat {
	g := m.G
	type rep struct{ pub, d int32 }
	by := map[int32][]int{}
	pub := make([]int32, t.N)
	for i, d := range t.Date {
		pub[i] = -1
		if d < 0 || !fin(t.Num["holders_chg_pct"][i]) {
			continue
		}
		y, mo, q := ymd(d)
		p := d + 20
		switch mo*100 + q {
		case 331:
			p = dayOf(y, 4, 30)
		case 630:
			p = dayOf(y, 8, 31)
		case 930:
			p = dayOf(y, 10, 31)
		case 1231:
			p = dayOf(y+1, 4, 30)
		}
		if a := t.Day["ann"]; a != nil && a[i] >= d {
			p = a[i]
		}
		pub[i] = p
		by[t.Code()[i]] = append(by[t.Code()[i]], i)
	}
	// the same count of days as for every other carried figure: sessions and publication days together
	set := map[int32]bool{}
	for _, p := range pub {
		if p >= 0 {
			set[p] = true
		}
	}
	for _, d := range g.Cal {
		set[d] = true
	}
	un := make([]int32, 0, len(set))
	for d := range set {
		un = append(un, d)
	}
	sort.Slice(un, func(a, b int) bool { return un[a] < un[b] })
	pos := map[int32]int{}
	for i, d := range un {
		pos[d] = i
	}
	out := g.New()
	for c, ix := range by {
		j, ok := g.Col[c]
		if !ok {
			continue
		}
		sort.Slice(ix, func(a, b int) bool {
			if pub[ix[a]] != pub[ix[b]] {
				return pub[ix[a]] < pub[ix[b]]
			}
			return t.Date[ix[a]] < t.Date[ix[b]]
		})
		k, best := 0, -1
		for s, d := range g.Cal {
			for k < len(ix) && pub[ix[k]] <= d {
				if best < 0 || t.Date[ix[k]] >= t.Date[best] || oldRules {
					best = ix[k]
				}
				k++
			}
			if best >= 0 && pos[d]-pos[pub[best]] <= 130 {
				out[j][s] = t.Num["holders_chg_pct"][best]
			}
		}
	}
	return out
}

func hongkong(dir string, asof int32) *Market {
	m, close, vol := plain(dir, "hk", asof)
	g, from := m.G, dayOf(2014, 1, 1)
	amt := m.tradedValue(close, vol, 10e6)
	s := g.Wide(since(Load(dir, "southbound", "code", "sb_pct"), from), "sb_pct", 5)
	m.F["south_pct"] = s
	m.F["south_chg_5"], m.F["south_chg_20"] = rows(s, func(a []float64) []float64 { return diffN(a, 5) }), rows(s, func(a []float64) []float64 { return diffN(a, 20) })
	// the report of a day is never repeated: a day without it counts on neither side
	ss := g.Wide(since(Load(dir, "shortsell", "code", "ss_shares"), from), "ss_shares", 0)
	ss = each(ss, vol, func(x, v float64) float64 {
		if fin(v) {
			return x
		}
		return nan
	})
	on := each(vol, ss, func(v, x float64) float64 {
		if fin(x) {
			return v
		}
		return nan
	})
	sum := func(a []float64) []float64 { return rollSum(a, 20, 4) }
	m.F["short_sell_ratio_20"] = each(rows(ss, sum), rows(on, sum), func(x, y float64) float64 { return ratio(x, y) * 100 })
	sp := since(Load(dir, "shortpos", "code", "sp_shares", "sp_value"), from)
	avg := rows(amt, func(a []float64) []float64 {
		s, n := rollSum(a, 20, 5), make([]float64, len(a))
		for t := range a {
			if fin(a[t]) {
				n[t] = 1
			}
		}
		n = rollSum(n, 20, 1)
		for t := range s {
			s[t] /= n[t]
		}
		return s
	})
	m.F["short_pos_value_ratio"] = each(g.Wide(sp, "sp_value", 10), avg, ratio)
	m.F["short_pos_chg_4w"] = rows(g.Wide(sp, "sp_shares", 10), func(a []float64) []float64 { return growth(a, 20) })
	return m
}

func japan(dir string, asof int32) *Market {
	m, close, vol := plain(dir, "jp", asof)
	g, from := m.G, dayOf(2014, 1, 1)
	m.tradedValue(close, vol, 100e6)
	sp := since(Load(dir, "short_pos", "code", "short_pos_pct", "short_reporters"), from)
	first := int32(1 << 30)
	for _, d := range sp.Date {
		if d >= 0 {
			first = min(first, d)
		}
	}
	s0 := g.From(first)
	none := func(col string) Mat { // nobody reports a stock: nobody is above the reporting limit
		a := g.Wide(sp, col, 5)
		for j := range a {
			for t := range a[j] {
				if t < s0 || !fin(m.Px[j][t]) {
					a[j][t] = nan
				} else if !fin(a[j][t]) {
					a[j][t] = 0
				}
			}
		}
		return a
	}
	m.F["short_pos_pct"], m.F["short_reporters"] = none("short_pos_pct"), none("short_reporters")
	m.F["short_pos_chg_20"] = rows(m.F["short_pos_pct"], func(a []float64) []float64 { return diffN(a, 20) })
	mt := since(Load(dir, "mtall", "code", "margin_buy_bal", "margin_sell_bal", "margin_buy_pct"), from)
	b, s := g.Wide(mt, "margin_buy_bal", 3), g.Wide(mt, "margin_sell_bal", 3)
	sold20 := rows(vol, func(a []float64) []float64 { return rollSum(a, 20, 12) })
	perSession(vol, sold20, 20)
	m.F["margin_buy_pct"] = g.Wide(mt, "margin_buy_pct", 3)
	m.F["margin_ratio_jp"], m.F["margin_buy_vol"] = each(b, s, ratio), each(b, sold20, ratio)
	up := func(a []float64) []float64 { return growth(a, 20) }
	m.F["margin_buy_chg_20"], m.F["margin_sell_chg_20"] = rows(b, up), rows(s, up)
	return m
}
