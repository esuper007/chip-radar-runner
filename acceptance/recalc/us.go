// United States: what the 13F managers, short sellers and insiders did, each fact from the day it was public.
package main

import (
	"math"
	"regexp"
	"sort"
	"strings"
)

var listed = regexp.MustCompile(`^([A-Z]{1,5}|[A-Z]{1,4}-[AB])$`)

func newest(t *Table) int32 {
	d := int32(-1)
	for _, x := range t.Date {
		d = max(d, x)
	}
	return d
}

func since(t *Table, day int32) *Table {
	for i, d := range t.Date {
		if d < day {
			t.Date[i] = -1
		}
	}
	return t
}

func weekday(d int32) int { return int((d + 4) % 7) } // 0 = Sunday

func workdays(d int32, n int) int32 {
	for n > 0 {
		d++
		if w := weekday(d); w != 0 && w != 6 {
			n--
		}
	}
	return d
}

// sessions: days on which at least half of the usual number of stocks has a price
func sessions(p *Table) map[int32]bool {
	cnt := map[int32]int{}
	for _, d := range p.Date {
		if d >= 0 {
			cnt[d]++
		}
	}
	var ds []int32
	for d := range cnt {
		ds = append(ds, d)
	}
	sort.Slice(ds, func(a, b int) bool { return ds[a] < ds[b] })
	out := map[int32]bool{}
	for i, d := range ds {
		var near []int
		for k := max(0, i-20); k <= min(len(ds)-1, i+20); k++ {
			near = append(near, cnt[ds[k]])
		}
		sort.Ints(near)
		md := float64(near[len(near)/2])
		if len(near)%2 == 0 {
			md = float64(near[len(near)/2]+near[len(near)/2-1]) / 2
		}
		if float64(cnt[d]) >= .5*md {
			out[d] = true
		}
	}
	return out
}

// sessions, and what the source says about days on which it has no volume for the market as a whole. Prices that are all those of the
// day before: the exchange did not open. Prices that moved: there was trading, and how much is not known.
func openDays(p *Table) map[int32]bool {
	days := sessions(p)
	type bar struct {
		code int32
		i    int
	}
	rows := map[int32][]bar{}
	for i, d := range p.Date {
		if d >= 0 {
			if days[d] {
				rows[d] = append(rows[d], bar{p.Code()[i], i})
			} else {
				p.Date[i] = -1
			}
		}
	}
	var ds []int32
	for d := range rows {
		ds = append(ds, d)
	}
	sort.Slice(ds, func(a, b int) bool { return ds[a] < ds[b] })
	v, c := p.Num["volume"], p.Num["close"]
	sold := func(i int) bool { return fin(v[i]) && v[i] != 0 }
	var shut []int32
	for k := 1; k < len(ds); k++ {
		still := 0
		for _, b := range rows[ds[k]] {
			if !sold(b.i) {
				still++
			}
		}
		if 10*still <= 7*len(rows[ds[k]]) {
			continue
		}
		was := map[int32]float64{}
		for _, b := range rows[ds[k-1]] {
			was[b.code] = c[b.i]
		}
		moved, both := 0, 0
		for _, b := range rows[ds[k]] {
			if w, ok := was[b.code]; ok && fin(w) && fin(c[b.i]) {
				both++
				if math.Abs(c[b.i]/w-1) > 1e-4 {
					moved++
				}
			}
		}
		if 10*moved < both {
			shut = append(shut, ds[k])
			continue
		}
		for _, b := range rows[ds[k]] {
			if !sold(b.i) {
				v[b.i] = nan
			}
		}
	}
	for _, d := range shut {
		delete(days, d)
		for _, b := range rows[d] {
			p.Date[b.i] = -1
		}
	}
	return days
}

// perSession: a sum over the last n sessions as an average of those of which the source has anything at all
func perSession(all, sums Mat, n int) {
	if len(all) == 0 {
		return
	}
	T := len(all[0])
	lost := make([]bool, T)
	for t := range lost {
		lost[t] = true
		for j := range all {
			if fin(all[j][t]) {
				lost[t] = false
				break
			}
		}
	}
	for t := 0; t < T; t++ {
		k := float64(n)
		for u := max(0, t-n+1); u <= t; u++ {
			if lost[u] {
				k--
			}
		}
		for j := range sums {
			sums[j][t] /= k
		}
	}
}

// later[t] = how many of today's shares one share of session t has become
func splits(g *Grid, dir string) map[int][]float64 {
	t := Load(dir, "splits", "code", "ratio")
	at := map[int]map[int]float64{}
	for i, d := range t.Date {
		j, ok := g.Col[t.Code()[i]]
		r := t.Num["ratio"][i]
		if s := g.From(d); ok && r > 0 && s < len(g.Cal) {
			if at[j] == nil {
				at[j] = map[int]float64{}
			}
			if at[j][s] == 0 {
				at[j][s] = 1
			}
			at[j][s] *= r
		}
	}
	out := map[int][]float64{}
	for j, e := range at {
		x, k := make([]float64, len(g.Cal)), 1.0
		for s := len(g.Cal) - 1; s >= 0; s-- {
			x[s] = k
			if r, ok := e[s]; ok {
				k *= r
			}
		}
		out[j] = x
	}
	return out
}

func toToday(g *Grid, later map[int][]float64, t *Table, col string, code []int32) {
	v := t.Num[col]
	for i, d := range t.Date {
		if j, ok := g.Col[code[i]]; ok {
			if x := later[j]; x != nil {
				v[i] *= x[max(0, g.From(d+1)-1)]
			}
		}
	}
}

func (g *Grid) pricesOf(p *Table) (Mat, Mat, Mat) {
	px, close, vol := g.Wide(p, "adj_close", 0), g.Wide(p, "close", 0), g.Wide(p, "volume", 0)
	if !oldRules { // a bar without any trade is not a price, and neither is zero or less
		for j := range px {
			for t := range px[j] {
				if vol[j][t] == 0 || px[j][t] <= 0 || !(close[j][t] > 0) {
					px[j][t] = nan
				}
			}
		}
	}
	return px, close, vol
}

func (m *Market) ages() {
	m.Age = make([][]int32, len(m.Px))
	for j, p := range m.Px {
		a, n := make([]int32, len(p)), int32(0)
		for t, v := range p {
			if fin(v) {
				n++
			}
			a[t] = n
		}
		m.Age[j] = a
	}
}

func united(dir string, asof int32) *Market {
	from := dayOf(2014, 1, 1)
	p := since(Load(dir, "price", "code", "adj_close", "close", "volume"), from)
	before(p, asof)
	days := openDays(p)
	uni := Load(dir, "universe", "code", "cik")
	at, cik := map[int32]int32{}, map[int32]int{}
	for i, c := range uni.Code() {
		if d, ok := at[c]; !ok || uni.Date[i] >= d {
			at[c], cik[c] = uni.Date[i], int(uni.Num["cik"][i])
		}
	}
	fund, ft := map[int32]bool{}, Load(dir, "funds", "code")
	last := newest(ft)
	for i, c := range ft.Code() {
		if ft.Date[i] == last {
			fund[c] = true
		}
	}
	have := map[int32]bool{}
	for i, c := range p.Code() {
		if p.Date[i] >= 0 {
			have[c] = true
		}
	}
	var codes []int32
	for c := range have {
		if _, ok := cik[c]; ok && !fund[c] {
			codes = append(codes, c)
		}
	}
	sort.Slice(codes, func(a, b int) bool { return words.name[codes[a]] < words.name[codes[b]] })
	g := NewGrid(days, codes)
	N, T := len(codes), len(g.Cal)
	m := &Market{Name: "us", G: g, V: map[string]Mat{}, F: map[string]Mat{}, Core: -1}
	px, close, vol := g.pricesOf(p)
	p = nil
	m.Px, m.Close = px, close
	m.ages()
	prices(m, vol)
	later := splits(g, dir)
	// Berkshire's class B share is BRK-B in one list, BRK/B or BRKB in another
	alias := map[int32]int32{}
	for _, c := range codes {
		if w := words.name[c]; strings.Contains(w, "-") {
			for _, s := range []string{"", "/"} {
				a := words.Of([]byte(strings.Replace(w, "-", s, 1)))
				if _, ok := g.Col[a]; !ok {
					alias[a] = c
				}
			}
		}
	}
	rename := func(t *Table) *Table {
		for i, c := range t.Code() {
			if a, ok := alias[c]; ok {
				t.Code()[i] = a
			}
		}
		return t
	}

	m.Value, m.Liquid = make(Mat, N), bools(N, T)
	for j := 0; j < N; j++ {
		a := make([]float64, T)
		for t := range a {
			a[t] = close[j][t] * vol[j][t]
		}
		full, some := rollSum(a, 20, 12), rollSum(a, 20, 10)
		for t := range a {
			some[t] /= 20
			raw := close[j][t]
			if k := later[j]; k != nil {
				raw *= k[t]
			}
			m.Liquid[j][t] = full[t]/20 >= 2e6 && raw >= 3
		}
		m.Value[j] = some
	}

	// --- 13F
	ftd := rename(since(Load(dir, "ftd", "code", "cusip", "fails"), from))
	norm := map[int32]int32{}
	cu := func(w int32) int32 {
		if w < 0 {
			return -1
		}
		if x, ok := norm[w]; ok {
			return x
		}
		s := strings.ToUpper(words.name[w])
		for len(s) < 9 {
			s = "0" + s
		}
		x := words.Of([]byte(s))
		norm[w] = x
		return x
	}
	type seen struct {
		d int32
		c int32
	}
	uses := map[int32]map[int32][]int32{} // security number -> ticker -> days on which it was used
	tick := map[int32]seen{}              // security number -> the last of our tickers it was traded under
	for i, c := range ftd.Code() {
		if _, ok := g.Col[c]; !ok || ftd.Date[i] < 0 {
			continue
		}
		k := cu(ftd.Str["cusip"][i])
		if k < 0 {
			continue
		}
		if x, ok := tick[k]; !ok || ftd.Date[i] >= x.d {
			tick[k] = seen{ftd.Date[i], c}
		}
		if uses[k] == nil {
			uses[k] = map[int32][]int32{}
		}
		uses[k][c] = append(uses[k][c], ftd.Date[i])
	}
	// a changed ticker: the quarter belongs to the one that had a price when the quarter became known
	tickerOf := func(number, quarter int32) (int32, bool) {
		last, ok := tick[number]
		if !ok || len(uses[number]) < 2 {
			return last.c, ok
		}
		s := min(g.From(quarter+48), T-1)
		now := g.Cal[s]
		best, rank, when := int32(-1), 0, int32(0)
		for c, ds := range uses[number] {
			p, alive := m.Px[g.Col[c]], false
			for t := max(0, s-10); t <= s; t++ {
				alive = alive || fin(p[t])
			}
			if !alive {
				continue
			}
			was, first := int32(-1), int32(1<<30)
			for _, d := range ds {
				first = min(first, d)
				if d <= now {
					was = max(was, d)
				}
			}
			r, w := 1, -first // not used yet: the earliest
			if was >= 0 {
				r, w = 2, was
			}
			name := words.name[c]
			if best < 0 || r > rank || r == rank && (w > when || w == when && (r == 2) == (name > words.name[best])) {
				best, rank, when = c, r, w
			}
		}
		if best < 0 {
			return last.c, true
		}
		return best, true
	}
	ftd.Str["cusip"] = nil
	f := since(Load(dir, "f13", "cusip", "inst_shares", "n_mgr", "n_act", "n_top", "w_act", "n_all", "n_act_all"), from)
	seenAt := Load(dir, "f13", "x").Date // dates only
	_ = seenAt
	sn := Load(dir, "f13", "seen")
	type qrow struct{ sh, n, mx, act, top, w float64 }
	quarters := map[int32]map[int]*qrow{}
	all, allAct, late := map[int32]float64{}, map[int32]float64{}, map[int32]int32{}
	for i, d := range f.Date {
		if d < 0 {
			continue
		}
		if x := sn.Day["seen"]; x != nil && x[i] >= 0 {
			late[d] = max(late[d], x[i])
		}
		c, ok := tickerOf(f.Str["cusip"][i], d)
		if !ok {
			continue
		}
		j := g.Col[c]
		if quarters[d] == nil {
			quarters[d] = map[int]*qrow{}
		}
		q := quarters[d][j]
		if q == nil {
			q = &qrow{}
			quarters[d][j] = q
		}
		q.sh += f.Num["inst_shares"][i]
		q.n += f.Num["n_mgr"][i]
		q.mx = math.Max(q.mx, f.Num["n_mgr"][i])
		q.act = math.Max(q.act, f.Num["n_act"][i])
		q.top = math.Max(q.top, f.Num["n_top"][i])
		q.w = math.Max(q.w, f.Num["w_act"][i])
		all[d], allAct[d] = math.Max(all[d], f.Num["n_all"][i]), math.Max(allAct[d], f.Num["n_act_all"][i])
	}
	f = nil
	var qs []int32
	for d := range quarters {
		qs = append(qs, d)
	}
	sort.Slice(qs, func(a, b int) bool { return qs[a] < qs[b] })
	for _, k := range []string{"f13_breadth_chg", "f13_act_chg", "f13_top_chg", "f13_w_chg"} {
		m.V[k] = g.New()
	}
	m.F["f13_act_share"] = g.New()
	use := func(i int) int { // public 48 days after the quarter, or when our own system had it
		d := qs[i] + 48
		if x, ok := late[qs[i]]; ok {
			d = max(d, x)
		}
		return g.From(d)
	}
	zero := &qrow{}
	for i := 1; i < len(qs); i++ {
		a, b := use(i), T
		if i+1 < len(qs) {
			b = use(i + 1)
		}
		b = min(b, a+80, T)
		now, was := quarters[qs[i]], quarters[qs[i-1]]
		for j := 0; j < N; j++ {
			x, y := now[j], was[j]
			if x == nil {
				x = zero
			}
			if y == nil {
				y = zero
			}
			hi, lo := math.Max(x.mx, y.mx), math.Min(x.mx, y.mx)
			ok := hi > 0 && (hi < 30 || lo*4 >= hi)
			n1, n0 := allAct[qs[i]], allAct[qs[i-1]]
			v := []float64{same((x.mx-y.mx)/all[qs[i-1]]*100, 7), same((x.act/n1-y.act/n0)*100, 7), same((x.top/n1-y.top/n0)*100, 7), same((x.w/n1-y.w/n0)*1e4, 7)}
			for t := a; t < b; t++ {
				if ok {
					for q, k := range []string{"f13_breadth_chg", "f13_act_chg", "f13_top_chg", "f13_w_chg"} {
						m.V[k][j][t] = v[q]
					}
				}
				if x.mx > 0 {
					m.F["f13_act_share"][j][t] = x.act / n1 * 100
				}
			}
		}
	}

	// --- one security per company: the one most managers held on average up to that day, then the most traded up to that day
	family := map[int][]int{}
	for j, c := range codes {
		if k, ok := cik[c]; ok && k > 0 && k != 312070 { // only notes that track something else
			family[k] = append(family[k], j)
		}
	}
	mainDay := bools(N, T)
	for _, js := range family {
		best := make([]float64, T)
		turn := make([]float64, T)
		pick := make([]int, T)
		for t := range pick {
			pick[t], best[t] = -1, -1
		}
		for _, j := range js {
			avg, sum, n := make([]float64, T), 0.0, 0.0
			for _, d := range qs {
				if q := quarters[d][j]; q != nil {
					sum += q.n
					n++
					for t := g.From(d) + 32; t < T; t++ {
						avg[t] = math.Round(sum/n*1e6) / 1e6
					}
				}
			}
			s, k, seenLast := 0.0, 0.0, -100
			for t := 0; t < T; t++ {
				if v := close[j][t] * vol[j][t]; fin(v) {
					s += v
					k++
					seenLast = t
				}
				if t-seenLast > 19 { // not traded yet, or no longer
					continue
				}
				x := s / k
				if avg[t] > best[t] || avg[t] == best[t] && x > turn[t] {
					best[t], turn[t], pick[t] = avg[t], x, j
				}
			}
		}
		for t, j := range pick {
			if j < 0 { // none of them has traded yet: a company with one security has nothing to choose
				if len(js) == 1 {
					mainDay[js[0]][t] = true
				}
				continue
			}
			mainDay[j][t] = true
		}
	}

	// --- shares outstanding as the company itself reported them
	sh := make(Mat, N)
	st := Load(dir, "shares", "cik", "shares", "end")
	type rep struct {
		end string
		d   int32
		v   float64
	}
	latest := map[int]rep{}
	for i := range st.Date {
		k, e := int(st.Num["cik"][i]), words.name[st.Str["end"][i]]
		if x, ok := latest[k]; !ok || e > x.end || e == x.end && st.Date[i] >= x.d {
			latest[k] = rep{e, st.Date[i], st.Num["shares"][i]}
		}
	}
	hs := Load(dir, "shares_hist", "cik", "shares")
	if !oldRules { // the newest reports are in a file of their own, by the day on their cover
		for i := range st.Date {
			if e := st.Str["end"][i]; e >= 0 && fin(st.Num["shares"][i]) {
				hs.Date = append(hs.Date, parseDay(words.name[e]))
				hs.Num["cik"], hs.Num["shares"], hs.N = append(hs.Num["cik"], st.Num["cik"][i]), append(hs.Num["shares"], st.Num["shares"][i]), hs.N+1
			}
		}
	}
	each := &Table{Num: map[string][]float64{}, Str: map[string][]int32{}}
	for i := range hs.Date { // one row for every security of the company
		for _, j := range family[int(hs.Num["cik"][i])] {
			each.Date, each.Str["code"], each.Num["shares"], each.N = append(each.Date, hs.Date[i]), append(each.Str["code"], codes[j]), append(each.Num["shares"], hs.Num["shares"][i]), each.N+1
		}
	}
	hs = each
	since(hs, 0)
	toToday(g, later, hs, "shares", hs.Code())
	order, same1 := make([]int32, hs.N), map[[2]int32]int{}
	for i := range hs.Date {
		if hs.Date[i] < 0 || hs.Str["code"][i] < 0 { // not one of the ranked securities
			hs.Date[i] = -1
			continue
		}
		hs.Date[i] += 10
		if s := g.From(hs.Date[i]); s < T {
			order[i] = hs.Date[i]
			hs.Date[i] = g.Cal[s] // from the next session on; of two reports on one session the later one
			key := [2]int32{hs.Str["code"][i], int32(s)}
			if q, ok := same1[key]; ok {
				if order[q] > order[i] {
					hs.Date[i] = -1
					continue
				}
				hs.Date[q] = -1
			}
			same1[key] = i
		} else {
			hs.Date[i] = -1
		}
	}
	hw := g.Wide(hs, "shares", 400)
	for j := range hw {
		x, next := hw[j], nan
		for t := T - 1; t >= 0 && !oldRules; t-- { // before the first report nobody knew the number
			if !(x[t] > 0) || !mainDay[j][t] {
				x[t] = nan
			}
		}
		for t := T - 1; t >= 0 && oldRules; t-- {
			if x[t] > 0 {
				next = x[t]
			} else {
				x[t] = next
			}
			if !fin(x[t]) {
				if r, ok := latest[cik[codes[j]]]; ok && r.v > 0 {
					x[t] = r.v
				}
			}
		}
		sh[j] = x
	}
	hw = nil

	// --- size of the company
	for _, d := range qs {
		for j, q := range quarters[d] {
			if x := later[j]; x != nil {
				q.sh *= x[max(0, g.From(d+1)-1)]
			}
		}
	}
	ht := &Table{Num: map[string][]float64{}, Str: map[string][]int32{}}
	for _, d := range qs {
		for j, q := range quarters[d] {
			ht.Date, ht.Str["code"], ht.Num["s"], ht.N = append(ht.Date, d), append(ht.Str["code"], codes[j]), append(ht.Num["s"], q.sh), ht.N+1
		}
	}
	held := g.Wide(ht, "s", 70)
	m.Cap = make(Mat, N)
	m.F["inst_own_pct"] = make(Mat, N)
	good := make(Mat, N)
	for j := range held {
		held[j] = shift(held[j], 32)
		own, gd := make([]float64, T), make([]float64, T)
		for t := range own {
			own[t], gd[t] = nan, nan
			if sh[j][t] > 0 {
				own[t] = held[j][t] / sh[j][t] * 100
				if c := close[j][t] * sh[j][t]; m.Value[j][t]/c >= .0007 {
					gd[t] = c
				}
			}
			if !(held[j][t] > 0) {
				held[j][t] = nan
			}
		}
		m.F["inst_own_pct"][j], good[j] = own, gd
	}
	ratio := make([]float64, T)
	var q []float64
	for t := range ratio {
		q = q[:0]
		for j := range good {
			if r := good[j][t] / (close[j][t] * held[j][t]); fin(r) {
				q = append(q, r)
			}
		}
		ratio[t] = nan
		if n := len(q); n > 0 {
			sort.Float64s(q)
			ratio[t] = (q[n/2] + q[(n-1)/2]) / 2
		}
	}
	ratio = carry(ratio, -1)
	for j := range good {
		c := good[j]
		for t := range c {
			if !fin(c[t]) {
				c[t] = close[j][t] * held[j][t] * ratio[t]
			}
			if !mainDay[j][t] {
				c[t] = nan
			}
		}
		m.Cap[j] = c
	}
	held, good = nil, nil

	// --- short sellers
	sv := rename(since(Load(dir, "shortvol", "code", "short_vol", "total_vol"), from))
	a, b := g.Wide(sv, "short_vol", 0), g.Wide(sv, "total_vol", 0)
	sv = nil
	r := make(Mat, N)
	for j := range a {
		x, y := rollSum(a[j], 20, 12), rollSum(b[j], 20, 12)
		for t := range x {
			if y[t] > 0 {
				x[t] = x[t] / y[t] * 100
			} else {
				x[t] = nan
			}
		}
		r[j] = x
	}
	m.F["short_vol_ratio_20"] = r
	a, b = nil, nil
	si := rename(since(Load(dir, "si", "code", "si"), from))
	toToday(g, later, si, "si", si.Code())
	for i, d := range si.Date {
		if d >= 0 {
			si.Date[i] = workdays(d, 8)
		}
	}
	w := g.Wide(si, "si", 15)
	si = nil
	pct, dtc := make(Mat, N), make(Mat, N)
	for j := range w {
		day := rollSum(vol[j], 20, 12)
		x, y := make([]float64, T), make([]float64, T)
		for t := range x {
			x[t], y[t] = nan, nan
			if sh[j][t] > 0 {
				x[t] = w[j][t] / sh[j][t] * 100
			}
			if day[t] > 0 {
				y[t] = w[j][t] / (day[t] / 20)
			}
		}
		pct[j], dtc[j] = x, y
	}
	m.F["short_interest_pct"], m.F["short_interest_dtc"] = pct, dtc
	m.F["short_interest_chg"], m.F["turnover_20"] = make(Mat, N), make(Mat, N)
	for j := range w {
		m.F["short_interest_chg"][j] = growth(w[j], 15)
		x := rollSum(vol[j], 20, 12)
		for t := range x {
			if sh[j][t] > 0 {
				x[t] = x[t] / 20 / sh[j][t] * 100
			} else {
				x[t] = nan
			}
		}
		m.F["turnover_20"][j] = x
	}
	w = nil
	// --- fails to deliver, one figure per release
	toToday(g, later, ftd, "fails", ftd.Code())
	type key struct{ d, c int32 }
	sum := map[key]float64{}
	for i, d := range ftd.Date {
		if d < 0 {
			continue
		}
		if _, ok := g.Col[ftd.Code()[i]]; !ok || !fin(ftd.Num["fails"][i]) {
			continue
		}
		y, mo, dd := ymd(d)
		mo++
		if mo > 12 {
			y, mo = y+1, 1
		}
		out := dayOf(y, mo, 1)
		if dd > 15 {
			out = dayOf(y, mo, 1) + 15
		}
		sum[key{out, ftd.Code()[i]}] += ftd.Num["fails"][i]
	}
	ftd = nil
	ht = &Table{Num: map[string][]float64{}, Str: map[string][]int32{}}
	for k, v := range sum {
		ht.Date, ht.Str["code"], ht.Num["s"], ht.N = append(ht.Date, k.d), append(ht.Str["code"], k.c), append(ht.Num["s"], v), ht.N+1
	}
	sum = nil
	w = g.Wide(ht, "s", 12)
	for j := range w {
		for t := range w[j] {
			if sh[j][t] > 0 {
				w[j][t] = w[j][t] / sh[j][t] * 100
			} else {
				w[j][t] = nan
			}
		}
	}
	m.F["ftd_pct_20"] = w
	// --- insiders. A value above a tenth of the company is a typing error
	ins := since(Load(dir, "insider", "code", "ins_buy_value", "ins_sell_value", "ins_buyers"), from)
	first := int32(1 << 30)
	for i, d := range ins.Date {
		if d >= 0 {
			ins.Date[i] = workdays(d, 2)
			first = min(first, ins.Date[i])
		}
	}
	s0 := g.From(first)
	bv, sl, by := g.Wide(ins, "ins_buy_value", 0), g.Wide(ins, "ins_sell_value", 0), g.Wide(ins, "ins_buyers", 0)
	ins = nil
	net := make(Mat, N)
	for j := range bv {
		cap := make([]float64, T)
		for t := range cap {
			cap[t] = nan
			if sh[j][t] > 0 {
				cap[t] = close[j][t] * sh[j][t]
			}
			if t < s0 {
				bv[j][t], sl[j][t], by[j][t] = nan, nan, nan
				continue
			}
			for _, x := range []Mat{bv, sl} {
				if v := x[j][t]; !fin(v) || !(v <= cap[t]*.1) {
					x[j][t] = 0
				}
			}
			if !fin(by[j][t]) {
				by[j][t] = 0
			}
		}
		x, y := rollSum(bv[j], 63, 1), rollSum(sl[j], 63, 1)
		for t := range x {
			if cap[t] > 0 {
				x[t] = (x[t] - y[t]) / cap[t] * 1e4
			} else {
				x[t] = nan
			}
		}
		net[j], by[j] = x, rollSum(by[j], 63, 1)
	}
	m.F["insider_net_buy_90"], m.F["insider_buyers_90"] = net, by
	m.Ind = sectors(dir, codes, cik)
	return m
}

func sectors(dir string, codes []int32, cik map[int32]int) []int {
	t := Load(dir, "sic", "cik", "sic")
	at, sic := map[int]int32{}, map[int]int{}
	for i, d := range t.Date {
		k := int(t.Num["cik"][i])
		if x, ok := at[k]; !ok || d >= x {
			at[k], sic[k] = d, int(t.Num["sic"][i])
		}
	}
	out, n := make([]int, len(codes)), 0
	for j, c := range codes {
		out[j] = -1
		if s, ok := sic[cik[c]]; ok {
			out[j] = sectorOf(s)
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

// SEC industry codes, sixteen groups; the first range that fits wins. 99 = none of them
var sectorTable = [][]int{
	{1, 3674, 3674, 3559, 3559},
	{2, 2830, 2836, 3693, 3693, 3821, 3821, 3826, 3826, 3829, 3829, 3840, 3851, 5047, 5047, 5122, 5122, 6324, 6324, 8000, 8099, 8731, 8731},
	{3, 7370, 7379},
	{4, 3570, 3579, 3660, 3679, 3810, 3829},
	{5, 6500, 6599, 6798, 6798},
	{6, 6000, 6799},
	{7, 1200, 1399, 2900, 2999, 4610, 4619, 4922, 4923},
	{8, 4900, 4999},
	{9, 5000, 5999},
	{10, 100, 999, 2000, 2199, 2840, 2844},
	{11, 1000, 1099, 1400, 1499, 2600, 2699, 2800, 2899, 3200, 3399},
	{12, 2200, 2599, 3000, 3199, 3630, 3659, 3711, 3711, 3714, 3716, 3750, 3751, 3900, 3999, 7000, 7099, 7800, 7999},
	{13, 2700, 2799, 4800, 4899},
	{14, 4000, 4599, 4700, 4799},
	{15, 1500, 1799, 3400, 3799},
	{16, 7200, 7799, 8100, 8999},
}

func sectorOf(s int) int {
	if s == 0 {
		return -1
	}
	for _, r := range sectorTable {
		for i := 1; i < len(r); i += 2 {
			if s >= r[i] && s <= r[i+1] {
				return r[0]
			}
		}
	}
	return 99
}
